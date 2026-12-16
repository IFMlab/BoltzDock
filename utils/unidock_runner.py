"""Dock prepared SDF files with Uni-Dock.

Each GPU processes its shard in bounded batches. Results are merged after all
shards finish. Compounds without valid poses receive no artificial score.
"""

import logging
import math
import multiprocessing as mp
import os
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd
from rdkit import Chem

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from config import UniDockConfig  # noqa: E402

log = logging.getLogger(__name__)

SMILES_COL = "smiles"
SCORE_COL = "docking_score"


def _ensure_unidock_tools_importable() -> None:
    """Use BoltzDock's vendored Uni-Dock Python wrapper when available.

    Some external ``unidock_tools`` builds have incompatible receptor handling
    and reject prepared PDBQT receptors.  Prefer the vendored wrapper so the
    receptor-preparation contract stays stable across user environments.
    """
    vendor_dir = _ROOT / "vendor"
    vendored_pkg = vendor_dir / "unidock_tools" / "application" / "unidock_pipeline.py"
    if vendored_pkg.is_file():
        vendor_path = str(vendor_dir)
        if vendor_path in sys.path:
            sys.path.remove(vendor_path)
        sys.path.insert(0, vendor_path)
        for name in list(sys.modules):
            if name == "unidock_tools" or name.startswith("unidock_tools."):
                del sys.modules[name]
        import unidock_tools.application.unidock_pipeline  # noqa: F401
        log.info("Using vendored unidock_tools from %s", vendor_dir / "unidock_tools")
        return

    try:
        import unidock_tools.application.unidock_pipeline  # noqa: F401
        return
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "BoltzDock requires Uni-Dock Python wrapper API `unidock_tools.application.unidock_pipeline`. "
            "Use the BoltzDock vendored wrapper or install a compatible Uni-Dock tools package."
        ) from exc


# ---------------------------------------------------------------------------
# Child-process entry point for one GPU shard
# (must be a top-level function so it survives pickle with spawn)
# ---------------------------------------------------------------------------

def _dock_shard_entrypoint(
    gpu_id: int,
    sdf_str_paths: List[str],
    receptor_str: str,
    cfg_dict: dict,
    workdir_str: str,
    save_dir_str: str,
) -> None:
    """
    Run UniDock on one GPU shard in an isolated child process.

    Setting CUDA_VISIBLE_DEVICES before the first CUDA import ensures the
    child process exclusively uses the requested GPU.  All arguments are
    plain Python types (str / int / float) to guarantee picklability with
    the 'spawn' start method.

    Results are written to *save_dir_str*/results.csv by UniDock; the
    parent process reads them after all shards join.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    _limit_child_thread_pools()

    # Late import: CUDA initialises here, after env-var is set.
    # unidock_tools uses Pool(os.cpu_count()) internally; patch its module-level
    # os.cpu_count to keep topology/postprocessing worker fan-out bounded.
    _ensure_unidock_tools_importable()
    import unidock_tools.application.unidock_pipeline as unidock_pipeline

    cpu_workers = max(1, int(cfg_dict.get("cpu_workers", 4)))
    unidock_pipeline.os.cpu_count = lambda: cpu_workers
    UniDock = unidock_pipeline.UniDock

    receptor = Path(receptor_str)
    sdf_paths = [Path(p) for p in sdf_str_paths]
    workdir = Path(workdir_str)
    save_dir = Path(save_dir_str)
    workdir.mkdir(parents=True, exist_ok=True)
    save_dir.mkdir(parents=True, exist_ok=True)

    runner = UniDock(
        receptor=receptor,
        ligands=sdf_paths,
        workdir=workdir,
        center_x=cfg_dict["center_x"],
        center_y=cfg_dict["center_y"],
        center_z=cfg_dict["center_z"],
        size_x=cfg_dict["size_x"],
        size_y=cfg_dict["size_y"],
        size_z=cfg_dict["size_z"],
    )
    runner.docking(
        save_dir=save_dir,
        scoring_function=cfg_dict["scoring_function"],
        search_mode=cfg_dict["search_mode"],
        exhaustiveness=cfg_dict["exhaustiveness"],
        max_step=cfg_dict["max_step"],
        num_modes=cfg_dict["num_modes"],
        refine_step=cfg_dict["refine_step"],
        energy_range=cfg_dict["energy_range"],
        seed=cfg_dict["seed"],
        batch_size=cfg_dict["batch_size"],
        score_name=cfg_dict["score_name"],
        topn=cfg_dict["num_modes"],
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_unidock_on_sdfs(
    sdf_paths: List[Path],
    receptor: Path,
    cfg: UniDockConfig,
    workdir: Path,
    save_dir: Path,
) -> pd.DataFrame:
    """
    Dock all molecules in *sdf_paths* and return a clean DataFrame.

    Parameters
    ----------
    sdf_paths : prepared ligand SDF files
    receptor  : .pdbqt (or .pdb, auto-converted) receptor file
    cfg       : UniDockConfig  (cfg.num_gpus controls single vs multi-GPU)
    workdir   : scratch directory for Uni-Dock intermediates
    save_dir  : where Uni-Dock writes docked SDF outputs

    Returns
    -------
    pd.DataFrame with columns [smiles, docking_score] – failures already removed.
    """
    if not sdf_paths:
        log.warning("run_unidock_on_sdfs: received an empty SDF list.")
        return pd.DataFrame(columns=[SMILES_COL, SCORE_COL])

    _ensure_unidock_tools_importable()

    # -----------------------------------------------------------------
    # Pre-filter: keep atom-containing SDF records only.  This protects
    # Uni-Dock from empty records in curated or third-party SDF inputs.
    # Write atom-containing molecules only to clean SDFs in the workdir.
    # -----------------------------------------------------------------
    clean_dir = workdir / "docking_inputs"
    clean_dir.mkdir(parents=True, exist_ok=True)
    clean_sdf_paths = _filter_empty_sdf_records(sdf_paths, clean_dir)

    if not clean_sdf_paths:
        log.warning("run_unidock_on_sdfs: all SDF records were empty after filtering.")
        return pd.DataFrame(columns=[SMILES_COL, SCORE_COL])

    log.info(
        f"Uni-Dock: docking {len(clean_sdf_paths):,} compounds "
        f"on {cfg.num_gpus} GPU(s) …"
    )
    log.info(f"Uni-Dock search_mode: {cfg.search_mode}")
    log.info(f"Uni-Dock exhaustiveness: {cfg.exhaustiveness}")
    log.info(f"Uni-Dock max_step: {cfg.max_step}")
    save_dir.mkdir(parents=True, exist_ok=True)
    workdir.mkdir(parents=True, exist_ok=True)

    if cfg.num_gpus > 1:
        return _run_multi_gpu(clean_sdf_paths, receptor, cfg, workdir, save_dir)
    else:
        return _run_single_gpu(clean_sdf_paths, receptor, cfg, workdir, save_dir)


# ---------------------------------------------------------------------------
# Single-GPU path
# ---------------------------------------------------------------------------

def _run_single_gpu(
    clean_sdf_paths: List[Path],
    receptor: Path,
    cfg: UniDockConfig,
    workdir: Path,
    save_dir: Path,
) -> pd.DataFrame:
    """Dock all ligands on one GPU, restarting the child process per sub-batch."""
    gpu_id = _parse_gpu_ids(cfg)[0]
    cfg_dict = _cfg_to_child_dict(cfg)
    raw = _run_gpu_batches(
        shard_index=0,
        gpu_id=gpu_id,
        shard=clean_sdf_paths,
        receptor=receptor,
        cfg=cfg,
        cfg_dict=cfg_dict,
        shard_workdir=workdir,
        shard_save=save_dir,
    )
    if raw.empty:
        log.error("Uni-Dock produced no valid raw result rows.")
        return pd.DataFrame(columns=[SMILES_COL, SCORE_COL])
    raw.to_csv(save_dir / "results.csv", index=False)
    df = _parse_results_csv(save_dir / "results.csv", save_dir)
    log.info(
        f"  Uni-Dock complete: {len(df):,} valid poses out of "
        f"{len(clean_sdf_paths):,} input compounds"
    )
    return df


# ---------------------------------------------------------------------------
# Multi-GPU path
# ---------------------------------------------------------------------------

def _run_multi_gpu(
    clean_sdf_paths: List[Path],
    receptor: Path,
    cfg: UniDockConfig,
    workdir: Path,
    save_dir: Path,
) -> pd.DataFrame:
    """
    Split ligands across cfg.num_gpus GPUs, dock in parallel child processes,
    then merge results.

    Each child process:
      • is spawned fresh (no inherited CUDA context)
      • sets CUDA_VISIBLE_DEVICES=<gpu_id> before any CUDA import
      • writes its results.csv to save_dir/gpu<N>/
    """
    gpu_ids = _parse_gpu_ids(cfg)
    n = len(gpu_ids)
    total = len(clean_sdf_paths)
    shard_size = math.ceil(total / n)
    shards = [
        clean_sdf_paths[i * shard_size: (i + 1) * shard_size]
        for i in range(n)
        if clean_sdf_paths[i * shard_size: (i + 1) * shard_size]
    ]
    log.info(
        f"  Multi-GPU docking: {n} GPUs (CUDA ids {gpu_ids}), "
        f"{[len(s) for s in shards]} ligands per shard"
    )

    cfg_dict = _cfg_to_child_dict(cfg)

    batch_size = _effective_run_batch_size(cfg)
    shard_save_dirs: list[Path] = []
    shard_workdirs: list[Path] = []
    shard_batches: list[list[list[Path]]] = []
    raw_parts_by_shard: list[list[pd.DataFrame]] = []

    for shard_index, shard in enumerate(shards):
        shard_workdir = workdir / f"gpu{shard_index}"
        shard_save = save_dir / f"gpu{shard_index}"
        shard_workdir.mkdir(parents=True, exist_ok=True)
        shard_save.mkdir(parents=True, exist_ok=True)
        batches = _chunked(shard, batch_size)
        shard_workdirs.append(shard_workdir)
        shard_save_dirs.append(shard_save)
        shard_batches.append(batches)
        raw_parts_by_shard.append([])
        log.info(
            "  GPU shard %s on CUDA id %s: %s ligands in %s memory-safe batch(es) of <= %s",
            shard_index,
            gpu_ids[shard_index],
            len(shard),
            len(batches),
            batch_size,
        )

    ctx = mp.get_context("spawn")
    max_batches = max(len(batches) for batches in shard_batches)
    for batch_index in range(max_batches):
        launched: list[tuple[int, mp.Process]] = []
        for shard_index, batches in enumerate(shard_batches):
            if batch_index >= len(batches):
                continue
            shard_save = shard_save_dirs[shard_index]
            results_csv = shard_save / "results.csv"
            if results_csv.exists():
                results_csv.unlink()
            p = ctx.Process(
                target=_dock_shard_entrypoint,
                args=(
                    gpu_ids[shard_index],
                    [str(p) for p in batches[batch_index]],
                    str(receptor),
                    cfg_dict,
                    str(shard_workdirs[shard_index] / f"batch_{batch_index:04d}"),
                    str(shard_save),
                ),
            )
            p.start()
            launched.append((shard_index, p))
            log.info(
                "  Launched GPU shard %s batch %s/%s on CUDA id %s (pid %s): %s ligands",
                shard_index,
                batch_index + 1,
                len(batches),
                gpu_ids[shard_index],
                p.pid,
                len(batches[batch_index]),
            )

        for shard_index, p in launched:
            p.join()
            batches = shard_batches[shard_index]
            if p.exitcode != 0:
                log.warning(
                    "  GPU shard %s batch %s/%s exited with code %s",
                    shard_index,
                    batch_index + 1,
                    len(batches),
                    p.exitcode,
                )
                continue
            results_csv = shard_save_dirs[shard_index] / "results.csv"
            if not results_csv.exists():
                log.warning(
                    "  GPU shard %s batch %s/%s produced no results.csv",
                    shard_index,
                    batch_index + 1,
                    len(batches),
                )
                continue
            raw = pd.read_csv(results_csv)
            if raw.empty:
                log.warning(
                    "  GPU shard %s batch %s/%s produced an empty results.csv",
                    shard_index,
                    batch_index + 1,
                    len(batches),
                )
                continue
            raw_parts_by_shard[shard_index].append(raw)
            log.info(
                "  GPU shard %s batch %s/%s finished OK: %s pose rows, %s ligands",
                shard_index,
                batch_index + 1,
                len(batches),
                len(raw),
                raw["file_name"].nunique() if "file_name" in raw.columns else "unknown",
            )

    # Merge results from all shard save dirs
    all_dfs: List[pd.DataFrame] = []
    total_input = 0
    for shard_index, shard_save in enumerate(shard_save_dirs):
        raw_parts = raw_parts_by_shard[shard_index]
        if not raw_parts:
            log.warning(f"  GPU shard {shard_index}: no raw results collected in {shard_save}")
            continue
        raw = pd.concat(raw_parts, ignore_index=True)
        results_csv = shard_save / "results.csv"
        raw.to_csv(results_csv, index=False)
        shard_df = _parse_results_csv(results_csv, shard_save)
        log.info(f"  GPU shard {shard_index}: {len(shard_df):,} valid poses")
        all_dfs.append(shard_df)
        total_input += len(shards[shard_index])

    if not all_dfs:
        log.error("Multi-GPU docking: no valid results from any shard.")
        return pd.DataFrame(columns=[SMILES_COL, SCORE_COL])

    df = pd.concat(all_dfs, ignore_index=True)
    log.info(
        f"  Uni-Dock multi-GPU complete: {len(df):,} valid poses out of "
        f"{total_input:,} input compounds"
    )
    return df


def _cfg_to_child_dict(cfg: UniDockConfig) -> dict:
    return {
        "center_x": cfg.center_x, "center_y": cfg.center_y,
        "center_z": cfg.center_z, "size_x": cfg.size_x,
        "size_y": cfg.size_y, "size_z": cfg.size_z,
        "scoring_function": cfg.scoring_function,
        "search_mode": cfg.search_mode,
        "exhaustiveness": cfg.exhaustiveness,
        "max_step": cfg.max_step, "num_modes": cfg.num_modes,
        "refine_step": cfg.refine_step, "energy_range": cfg.energy_range,
        "seed": cfg.seed, "batch_size": cfg.batch_size,
        "cpu_workers": max(1, int(getattr(cfg, "cpu_workers", 4) or 4)),
        "score_name": cfg.score_name,
    }


def _run_gpu_batches(
    *,
    shard_index: int,
    gpu_id: int,
    shard: list[Path],
    receptor: Path,
    cfg: UniDockConfig,
    cfg_dict: dict,
    shard_workdir: Path,
    shard_save: Path,
) -> pd.DataFrame:
    """
    Dock one shard as restartable sub-batches.

    A single long-lived UniDock Python process can retain RAM across internal
    Uni-Dock batches.  Running one OS child per sub-batch caps that growth and
    makes memory pressure proportional to the sub-batch size rather than the
    whole target.
    """
    shard_workdir.mkdir(parents=True, exist_ok=True)
    shard_save.mkdir(parents=True, exist_ok=True)
    batch_size = _effective_run_batch_size(cfg)
    batches = _chunked(shard, batch_size)
    log.info(
        "  GPU shard %s on CUDA id %s: %s ligands in %s memory-safe batch(es) of <= %s",
        shard_index,
        gpu_id,
        len(shard),
        len(batches),
        batch_size,
    )

    ctx = mp.get_context("spawn")
    raw_parts: list[pd.DataFrame] = []
    for batch_index, batch in enumerate(batches):
        results_csv = shard_save / "results.csv"
        if results_csv.exists():
            results_csv.unlink()
        batch_workdir = shard_workdir / f"batch_{batch_index:04d}"
        p = ctx.Process(
            target=_dock_shard_entrypoint,
            args=(
                gpu_id,
                [str(p) for p in batch],
                str(receptor),
                cfg_dict,
                str(batch_workdir),
                str(shard_save),
            ),
        )
        p.start()
        log.info(
            "  Launched GPU shard %s batch %s/%s on CUDA id %s (pid %s): %s ligands",
            shard_index,
            batch_index + 1,
            len(batches),
            gpu_id,
            p.pid,
            len(batch),
        )
        p.join()
        if p.exitcode != 0:
            log.warning(
                "  GPU shard %s batch %s/%s exited with code %s",
                shard_index,
                batch_index + 1,
                len(batches),
                p.exitcode,
            )
            continue
        if not results_csv.exists():
            log.warning(
                "  GPU shard %s batch %s/%s produced no results.csv",
                shard_index,
                batch_index + 1,
                len(batches),
            )
            continue
        raw = pd.read_csv(results_csv)
        if raw.empty:
            log.warning(
                "  GPU shard %s batch %s/%s produced an empty results.csv",
                shard_index,
                batch_index + 1,
                len(batches),
            )
            continue
        raw_parts.append(raw)
        log.info(
            "  GPU shard %s batch %s/%s finished OK: %s pose rows, %s ligands",
            shard_index,
            batch_index + 1,
            len(batches),
            len(raw),
            raw["file_name"].nunique() if "file_name" in raw.columns else "unknown",
        )

    if not raw_parts:
        return pd.DataFrame(columns=["file_name", "mol_name", "conf_id", "score"])
    return pd.concat(raw_parts, ignore_index=True)


def _effective_run_batch_size(cfg: UniDockConfig) -> int:
    run_batch_size = int(getattr(cfg, "run_batch_size", 0) or cfg.batch_size)
    internal_batch_size = int(cfg.batch_size or run_batch_size)
    return max(1, min(run_batch_size, internal_batch_size))


def _chunked(items: list[Path], size: int) -> list[list[Path]]:
    return [items[i: i + size] for i in range(0, len(items), size)]


def _limit_child_thread_pools() -> None:
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "RDKIT_NUM_THREADS",
    ):
        os.environ.setdefault(name, "1")
    os.environ.setdefault("MALLOC_ARENA_MAX", "2")


def _parse_gpu_ids(cfg: UniDockConfig) -> list[int]:
    raw = getattr(cfg, "gpu_ids", None)
    if raw:
        ids = [int(part.strip()) for part in str(raw).split(",") if part.strip()]
    else:
        ids = list(range(max(1, int(cfg.num_gpus or 1))))
    if len(ids) != int(cfg.num_gpus or len(ids)):
        raise ValueError(f"cfg.num_gpus={cfg.num_gpus} but gpu_ids={ids}")
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate Uni-Dock gpu_ids: {ids}")
    return ids


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _filter_empty_sdf_records(sdf_paths: List[Path], out_dir: Path) -> List[Path]:
    """
    Read each SDF and write a cleaned copy that contains only records with
    at least one atom.  Empty records cause Uni-Dock to abort the whole batch.

    Returns a flat list of single-molecule SDF files ready for Uni-Dock.
    """
    clean_paths: List[Path] = []
    mol_idx = 0
    for sdf in sdf_paths:
        try:
            suppl = Chem.SDMolSupplier(str(sdf), removeHs=False, sanitize=False)
        except Exception as e:
            log.debug(f"  Cannot open {sdf}: {e}")
            continue
        for mol in suppl:
            if mol is None:
                continue
            if mol.GetNumAtoms() == 0:
                log.debug(f"  Skipping empty record in {sdf.name}")
                continue
            out_path = out_dir / f"mol_{mol_idx:06d}.sdf"
            w = Chem.SDWriter(str(out_path))
            w.write(mol)
            w.close()
            clean_paths.append(out_path)
            mol_idx += 1
    log.info(f"  SDF pre-filter: {mol_idx:,} valid records from {len(sdf_paths):,} input SDF(s)")
    return clean_paths

def _parse_results_csv(results_csv: Path, save_dir: Path) -> pd.DataFrame:
    """
    Parse Uni-Dock's results.csv and the individual output SDFs to recover
    SMILES + best docking score per compound.

    Column layout of results.csv (from unidock_pipeline.py):
        file_name, mol_name, conf_id, score

    The SMILES is recovered from each docked SDF (the '_Name' or embedded
    SMILES property).  Falls back to mol_name if SMILES cannot be recovered.

    Drop-Failed Protocol:
        - Any compound whose SDF is absent or empty is excluded.
        - No artificial scores assigned.
    """
    raw = pd.read_csv(results_csv)
    if raw.empty:
        return _parse_result_sdfs(save_dir)

    # Keep only the best-scoring pose per molecule (lowest score)
    best = raw.sort_values("score").groupby("file_name", as_index=False).first()

    records = []
    for _, row in best.iterrows():
        sdf_path = save_dir / f"{row['file_name']}.sdf"
        smiles = _smiles_from_sdf(sdf_path, row["mol_name"])
        if smiles is None:
            log.debug(f"  Dropping {row['file_name']}: could not recover SMILES")
            continue
        score = float(row["score"])
        if _is_invalid_score(score):
            log.debug(f"  Dropping {row['file_name']}: invalid score {score}")
            continue
        records.append({SMILES_COL: smiles, SCORE_COL: score})

    df = pd.DataFrame(records)
    sdf_count = sum(1 for _ in save_dir.glob("*.sdf"))
    if sdf_count > len(df):
        log.warning(
            "  Uni-Dock results.csv contains %d ligand(s), but %d docked SDF(s) exist in %s; "
            "reconstructing scores from SDF outputs",
            len(df),
            sdf_count,
            save_dir,
        )
        sdf_df = _parse_result_sdfs(save_dir)
        if len(sdf_df) > len(df):
            return sdf_df
    return df


def _parse_result_sdfs(save_dir: Path) -> pd.DataFrame:
    records: list[dict[str, float | str]] = []
    for sdf_path in sorted(save_dir.glob("*.sdf")):
        parsed = _best_score_from_sdf(sdf_path)
        if parsed is None:
            continue
        smiles, score = parsed
        records.append({SMILES_COL: smiles, SCORE_COL: score})
    return pd.DataFrame(records, columns=[SMILES_COL, SCORE_COL])


def _best_score_from_sdf(sdf_path: Path) -> Optional[tuple[str, float]]:
    if not sdf_path.exists() or sdf_path.stat().st_size == 0:
        return None
    try:
        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
        best_score: Optional[float] = None
        smiles: Optional[str] = None
        for mol in suppl:
            if mol is None:
                continue
            if smiles is None:
                for prop in ["smiles", "SMILES", "Smiles"]:
                    if mol.HasProp(prop):
                        smiles = mol.GetProp(prop).strip()
                        break
                if not smiles:
                    smiles = Chem.MolToSmiles(mol)
            if not mol.HasProp(SCORE_COL):
                continue
            try:
                score = float(mol.GetProp(SCORE_COL))
            except ValueError:
                continue
            if _is_invalid_score(score):
                continue
            if best_score is None or score < best_score:
                best_score = score
        if smiles is None or best_score is None:
            return None
        return smiles, best_score
    except Exception as e:
        log.debug(f"  SDF score extraction failed for {sdf_path}: {e}")
        return None


def _smiles_from_sdf(sdf_path: Path, fallback_name: str) -> Optional[str]:
    """Extract the SMILES from a docked SDF file."""
    if not sdf_path.exists() or sdf_path.stat().st_size == 0:
        return None
    try:
        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False)
        mol = next((m for m in suppl if m is not None), None)
        if mol is None:
            return None
        # Prefer embedded SMILES property, then canonical SMILES from structure
        for prop in ["smiles", "SMILES", "Smiles"]:
            if mol.HasProp(prop):
                return mol.GetProp(prop)
        return Chem.MolToSmiles(mol)
    except Exception as e:
        log.debug(f"  SMILES extraction failed for {sdf_path}: {e}")
        return fallback_name  # fall back to mol_name


def _is_invalid_score(score: float) -> bool:
    """Return True if the score signals a failed or nonsensical dock."""
    import math
    return math.isnan(score) or math.isinf(score) or score >= 0.0
