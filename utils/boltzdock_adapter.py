"""BoltzDock Boltz-2 affinity scoring adapter for docking poses."""

from __future__ import annotations

import csv
import inspect
import json
import logging
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from utils.native_template_cif import make_native_template_boltzina
from utils.poses import _collect_valid_poses, _sdf_to_pdb

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class BoltzDockScoreConfig:
    work_dir: Path
    receptor_pdb: Path
    fname: str
    vina_config: Path
    prepared_mols_file: Path
    boltzina_root: Path
    boltzina_python: Path = Path(sys.executable)
    batch_size: int = 1
    num_workers: int = 20
    num_gpus: int = 1
    gpu_ids: Optional[str] = None
    score_top_n: int = 1
    pose_aggregation: str = "mean"
    input_ligand_name: str = "UNL"
    ligand_chain_id: str = "B"
    keep_intermediate_files: bool = False
    boltz_override: bool = False
    rescoring_progress: str = "auto"
    progress_interval: float = 10.0
    validation_report_mode: str = "failures"
    staging_progress_interval: int = 500
    validate_cropper: bool = True
    affinity_diagnostics: bool = False
    affinity_recycling_steps: int = 1
    affinity_sampling_steps: int = 200
    affinity_diffusion_samples: int = 1
    use_kernels: bool = False
    force: bool = False


def score_unidock_with_boltzdock(
    *,
    save_dir: Path,
    output_dir: Path,
    cfg: BoltzDockScoreConfig,
    unidock_num_gpus: int,
) -> pd.DataFrame:
    """Score Uni-Dock output through the BoltzDock Boltz-2 affinity path."""
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    # Rebuild pose_pdbs from scratch: the scoring script globs every pose_*.pdb
    # in this dir, so stale poses from a prior run must not survive.
    pose_pdb_dir = output_dir / "pose_pdbs"
    if pose_pdb_dir.exists():
        shutil.rmtree(pose_pdb_dir)
    pose_pdb_dir.mkdir(parents=True, exist_ok=True)

    poses = _collect_valid_poses(save_dir, unidock_num_gpus, top_n_poses=cfg.score_top_n)
    if not poses:
        raise RuntimeError(f"No valid Uni-Dock poses found under {save_dir}")

    pdb_paths: list[Path] = []
    pose_rows: list[dict] = []
    idx_to_query_id: dict[int, str] = {}
    for ligand_idx, (query_id, smiles, file_name, sdf_path, pose_rank, docking_score) in enumerate(poses):
        pdb_path = pose_pdb_dir / f"pose_{ligand_idx:06d}.pdb"
        if not _sdf_to_pdb(sdf_path, pdb_path, model_idx=pose_rank):
            pose_rows.append(
                {
                    "ligand_idx": ligand_idx,
                    "query_id": query_id,
                    "smiles": smiles,
                    "pose_idx": pose_rank,
                    "docking_score": docking_score,
                    "source_sdf": str(sdf_path),
                    "pdb_path": str(pdb_path),
                    "status": "sdf_to_pdb_failed",
                }
            )
            continue
        pdb_paths.append(pdb_path)
        idx_to_query_id[ligand_idx] = query_id
        pose_rows.append(
            {
                "ligand_idx": ligand_idx,
                "query_id": query_id,
                "smiles": smiles,
                "pose_idx": pose_rank,
                "docking_score": docking_score,
                "source_sdf": str(sdf_path),
                "pdb_path": str(pdb_path),
                "status": "ok",
            }
        )

    pose_map = pd.DataFrame(pose_rows)
    pose_map_csv = output_dir.parent / "docking" / "results" / "pose_map.csv"
    pose_map_csv.parent.mkdir(parents=True, exist_ok=True)
    pose_map.to_csv(pose_map_csv, index=False)
    (pose_pdb_dir / "idx_to_query_id.json").write_text(json.dumps(idx_to_query_id, indent=2) + "\n")
    if not pdb_paths:
        raise RuntimeError("All Uni-Dock SDF to PDB pose conversions failed")

    return score_pose_pdbs_with_boltzdock(
        pose_map=pose_map,
        output_dir=output_dir,
        cfg=cfg,
        pose_pdb_dir=pose_pdb_dir,
        idx_to_query_id=idx_to_query_id,
    )


def score_pose_pdbs_with_boltzdock(
    *,
    pose_map: pd.DataFrame,
    output_dir: Path,
    cfg: BoltzDockScoreConfig,
    pose_pdb_dir: Path,
    idx_to_query_id: Optional[dict[int, str]] = None,
) -> pd.DataFrame:
    """Score already materialized pose PDBs through the Boltz-2 affinity head.

    Docking engines should write one PDB per pose and a ``pose_map`` table with
    ``ligand_idx``, ``query_id``, ``smiles``, ``pose_idx``, ``docking_score`` and
    ``pdb_path`` columns. This keeps pose generation pluggable while preserving
    one Boltz-2 scoring implementation.
    """
    output_dir = Path(output_dir).expanduser().resolve()
    pose_pdb_dir = Path(pose_pdb_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    pose_pdb_dir.mkdir(parents=True, exist_ok=True)

    if pose_map.empty:
        raise RuntimeError("No docking poses available for Boltz-2 scoring")
    if "ligand_idx" not in pose_map.columns or "pdb_path" not in pose_map.columns:
        raise RuntimeError("pose_map must contain ligand_idx and pdb_path columns")

    ok_pose_map = pose_map.copy()
    if "status" in ok_pose_map.columns:
        ok_pose_map = ok_pose_map[ok_pose_map["status"].fillna("ok").eq("ok")]
    ok_pose_map = ok_pose_map[ok_pose_map["pdb_path"].notna()]
    ok_pose_map = ok_pose_map.copy()
    ok_pose_map["pdb_path"] = ok_pose_map["pdb_path"].astype(str)
    ok_pose_map = ok_pose_map[ok_pose_map["pdb_path"].map(lambda value: Path(value).is_file())]
    ok_pose_map = ok_pose_map.sort_values("pdb_path").reset_index(drop=True)
    if ok_pose_map.empty:
        raise RuntimeError("No existing pose PDB files found for Boltz-2 scoring")

    scoring_pose_map = ok_pose_map.copy()
    scoring_pose_map["source_ligand_idx"] = scoring_pose_map["ligand_idx"]
    scoring_pose_map["ligand_idx"] = range(len(scoring_pose_map))
    pdb_paths = [Path(path) for path in scoring_pose_map["pdb_path"].tolist()]
    idx_to_query_id = {
        int(row["ligand_idx"]): str(row["query_id"])
        for _, row in scoring_pose_map.iterrows()
        if pd.notna(row.get("query_id"))
    }
    (pose_pdb_dir / "idx_to_query_id.json").write_text(json.dumps(idx_to_query_id, indent=2) + "\n")

    log.info("BoltzDock Boltz-2 affinity scoring backend: %s", cfg.boltzina_root)
    log.info("Boltz Python: %s", cfg.boltzina_python)
    log.info("Prepared mols: %s", cfg.prepared_mols_file)
    log.info("Pose CIF mode: native Boltz template cleanup")
    raw_csv = output_dir / "boltzina_results_raw.csv"
    _run_boltzdock_scoring_subprocess(
        cfg=cfg,
        output_dir=output_dir,
        pose_pdb_dir=pose_pdb_dir,
        raw_csv=raw_csv,
    )
    raw = pd.read_csv(raw_csv) if raw_csv.exists() else pd.DataFrame()

    pose_level = _merge_pose_scores(raw, scoring_pose_map)
    pose_level = _annotate_pose_aggregation_metadata(
        pose_level,
        score_top_n=cfg.score_top_n,
        pose_aggregation=cfg.pose_aggregation,
    )
    pose_level_csv = output_dir / "boltzina_results.csv"
    pose_level.to_csv(pose_level_csv, index=False)
    dataset = _aggregate_pose_scores(
        pose_level,
        score_top_n=cfg.score_top_n,
        pose_aggregation=cfg.pose_aggregation,
    )
    aggregated_csv = output_dir / "boltzina_results_aggregated.csv"
    dataset.to_csv(aggregated_csv, index=False)
    _write_pre_affinity_summary(output_dir, pose_level)
    return dataset


def _run_boltzdock_scoring_subprocess(
    *,
    cfg: BoltzDockScoreConfig,
    output_dir: Path,
    pose_pdb_dir: Path,
    raw_csv: Path,
) -> None:
    root = Path(__file__).resolve().parent.parent
    script = root / "scripts" / "score_boltzdock_pose_pdbs.py"
    python = Path(cfg.boltzina_python).expanduser()
    if not python.is_absolute():
        python = python.absolute()
    if not python.is_file():
        raise FileNotFoundError(f"BoltzDock scoring Python not found: {python}")
    log.info("Launching Boltz-2 scoring subprocess with Python: %s", python)
    cmd = [
        str(python),
        str(script),
        "--pose-pdb-dir",
        str(pose_pdb_dir),
        "--output-dir",
        str(output_dir),
        "--output-csv",
        str(raw_csv),
        "--work-dir",
        str(cfg.work_dir),
        "--receptor-pdb",
        str(cfg.receptor_pdb),
        "--fname",
        cfg.fname,
        "--vina-config",
        str(cfg.vina_config),
        "--prepared-mols-file",
        str(cfg.prepared_mols_file),
        "--idx-to-query-id-json",
        str(pose_pdb_dir / "idx_to_query_id.json"),
        "--boltzina-root",
        str(cfg.boltzina_root),
        "--batch-size",
        str(cfg.batch_size),
        "--num-workers",
        str(cfg.num_workers),
        "--num-gpus",
        str(cfg.num_gpus),
        "--input-ligand-name",
        cfg.input_ligand_name,
        "--ligand-chain-id",
        cfg.ligand_chain_id,
        "--rescoring-progress",
        cfg.rescoring_progress,
        "--progress-interval",
        str(cfg.progress_interval),
        "--validation-report-mode",
        cfg.validation_report_mode,
        "--staging-progress-interval",
        str(cfg.staging_progress_interval),
        "--affinity-recycling-steps",
        str(cfg.affinity_recycling_steps),
        "--affinity-sampling-steps",
        str(cfg.affinity_sampling_steps),
        "--affinity-diffusion-samples",
        str(cfg.affinity_diffusion_samples),
    ]
    if cfg.validate_cropper:
        cmd.append("--validate-cropper")
    else:
        cmd.append("--no-validate-cropper")
    if cfg.affinity_diagnostics:
        cmd.append("--affinity-diagnostics")
    if cfg.use_kernels:
        cmd.append("--use-kernels")
    if cfg.gpu_ids:
        cmd.extend(["--gpu-ids", cfg.gpu_ids])
    if cfg.keep_intermediate_files:
        cmd.append("--keep-intermediate-files")
    if cfg.boltz_override or cfg.force:
        cmd.append("--boltz-override")

    env = _boltzdock_subprocess_env(root, cfg.boltzina_root)
    subprocess.run(cmd, check=True, env=env)


def _boltzdock_subprocess_env(boltzdock_root: Path, boltzina_root: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(boltzdock_root), str(Path(boltzina_root).expanduser().resolve()), env.get("PYTHONPATH", "")]
    )
    env["BOLTZINA_ROOT"] = str(Path(boltzina_root).expanduser().resolve())
    maxit_paths: list[str] = []
    maxit_root = env.get("BOLTZDOCK_MAXIT_ROOT") or env.get("RCSBROOT")
    if not maxit_root:
        default_root = Path.home() / ".boltzina" / "maxit-v11.300-prod-src"
        if default_root.exists():
            maxit_root = str(default_root)
    if maxit_root:
        root = Path(maxit_root).expanduser().resolve()
        env["RCSBROOT"] = str(root)
        maxit_paths.extend(
            [
                str(root / "bin"),
                str(root / "maxit-v10.1" / "bin"),
            ]
        )
    maxit_bin = shutil.which("maxit")
    if maxit_bin:
        maxit_paths.append(str(Path(maxit_bin).resolve().parent))
    if maxit_paths:
        env["PATH"] = os.pathsep.join([*maxit_paths, env.get("PATH", "")])
    return env


def _merge_pose_scores(raw: pd.DataFrame, pose_map: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame(
            columns=[
                "query_id",
                "smiles",
                "pose_idx",
                "docking_score",
                "affinity_pred_value",
                "affinity_probability_binary",
                "pre_affinity_validation_pass",
                "failure_reason",
            ]
        )
    scored = raw.copy()
    if "ligand_idx" not in scored.columns:
        scored["ligand_idx"] = range(len(scored))
    scored["ligand_idx"] = scored["ligand_idx"].astype(int)
    merged = scored.merge(pose_map, on="ligand_idx", how="left", suffixes=("", "_pose"))
    for column in ("query_id", "smiles", "pose_idx", "docking_score", "source_sdf", "pdb_path"):
        pose_column = f"{column}_pose"
        if pose_column in merged.columns:
            if column in merged.columns:
                merged[column] = merged[column].where(merged[column].notna() & merged[column].astype(str).ne(""), merged[pose_column])
            else:
                merged[column] = merged[pose_column]
    merged["pre_affinity_validation_pass"] = True
    if "failure_reason" not in merged.columns:
        merged["failure_reason"] = ""
    columns = [
        "query_id",
        "smiles",
        "pose_idx",
        "docking_score",
        "affinity_pred_value",
        "affinity_probability_binary",
        "pre_affinity_validation_pass",
        "failure_reason",
        "ligand_idx",
        "source_sdf",
        "pdb_path",
    ]
    return merged[[column for column in columns if column in merged.columns]]


def _annotate_pose_aggregation_metadata(
    pose_level: pd.DataFrame,
    *,
    score_top_n: int,
    pose_aggregation: str,
) -> pd.DataFrame:
    annotated = pose_level.copy()
    annotated["score_top_n"] = int(score_top_n)
    annotated["pose_aggregation"] = pose_aggregation
    annotated["aggregation_method"] = f"top{score_top_n}_{pose_aggregation}"
    annotated["used_for_aggregation"] = False
    annotated["selected_by_aggregation"] = False
    if annotated.empty or "query_id" not in annotated.columns or "pose_idx" not in annotated.columns:
        return annotated

    topn_index = (
        annotated.sort_values(["query_id", "pose_idx"])
        .groupby("query_id", sort=False)
        .head(score_top_n)
        .index
    )
    annotated.loc[topn_index, "used_for_aggregation"] = True

    if pose_aggregation == "best_probability":
        candidates = annotated.loc[topn_index].copy()
        candidates["affinity_probability_binary"] = pd.to_numeric(
            candidates["affinity_probability_binary"],
            errors="coerce",
        )
        for _, group in candidates.dropna(subset=["affinity_probability_binary"]).groupby("query_id", sort=False):
            annotated.loc[group["affinity_probability_binary"].idxmax(), "selected_by_aggregation"] = True
    elif pose_aggregation == "best_affinity":
        candidates = annotated.loc[topn_index].copy()
        candidates["affinity_pred_value"] = pd.to_numeric(candidates["affinity_pred_value"], errors="coerce")
        for _, group in candidates.dropna(subset=["affinity_pred_value"]).groupby("query_id", sort=False):
            annotated.loc[group["affinity_pred_value"].idxmin(), "selected_by_aggregation"] = True

    return annotated


def _aggregate_pose_scores(
    pose_level: pd.DataFrame,
    *,
    score_top_n: int,
    pose_aggregation: str,
) -> pd.DataFrame:
    if pose_level.empty:
        return pd.DataFrame(
            columns=[
                "query_id",
                "smiles",
                "affinity_pred_value",
                "affinity_probability_binary",
                "docking_score",
                "consensus_score",
                "n_poses_scored",
                "aggregation_method",
            ]
        )
    allowed = {"mean", "median", "best_probability", "best_affinity"}
    if pose_aggregation not in allowed:
        raise ValueError(f"Unsupported pose_aggregation={pose_aggregation}. Allowed: {sorted(allowed)}")
    df = pose_level.copy()
    df = df.sort_values(["query_id", "pose_idx"]).groupby("query_id", as_index=False).head(score_top_n)
    df["affinity_pred_value"] = pd.to_numeric(df["affinity_pred_value"], errors="coerce")
    df["affinity_probability_binary"] = pd.to_numeric(df["affinity_probability_binary"], errors="coerce")
    if "docking_score" not in df.columns:
        df["docking_score"] = pd.NA
    df["docking_score"] = pd.to_numeric(df["docking_score"], errors="coerce")
    df = df.dropna(subset=["affinity_pred_value", "affinity_probability_binary"])

    rows: list[dict] = []
    for (query_id, smiles), group in df.groupby(["query_id", "smiles"], sort=False):
        if group.empty:
            continue
        docking_scores = pd.to_numeric(group.get("docking_score"), errors="coerce")
        docking_score = float(docking_scores.min()) if docking_scores.notna().any() else pd.NA
        if pose_aggregation == "mean":
            affinity = float(group["affinity_pred_value"].mean())
            probability = float(group["affinity_probability_binary"].mean())
        elif pose_aggregation == "median":
            affinity = float(group["affinity_pred_value"].median())
            probability = float(group["affinity_probability_binary"].median())
        elif pose_aggregation == "best_probability":
            selected = group.loc[group["affinity_probability_binary"].idxmax()]
            affinity = float(selected["affinity_pred_value"])
            probability = float(selected["affinity_probability_binary"])
        elif pose_aggregation == "best_affinity":
            selected = group.loc[group["affinity_pred_value"].idxmin()]
            affinity = float(selected["affinity_pred_value"])
            probability = float(selected["affinity_probability_binary"])
        else:
            raise ValueError(f"Unexpected pose_aggregation={pose_aggregation}")
        rows.append(
            {
                "query_id": query_id,
                "smiles": smiles,
                "affinity_pred_value": affinity,
                "affinity_probability_binary": probability,
                "docking_score": docking_score,
                "n_poses_scored": int(group["pose_idx"].count()),
                "aggregation_method": f"top{score_top_n}_{pose_aggregation}",
            }
        )
    dataset = pd.DataFrame(
        rows,
        columns=[
            "query_id",
            "smiles",
            "affinity_pred_value",
            "affinity_probability_binary",
            "docking_score",
            "n_poses_scored",
            "aggregation_method",
        ],
    )
    return _add_classic_consensus_score(dataset)


def _add_classic_consensus_score(dataset: pd.DataFrame) -> pd.DataFrame:
    """Add the single public BoltzDock consensus score to ligand-level output."""
    result = dataset.copy()
    if result.empty:
        if "consensus_score" not in result.columns:
            result["consensus_score"] = pd.Series(dtype="float64")
        return result

    docking = pd.to_numeric(result.get("docking_score"), errors="coerce")
    probability = pd.to_numeric(result.get("affinity_probability_binary"), errors="coerce")
    oriented_docking = -docking
    valid_docking = oriented_docking.dropna()
    if valid_docking.empty or valid_docking.max() == valid_docking.min():
        docking_norm = pd.Series(pd.NA, index=result.index, dtype="Float64")
    else:
        docking_norm = (oriented_docking - valid_docking.min()) / (valid_docking.max() - valid_docking.min())
    result["consensus_score"] = 0.5 * docking_norm.astype("float64") + 0.5 * probability
    preferred_columns = [
        "query_id",
        "smiles",
        "affinity_pred_value",
        "affinity_probability_binary",
        "docking_score",
        "consensus_score",
        "n_poses_scored",
        "aggregation_method",
    ]
    existing_preferred = [column for column in preferred_columns if column in result.columns]
    remaining = [column for column in result.columns if column not in existing_preferred]
    return result[existing_preferred + remaining]


def _write_pre_affinity_summary(output_dir: Path, pose_level: pd.DataFrame) -> None:
    path = output_dir / "pre_affinity_validation.csv"
    columns = ["query_id", "pose_idx", "pre_affinity_validation_pass", "failure_reason"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for _, row in pose_level.iterrows():
            writer.writerow(
                {
                    "query_id": row.get("query_id", ""),
                    "pose_idx": row.get("pose_idx", ""),
                    "pre_affinity_validation_pass": row.get("pre_affinity_validation_pass", ""),
                    "failure_reason": row.get("failure_reason", ""),
                }
            )
