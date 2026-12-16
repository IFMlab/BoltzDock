"""AutoDock Vina pose-generation backend for BoltzDock.

This module ports the docking-engine part of Boltzina into BoltzDock while
keeping the BoltzDock scoring path unchanged. It writes the same pose-map
contract consumed by the Boltz-2 affinity scoring adapter:

    ligand_idx, query_id, smiles, pose_idx, docking_score, pdb_path, status

Vina is intentionally only a pose generator here. Complex CIF construction and
pre-affinity validation remain centralized in the current Boltz-2 scoring
adapter.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Optional

import pandas as pd
from rdkit import Chem

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class VinaDockConfig:
    center_x: float
    center_y: float
    center_z: float
    size_x: float
    size_y: float
    size_z: float
    vina_config: Path
    receptor_pdb: Path
    receptor_pdbqt: Optional[Path]
    work_dir: Path
    fname: str
    vina_binary: Optional[Path] = None
    vina_cpu: int = 1
    num_modes: int = 5
    seed: int = 181129
    num_workers: int = 20
    force: bool = False


def run_vina_on_sdfs(
    *,
    sdf_paths: list[Path],
    cfg: VinaDockConfig,
    workdir: Path,
    results_dir: Path,
    pose_pdb_dir: Path,
) -> pd.DataFrame:
    """Dock prepared SDF ligands with AutoDock Vina and return pose_map rows."""
    if not sdf_paths:
        return pd.DataFrame(columns=_pose_map_columns())

    workdir = Path(workdir).expanduser().resolve()
    results_dir = Path(results_dir).expanduser().resolve()
    pose_pdb_dir = Path(pose_pdb_dir).expanduser().resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    pose_pdb_dir.mkdir(parents=True, exist_ok=True)

    vina_binary = _resolve_vina_binary(cfg.vina_binary)
    obabel = _resolve_tool("obabel")
    receptor_pdbqt = _resolve_receptor_pdbqt(cfg, workdir)

    log.info("Vina: docking %d compounds with %d worker(s)", len(sdf_paths), max(1, cfg.num_workers))
    log.info("Vina binary: %s", vina_binary)
    log.info("Vina receptor: %s", receptor_pdbqt)
    log.info("Vina config: %s", cfg.vina_config)
    log.info("Vina num_modes: %s", cfg.num_modes)

    tasks = [
        {
            "orig_ligand_idx": i,
            "sdf_path": str(Path(sdf).expanduser().resolve()),
            "workdir": str(workdir / f"ligand_{i:06d}"),
            "vina_binary": str(vina_binary),
            "obabel": str(obabel),
            "receptor_pdbqt": str(receptor_pdbqt),
            "vina_config": str(Path(cfg.vina_config).expanduser().resolve()),
            "vina_cpu": int(cfg.vina_cpu),
            "num_modes": int(cfg.num_modes),
            "seed": int(cfg.seed),
            "force": bool(cfg.force),
        }
        for i, sdf in enumerate(sdf_paths)
    ]

    if cfg.num_workers <= 1:
        worker_results = [_dock_one(task) for task in tasks]
    else:
        worker_count = max(1, int(cfg.num_workers) // max(1, int(cfg.vina_cpu)))
        with Pool(worker_count) as pool:
            worker_results = list(pool.imap(_dock_one, tasks))

    rows: list[dict] = []
    pose_ligand_idx = 0
    for result in worker_results:
        if result["status"] != "ok":
            rows.append(
                {
                    "ligand_idx": pose_ligand_idx,
                    "original_ligand_idx": result["orig_ligand_idx"],
                    "query_id": result.get("query_id", ""),
                    "smiles": result.get("smiles", ""),
                    "pose_idx": "",
                    "docking_score": "",
                    "source_sdf": result["sdf_path"],
                    "pdb_path": "",
                    "status": result["status"],
                    "failure_reason": result.get("failure_reason", ""),
                }
            )
            pose_ligand_idx += 1
            continue
        for pose in result["poses"]:
            dst_pdb = pose_pdb_dir / f"pose_{pose_ligand_idx:06d}.pdb"
            shutil.copy2(pose["pdb_path"], dst_pdb)
            rows.append(
                {
                    "ligand_idx": pose_ligand_idx,
                    "original_ligand_idx": result["orig_ligand_idx"],
                    "query_id": result["query_id"],
                    "smiles": result["smiles"],
                    "pose_idx": pose["pose_idx"],
                    "docking_score": pose["docking_score"],
                    "source_sdf": result["sdf_path"],
                    "pdb_path": str(dst_pdb),
                    "status": "ok",
                    "failure_reason": "",
                }
            )
            pose_ligand_idx += 1

    pose_map = pd.DataFrame(rows, columns=_pose_map_columns())
    pose_map.to_csv(results_dir / "pose_map.csv", index=False)
    pose_map.to_csv(results_dir / "vina_results.csv", index=False)
    ok_rows = pose_map[pose_map["status"].eq("ok")]
    log.info(
        "Vina complete: %d valid poses for %d/%d ligands",
        len(ok_rows),
        ok_rows["original_ligand_idx"].nunique() if not ok_rows.empty else 0,
        len(sdf_paths),
    )
    return pose_map


def _dock_one(task: dict) -> dict:
    sdf_path = Path(task["sdf_path"])
    out_dir = Path(task["workdir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    query_id, smiles = _read_sdf_identity(sdf_path)
    ligand_pdbqt = out_dir / "ligand.pdbqt"
    docked_pdbqt = out_dir / "docked.pdbqt"
    split_prefix = out_dir / "docked_ligand_.pdb"
    try:
        if task["force"] or not ligand_pdbqt.exists():
            _run(
                [
                    task["obabel"],
                    str(sdf_path),
                    "-O",
                    str(ligand_pdbqt),
                    "--partialcharge",
                    "gasteiger",
                ],
                timeout=300,
            )
        if task["force"] or not docked_pdbqt.exists():
            cmd = [
                task["vina_binary"],
                "--receptor",
                task["receptor_pdbqt"],
                "--ligand",
                str(ligand_pdbqt),
                "--out",
                str(docked_pdbqt),
                "--config",
                task["vina_config"],
                "--cpu",
                str(task["vina_cpu"]),
                "--num_modes",
                str(task["num_modes"]),
                "--seed",
                str(task["seed"]),
            ]
            _run(cmd, timeout=1800)
        scores = _parse_vina_scores(docked_pdbqt)
        _run([task["obabel"], str(docked_pdbqt), "-m", "-O", str(split_prefix)], timeout=300)
        poses = []
        for pose_idx in range(1, int(task["num_modes"]) + 1):
            pdb_path = out_dir / f"docked_ligand_{pose_idx}.pdb"
            if not pdb_path.is_file():
                continue
            poses.append(
                {
                    "pose_idx": pose_idx,
                    "docking_score": scores.get(pose_idx),
                    "pdb_path": str(pdb_path),
                }
            )
        if not poses:
            raise RuntimeError("Vina produced no split pose PDB files")
        return {
            "status": "ok",
            "orig_ligand_idx": task["orig_ligand_idx"],
            "sdf_path": str(sdf_path),
            "query_id": query_id,
            "smiles": smiles,
            "poses": poses,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "failed",
            "orig_ligand_idx": task["orig_ligand_idx"],
            "sdf_path": str(sdf_path),
            "query_id": query_id,
            "smiles": smiles,
            "failure_reason": str(exc),
            "poses": [],
        }


def _resolve_receptor_pdbqt(cfg: VinaDockConfig, workdir: Path) -> Path:
    if cfg.receptor_pdbqt and Path(cfg.receptor_pdbqt).is_file():
        return Path(cfg.receptor_pdbqt).expanduser().resolve()
    receptor = Path(cfg.receptor_pdb).expanduser().resolve()
    if receptor.suffix.lower() == ".pdbqt" and receptor.is_file():
        return receptor
    out_dir = workdir / "receptor"
    out_dir.mkdir(parents=True, exist_ok=True)
    source_complex_cif = cfg.work_dir / "predictions" / cfg.fname / f"{cfg.fname}_model_0.cif"
    try:
        from vendor.boltz_affinity_backend.boltzina.scripts.receptor_prep import (  # noqa: PLC0415
            parse_grid_center_from_vina_config,
            prepare_receptor_pdbqt_auto,
        )
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Vina receptor PDBQT was not supplied and vendored receptor preparation "
            f"could not be imported: {exc}"
        ) from exc

    pocket_center = parse_grid_center_from_vina_config(Path(cfg.vina_config))
    return prepare_receptor_pdbqt_auto(
        source_protein_pdb=receptor,
        output_prefix=out_dir / "receptor",
        output_dir=out_dir,
        target=cfg.fname,
        source_complex_cif=source_complex_cif if source_complex_cif.exists() else None,
        receptor_pdbqt_override=None,
        pocket_center=pocket_center,
        pocket_radius=12.0,
    )


def _read_sdf_identity(path: Path) -> tuple[str, str]:
    title = path.stem
    smiles = ""
    try:
        supplier = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=False)
        mol = supplier[0] if supplier and len(supplier) else None
        if mol is not None:
            if mol.HasProp("query_id"):
                title = mol.GetProp("query_id")
            elif mol.HasProp("_Name"):
                title = mol.GetProp("_Name") or path.stem
            if mol.HasProp("SMILES"):
                smiles = mol.GetProp("SMILES")
            else:
                smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
    except Exception:
        pass
    return title, smiles


def _parse_vina_scores(path: Path) -> dict[int, float]:
    scores: dict[int, float] = {}
    if not path.is_file():
        return scores
    rank = 1
    pattern = re.compile(r"REMARK VINA RESULT:\s+([-+]?\d+(?:\.\d+)?)")
    for line in path.read_text(errors="replace").splitlines():
        match = pattern.search(line)
        if not match:
            continue
        scores[rank] = float(match.group(1))
        rank += 1
    return scores


def _resolve_vina_binary(supplied: Optional[Path]) -> Path:
    candidates: list[Path] = []
    if supplied:
        candidates.append(Path(supplied).expanduser())
    for env_name in ("BOLTZDOCK_VINA_BINARY", "BOLTZINA_VINA_BIN"):
        if os.environ.get(env_name):
            candidates.append(Path(os.environ[env_name]).expanduser())
    found = shutil.which("vina")
    if found:
        candidates.append(Path(found))
    bundled = Path(__file__).resolve().parents[1] / "bin" / "vina"
    candidates.append(bundled)
    candidates.append(Path.home() / ".boltzina" / "bin" / "vina")
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    raise RuntimeError("AutoDock Vina binary not found. Pass --vina-binary or set BOLTZDOCK_VINA_BINARY.")


def _resolve_tool(name: str) -> Path:
    found = shutil.which(name)
    if not found:
        raise RuntimeError(f"Required tool not found on PATH for Vina backend: {name}")
    return Path(found).resolve()


def _run(cmd: list[str], *, timeout: int) -> None:
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=timeout)
    except subprocess.CalledProcessError as exc:
        stderr = (exc.stderr or "").strip()
        stdout = (exc.stdout or "").strip()
        raise RuntimeError(f"command failed: {cmd}\nstdout: {stdout[-1000:]}\nstderr: {stderr[-1000:]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"command timed out after {timeout}s: {cmd}") from exc


def _pose_map_columns() -> list[str]:
    return [
        "ligand_idx",
        "original_ligand_idx",
        "query_id",
        "smiles",
        "pose_idx",
        "docking_score",
        "source_sdf",
        "pdb_path",
        "status",
        "failure_reason",
    ]
