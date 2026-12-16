"""DiffDock pose-generation backend for BoltzDock.

DiffDock is used here only as a pose generator. Its confidence score is kept as
``docking_score`` for diagnostics; final ligand ranking still comes from the
shared Boltz-2 affinity-head scoring adapter.
"""

from __future__ import annotations

import csv
import logging
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd
from rdkit import Chem

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class DiffDockConfig:
    receptor_pdb: Path
    diffdock_root: Path
    diffdock_python: Optional[Path] = None
    num_poses: int = 5
    seed: int = 181129
    force: bool = False


def run_diffdock_on_sdfs(
    *,
    sdf_paths: list[Path],
    cfg: DiffDockConfig,
    workdir: Path,
    results_dir: Path,
    pose_pdb_dir: Path,
) -> pd.DataFrame:
    """Run DiffDock on prepared ligand SDFs and return BoltzDock pose_map rows."""
    if not sdf_paths:
        return pd.DataFrame(columns=_pose_map_columns())

    workdir = Path(workdir).expanduser().resolve()
    results_dir = Path(results_dir).expanduser().resolve()
    pose_pdb_dir = Path(pose_pdb_dir).expanduser().resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    pose_pdb_dir.mkdir(parents=True, exist_ok=True)

    diffdock_root = _resolve_diffdock_root(cfg.diffdock_root)
    diffdock_python = _resolve_diffdock_python(cfg.diffdock_python)
    receptor_pdb = Path(cfg.receptor_pdb).expanduser().resolve()
    if not receptor_pdb.is_file():
        raise FileNotFoundError(f"DiffDock receptor PDB not found: {receptor_pdb}")

    input_csv = workdir / "diffdock_input.csv"
    prediction_dir = workdir / "predictions"
    inference_config = workdir / "diffdock_inference_args.yaml"
    log_path = results_dir / "diffdock.log"

    identities = [_read_sdf_identity(path) for path in sdf_paths]
    _write_input_csv(input_csv, receptor_pdb, sdf_paths, identities)
    _write_inference_config(diffdock_root, inference_config, cfg.num_poses)

    cmd = [
        str(diffdock_python),
        "-m",
        "inference",
        "--config",
        str(inference_config),
        "--protein_ligand_csv",
        str(input_csv),
        "--out_dir",
        str(prediction_dir),
        "--log",
        "INFO",
    ]
    log.info("DiffDock: docking %d compounds", len(sdf_paths))
    log.info("DiffDock root: %s", diffdock_root)
    log.info("DiffDock python: %s", diffdock_python)
    log.info("DiffDock receptor: %s", receptor_pdb)
    log.info("DiffDock samples_per_complex: %s", cfg.num_poses)
    if cfg.force or not _diffdock_outputs_complete(prediction_dir, identities, cfg.num_poses):
        with log_path.open("w") as handle:
            subprocess.run(cmd, cwd=diffdock_root, stdout=handle, stderr=subprocess.STDOUT, check=True)
    else:
        log.info("DiffDock outputs already exist; reusing %s", prediction_dir)

    rows: list[dict] = []
    pose_ligand_idx = 0
    for original_ligand_idx, (sdf_path, (query_id, smiles)) in enumerate(zip(sdf_paths, identities)):
        pose_files = _collect_diffdock_pose_files(prediction_dir / query_id, cfg.num_poses)
        if not pose_files:
            rows.append(
                {
                    "ligand_idx": pose_ligand_idx,
                    "original_ligand_idx": original_ligand_idx,
                    "query_id": query_id,
                    "smiles": smiles,
                    "pose_idx": "",
                    "docking_score": "",
                    "source_sdf": str(sdf_path),
                    "pdb_path": "",
                    "status": "diffdock_no_poses",
                    "failure_reason": f"No DiffDock rank*.sdf files found for {query_id}",
                }
            )
            pose_ligand_idx += 1
            continue
        for pose in pose_files:
            dst_pdb = pose_pdb_dir / f"pose_{pose_ligand_idx:06d}.pdb"
            try:
                _sdf_pose_to_pdb(pose["sdf_path"], dst_pdb)
                rows.append(
                    {
                        "ligand_idx": pose_ligand_idx,
                        "original_ligand_idx": original_ligand_idx,
                        "query_id": query_id,
                        "smiles": smiles,
                        "pose_idx": pose["pose_idx"],
                        "docking_score": pose["confidence"],
                        "source_sdf": str(pose["sdf_path"]),
                        "pdb_path": str(dst_pdb),
                        "status": "ok",
                        "failure_reason": "",
                    }
                )
            except Exception as exc:
                log.warning(
                    "Skipping unreadable DiffDock pose SDF for %s pose %s: %s",
                    query_id,
                    pose["pose_idx"],
                    pose["sdf_path"],
                )
                rows.append(
                    {
                        "ligand_idx": pose_ligand_idx,
                        "original_ligand_idx": original_ligand_idx,
                        "query_id": query_id,
                        "smiles": smiles,
                        "pose_idx": pose["pose_idx"],
                        "docking_score": pose["confidence"],
                        "source_sdf": str(pose["sdf_path"]),
                        "pdb_path": "",
                        "status": "diffdock_unreadable_pose_sdf",
                        "failure_reason": str(exc),
                    }
                )
            pose_ligand_idx += 1

    pose_map = pd.DataFrame(rows, columns=_pose_map_columns())
    pose_map.to_csv(results_dir / "pose_map.csv", index=False)
    pose_map.to_csv(results_dir / "diffdock_results.csv", index=False)
    ok_rows = pose_map[pose_map["status"].eq("ok")]
    log.info(
        "DiffDock complete: %d valid poses for %d/%d ligands",
        len(ok_rows),
        ok_rows["original_ligand_idx"].nunique() if not ok_rows.empty else 0,
        len(sdf_paths),
    )
    return pose_map


def _write_input_csv(
    path: Path,
    receptor_pdb: Path,
    sdf_paths: list[Path],
    identities: list[tuple[str, str]],
) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["complex_name", "protein_path", "ligand_description", "protein_sequence"])
        writer.writeheader()
        for sdf_path, (query_id, _) in zip(sdf_paths, identities):
            writer.writerow(
                {
                    "complex_name": query_id,
                    "protein_path": str(receptor_pdb),
                    "ligand_description": str(Path(sdf_path).expanduser().resolve()),
                    "protein_sequence": "",
                }
            )


def _write_inference_config(diffdock_root: Path, path: Path, num_poses: int) -> None:
    default_config = diffdock_root / "default_inference_args.yaml"
    if not default_config.is_file():
        raise FileNotFoundError(f"DiffDock default config missing: {default_config}")
    data = _read_simple_yaml(default_config)
    data["samples_per_complex"] = int(num_poses)
    data["batch_size"] = max(1, min(10, int(num_poses)))
    for key in ("model_dir", "confidence_model_dir"):
        if key in data and data[key]:
            value = Path(str(data[key]))
            if not value.is_absolute():
                data[key] = str((diffdock_root / value).resolve())
    with path.open("w") as handle:
        for key, value in data.items():
            handle.write(f"{key}: {_format_yaml_scalar(value)}\n")


def _read_simple_yaml(path: Path) -> dict:
    data: dict = {}
    for raw_line in path.read_text().splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        data[key.strip()] = _parse_yaml_scalar(value.strip())
    return data


def _parse_yaml_scalar(value: str):
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    if value.lower() in {"none", "null"}:
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value.strip("'\"")


def _format_yaml_scalar(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value)
    if not text or any(ch in text for ch in [":", "#", "[", "]", "{", "}", ","]):
        return repr(text)
    return text


def _diffdock_outputs_complete(prediction_dir: Path, identities: list[tuple[str, str]], num_poses: int) -> bool:
    return all(len(_collect_diffdock_pose_files(prediction_dir / query_id, num_poses)) >= num_poses for query_id, _ in identities)


def _collect_diffdock_pose_files(complex_dir: Path, num_poses: int) -> list[dict]:
    if not complex_dir.is_dir():
        return []
    poses: list[dict] = []
    for path in complex_dir.glob("rank*_confidence*.sdf"):
        match = re.match(r"rank(\d+)_confidence([-+0-9.]+)\.sdf$", path.name)
        if not match:
            continue
        poses.append({"pose_idx": int(match.group(1)), "confidence": float(match.group(2)), "sdf_path": path})
    poses.sort(key=lambda row: row["pose_idx"])
    if not poses and (complex_dir / "rank1.sdf").is_file():
        poses.append({"pose_idx": 1, "confidence": None, "sdf_path": complex_dir / "rank1.sdf"})
    return poses[: int(num_poses)]


def _sdf_pose_to_pdb(sdf_path: Path, pdb_path: Path) -> None:
    supplier = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
    mol = supplier[0] if supplier and len(supplier) else None
    if mol is None:
        raise RuntimeError(f"RDKit could not read DiffDock pose SDF: {sdf_path}")
    Chem.MolToPDBFile(mol, str(pdb_path))
    if not pdb_path.is_file() or pdb_path.stat().st_size == 0:
        raise RuntimeError(f"Failed to write pose PDB: {pdb_path}")


def _read_sdf_identity(path: Path) -> tuple[str, str]:
    mol = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=False)[0]
    if mol is None:
        raise RuntimeError(f"RDKit could not read ligand SDF: {path}")
    query_id = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else Path(path).stem
    smiles = ""
    for key in ("SMILES", "smiles", "input_smiles"):
        if mol.HasProp(key):
            smiles = mol.GetProp(key).strip()
            break
    if not smiles:
        try:
            smiles = Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True)
        except Exception:
            smiles = ""
    return query_id, smiles


def _resolve_diffdock_root(supplied: Path) -> Path:
    root = Path(supplied).expanduser().resolve()
    if not (root / "inference.py").is_file():
        raise FileNotFoundError(f"DiffDock root does not contain inference.py: {root}")
    return root


def _resolve_diffdock_python(supplied: Optional[Path]) -> Path:
    candidates: list[Path] = []
    if supplied:
        candidates.append(Path(supplied).expanduser())
    env_value = os.environ.get("BOLTZDOCK_DIFFDOCK_PYTHON")
    if env_value:
        candidates.append(Path(env_value).expanduser())
    candidates.append(Path.home() / "miniconda3" / "envs" / "diffdock" / "bin" / "python")
    candidates.append(Path(sys.executable))
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()
    raise FileNotFoundError("DiffDock Python not found. Pass --diffdock-python or set BOLTZDOCK_DIFFDOCK_PYTHON.")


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
