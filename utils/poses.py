"""Read ranked Uni-Dock poses and convert selected SDF records to PDB."""

import logging
import math
import subprocess
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd
from rdkit import Chem

log = logging.getLogger(__name__)


def _smiles_from_sdf(sdf_path: Path) -> Optional[str]:
    """Extract the canonical SMILES from the first valid mol in an SDF file."""
    if not sdf_path.exists() or sdf_path.stat().st_size == 0:
        return None
    try:
        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False)
        mol = next((m for m in suppl if m is not None), None)
        if mol is None:
            return None
        for prop in ("smiles", "SMILES", "Smiles"):
            if mol.HasProp(prop):
                return mol.GetProp(prop)
        return Chem.MolToSmiles(mol)
    except Exception as e:
        log.debug(f"SMILES extraction failed for {sdf_path}: {e}")
        return None


def _query_id_from_sdf(sdf_path: Path) -> Optional[str]:
    """Extract the original ligand query_id from an SDF if Uni-Dock preserved it."""
    if not sdf_path.exists() or sdf_path.stat().st_size == 0:
        return None
    try:
        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False)
        mol = next((m for m in suppl if m is not None), None)
        if mol is None:
            return None
        for prop in ("query_id", "mol_name", "_Name"):
            if mol.HasProp(prop):
                value = mol.GetProp(prop).strip()
                if value:
                    return value
    except Exception as e:
        log.debug(f"query_id extraction failed for {sdf_path}: {e}")
    return None


def _collect_valid_poses(
    save_dir: Path,
    num_gpus: int,
    top_n_poses: int = 5,
) -> List[Tuple[str, str, str, Path, int, float]]:
    """
    Parse Uni-Dock ``results.csv`` files to identify valid docked compounds.

    Returns a list of ``(query_id, smiles, file_name, sdf_path, pose_rank, docking_score)``
    tuples
    for all valid poses that passed the Drop-Failed Protocol
    (docking score < 0.0).  ``pose_rank`` is 1-based (1 = best docking score) and
    used to select the correct model from the multi-pose SDF via obabel.
    Only the best ``top_n_poses`` poses per compound are kept.
    """
    dirs_to_check: List[Path] = []
    if num_gpus > 1:
        for gpu_id in range(num_gpus):
            gpu_dir = save_dir / f"gpu{gpu_id}"
            if gpu_dir.exists():
                dirs_to_check.append(gpu_dir)
    else:
        dirs_to_check.append(save_dir)

    results: List[Tuple[str, str, str, Path, int, float]] = []
    for d in dirs_to_check:
        results_csv = d / "results.csv"
        if not results_csv.exists():
            log.warning(f"No results.csv found in {d}")
            continue

        raw = pd.read_csv(results_csv)
        if raw.empty:
            continue

        # Keep ALL valid poses per molecule, sorted best-first (lowest docking score).
        # Assign a 1-based per-compound pose rank so we can extract the
        # correct model from the multi-model SDF with obabel -f N -l N.
        sorted_raw = raw.sort_values("score").copy()
        sorted_raw["_pose_rank"] = (
            sorted_raw.groupby("file_name").cumcount() + 1
        )

        # Limit to top_n_poses best Vina poses per compound before BoltzDock scoring
        sorted_raw = sorted_raw[sorted_raw["_pose_rank"] <= top_n_poses]

        for _, row in sorted_raw.iterrows():
            score = float(row["score"])
            if math.isnan(score) or math.isinf(score) or score >= 0.0:
                continue  # Drop-Failed: discard invalid / non-binding poses

            sdf_path = d / f"{row['file_name']}.sdf"
            if not sdf_path.exists() or sdf_path.stat().st_size == 0:
                continue

            smiles = _smiles_from_sdf(sdf_path)
            if smiles is None:
                log.debug(f"Could not extract SMILES from {sdf_path}")
                continue

            query_id = _query_id_from_sdf(sdf_path) or str(row.get("mol_name", row["file_name"]))
            results.append(
                (
                    query_id,
                    smiles,
                    str(row["file_name"]),
                    sdf_path,
                    int(row["_pose_rank"]),
                    score,
                )
            )

    log.info(f"  Collected {len(results):,} valid docked poses for BoltzDock scoring (Top-{top_n_poses} Average)")
    return results


def _sdf_to_pdb(sdf_path: Path, pdb_path: Path, model_idx: int = 1) -> bool:
    """
    Convert an SDF file to PDB using Open Babel, extracting the specified
    pose model (1-based).  Open Babel assigns residue name ``UNL`` by default.
    ``model_idx`` should match the 1-based pose rank from Uni-Dock results.csv
    so that Top-5 Average scores all poses independently.
    """
    try:
        result = subprocess.run(
            ["obabel", str(sdf_path), "-O", str(pdb_path),
             "-f", str(model_idx), "-l", str(model_idx)],  # specified pose model
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode != 0:
            log.debug(f"obabel failed for {sdf_path}: {result.stderr.strip()}")
            return False
        return pdb_path.exists() and pdb_path.stat().st_size > 0
    except subprocess.TimeoutExpired:
        log.debug(f"obabel timeout for {sdf_path}")
        return False
    except FileNotFoundError:
        raise RuntimeError(
            "Open Babel (obabel) not found on PATH. "
            "Install it with: conda install -c conda-forge openbabel"
        )
