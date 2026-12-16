"""Ligand preparation and Uni-Dock settings."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Ligand preparation
# ---------------------------------------------------------------------------
@dataclass
class LigandPrepConfig:
    # `original_boltzina` mirrors the vendored Boltz affinity ligand-prep logic:
    # Boltz conformer generation, deterministic PDB atom names, and prepared_mols.pkl.
    # `prepared_sdf` bypasses 2D->3D prep and uses curated SDF files directly.
    method: str = "original_boltzina"
    prepared_sdf_dir: Optional[Path] = None
    prepared_mols_file: Optional[Path] = None
    seed: int = 181129
    num_workers: int = -1


# ---------------------------------------------------------------------------
# Uni-Dock
# ---------------------------------------------------------------------------
@dataclass
class UniDockConfig:
    center_x: float = 0.0
    center_y: float = 0.0
    center_z: float = 0.0
    size_x: float = 22.5
    size_y: float = 22.5
    size_z: float = 22.5
    scoring_function: str = "vina"
    search_mode: str = "detail"
    exhaustiveness: int = 512
    max_step: int = 40
    num_modes: int = 5
    refine_step: int = 3
    energy_range: float = 3.0
    seed: int = 181129
    batch_size: int = 18_000         # lower to 10 000 for 24 GB GPUs
    run_batch_size: int = 5_000      # outer per-process ligand batch; bounds RAM growth
    cpu_workers: int = 4             # cap unidock_tools Pool(os.cpu_count()) worker fan-out
    num_gpus: int = 1
    gpu_ids: Optional[str] = None    # comma-separated visible CUDA device ids, e.g. "0,1"
    score_name: str = "docking_score"
