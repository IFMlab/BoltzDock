import os
import gc
import subprocess
import pickle
import json
import csv
import copy
import sys
from datetime import datetime
import time
import torch
import numpy as np
from tqdm import tqdm
from pathlib import Path
from typing import List, Dict, Any, Optional
from multiprocessing import Pool
import pandas as pd
from rdkit import Chem
import shutil
Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)

from boltzina.data.parse.mmcif import parse_mmcif
from boltzina.affinity.predict_affinity import load_boltz2_model, predict_affinity
from boltzina.scripts.receptor_prep import (
    parse_grid_center_from_vina_config,
    prepare_receptor_pdbqt_auto,
    validate_receptor_pdbqt,
)
from boltz.main import get_cache_path

class Boltzina:
    def __init__(
        self,
        receptor_pdb: str,
        output_dir: str,
        config: str,
        work_dir: Optional[str] = None,
        seed: Optional[int] = None,
        num_workers: int = 4,
        vina_cpu: int = 1,
        batch_size: int = 4,
        num_boltz_poses: int = 1,
        timeout: int = 300,
        vina_override: bool = False,
        boltz_override: bool = False,
        input_ligand_name: str = "MOL",
        base_ligand_name: str = "MOL",
        ligand_chain_id: str = "B",
        fname: Optional[str] = None,
        float32_matmul_precision: str = "highest",
        scoring_only: bool = False,
        skip_docking: bool = False,
        docking_only: bool = False,
        skip_run_structure: bool = True,
        use_kernels: bool = False,
        clean_intermediate_files: bool = True,
        prepared_mols_file: Optional[str] = None,
        predict_affinity_args: Optional[dict] = None,
        pairformer_args: Optional[dict] = None,
        msa_args: Optional[dict] = None,
        steering_args: Optional[dict] = None,
        diffusion_process_args: Optional[dict] = None,
        run_trunk_and_structure: bool = True, # Strongly recommended to be True
        ligand_idx_offset: int = 0,
        chunk_id: Optional[str] = None,
        pose_aggregation: str = "best_affinity",
        aggregate_top_n: int = 5,
        native_replay_record: Optional[str] = None,
        allow_uncropped_fallback: bool = False,
        validate_cropper: bool = True,
        allow_large_molecule_skip_fraction: bool = False,
        include_debug_identity_columns: bool = False,
        vina_binary: Optional[str] = None,
        receptor_pdbqt: Optional[str] = None,
        receptor_prep_backend: str = "auto",
        record_ids_filter: Optional[set[str] | list[str]] = None,
        num_gpus: int = 1,
        gpu_ids: Optional[list[int] | str] = None,
        rescoring_progress: str = "auto",
        progress_interval: float = 10.0,
        rescoring_stale_timeout: float = 300.0,
        validation_report_mode: str = "failures",
        staging_progress_interval: int = 500,
        affinity_diagnostics: bool = False,
    ):
        self.receptor_pdb = Path(receptor_pdb)
        self.output_dir = Path(output_dir)
        self.config = Path(config)
        self.work_dir = Path(work_dir)
        self.seed = seed
        self.vina_override = vina_override
        self.boltz_override = boltz_override
        self.num_workers = num_workers
        self.batch_size = batch_size
        self.results = []
        # Pose-level failure diagnostics (filled after pre_affinity validation).
        self.pose_failures: list[dict] = []
        self._pose_failure_keys: set[tuple[str, str]] = set()
        self.scoring_validation_summary: dict[str, int] = {}
        self.num_boltz_poses = num_boltz_poses
        self.pose_idxs = [str(pose_idx) for pose_idx in range(1, self.num_boltz_poses + 1)]
        self.input_ligand_name = input_ligand_name
        self.base_ligand_name = base_ligand_name
        self.ligand_chain_id = ligand_chain_id
        self.float32_matmul_precision = float32_matmul_precision
        self.scoring_only = scoring_only
        self.skip_docking = skip_docking
        self.docking_only = docking_only
        self.skip_run_structure = skip_run_structure
        self.use_kernels = use_kernels
        self.timeout = timeout
        self.clean_intermediate_files = clean_intermediate_files
        self.predict_affinity_args = predict_affinity_args
        self.pairformer_args = pairformer_args
        self.msa_args = msa_args
        self.steering_args = steering_args
        self.diffusion_process_args = diffusion_process_args
        self.run_trunk_and_structure = run_trunk_and_structure
        # Create output directory if it doesn't exist
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.prepared_mols_file = prepared_mols_file
        self.mol_dict = None
        self.vina_cpu = vina_cpu
        self.receptor_pdbqt_override = Path(receptor_pdbqt).expanduser().resolve() if receptor_pdbqt else None
        self.receptor_prep_backend = receptor_prep_backend
        self.record_ids_filter = set(record_ids_filter) if record_ids_filter else None
        self.ligand_idx_offset = ligand_idx_offset
        self.chunk_id = chunk_id
        self.pose_aggregation = pose_aggregation
        self.aggregate_top_n = aggregate_top_n
        self.native_replay_record = native_replay_record
        self.fname = fname or self.receptor_pdb.stem.replace("_model_0_protein", "")
        self.allow_uncropped_fallback = allow_uncropped_fallback
        self.validate_cropper = validate_cropper
        self.allow_large_molecule_skip_fraction = allow_large_molecule_skip_fraction
        self.include_debug_identity_columns = include_debug_identity_columns
        self.num_gpus = int(num_gpus or 1)
        self.gpu_ids = self._normalize_gpu_ids(gpu_ids, self.num_gpus)
        self.rescoring_progress = rescoring_progress
        self.progress_interval = float(progress_interval or 10.0)
        self.rescoring_stale_timeout = float(rescoring_stale_timeout or 300.0)
        self.validation_report_mode = validation_report_mode
        self.staging_progress_interval = int(staging_progress_interval)
        self.affinity_diagnostics = bool(affinity_diagnostics)
        if self.rescoring_progress not in {"auto", "bar", "plain", "none"}:
            raise ValueError("rescoring_progress must be one of: auto, bar, plain, none")
        if self.progress_interval <= 0:
            raise ValueError("progress_interval must be > 0")
        if self.rescoring_stale_timeout <= 0:
            raise ValueError("rescoring_stale_timeout must be > 0")
        if self.validation_report_mode not in {"all", "failures", "none"}:
            raise ValueError("validation_report_mode must be one of: all, failures, none")
        if self.staging_progress_interval < 0:
            raise ValueError("staging_progress_interval must be >= 0")
        self.vina_binary = self._resolve_vina_binary(
            vina_binary,
            required=not (scoring_only or skip_docking),
        )
        if self.vina_binary is not None:
            self._print_vina_version()
        self.cropper_status: dict[str, dict] = {}
        allowed_aggregations = {
            "best_affinity",
            "best_probability",
            "mean",
            "median",
            "topn_mean",
        }
        if self.pose_aggregation not in allowed_aggregations:
            raise ValueError(
                f"Unsupported pose_aggregation={self.pose_aggregation}. "
                f"Allowed: {sorted(allowed_aggregations)}"
            )
        if self.pose_aggregation == "topn_mean" and self.aggregate_top_n < 1:
            raise ValueError("aggregate_top_n must be >= 1 when pose_aggregation=topn_mean")
        suffix = f"_{self.chunk_id}" if self.chunk_id else ""
        self.results_checkpoint_csv = self.output_dir / f"boltzina_results{suffix}.checkpoint.csv"
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_timestamp = datetime.now().isoformat(timespec="seconds")
        self._run_outputs_prepared = False
        self.runtime_metrics: dict[str, float | int | str] = {
            "run_id": self.run_id,
            "target": self.fname,
            "chunk_id": self.chunk_id or "",
            "requested_poses_per_ligand": self.num_boltz_poses,
            "ligand_count": 0,
            "receptor_prep_seconds": 0.0,
            "docking_seconds": 0.0,
            "preaffinity_seconds": 0.0,
            "scoring_seconds": 0.0,
            "aggregation_seconds": 0.0,
            "total_run_seconds": 0.0,
            "found_pose_cifs": 0,
            "scored_poses": 0,
            "skipped_failed_poses": 0,
        }

        self.ligand_files = []
        # Prepare receptor PDBQT file
        if not self.scoring_only:
            receptor_start = time.perf_counter()
            self.receptor_pdbqt = self._prepare_receptor()
            self.runtime_metrics["receptor_prep_seconds"] = time.perf_counter() - receptor_start
        else:
            self.receptor_pdbqt = self.receptor_pdb

        # Initialize cache directory and CCD
        self.cache_dir = Path(get_cache_path())
        self.ccd_path = self.cache_dir / 'ccd.pkl'
        self.ccd = None
        manifest_path = self.work_dir / "processed" / "manifest.json"
        with open(manifest_path, "r") as f:
            manifest = json.load(f)
        self.manifest = manifest

        self.fname = self._get_fname() if fname is None else fname
        self.runtime_metrics["target"] = self.fname
        torch.set_float32_matmul_precision(self.float32_matmul_precision)
        self.vina_box = self._parse_vina_box(self.config)


    @staticmethod
    def _registered_vina_candidates() -> list[Path]:
        candidates: list[Path] = []
        config_root = Path.home() / ".boltzina"
        for path in [config_root / "config.json", *config_root.glob("*.json")]:
            if not path.exists():
                continue
            try:
                data = json.loads(path.read_text())
            except Exception:
                continue
            for key in ("vina_binary", "vina_bin", "vina_path"):
                value = data.get(key)
                if value:
                    candidates.append(Path(value).expanduser())
        return candidates

    @staticmethod
    def _candidate_vina_paths(explicit: Optional[str]) -> list[Path]:
        candidates: list[Path] = []
        if explicit:
            candidates.append(Path(explicit).expanduser())
        env_value = os.environ.get("BOLTZINA_VINA_BIN")
        if env_value:
            candidates.append(Path(env_value).expanduser())
        repo_root = Path(__file__).resolve().parent
        candidates.append(repo_root / "bin" / "vina")
        candidates.extend(Boltzina._registered_vina_candidates())
        found = shutil.which("vina")
        if found:
            candidates.append(Path(found))
        for root in (
            Path.home() / ".boltzina",
            Path(sys.executable).parent,
        ):
            candidates.append(root / "vina" if root.is_dir() else root)
        return candidates

    @staticmethod
    def _resolve_vina_binary(explicit: Optional[str] = None, required: bool = True) -> Optional[Path]:
        seen: set[str] = set()
        for candidate in Boltzina._candidate_vina_paths(explicit):
            candidate = candidate.expanduser()
            key = str(candidate)
            if key in seen:
                continue
            seen.add(key)
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate.resolve()
        if required:
            raise RuntimeError(
                "AutoDock Vina executable not found.\n"
                "Set --vina_binary, config.vina_binary, BOLTZINA_VINA_BIN, "
                "or install Vina on PATH."
            )
        return None

    def _print_vina_version(self) -> None:
        try:
            proc = subprocess.run(
                [str(self.vina_binary), "--version"],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
            version = (proc.stdout or proc.stderr or "").strip().splitlines()
            version_text = version[0] if version else "version unavailable"
        except Exception as e:
            version_text = f"version check failed: {e}"
        print(f"AutoDock Vina binary: {self.vina_binary}")
        print(f"AutoDock Vina version: {version_text}")

    @staticmethod
    def _normalize_gpu_ids(gpu_ids: Optional[list[int] | str], num_gpus: int) -> list[int]:
        if gpu_ids is None or gpu_ids == "":
            return list(range(max(1, int(num_gpus or 1))))
        if isinstance(gpu_ids, str):
            ids = [int(part.strip()) for part in gpu_ids.split(",") if part.strip()]
        else:
            ids = [int(gpu_id) for gpu_id in gpu_ids]
        if not ids:
            ids = list(range(max(1, int(num_gpus or 1))))
        if num_gpus and len(ids) != int(num_gpus):
            raise ValueError(f"--num-gpus={num_gpus} but --gpu-ids has {len(ids)} entries: {ids}")
        return ids

    def _validate_gpu_options(self) -> None:
        if self.num_gpus <= 1:
            return
        if len(set(self.gpu_ids)) != len(self.gpu_ids):
            raise RuntimeError(f"duplicate GPU ids requested: {self.gpu_ids}")
        if torch.cuda.is_available():
            visible = torch.cuda.device_count()
            if self.num_gpus > visible:
                raise RuntimeError(
                    f"requested {self.num_gpus} GPUs but torch sees only {visible} visible CUDA devices"
                )
            too_high = [gpu_id for gpu_id in self.gpu_ids if gpu_id < 0 or gpu_id >= visible]
            if too_high:
                raise RuntimeError(
                    f"requested GPU ids {too_high}, but valid visible ids are 0..{visible - 1}"
                )
        else:
            raise RuntimeError("multi-GPU rescoring requested but torch.cuda.is_available() is False")
        print(f"Multi-GPU rescoring enabled: gpu_ids={self.gpu_ids}")

    @staticmethod
    def _parse_vina_box(config_path: Path) -> Optional[dict]:
        """Parse center/size from a Vina config file. Returns None if not found."""
        box = {}
        try:
            for line in Path(config_path).read_text().splitlines():
                line = line.split("#")[0].strip()
                if "=" in line:
                    key, _, val = line.partition("=")
                    key, val = key.strip(), val.strip()
                    if key in ("center_x", "center_y", "center_z",
                               "size_x", "size_y", "size_z"):
                        box[key] = float(val)
        except Exception:
            return None
        if len(box) == 6:
            return box
        return None

    @staticmethod
    def _pose_in_box(pdb_file: Path, box: dict) -> bool:
        """Return True if the ligand centre-of-mass lies within the Vina search box."""
        coords = []
        for line in pdb_file.read_text().splitlines():
            if line.startswith(("ATOM", "HETATM")):
                try:
                    x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
                    coords.append((x, y, z))
                except ValueError:
                    pass
        if not coords:
            return True  # can't check — let it through
        cx = sum(c[0] for c in coords) / len(coords)
        cy = sum(c[1] for c in coords) / len(coords)
        cz = sum(c[2] for c in coords) / len(coords)
        return (
            abs(cx - box["center_x"]) <= box["size_x"] / 2 and
            abs(cy - box["center_y"]) <= box["size_y"] / 2 and
            abs(cz - box["center_z"]) <= box["size_z"] / 2
        )

    def _prepare_receptor(self) -> Path:
        """Prepare receptor PDBQT file from the current target receptor."""
        receptor_pdbqt = self.output_dir / "receptor.pdbqt"
        pocket_center = parse_grid_center_from_vina_config(self.config)
        if receptor_pdbqt.exists() and not self.vina_override:
            report_path = self.output_dir / "receptor_prep_report.json"
            warning_text = ""
            if report_path.exists():
                try:
                    report = json.loads(report_path.read_text())
                    warning_chunks = report.get("stderr_tail") or []
                    warning_text = "\n".join(str(chunk) for chunk in warning_chunks)
                except Exception:
                    warning_text = ""
            validation = validate_receptor_pdbqt(
                self.receptor_pdb,
                receptor_pdbqt,
                pocket_center=pocket_center,
                pocket_radius=12.0,
                backend_used="existing_receptor",
                warning_text=warning_text,
            )
            if not validation["production_valid"]:
                raise RuntimeError(
                    f"existing receptor PDBQT failed production validation: "
                    f"{validation['validation_failure_reason']}"
                )
            print(f"Skipping receptor preparation for {receptor_pdbqt} because it already exists and passed validation")
            return receptor_pdbqt
        source_complex_cif = None
        try:
            source_complex_cif = self.work_dir / "predictions" / self.fname / f"{self.fname}_model_0.cif"
        except Exception:
            source_complex_cif = None
        return prepare_receptor_pdbqt_auto(
            source_protein_pdb=self.receptor_pdb,
            output_prefix=self.output_dir / "receptor",
            output_dir=self.output_dir,
            target=self.fname or self.receptor_pdb.stem,
            source_complex_cif=source_complex_cif if source_complex_cif and source_complex_cif.exists() else None,
            default_altloc="A",
            backend=self.receptor_prep_backend,
            receptor_pdbqt_override=self.receptor_pdbqt_override,
            pocket_center=pocket_center,
            pocket_radius=12.0,
        )

    def _load_ccd(self) -> Dict[str, Any]:
        if self.ccd_path.exists():
            with self.ccd_path.open('rb') as file:
                ccd = pickle.load(file)
                if self.base_ligand_name in ccd:
                    ccd.pop(self.base_ligand_name)
                return ccd
        else:
            return {}

    def _get_fname(self) -> str:
        return self.manifest["records"][0]["id"]

    def _validate_pre_docking_setup(self, ligand_files: List[str]) -> None:
        """Hard-fail on missing global setup before ligand prep or Vina starts."""
        missing: list[str] = []
        if self.vina_binary is None or not Path(self.vina_binary).is_file() or not os.access(self.vina_binary, os.X_OK):
            missing.append(
                "AutoDock Vina executable not found or not executable. "
                "Set --vina_binary, config.vina_binary, BOLTZINA_VINA_BIN, "
                "or install Vina on PATH."
            )
        if self.vina_box is None:
            missing.append(
                f"vina_config missing center/size keys or unreadable: {self.config}. "
                "Run boltzina/scripts/setup_boltzina_target.py for fresh targets."
            )
        if not self.receptor_pdb.exists():
            missing.append(f"receptor_pdb missing: {self.receptor_pdb}")
        if not ligand_files:
            missing.append("ligand_files is empty")
        else:
            missing_ligands = [str(p) for p in ligand_files if not Path(p).exists()]
            if missing_ligands:
                missing.append(f"missing ligand_files: {missing_ligands[:10]}")
        fname = self.fname
        required = {
            "work_dir": self.work_dir,
            "manifest": self.work_dir / "processed" / "manifest.json",
            "constraints": self.work_dir / "processed" / "constraints" / f"{fname}.npz",
            "mols": self.work_dir / "processed" / "mols" / f"{fname}.pkl",
            "native_pre_affinity": self.work_dir / "predictions" / fname / f"pre_affinity_{fname}.npz",
            "output_dir": self.output_dir,
        }
        for label, path in required.items():
            if label in {"work_dir", "output_dir"}:
                if not path.exists():
                    missing.append(f"{label} missing: {path}")
            elif not path.is_file():
                missing.append(f"{label} missing: {path}")
        if missing:
            raise RuntimeError("Boltzina docking setup incomplete before docking:\n- " + "\n- ".join(missing))
        print("Pre-docking setup check passed:")
        print(f"  Vina binary: {self.vina_binary}")
        print(f"  Vina config: {self.config}")
        print(f"  Receptor PDB: {self.receptor_pdb}")
        print(f"  Ligand files: {len(ligand_files)}")

    def _validate_docking_produced_poses(self, ligand_files: List[str]) -> None:
        """Stop early if docking/preprocessing produced no usable pose CIFs."""
        if not ligand_files:
            return
        found = []
        first_reason = None
        for idx, ligand_file in enumerate(ligand_files, start=self.ligand_idx_offset):
            ligand_output_dir = self.output_dir / "out" / str(idx)
            docked_ligands_dir = ligand_output_dir / "docked_ligands"
            pose_cifs = sorted(docked_ligands_dir.glob("*_complex_fix.cif")) if docked_ligands_dir.exists() else []
            found.extend(pose_cifs)
            if first_reason is None and not pose_cifs:
                docked_pdbqt = ligand_output_dir / "docked.pdbqt"
                if not docked_pdbqt.exists():
                    first_reason = f"no docked.pdbqt for ligand idx={idx} ({ligand_file})"
                elif not docked_ligands_dir.exists():
                    first_reason = f"docked_ligands directory missing for ligand idx={idx}: {docked_ligands_dir}"
                else:
                    first_reason = f"no *_complex_fix.cif files under {docked_ligands_dir}"
        if not found:
            raise RuntimeError(
                "Docking produced zero valid poses. First docking failure: "
                f"{first_reason or 'no complex_fix.cif files were produced'}"
            )

    def _chunk_suffix(self) -> str:
        return f"_{self.chunk_id}" if self.chunk_id else ""

    def _archive_path_for_stale_output(self, path: Path) -> Path:
        archive_dir = self.output_dir / "run_archives" / self.run_id
        archive_dir.mkdir(parents=True, exist_ok=True)
        rel = path.relative_to(self.output_dir)
        target = archive_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            target = target.with_name(f"{target.stem}_{self.run_id}{target.suffix}")
        return target

    def _prepare_run_outputs(self) -> None:
        """Archive stale chunk outputs before a new run writes current audit files."""
        if self._run_outputs_prepared:
            return
        self._run_outputs_prepared = True
        suffix = self._chunk_suffix()
        validation_dir = self.output_dir / "boltz_out" / "validation"
        processed_dir = self.output_dir / "boltz_out" / "processed"
        candidates: list[Path] = [
            self.output_dir / f"boltzina_pose_failures{suffix}.csv",
            self.output_dir / f"boltzina_rescore_failures{suffix}.csv",
            self.output_dir / f"boltzina_cropper_status{suffix}.csv",
            self.output_dir / f"boltzina_results{suffix}.csv",
            self.output_dir / f"boltzina_results_aggregated{suffix}.csv",
            self.output_dir / f"boltzina_results{suffix}.checkpoint.csv",
        ]
        candidates.extend(sorted(self.output_dir.glob(f"boltzina_results{suffix}_gpu*.csv")))
        candidates.extend(sorted(self.output_dir.glob(f"boltzina_results.checkpoint{suffix}_gpu*.csv")))
        if validation_dir.exists():
            candidates.extend(sorted(validation_dir.glob(f"scoring{suffix}_gpu*.log")))
            candidates.extend(sorted(validation_dir.glob("scoring_gpu*.log")))
            candidates.extend(sorted(validation_dir.glob(f"cropper_runtime_status{suffix}_gpu*.csv")))
            candidates.extend(sorted(validation_dir.glob(f"checkpoint_metadata{suffix}_gpu*.json")))
        if processed_dir.exists():
            candidates.extend(sorted(processed_dir.glob(f"manifest{suffix}_gpu*.json")))
        worker_status_dir = self.output_dir / "worker_status"
        if worker_status_dir.exists():
            worker_status_pattern = f"*{suffix}*.json" if suffix else "*.json"
            candidates.extend(sorted(worker_status_dir.glob(worker_status_pattern)))

        archived = 0
        for path in candidates:
            if not path.exists() or not path.is_file():
                continue
            archive_path = self._archive_path_for_stale_output(path)
            shutil.move(str(path), str(archive_path))
            archived += 1
        if archived:
            print(
                f"Archived {archived} stale chunk output files to "
                f"{self.output_dir / 'run_archives' / self.run_id}"
            )

    def run(self, ligand_files: List[str]) -> None:
        run_start = time.perf_counter()
        if self.scoring_only:
            print("Running scoring only...")
            self.run_scoring_only(ligand_files)
            self.runtime_metrics["total_run_seconds"] = time.perf_counter() - run_start
            return
        self.ligand_files = ligand_files
        self.runtime_metrics["ligand_count"] = len(ligand_files)
        self._prepare_run_outputs()
        if not self.skip_docking:
            self._validate_pre_docking_setup(ligand_files)
        prep_tasks = []
        for idx, ligand_file in enumerate(ligand_files, start=self.ligand_idx_offset):
            ligand_path = Path(ligand_file)
            ligand_output_dir = self.output_dir / "out" / str(idx)
            ligand_output_dir.mkdir(parents=True, exist_ok=True)
            if (ligand_output_dir / "done").exists() and not self.vina_override:
                continue
            prep_tasks.append((idx, ligand_path, ligand_output_dir))
        print(f"Docking {len(ligand_files)} ligands with {self.num_workers} workers...")

        if not self.skip_docking:
            docking_start = time.perf_counter()
            if self.num_workers == 1:
                for task in tqdm(prep_tasks, desc="Preparing ligands"):
                    self._prepare_ligand(task)
            else:
                ligand_num_workers = self.num_workers // self.vina_cpu
                with Pool(ligand_num_workers) as pool:
                    list(tqdm(pool.imap(self._prepare_ligand, prep_tasks), total=len(prep_tasks), desc="Preparing ligands"))
            self.runtime_metrics["docking_seconds"] = time.perf_counter() - docking_start
        else:
            print("Skipping docking...")

        if not self.skip_docking:
            self._validate_docking_produced_poses(ligand_files)

        if self.docking_only:
            print("[docking_only] Vina docking complete — skipping GPU rescoring.")
            return

        self.ccd = self._load_ccd()
        if self.prepared_mols_file:
            with open(self.prepared_mols_file, "rb") as f:
                self.mol_dict = pickle.load(f)

        for idx, ligand_file in enumerate(ligand_files, start=self.ligand_idx_offset):
            all_exist = True
            for pose_idx in self.pose_idxs:
                fname = f"{self.fname}_{idx}_{pose_idx}"
                if not (self.output_dir / "boltz_out" / "predictions" / fname / f"affinity_{fname}.json").exists():
                    all_exist = False
                    break
            if not all_exist:
                ligand_output_dir = self.output_dir / "out" / str(idx)
                try:
                    self._update_ccd_for_ligand(ligand_output_dir, Path(ligand_file))
                except Exception as e:
                    print(f"Warning: skipping CCD update for ligand {ligand_file} (idx={idx}): {e}")

        print("Preparing structures for scoring...")
        structure_tasks = []
        expected_by_ligand: dict[int, int] = {}
        found_by_ligand: dict[int, int] = {}
        missing_pose_record_ids: set[str] = set()
        self.scoring_validation_summary = {
            "expected_poses": 0,
            "found_pose_cifs": 0,
            "missing_pose_cifs": 0,
            "valid_pre_affinity_records": 0,
            "skipped_records": 0,
        }
        for idx, ligand_file in enumerate(ligand_files, start=self.ligand_idx_offset):
            ligand_path = Path(ligand_file)
            ligand_output_dir = self.output_dir / "out" / str(idx)
            docked_ligands_dir = ligand_output_dir / "docked_ligands"
            for pose_idx in self.pose_idxs:
                expected_complex_file = docked_ligands_dir / f"docked_ligand_{pose_idx}_{self.ligand_chain_id}_complex_fix.cif"
                complex_file = self._resolve_existing_pose_cif(expected_complex_file, pose_idx)
                fname = f"{self.fname}_{ligand_output_dir.stem}_{pose_idx}"
                if self.record_ids_filter is not None and fname not in self.record_ids_filter:
                    continue
                affinity_file = self.output_dir / "boltz_out" / "predictions" / fname / f"affinity_{fname}.json"
                pre_affinity_file = self.output_dir / "boltz_out" / "predictions" / fname / f"pre_affinity_{fname}.npz"
                self.scoring_validation_summary["expected_poses"] += 1
                expected_by_ligand[idx] = expected_by_ligand.get(idx, 0) + 1
                if affinity_file.exists() and not self.boltz_override:
                    continue
                if pre_affinity_file.exists() and not self.boltz_override:
                    continue
                if self.skip_docking and not complex_file.exists():
                    self.scoring_validation_summary["missing_pose_cifs"] += 1
                    self.scoring_validation_summary["skipped_records"] += 1
                    missing_pose_record_ids.add(fname)
                    self._record_missing_pose_cif(
                        ligand_idx=idx,
                        pose_idx=pose_idx,
                        expected_path=expected_complex_file,
                        ligand_name=str(ligand_file),
                        record_id=fname,
                    )
                    continue
                if complex_file.exists():
                    self.scoring_validation_summary["found_pose_cifs"] += 1
                    found_by_ligand[idx] = found_by_ligand.get(idx, 0) + 1
                structure_tasks.append((complex_file, pose_idx, idx))

        for idx, expected_count in expected_by_ligand.items():
            if expected_count > 0 and found_by_ligand.get(idx, 0) == 0:
                self._record_missing_pose_cif(
                    ligand_idx=idx,
                    pose_idx=None,
                    expected_path=self.output_dir / "out" / str(idx) / "docked_ligands",
                    ligand_name=self._ligand_name_for_idx(idx),
                    record_id=f"{self.fname}_{idx}",
                    stage="missing_all_pose_cifs",
                    failure_reason="all expected pose CIFs missing for ligand",
                )

        print(f"Preparing {len(structure_tasks)} structures with {self.num_workers} workers...")
        (self.output_dir / "boltz_out" / "processed").mkdir(parents=True, exist_ok=True)

        preaffinity_start = time.perf_counter()
        for complex_file, pose_idx, ligand_idx in tqdm(structure_tasks, desc="Preparing structures"):
            self._prepare_structure(complex_file, pose_idx, ligand_idx)
        self.runtime_metrics["preaffinity_seconds"] = time.perf_counter() - preaffinity_start

        # clean CCD and mol_dict
        self.ccd = None
        self.mol_dict = None
        gc.collect()

        if self.clean_intermediate_files:
            for complex_file, pose_idx, ligand_idx in tqdm(structure_tasks, desc="Preparing structures"):
                    self._cleanup_preaffinity_intermediates(pose_idx, ligand_idx)

        record_ids = []
        for idx, ligand_file in enumerate(ligand_files, start=self.ligand_idx_offset):
            ligand_path = Path(ligand_file)
            ligand_output_dir = self.output_dir / "out" / str(idx)
            docked_ligands_dir = ligand_output_dir / "docked_ligands"
            for pose_idx in self.pose_idxs:
                fname = f"{self.fname}_{idx}_{pose_idx}"
                if self.record_ids_filter is not None and fname not in self.record_ids_filter:
                    continue
                affinity_file = self.output_dir / "boltz_out" / "predictions" / fname / f"affinity_{fname}.json"
                pre_affinity_file = self.output_dir / "boltz_out" / "predictions" / fname / f"pre_affinity_{fname}.npz"
                complex_cif = self._resolve_existing_pose_cif(
                    docked_ligands_dir / f"docked_ligand_{pose_idx}_{self.ligand_chain_id}_complex_fix.cif",
                    pose_idx,
                )
                if not complex_cif.exists():
                    if fname not in missing_pose_record_ids:
                        self.scoring_validation_summary["missing_pose_cifs"] += 1
                        self.scoring_validation_summary["skipped_records"] += 1
                        missing_pose_record_ids.add(fname)
                        self._record_pose_failure(
                            ligand_idx=idx,
                            ligand_name=str(ligand_file),
                            pose_rank=pose_idx,
                            record_id=fname,
                            stage="missing_pose_cif",
                            failure_reason="expected pose CIF missing",
                            file_path=complex_cif,
                            complex_cif=complex_cif,
                            pre_affinity_path=pre_affinity_file,
                            used_uncropped_fallback=False,
                        )
                    continue
                if affinity_file.exists() and not self.boltz_override:
                    continue
                if not pre_affinity_file.exists(): # If preparation failed
                    if fname not in missing_pose_record_ids:
                        self.scoring_validation_summary["skipped_records"] += 1
                        self._record_pose_failure(
                            ligand_idx=idx,
                            ligand_name=str(ligand_file),
                            pose_rank=pose_idx,
                            record_id=fname,
                            stage="pre_affinity_generation",
                            failure_reason="pre_affinity artifact was not generated",
                            file_path=pre_affinity_file,
                            complex_cif=complex_cif,
                            pre_affinity_path=pre_affinity_file,
                            used_uncropped_fallback=False,
                        )
                    continue
                if not self._validate_record_pre_affinity(
                    pre_affinity_path=pre_affinity_file,
                    record_id=fname,
                    ligand_idx=idx,
                    pose_idx=pose_idx,
                    ligand_name=str(ligand_file),
                    complex_cif=self._resolve_existing_pose_cif(
                        docked_ligands_dir / f"docked_ligand_{pose_idx}_{self.ligand_chain_id}_complex_fix.cif",
                        pose_idx,
                    ),
                ):
                    self.scoring_validation_summary["skipped_records"] += 1
                    continue
                record_ids.append(fname)
        self.scoring_validation_summary["valid_pre_affinity_records"] = len(record_ids)

        print(f"Affinity prediction will be run for {len(record_ids)} records")
        self._print_scoring_validation_summary()
        if len(record_ids) == 0:
            if self.record_ids_filter is not None:
                print("No filtered records require scoring; extracting existing affinity outputs.")
                self._extract_results()
                self._write_cropper_status_sidecar()
                self._save_aggregated_results_csv()
                self._save_pose_failures_csv()
                return
            self._save_pose_failures_csv()
            raise RuntimeError(
                "No valid poses remain after pre_affinity validation / artifact checks. "
                "This usually indicates a ligand/CIF mapping failure (e.g., many [0,0,0] ligand atoms)."
            )
        self._update_manifest(record_ids)
        self._link_constraints(record_ids)
        record_ids = self._validate_molecule_records(record_ids)
        if len(record_ids) == 0:
            self._save_pose_failures_csv()
            raise RuntimeError(
                "No valid poses remain after molecule conformer validation. "
                "See boltzina_pose_failures.csv and boltz_out/validation/*.json."
            )
        self._update_manifest(record_ids)
        if self.validate_cropper:
            record_ids = self._validate_cropper_records(record_ids)
            if len(record_ids) == 0:
                self._save_pose_failures_csv()
                raise RuntimeError(
                    "No valid poses remain after affinity cropper validation. "
                    "See boltzina_pose_failures.csv and boltz_out/validation/*.json."
                )
            self._update_manifest(record_ids)

        print("Scoring poses with BoltzDock...")
        # Execute scoring with torch multiprocessing
        scoring_start = time.perf_counter()
        self._score_poses_dispatch(record_ids)
        self.runtime_metrics["scoring_seconds"] = time.perf_counter() - scoring_start
        aggregation_start = time.perf_counter()
        self._extract_results()
        self._write_cropper_status_sidecar()
        self._save_aggregated_results_csv()
        self._save_pose_failures_csv()
        self.runtime_metrics["aggregation_seconds"] = time.perf_counter() - aggregation_start
        self.runtime_metrics["scored_poses"] = len(self.results)
        self.runtime_metrics["found_pose_cifs"] = self.scoring_validation_summary.get("found_pose_cifs", 0)
        self.runtime_metrics["skipped_failed_poses"] = len(self.pose_failures)
        self.runtime_metrics["total_run_seconds"] = time.perf_counter() - run_start

        # Clean up intermediate files after scoring
        if self.clean_intermediate_files:
            self._cleanup_scoring_intermediates()

    def _prepare_ligand(self, task_data):
        """Prepare ligand task for multiprocessing"""
        idx, ligand_path, ligand_output_dir = task_data

        try:
            ligand_pdbqt = ligand_output_dir / "ligand.pdbqt"
            docked_pdbqt = ligand_output_dir / "docked.pdbqt"
            if not docked_pdbqt.exists() or self.vina_override:
                self._clear_stale_docking_outputs(ligand_output_dir)
                # Convert ligand to PDBQT format if needed
                self._convert_to_pdbqt(ligand_path, ligand_pdbqt)

                # Run Vina docking
                self._run_vina(ligand_pdbqt, docked_pdbqt)

            # Preprocess docked structures
            self._preprocess_docked_structures(idx, docked_pdbqt)

            # Clean up intermediate files (keep docked.pdbqt)
            if self.clean_intermediate_files:
                self._cleanup_vina_intermediates(ligand_output_dir)

            # Touch done file only on successful completion
            (ligand_output_dir / "done").touch()

        except Exception as e:
            print(f"Error processing ligand {ligand_path} (idx={idx}): {e}")
            # Remove done file if it exists (in case of partial failure)
            done_file = ligand_output_dir / "done"
            if done_file.exists():
                try:
                    done_file.unlink()
                except OSError:
                    pass

    def _clear_stale_docking_outputs(self, ligand_output_dir: Path) -> None:
        """Remove pose-derived outputs before forced redocking."""
        docked_ligands_dir = ligand_output_dir / "docked_ligands"
        if docked_ligands_dir.exists():
            shutil.rmtree(docked_ligands_dir)
        done_file = ligand_output_dir / "done"
        if done_file.exists():
            done_file.unlink()

    def _convert_to_pdbqt(self, input_file: Path, output_file: Path) -> None:
        if output_file.exists() and not self.vina_override:
            return
        # --partialcharge gasteiger is required for Vina to produce non-zero
        # affinities; without it obabel writes +0.000 for every atom.
        cmd = ["obabel", str(input_file), "-O", str(output_file),
               "--partialcharge", "gasteiger"]
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            if not output_file.exists():
                raise RuntimeError(f"Failed to create PDBQT file: {output_file}")
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Error converting {input_file} to PDBQT: {e.stderr}")
        except Exception as e:
            raise RuntimeError(f"Unexpected error during PDBQT conversion: {e}")

    def _run_vina(self, ligand_pdbqt: Path, output_pdbqt: Path) -> None:
        if output_pdbqt.exists() and not self.vina_override:
            print(f"Skipping Vina docking for {output_pdbqt} because it already exists")
            return
        if self.vina_binary is None:
            self.vina_binary = self._resolve_vina_binary(required=True)
        cmd = [
            str(self.vina_binary),
            "--receptor", str(self.receptor_pdbqt),
            "--ligand", str(ligand_pdbqt),
            "--out", str(output_pdbqt),
            "--config", str(self.config),
            "--cpu", str(self.vina_cpu),
        ]
        try:
            subprocess.run(cmd, check=True, timeout=self.timeout,
                           capture_output=True, text=True)
            if not output_pdbqt.exists():
                raise RuntimeError(f"Vina failed to create output file: {output_pdbqt}")
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"Vina docking timed out for {ligand_pdbqt} after {self.timeout} seconds")
        except subprocess.CalledProcessError as e:
            stderr = (e.stderr or "").strip()
            raise RuntimeError(f"Vina docking failed for {ligand_pdbqt}: {stderr}")
        except Exception as e:
            raise RuntimeError(f"Unexpected error during Vina docking: {e}")

    def _preprocess_docked_structures(self, ligand_idx: int, docked_pdbqt: Path) -> None:
        ligand_output_dir = self.output_dir / "out" / str(ligand_idx)
        docked_ligands_dir = ligand_output_dir / "docked_ligands"
        docked_ligands_dir.mkdir(exist_ok=True)
        complex_fix_cifs = [
            docked_ligands_dir / f"docked_ligand_{pose_idx}_{self.ligand_chain_id}_complex_fix.cif"
            for pose_idx in self.pose_idxs
        ]

        if all(complex_fix_cif.exists() for complex_fix_cif in complex_fix_cifs) and not self.vina_override:
            return

        # Convert PDBQT to PDB and split into multiple files
        cmd = [
            "obabel", str(docked_pdbqt), "-m", "-O",
            str(docked_ligands_dir / "docked_ligand_.pdb")
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to convert docked PDBQT to PDB files: {e.stderr}")
        except Exception as e:
            raise RuntimeError(f"Unexpected error during PDBQT to PDB conversion: {e}")

        # Process each docked pose
        for pose_idx in self.pose_idxs:
            pdb_file = docked_ligands_dir / f"docked_ligand_{pose_idx}.pdb"
            if not pdb_file.exists():
                continue

            # Skip poses whose centre-of-mass lies outside the Vina search box
            if self.vina_box and not self._pose_in_box(pdb_file, self.vina_box):
                print(f"  [box filter] pose {pose_idx} out of search box — skipping Boltz-2 rescoring")
                continue

            ligand_output_dir = self.output_dir / "out" / str(ligand_idx)
            base_name = f"docked_ligand_{pose_idx}"
            self._process_pose(ligand_output_dir, base_name, pdb_file)

    def _process_pose(self, ligand_output_dir: Path, base_name: str, pdb_file: Path) -> None:
        docked_ligands_dir = ligand_output_dir / "docked_ligands"
        docked_ligands_dir.mkdir(exist_ok=True)
        prep_file = docked_ligands_dir / f"{base_name}_prep.pdb"
        complex_file = docked_ligands_dir / f"{base_name}_{self.ligand_chain_id}_complex.pdb"
        complex_cif = docked_ligands_dir / f"{base_name}_{self.ligand_chain_id}_complex.cif"
        complex_fix_cif = docked_ligands_dir / f"{base_name}_{self.ligand_chain_id}_complex_fix.cif"
        if complex_fix_cif.exists() and not self.vina_override:
            return
        # Process with pdb_chain and pdb_rplresname
        try:
            if self.input_ligand_name != self.base_ligand_name:
                cmd1 = f"pdb_chain -{self.ligand_chain_id} {pdb_file} | pdb_rplresname -\"{self.input_ligand_name}\":{self.base_ligand_name} | pdb_tidy > {prep_file}"
                subprocess.run(cmd1, shell=True, check=True)
            else:
                cmd1 = f"pdb_chain -{self.ligand_chain_id} {pdb_file} | pdb_tidy > {prep_file}"
                subprocess.run(cmd1, shell=True, check=True)

            if not prep_file.exists():
                raise RuntimeError(f"Failed to create prep file: {prep_file}")

            # Merge with receptor
            cmd2 = f"pdb_merge {self.receptor_pdb} {prep_file} | pdb_tidy > {complex_file}"
            subprocess.run(cmd2, shell=True, check=True)

            if not complex_file.exists():
                raise RuntimeError(f"Failed to create complex file: {complex_file}")

            # Convert to CIF (try maxit first, fall back to gemmi)
            cmd3 = [
                "maxit", "-input", str(complex_file), "-output", str(complex_cif), "-o", "1"
            ]
            try:
                subprocess.run(cmd3, check=True, capture_output=True, text=True)
            except subprocess.CalledProcessError as e:
                print(f"  maxit -o 1 failed for {complex_file}: {(e.stderr or '').strip()}")

            if not complex_cif.exists():
                # Fallback: write mmCIF directly via gemmi (no maxit required)
                try:
                    self._pdb_to_cif_gemmi(complex_file, complex_cif)
                except Exception as ge:
                    raise RuntimeError(f"Failed to create CIF file: {complex_cif}") from ge

            # Fix CIF (try maxit first, fall back to copying the gemmi-generated CIF)
            cmd4 = [
                "maxit", "-input", str(complex_cif), "-output", str(complex_fix_cif), "-o", "8"
            ]
            try:
                subprocess.run(cmd4, check=True, capture_output=True, text=True)
            except subprocess.CalledProcessError as e:
                print(f"  maxit -o 8 failed for {complex_cif}: {(e.stderr or '').strip()}")

            if not complex_fix_cif.exists():
                # Fallback: gemmi-produced mmCIF is already standards-compliant; copy as-is
                shutil.copy(complex_cif, complex_fix_cif)

        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Error processing pose {pdb_file}: {(e.stderr or '').strip()}")
        except Exception as e:
            raise RuntimeError(f"Unexpected error processing pose {pdb_file}: {e}")

    @staticmethod
    def _pdb_to_cif_gemmi(pdb_file: Path, cif_file: Path) -> None:
        """Convert a PDB complex file to mmCIF using gemmi (maxit fallback)."""
        import gemmi
        st = gemmi.read_structure(str(pdb_file))
        st.setup_entities()
        st.assign_label_seq_id()
        doc = st.make_mmcif_document()
        doc.write_file(str(cif_file))

    def _update_ccd_for_ligand(self, ligand_output_dir: Path, ligand_path: Optional[Path] = None):
        base_extra_mols_dir = self.output_dir / "boltz_out" / "processed" / "mols"
        base_extra_mols_dir.mkdir(exist_ok=True, parents=True)
        extra_mols_dir = ligand_output_dir / "boltz_out" / "mols"
        extra_mols_dir.mkdir(exist_ok=True, parents=True)

        if (extra_mols_dir / f"{self.base_ligand_name}.pkl").exists() and not self.vina_override:
            all_exist = True
            for pose_idx in self.pose_idxs:
                fname = f"{self.fname}_{ligand_output_dir.stem}_{pose_idx}"
                mols_pkl = base_extra_mols_dir / f"{fname}.pkl"
                if not mols_pkl.exists():
                    all_exist = False
                    break
                try:
                    with mols_pkl.open("rb") as f:
                        existing_mols = pickle.load(f)  # noqa: S301
                    if "UNL" not in existing_mols:
                        all_exist = False
                        break
                except Exception:
                    all_exist = False
                    break
            if all_exist:
                return

        if self.mol_dict:
            mol = self.mol_dict[ligand_path.stem]
        else:
            mol = Chem.MolFromPDBFile(str(ligand_path))
            if mol is None:
                # Retry without sanitization (handles bad-valence / non-standard atoms)
                mol = Chem.MolFromPDBFile(str(ligand_path), sanitize=False)
            if mol is None:
                raise ValueError(f"Failed to read PDB file {ligand_path}")
            for atom in mol.GetAtoms():
                pdb_info = atom.GetPDBResidueInfo()
                if pdb_info:
                    atom_name = pdb_info.GetName().strip().upper()
                    atom.SetProp("name", atom_name)

        for pose_idx in self.pose_idxs:
            fname = f"{self.fname}_{ligand_output_dir.stem}_{pose_idx}"
            with open(base_extra_mols_dir / f"{fname}.pkl", "wb") as f:
                pickle.dump({self.base_ligand_name: mol, "UNL": mol}, f)
        with open(extra_mols_dir / f"{self.base_ligand_name}.pkl", "wb") as f:
            pickle.dump(mol, f)
        return

    def _link_constraints(self, record_ids: List[str]) -> None:
        source_constraints_file = self.work_dir / "processed" / "constraints" / f"{self.fname}.npz"
        target_constraints_dir = self.output_dir / "boltz_out" / "processed" / "constraints"
        target_constraints_dir.mkdir(exist_ok=True, parents=True)
        for record_id in record_ids:
            target_constraints_file = target_constraints_dir / f"{record_id}.npz"
            if not target_constraints_file.exists():
                shutil.copy(source_constraints_file, target_constraints_file)
        return

    def _write_manifest_for_records(self, record_ids: List[str], manifest_path: Path) -> None:
        manifest = copy.deepcopy(self.manifest)
        record = [record for record in manifest["records"] if record["id"] == self.fname][0]
        manifest["records"] = []
        for record_id in record_ids:
            new_record = copy.deepcopy(record)
            # for chain_id, _ in enumerate(new_record["chains"]):
            #     if new_record["chains"][chain_id]["msa_id"] != -1:
            #         new_record["chains"][chain_id]["msa_id"] = f"{record_id}_{chain_id}"
            new_record["id"] = record_id
            manifest["records"].append(new_record)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=4)

    def _manifest_path(self) -> Path:
        manifest_fname = f"manifest_{self.chunk_id}.json" if self.chunk_id else "manifest.json"
        return self.output_dir / "boltz_out" / "processed" / manifest_fname

    def _update_manifest(self, record_ids: List[str]) -> None:
        self._write_manifest_for_records(record_ids, self._manifest_path())

    def _prepare_structure_parallel(self, task_data):
        complex_file, pose_idx, ligand_idx = task_data
        return self._prepare_structure(complex_file, pose_idx, ligand_idx)

    @staticmethod
    def _resolve_existing_pose_cif(complex_file: Path, pose_idx: str) -> Path:
        """Return the requested CIF or a same-pose CIF with another ligand chain suffix."""
        if complex_file.exists():
            return complex_file
        candidates = sorted(
            complex_file.parent.glob(f"docked_ligand_{pose_idx}_*_complex_fix.cif")
        )
        return candidates[0] if candidates else complex_file

    def _record_missing_pose_cif(
        self,
        ligand_idx: int,
        pose_idx: Optional[str],
        expected_path: Path,
        ligand_name: Optional[str] = None,
        record_id: Optional[str] = None,
        stage: str = "missing_pose_cif",
        failure_reason: str = "expected pose CIF missing",
    ) -> None:
        record_id = record_id or (
            f"{self.fname}_{ligand_idx}_{pose_idx}" if pose_idx is not None else f"{self.fname}_{ligand_idx}"
        )
        key = (record_id, stage)
        if key in self._pose_failure_keys:
            return
        self._pose_failure_keys.add(key)
        self._record_pose_failure(
            ligand_idx=ligand_idx,
            ligand_name=ligand_name if ligand_name is not None else self._ligand_name_for_idx(ligand_idx),
            pose_rank=pose_idx,
            record_id=record_id,
            stage=stage,
            failure_reason=failure_reason,
            file_path=expected_path,
            complex_cif=expected_path,
            pre_affinity_path=(
                self.output_dir
                / "boltz_out"
                / "predictions"
                / record_id
                / f"pre_affinity_{record_id}.npz"
            ) if pose_idx is not None else None,
            used_uncropped_fallback=False,
        )

    def _print_scoring_validation_summary(self) -> None:
        summary = self.scoring_validation_summary
        if not summary:
            return
        print("Pre-scoring validation summary:")
        print(f"  requested poses: {summary.get('expected_poses', 0)}")
        print(f"  found pose CIFs: {summary.get('found_pose_cifs', 0)}")
        print(f"  missing pose CIFs: {summary.get('missing_pose_cifs', 0)}")
        print(f"  valid pre_affinity records: {summary.get('valid_pre_affinity_records', 0)}")
        print(f"  skipped records: {summary.get('skipped_records', 0)}")

    @staticmethod
    def _format_seconds(seconds: float) -> str:
        return f"{seconds:.1f}s"

    def _log_stage_timing(self, label: str, start_time: float, count: Optional[int] = None) -> float:
        elapsed = time.perf_counter() - start_time
        suffix = f" for {count} records" if count is not None else ""
        print(f"[timing] {label}{suffix}: {self._format_seconds(elapsed)}")
        return elapsed

    def _maybe_log_staging_progress(self, label: str, completed: int, total: int, start_time: float) -> None:
        interval = self.staging_progress_interval
        if interval <= 0:
            return
        if completed != total and completed % interval != 0:
            return
        elapsed = time.perf_counter() - start_time
        rate = completed / elapsed if elapsed > 0 else 0.0
        print(
            f"[progress] {label}: {completed}/{total} "
            f"({completed / total:.1%}) | elapsed {self._format_seconds(elapsed)} "
            f"| {rate:.2f} records/s"
        )

    def _prepare_structure(self, complex_file: Path, pose_idx: str, ligand_idx: int) -> Optional[Path]:
        """Prepare structure by parsing MMCIF and saving structure data"""
        fname = f"{self.fname}_{ligand_idx}_{pose_idx}"
        pose_output_dir = self.output_dir / "boltz_out" / "predictions" / fname

        # Diagnostic mode: reuse native Boltz-2 artifacts (pre_affinity + native ligand mols)
        # instead of reconstructing pre_affinity from the pose CIF.
        if self.native_replay_record is not None:
            if self.native_replay_record != self.fname:
                raise RuntimeError(
                    "native replay diagnostic requires native_replay_record == config.fname "
                    f"(native_replay_record={self.native_replay_record}, fname={self.fname})"
                )
            if self.work_dir is None:
                raise RuntimeError("native replay diagnostic requires work_dir to be set")

            output_path = pose_output_dir / f"pre_affinity_{fname}.npz"
            if output_path.exists() and not self.boltz_override:
                return pose_output_dir

            native_pred_dir = self.work_dir / "predictions" / self.native_replay_record
            src_pre_affinity = (
                native_pred_dir / f"pre_affinity_{self.native_replay_record}.npz"
            )
            if not src_pre_affinity.exists():
                raise FileNotFoundError(src_pre_affinity)

            pose_output_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(src_pre_affinity, output_path)

            # Strict ligand identity check: compare prepared ligand mol vs native ligand mol
            prepared_pkl = (
                self.output_dir
                / "out"
                / str(ligand_idx)
                / "boltz_out"
                / "mols"
                / f"{self.base_ligand_name}.pkl"
            )
            if not prepared_pkl.exists():
                raise FileNotFoundError(
                    f"Prepared ligand mol for ligand_idx={ligand_idx} not found: {prepared_pkl}"
                )
            with prepared_pkl.open("rb") as f:
                prepared_mol = pickle.load(f)  # noqa: S301

            native_mols_pkl = (
                self.work_dir / "processed" / "mols" / f"{self.native_replay_record}.pkl"
            )
            if not native_mols_pkl.exists():
                raise FileNotFoundError(native_mols_pkl)
            with native_mols_pkl.open("rb") as f:
                native_mol_dict = pickle.load(f)  # noqa: S301
            if not isinstance(native_mol_dict, dict) or not native_mol_dict:
                raise RuntimeError(f"Unexpected native mols format in: {native_mols_pkl}")
            native_mol = next(iter(native_mol_dict.values()))

            # Compare atom counts and element composition (order-insensitive)
            # to ensure this is the same reference ligand.
            from collections import Counter

            prepared_atoms = [a.GetSymbol().upper() for a in prepared_mol.GetAtoms()]
            native_atoms = [a.GetSymbol().upper() for a in native_mol.GetAtoms()]
            if len(prepared_atoms) != len(native_atoms) or Counter(prepared_atoms) != Counter(native_atoms):
                raise RuntimeError(
                    "native replay ligand identity mismatch: prepared ligand mol does not match "
                    "native Boltz-2 ligand (atom count or element sequence differs)."
                )

            # Replace the extra_mols artifact for this record id with the native mols dict.
            base_extra_mols_dir = self.output_dir / "boltz_out" / "processed" / "mols"
            base_extra_mols_dir.mkdir(parents=True, exist_ok=True)
            dest_extra_mols_pkl = base_extra_mols_dir / f"{fname}.pkl"
            with dest_extra_mols_pkl.open("wb") as f:
                pickle.dump(native_mol_dict, f)  # noqa: S301

            expected_atom_count = int(native_mol.GetNumAtoms())
            valid, report = self.validate_pre_affinity(
                pre_affinity_path=output_path,
                expected_ligand_atom_count=expected_atom_count,
                expected_ligand_atom_names=None,
            )
            if not valid:
                self._write_validation_report(fname, "pre_affinity_validation", report)
                try:
                    output_path.unlink()
                except OSError:
                    pass
                self._record_pose_failure(
                    ligand_idx=ligand_idx,
                    ligand_name=None,
                    pose_rank=pose_idx,
                    record_id=fname,
                    stage="pre_affinity_validation(native_replay)",
                    failure_reason=report.get("failure_reason"),
                    file_path=output_path,
                    complex_cif=None,
                    pre_affinity_path=output_path,
                    used_uncropped_fallback=False,
                )
                return None

            return pose_output_dir

        complex_file = self._resolve_existing_pose_cif(complex_file, pose_idx)
        if not complex_file.exists():
            if self.skip_docking:
                self._record_missing_pose_cif(
                    ligand_idx=ligand_idx,
                    pose_idx=pose_idx,
                    expected_path=complex_file,
                )
                return None
            try:
                docked_pdbqt = self.output_dir / "out" / str(ligand_idx) / "docked.pdbqt"
                self._preprocess_docked_structures(ligand_idx, docked_pdbqt)
            except Exception as e:
                print(f"Warning: could not regenerate CIF for ligand {ligand_idx} pose {pose_idx}: {e}")
                return None
            # CIF may still be absent if Vina returned fewer than num_boltz_poses poses
            if not complex_file.exists():
                return None
        output_path = pose_output_dir / f"pre_affinity_{fname}.npz"
        if output_path.exists() and not self.boltz_override:
            print(f"Skipping structure preparation for pose {pose_idx} because it already exists")
            return pose_output_dir
        pose_output_dir.mkdir(parents=True, exist_ok=True)
        extra_mols_dir = self.output_dir / "out" / str(ligand_idx) / "boltz_out" / "mols"
        try:
            # Build local ccd copy that includes the ligand mol for this call.
            # Use the global boltz mols cache as moldir so standard residues
            # (ALA, GLY, etc.) are always found even when ccd.pkl is absent.
            local_ccd = dict(self.ccd)
            ligand_pkl = extra_mols_dir / f"{self.base_ligand_name}.pkl"
            if ligand_pkl.exists():
                with ligand_pkl.open("rb") as _f:
                    ligand_mol = pickle.load(_f)  # noqa: S301
                    local_ccd[self.base_ligand_name] = ligand_mol
                    # Docked pose CIFs often encode the ligand component as UNL.
                    # Keep the prepared ligand mol available under that CCD name
                    # so parse_mmcif does not drop the ligand chain.
                    local_ccd.setdefault("UNL", ligand_mol)
            # Parse MMCIF structure
            parsed_structure = parse_mmcif(
                path=str(complex_file),
                mols=local_ccd,
                moldir=self.cache_dir / "mols",
                call_compute_interfaces=False
            )

            # Save structure data
            structure_v2 = parsed_structure.data

            structure_v2.dump(output_path)
            assert output_path.exists(), f"Failed to save structure data for pose {pose_idx} at {output_path}"
            # Validate the generated pre_affinity artifact before scoring.
            # This prevents silent [0,0,0] coordinate failures caused by CIF<->prepared
            # ligand atom mismatches from propagating to affinity predictions.
            expected_mol = None
            if self.base_ligand_name in local_ccd:
                expected_mol = local_ccd[self.base_ligand_name]
            expected_atom_count = expected_mol.GetNumAtoms() if expected_mol is not None else None
            expected_atom_names = (
                [a.GetProp("name") for a in expected_mol.GetAtoms()] if expected_mol is not None else None
            )

            valid, report = self.validate_pre_affinity(
                pre_affinity_path=output_path,
                expected_ligand_atom_count=expected_atom_count,
                expected_ligand_atom_names=expected_atom_names,
            )
            if not valid:
                self._write_validation_report(fname, "pre_affinity_validation", report)
                # Remove invalid artifact so downstream never scores it.
                try:
                    output_path.unlink()
                except OSError:
                    pass

                ligand_list_idx = ligand_idx - self.ligand_idx_offset
                ligand_name = (
                    self.ligand_files[ligand_list_idx]
                    if 0 <= ligand_list_idx < len(self.ligand_files)
                    else None
                )
                self._record_pose_failure(
                    ligand_idx=ligand_idx,
                    ligand_name=ligand_name,
                    pose_rank=pose_idx,
                    record_id=fname,
                    stage="pre_affinity_validation",
                    failure_reason=report.get("failure_reason"),
                    file_path=output_path,
                    complex_cif=complex_file,
                    pre_affinity_path=output_path,
                    used_uncropped_fallback=False,
                )
                return None
            return pose_output_dir

        except Exception as e:
            if isinstance(e, FileNotFoundError):
                raise
                print(f"Error preparing structure for complex {complex_file} and pose {pose_idx}: {e}")
            return None

    @staticmethod
    def _summarize_pocket_field(pocket: np.ndarray) -> dict:
        summary = {
            "present": True,
            "shape": list(getattr(pocket, "shape", ())),
            "dtype": str(getattr(pocket, "dtype", type(pocket))),
            "is_none": False,
            "size": int(getattr(pocket, "size", 0)) if hasattr(pocket, "size") else None,
        }
        try:
            item = pocket.item() if getattr(pocket, "shape", None) == () else None
        except Exception:
            item = None
        summary["is_none"] = item is None and getattr(pocket, "dtype", None) == object
        if item is not None:
            summary["item_type"] = type(item).__name__
        return summary

    def _record_pose_failure(
        self,
        ligand_idx: Any,
        ligand_name: Any,
        pose_rank: Any,
        record_id: str,
        stage: str,
        failure_reason: str,
        file_path: Any = None,
        complex_cif: Any = None,
        pre_affinity_path: Any = None,
        used_uncropped_fallback: bool = False,
    ) -> None:
        self.pose_failures.append(
            {
                "ligand_idx": ligand_idx,
                "ligand_name": ligand_name,
                "pose_rank": pose_rank,
                "record_id": record_id,
                "stage": stage,
                "failure_reason": failure_reason,
                "file_path": str(file_path) if file_path is not None else None,
                "complex_cif": str(complex_cif) if complex_cif is not None else None,
                "pre_affinity_path": str(pre_affinity_path) if pre_affinity_path is not None else None,
                "used_uncropped_fallback": used_uncropped_fallback,
            }
        )

    def _write_validation_report(self, record_id: str, suffix: str, report: dict) -> Path:
        report_out_dir = self.output_dir / "boltz_out" / "validation"
        report_out_dir.mkdir(parents=True, exist_ok=True)
        report_path = report_out_dir / f"{record_id}_{suffix}.json"
        if not self._should_write_validation_report(report):
            return report_path
        with report_path.open("w") as f:
            json.dump(report, f, indent=2)
        return report_path

    def _should_write_validation_report(self, report: dict) -> bool:
        if self.validation_report_mode == "all":
            return True
        if self.validation_report_mode == "none":
            return False
        return report.get("validation_pass") is False or bool(report.get("failure_reason"))

    def _native_reference_preaffinity_path(self) -> Optional[Path]:
        if self.work_dir is None:
            return None
        path = self.work_dir / "predictions" / self.fname / f"pre_affinity_{self.fname}.npz"
        return path if path.exists() else None

    def populate_or_repair_pocket(
        self,
        pre_affinity_path: Path,
        native_reference_preaffinity: Optional[Path],
        mode: str = "copy_if_compatible",
    ) -> dict:
        """Copy compatible native pocket metadata when Boltz stores a concrete pocket field."""
        report = {
            "pre_affinity_path": str(pre_affinity_path),
            "native_reference_preaffinity": str(native_reference_preaffinity) if native_reference_preaffinity else None,
            "mode": mode,
            "repaired": False,
            "repair_mode": "none",
            "reason": None,
        }
        if mode not in {"copy_if_compatible", "compute_from_pose"}:
            report["reason"] = f"unsupported_mode:{mode}"
            return report
        if not native_reference_preaffinity or not native_reference_preaffinity.exists():
            report["reason"] = "native_reference_missing"
            return report
        try:
            with np.load(pre_affinity_path, allow_pickle=True) as gen_data:
                gen = {k: gen_data[k] for k in gen_data.files}
            with np.load(native_reference_preaffinity, allow_pickle=True) as ref_data:
                ref = {k: ref_data[k] for k in ref_data.files}
        except Exception as e:
            report["reason"] = f"npz_load_failed:{type(e).__name__}:{e}"
            return report

        if "pocket" not in ref:
            report["reason"] = "native_reference_missing_pocket"
            return report
        report["generated_pocket_summary"] = self._summarize_pocket_field(gen.get("pocket", np.array(None, dtype=object)))
        report["native_pocket_summary"] = self._summarize_pocket_field(ref["pocket"])

        try:
            native_pocket_item = ref["pocket"].item() if ref["pocket"].shape == () else ref["pocket"]
        except Exception:
            native_pocket_item = ref["pocket"]
        if native_pocket_item is None:
            report["reason"] = "native_reference_pocket_is_none;installed_affinity_cropper_uses_ligand_geometry"
            return report

        compatible = (
            "chains" in gen
            and "chains" in ref
            and "atoms" in gen
            and "atoms" in ref
            and "residues" in gen
            and "residues" in ref
            and gen["chains"].shape == ref["chains"].shape
            and gen["atoms"].shape == ref["atoms"].shape
            and gen["residues"].shape == ref["residues"].shape
        )
        if not compatible:
            report["reason"] = "native_reference_incompatible_chain_atom_or_residue_shape"
            return report

        gen["pocket"] = ref["pocket"]
        tmp_path = pre_affinity_path.with_suffix(pre_affinity_path.suffix + ".tmp")
        np.savez_compressed(str(tmp_path), **gen)
        tmp_npz_path = Path(str(tmp_path) + ".npz")
        tmp_npz_path.replace(pre_affinity_path)
        report["repaired"] = True
        report["repair_mode"] = "copied_native_reference_pocket"
        return report

    def _validate_record_pre_affinity(
        self,
        pre_affinity_path: Path,
        record_id: str,
        ligand_idx: int,
        pose_idx: str,
        ligand_name: Optional[str],
        complex_cif: Optional[Path],
    ) -> bool:
        repair_start = time.perf_counter()
        repair_report = self.populate_or_repair_pocket(
            pre_affinity_path=pre_affinity_path,
            native_reference_preaffinity=self._native_reference_preaffinity_path(),
            mode="copy_if_compatible",
        )
        self.runtime_metrics["pocket_repair_seconds"] = (
            self.runtime_metrics.get("pocket_repair_seconds", 0.0)
            + (time.perf_counter() - repair_start)
        )
        json_start = time.perf_counter()
        self._write_validation_report(record_id, "pocket_repair", repair_report)
        self.runtime_metrics["validation_json_write_seconds"] = (
            self.runtime_metrics.get("validation_json_write_seconds", 0.0)
            + (time.perf_counter() - json_start)
        )

        validation_start = time.perf_counter()
        valid, report = self.validate_pre_affinity(pre_affinity_path=pre_affinity_path)
        self.runtime_metrics["pre_affinity_validation_seconds"] = (
            self.runtime_metrics.get("pre_affinity_validation_seconds", 0.0)
            + (time.perf_counter() - validation_start)
        )
        report["record_id"] = record_id
        report["pocket_repair_mode"] = repair_report.get("repair_mode")
        json_start = time.perf_counter()
        self._write_validation_report(record_id, "pre_affinity_validation", report)
        self.runtime_metrics["validation_json_write_seconds"] = (
            self.runtime_metrics.get("validation_json_write_seconds", 0.0)
            + (time.perf_counter() - json_start)
        )
        self.cropper_status.setdefault(record_id, {})
        self.cropper_status[record_id].update(
            {
                "pre_affinity_validation_pass": bool(valid),
                "pocket_repair_mode": repair_report.get("repair_mode"),
            }
        )
        if valid:
            return True
        self._record_pose_failure(
            ligand_idx=ligand_idx,
            ligand_name=ligand_name,
            pose_rank=pose_idx,
            record_id=record_id,
            stage="pre_affinity_validation",
            failure_reason=report.get("failure_reason"),
            file_path=pre_affinity_path,
            complex_cif=complex_cif,
            pre_affinity_path=pre_affinity_path,
            used_uncropped_fallback=False,
        )
        return False

    @staticmethod
    def _rdkit_atom_name(atom: Chem.Atom) -> str:
        info = atom.GetPDBResidueInfo()
        if info is not None:
            name = info.GetName().strip()
            if name:
                return name
        if atom.HasProp("name"):
            return atom.GetProp("name").strip()
        return atom.GetSymbol()

    def _extract_ligand_from_pre_affinity(self, pre_affinity_path: Path) -> dict:
        with np.load(pre_affinity_path, allow_pickle=True) as data:
            atoms = data["atoms"]
            residues = data["residues"]
            chains = data["chains"]
            ligand_chain_indices = np.where(chains["mol_type"] == 3)[0]
            if len(ligand_chain_indices) != 1:
                raise ValueError(f"unexpected_ligand_chain_count:{len(ligand_chain_indices)}")
            lig_i = int(ligand_chain_indices[0])
            atom_start = int(chains["atom_idx"][lig_i])
            atom_count = int(chains["atom_num"][lig_i])
            res_start = int(chains["res_idx"][lig_i])
            res_count = int(chains["res_num"][lig_i])
            if atom_count < 1:
                raise ValueError("empty_ligand_atoms")
            if res_count < 1:
                raise ValueError("empty_ligand_residues")
            lig_atoms = atoms[atom_start : atom_start + atom_count]
            coords = np.array(lig_atoms["coords"], dtype=float)
            if not np.isfinite(coords).all():
                raise ValueError("nonfinite_ligand_coordinates")
            is_present = lig_atoms["is_present"].astype(bool)
            ligand_residue_name = str(residues["name"][res_start]).strip()
            atom_names = [str(name).strip() for name in lig_atoms["name"]]
            is_present_list = [bool(x) for x in is_present]
            elements = []
            if "element" in lig_atoms.dtype.names:
                elements = [str(element).strip() for element in lig_atoms["element"]]
            return {
                "ligand_residue_name": ligand_residue_name,
                "atom_names": atom_names,
                "coords": coords,
                "is_present": is_present_list,
                "elements": elements,
            }

    @staticmethod
    def _set_atom_name(atom: Chem.Atom, atom_name: str, residue_name: str) -> None:
        atom.SetProp("name", atom_name)
        info = atom.GetPDBResidueInfo()
        if info is None:
            info = Chem.AtomPDBResidueInfo()
        info.SetName(f"{atom_name:<4}"[:4])
        info.SetResidueName(f"{residue_name:<3}"[:3])
        atom.SetMonomerInfo(info)

    def ensure_record_mol_has_conformer_from_preaffinity(
        self,
        record_id: str,
        pre_affinity_path: Path,
        mol_pkl_path: Path,
    ) -> dict:
        """Validate/repair the per-record ligand Mol using pre_affinity coordinates."""
        report = {
            "record_id": record_id,
            "pre_affinity_path": str(pre_affinity_path),
            "mol_pkl_path": str(mol_pkl_path),
            "ligand_residue_name": None,
            "mol_keys_before": [],
            "mol_key_used": None,
            "atom_count_preaffinity": None,
            "atom_count_mol": None,
            "atom_names_preaffinity": [],
            "atom_names_mol_before": [],
            "atom_names_match_before": None,
            "conformers_before": None,
            "conformers_after": None,
            "conformer_source": None,
            "present_atom_count_preaffinity": None,
            "used_existing_conformer_for_missing_atoms": False,
            "warnings": [],
            "element_composition_preaffinity": {},
            "element_composition_mol": {},
            "validation_pass": False,
            "failure_reason": None,
        }
        try:
            lig = self._extract_ligand_from_pre_affinity(pre_affinity_path)
            residue_name = lig["ligand_residue_name"]
            atom_names = lig["atom_names"]
            coords = lig["coords"]
            is_present = np.array(lig["is_present"], dtype=bool)
            report["ligand_residue_name"] = residue_name
            report["atom_count_preaffinity"] = int(len(atom_names))
            report["present_atom_count_preaffinity"] = int(np.sum(is_present))
            report["atom_names_preaffinity"] = atom_names
            if lig["elements"]:
                report["element_composition_preaffinity"] = {
                    element: int(lig["elements"].count(element))
                    for element in sorted(set(lig["elements"]))
                }

            if not mol_pkl_path.exists():
                raise FileNotFoundError(mol_pkl_path)
            with mol_pkl_path.open("rb") as f:
                mol_obj = pickle.load(f)  # noqa: S301

            if isinstance(mol_obj, dict):
                mols = mol_obj
            else:
                mols = {self.base_ligand_name: mol_obj}
            report["mol_keys_before"] = [str(key) for key in mols.keys()]

            if residue_name in mols:
                key = residue_name
            elif self.base_ligand_name in mols:
                key = self.base_ligand_name
            elif "MOL" in mols:
                key = "MOL"
            elif len(mols) == 1:
                key = next(iter(mols.keys()))
            else:
                raise ValueError(f"no_mol_matching_ligand_residue:{residue_name}")

            mol = Chem.Mol(mols[key])
            report["mol_key_used"] = str(key)
            report["atom_count_mol"] = int(mol.GetNumAtoms())
            report["conformers_before"] = int(mol.GetNumConformers())
            mol_names_before = [self._rdkit_atom_name(atom) for atom in mol.GetAtoms()]
            report["atom_names_mol_before"] = mol_names_before
            report["atom_names_match_before"] = mol_names_before == atom_names
            if not report["atom_names_match_before"]:
                report["warnings"].append("atom_names_rewritten_to_match_preaffinity_order")
            mol_elements = [atom.GetSymbol() for atom in mol.GetAtoms()]
            report["element_composition_mol"] = {
                element: int(mol_elements.count(element))
                for element in sorted(set(mol_elements))
            }

            if mol.GetNumAtoms() != len(atom_names):
                raise ValueError(
                    f"atom_count_mismatch:mol={mol.GetNumAtoms()},pre_affinity={len(atom_names)}"
                )

            repair_coords = np.array(coords, dtype=float, copy=True)
            missing_or_zero = (
                (~is_present)
                | np.all(np.isclose(repair_coords, 0.0, atol=1e-6), axis=1)
            )
            if np.any(missing_or_zero):
                missing_count = int(np.sum(missing_or_zero))
                report["warnings"].append(
                    f"{missing_count}_ligand_atoms_missing_or_zero_in_preaffinity"
                )
                if mol.GetNumConformers() > 0:
                    existing_conf = mol.GetConformer()
                    for atom_idx in np.where(missing_or_zero)[0]:
                        pos = existing_conf.GetAtomPosition(int(atom_idx))
                        repair_coords[int(atom_idx)] = [float(pos.x), float(pos.y), float(pos.z)]
                    report["used_existing_conformer_for_missing_atoms"] = True
                    report["conformer_source"] = "pre_affinity_coords_with_existing_conformer_for_missing_atoms"
                else:
                    report["warnings"].append(
                        "no_existing_conformer_for_missing_atoms;using_preaffinity_coordinates_as_is"
                    )
                    report["conformer_source"] = "pre_affinity_coords_with_missing_atoms"
            else:
                report["conformer_source"] = "pre_affinity_coords"

            if not np.isfinite(repair_coords).all():
                raise ValueError("nonfinite_repaired_ligand_coordinates")

            while mol.GetNumConformers() > 0:
                mol.RemoveConformer(mol.GetConformer(0).GetId())

            from rdkit.Geometry import Point3D

            conformer = Chem.Conformer(mol.GetNumAtoms())
            conformer.SetId(0)
            for atom_idx, (atom_name, xyz) in enumerate(zip(atom_names, repair_coords)):
                self._set_atom_name(mol.GetAtomWithIdx(atom_idx), atom_name, residue_name)
                conformer.SetAtomPosition(
                    atom_idx,
                    Point3D(float(xyz[0]), float(xyz[1]), float(xyz[2])),
                )
            mol.AddConformer(conformer, assignId=True)

            report["conformers_after"] = int(mol.GetNumConformers())
            report["atom_names_mol_after"] = [
                self._rdkit_atom_name(atom) for atom in mol.GetAtoms()
            ]
            if report["conformers_after"] < 1:
                raise ValueError("no_conformers_after_repair")

            mol_pkl_path.parent.mkdir(parents=True, exist_ok=True)
            with mol_pkl_path.open("wb") as f:
                pickle.dump({residue_name: mol}, f)  # noqa: S301
            report["validation_pass"] = True
        except Exception as e:  # noqa: BLE001
            report["failure_reason"] = f"{type(e).__name__}:{e}"
        return report

    def ensure_record_mol_has_valid_conformer(
        self,
        record_id: str,
        pre_affinity_path: Path,
        mol_pkl_path: Path,
        fallback_base_mol_key: str = "MOL",
        allow_unl_to_mol: bool = True,
    ) -> dict:
        """Compatibility wrapper for robust per-record molecule validation."""
        original_base = self.base_ligand_name
        try:
            if fallback_base_mol_key:
                self.base_ligand_name = fallback_base_mol_key
            return self.ensure_record_mol_has_conformer_from_preaffinity(
                record_id=record_id,
                pre_affinity_path=pre_affinity_path,
                mol_pkl_path=mol_pkl_path,
            )
        finally:
            self.base_ligand_name = original_base

    def _validate_molecule_records(self, record_ids: list[str]) -> list[str]:
        """Repair and validate record-specific ligand Mol conformers before scoring."""
        valid_record_ids: list[str] = []
        summary = {
            "checked": 0,
            "repaired": 0,
            "reused_existing": 0,
            "skipped": 0,
            "failure_reasons": {},
        }
        predictions_dir = self.output_dir / "boltz_out" / "predictions"
        mols_dir = self.output_dir / "boltz_out" / "processed" / "mols"
        stage_start = time.perf_counter()
        total_records = len(record_ids)
        for record_id in record_ids:
            summary["checked"] += 1
            ligand_idx, pose_idx = self._parse_record_id(record_id)
            pre_affinity_path = predictions_dir / record_id / f"pre_affinity_{record_id}.npz"
            mol_pkl_path = mols_dir / f"{record_id}.pkl"
            report = self.ensure_record_mol_has_valid_conformer(
                record_id=record_id,
                pre_affinity_path=pre_affinity_path,
                mol_pkl_path=mol_pkl_path,
                fallback_base_mol_key=self.base_ligand_name,
                allow_unl_to_mol=True,
            )
            self._write_validation_report(record_id, "molecule_validation", report)
            if report.get("validation_pass"):
                valid_record_ids.append(record_id)
                summary["repaired"] += 1
                if report.get("used_existing_conformer_for_missing_atoms"):
                    summary["reused_existing"] += 1
                self._maybe_log_staging_progress(
                    "molecule conformer validation",
                    summary["checked"],
                    total_records,
                    stage_start,
                )
                continue
            summary["skipped"] += 1
            reason = report.get("failure_reason") or "<unknown>"
            summary["failure_reasons"][reason] = summary["failure_reasons"].get(reason, 0) + 1
            self._record_pose_failure(
                ligand_idx=ligand_idx,
                ligand_name=self._ligand_name_for_idx(ligand_idx),
                pose_rank=pose_idx,
                record_id=record_id,
                stage="molecule_conformer_validation",
                failure_reason=report.get("failure_reason"),
                file_path=mol_pkl_path,
                complex_cif=self._complex_cif_for_record(ligand_idx, pose_idx),
                pre_affinity_path=pre_affinity_path,
                used_uncropped_fallback=False,
                )
            self._maybe_log_staging_progress(
                "molecule conformer validation",
                summary["checked"],
                total_records,
                stage_start,
            )
        skipped = len(record_ids) - len(valid_record_ids)
        self._log_stage_timing("molecule conformer validation", stage_start, summary["checked"])
        print("Molecule conformer validation summary:")
        print(f"  checked: {summary['checked']}")
        print(f"  repaired: {summary['repaired']}")
        print(f"  reused_existing: {summary['reused_existing']}")
        print(f"  skipped: {summary['skipped']}")
        if summary["failure_reasons"]:
            print("  top_failure_reasons:")
            for reason, count in sorted(
                summary["failure_reasons"].items(),
                key=lambda item: item[1],
                reverse=True,
            )[:10]:
                print(f"    {count}: {reason}")
        if skipped:
            print(f"Molecule conformer validation skipped {skipped} records before scoring.")
        if record_ids:
            skip_fraction = skipped / len(record_ids)
            if skip_fraction > 0.10 and not self.allow_large_molecule_skip_fraction:
                self._save_pose_failures_csv()
                raise RuntimeError(
                    "Molecule conformer validation skipped "
                    f"{skipped}/{len(record_ids)} records ({skip_fraction:.1%}), "
                    "exceeding the 10% safety threshold. "
                    "Inspect boltzina_pose_failures.csv and *_molecule_validation.json, "
                    "or pass --allow-large-molecule-skip-fraction to proceed explicitly."
                )
        return valid_record_ids

    def validate_pre_affinity(
        self,
        pre_affinity_path: Path,
        expected_ligand_atom_count: Optional[int] = None,
        expected_ligand_atom_names: Optional[list[str]] = None,
        strict: bool = True,
    ) -> tuple[bool, dict]:
        """Validate a generated `pre_affinity_*.npz` artifact.

        Returns:
            (valid, report)
        """
        report: dict = {
            "pre_affinity_path": str(pre_affinity_path),
            "validation_pass": True,
            "failure_reason": None,
            "expected_ligand_atom_count": expected_ligand_atom_count,
            "expected_ligand_atom_names_provided": expected_ligand_atom_names is not None,
            "ligand_atom_count": None,
            "ligand_present_atom_count": None,
            "ligand_centroid": None,
            "protein_chain_count": None,
            "protein_atom_count": None,
            "protein_present_atom_count": None,
            "closest_protein_ligand_distance": None,
            "protein_residues_within_5A": None,
            "protein_residues_within_8A": None,
            "protein_residues_within_12A": None,
            "protein_residues_within_20A": None,
            "pocket_summary": None,
            "zero_coordinate_present_atoms": 0,
        }

        required_keys = [
            "atoms",
            "bonds",
            "residues",
            "chains",
            "coords",
            "mask",
            "pocket",
        ]
        loaded: dict[str, np.ndarray] = {}
        try:
            with np.load(pre_affinity_path, allow_pickle=True) as data:
                for k in required_keys:
                    if k not in data:
                        report["validation_pass"] = False
                        report["failure_reason"] = f"missing_npz_key:{k}"
                        return False, report
                loaded = {k: data[k] for k in required_keys}
        except Exception as e:
            report["validation_pass"] = False
            report["failure_reason"] = f"npz_load_failed:{type(e).__name__}:{e}"
            return False, report

        atoms = loaded["atoms"]
        residues = loaded["residues"]
        chains = loaded["chains"]
        mask = loaded["mask"]
        report["pocket_summary"] = self._summarize_pocket_field(loaded["pocket"])

        # Basic shape sanity.
        if atoms.shape[0] == 0:
            report["validation_pass"] = False
            report["failure_reason"] = "empty_atoms"
            return False, report
        if chains.shape[0] == 0:
            report["validation_pass"] = False
            report["failure_reason"] = "empty_chains"
            return False, report

        # Identify ligand chains: parse_mmcif sets chain mol_type=NONPOLYMER (value 3)
        ligand_chain_indices = np.where(chains["mol_type"] == 3)[0]
        if len(ligand_chain_indices) != 1:
            report["validation_pass"] = False
            report["failure_reason"] = f"unexpected_ligand_chain_count:{len(ligand_chain_indices)}"
            return False, report

        protein_chain_indices = np.where(chains["mol_type"] == 0)[0]
        report["protein_chain_count"] = int(len(protein_chain_indices))
        if len(protein_chain_indices) < 1:
            report["validation_pass"] = False
            report["failure_reason"] = "missing_protein_chain"
            return False, report

        lig_idx = int(ligand_chain_indices[0])
        lig_atom_start = int(chains["atom_idx"][lig_idx])
        lig_atom_count = int(chains["atom_num"][lig_idx])
        report["ligand_atom_count"] = lig_atom_count
        if lig_atom_count < 1:
            report["validation_pass"] = False
            report["failure_reason"] = "empty_ligand_atoms"
            return False, report

        if expected_ligand_atom_count is not None and lig_atom_count != expected_ligand_atom_count:
            report["validation_pass"] = False
            report["failure_reason"] = (
                f"ligand_atom_count_mismatch:got={lig_atom_count},expected={expected_ligand_atom_count}"
            )
            return False, report

        lig_atoms = atoms[lig_atom_start : lig_atom_start + lig_atom_count]
        if lig_atoms.shape[0] != lig_atom_count:
            report["validation_pass"] = False
            report["failure_reason"] = "ligand_atom_slice_shape_mismatch"
            return False, report

        coords = lig_atoms["coords"]
        is_present = lig_atoms["is_present"].astype(bool)
        present_lig_coords = coords[is_present]
        report["ligand_present_atom_count"] = int(present_lig_coords.shape[0])
        if present_lig_coords.shape[0] == 0:
            report["validation_pass"] = False
            report["failure_reason"] = "no_present_ligand_atoms"
            return False, report
        if not np.isfinite(present_lig_coords).all():
            report["validation_pass"] = False
            report["failure_reason"] = "nonfinite_ligand_coordinates"
            return False, report
        report["ligand_centroid"] = present_lig_coords.mean(axis=0).astype(float).tolist()

        # Failure mode: unmapped atoms become [0,0,0]
        zero_mask = np.all(np.isclose(coords, 0.0, atol=1e-6), axis=1)
        zero_present = np.where(zero_mask & is_present)[0]
        report["zero_coordinate_present_atoms"] = int(len(zero_present))

        if report["zero_coordinate_present_atoms"] > 0:
            report["validation_pass"] = False
            report["failure_reason"] = (
                f"zero_coordinates_present_atoms:{report['zero_coordinate_present_atoms']}"
            )
            if strict:
                return False, report
            # In non-strict mode we can allow, but still return invalid so we can skip.
            return False, report

        if expected_ligand_atom_names is not None:
            exp = expected_ligand_atom_names
            got = list(lig_atoms["name"])
            if len(exp) == len(got) and got != exp:
                report["validation_pass"] = False
                report["failure_reason"] = "ligand_atom_name_mismatch"
                return False, report

        protein_atom_slices = []
        protein_residue_ranges = []
        for chain_i in protein_chain_indices:
            chain_i = int(chain_i)
            atom_start = int(chains["atom_idx"][chain_i])
            atom_num = int(chains["atom_num"][chain_i])
            res_start = int(chains["res_idx"][chain_i])
            res_num = int(chains["res_num"][chain_i])
            if atom_num > 0:
                protein_atom_slices.append(atoms[atom_start : atom_start + atom_num])
            if res_num > 0:
                protein_residue_ranges.append((res_start, res_start + res_num))

        if not protein_atom_slices:
            report["validation_pass"] = False
            report["failure_reason"] = "empty_protein_atoms"
            return False, report
        protein_atoms = np.concatenate(protein_atom_slices)
        protein_present = protein_atoms["is_present"].astype(bool)
        protein_coords = protein_atoms["coords"][protein_present]
        report["protein_atom_count"] = int(protein_atoms.shape[0])
        report["protein_present_atom_count"] = int(protein_coords.shape[0])
        if protein_coords.shape[0] == 0:
            report["validation_pass"] = False
            report["failure_reason"] = "no_present_protein_atoms"
            return False, report
        if not np.isfinite(protein_coords).all():
            report["validation_pass"] = False
            report["failure_reason"] = "nonfinite_protein_coordinates"
            return False, report

        min_atom_dist = np.inf
        for start in range(0, protein_coords.shape[0], 2048):
            chunk = protein_coords[start : start + 2048]
            d = np.linalg.norm(chunk[:, None, :] - present_lig_coords[None, :, :], axis=-1)
            min_atom_dist = min(float(min_atom_dist), float(np.min(d)))
        report["closest_protein_ligand_distance"] = min_atom_dist

        residue_min_distances = []
        for res_start, res_end in protein_residue_ranges:
            for residue in residues[res_start:res_end]:
                atom_start = int(residue["atom_idx"])
                atom_num = int(residue["atom_num"])
                if atom_num <= 0:
                    continue
                residue_atoms = atoms[atom_start : atom_start + atom_num]
                residue_present = residue_atoms["is_present"].astype(bool)
                residue_coords = residue_atoms["coords"][residue_present]
                if residue_coords.shape[0] == 0:
                    continue
                if not np.isfinite(residue_coords).all():
                    continue
                d = np.linalg.norm(
                    residue_coords[:, None, :] - present_lig_coords[None, :, :],
                    axis=-1,
                )
                residue_min_distances.append(float(np.min(d)))

        if not residue_min_distances:
            report["validation_pass"] = False
            report["failure_reason"] = "no_protein_residue_distances"
            return False, report
        residue_min_distances = np.array(residue_min_distances, dtype=float)
        for cutoff in (5, 8, 12, 20):
            report[f"protein_residues_within_{cutoff}A"] = int(
                np.sum(residue_min_distances <= cutoff)
            )
        if report["protein_residues_within_20A"] < 1:
            report["validation_pass"] = False
            report["failure_reason"] = "no_protein_residue_within_20A_of_ligand"
            return False, report

        return True, report

    def _parse_record_id(self, record_id: str) -> tuple[Optional[int], Optional[str]]:
        try:
            _, ligand_idx_text, pose_idx = record_id.rsplit("_", 2)
        except ValueError:
            return None, None
        try:
            ligand_idx = int(ligand_idx_text)
        except ValueError:
            ligand_idx = None
        return ligand_idx, pose_idx or None

    def _ligand_name_for_idx(self, ligand_idx: Optional[int]) -> Optional[str]:
        if ligand_idx is None:
            return None
        ligand_list_idx = ligand_idx - self.ligand_idx_offset
        if 0 <= ligand_list_idx < len(self.ligand_files):
            return str(self.ligand_files[ligand_list_idx])
        return None

    def _record_metadata(self, record_id: str, include_docking_score: bool = False) -> dict:
        ligand_idx, pose_idx = self._parse_record_id(record_id)
        ligand_file = self._ligand_name_for_idx(ligand_idx)
        compound_id = Path(ligand_file).stem if ligand_file else ""
        ligand_name = Path(ligand_file).stem if ligand_file else ""
        metadata = {
            "record_id": record_id,
            "target": self.fname,
            "compound_id": compound_id,
            "pose_idx": pose_idx or "",
            "ligand_idx": ligand_idx if ligand_idx is not None else "",
            "ligand_file": ligand_file or "",
        }
        if ligand_name and ligand_name != compound_id:
            metadata["ligand_name"] = ligand_name
        if include_docking_score:
            if self.scoring_only or ligand_idx is None or pose_idx is None:
                metadata["docking_score"] = ""
            else:
                metadata["docking_score"] = self._extract_docking_score(
                    self.output_dir / "out" / str(ligand_idx) / "docked.pdbqt",
                    int(pose_idx),
                )
        return metadata

    def _debug_identity_fieldnames(self) -> list[str]:
        fields = ["record_id", "target", "ligand_idx", "ligand_file"]
        if any(row.get("ligand_name") for row in self.results):
            fields.append("ligand_name")
        return fields

    def _complex_cif_for_record(self, ligand_idx: Optional[int], pose_idx: Optional[str]) -> Optional[Path]:
        if ligand_idx is None or pose_idx is None:
            return None
        return (
            self._resolve_existing_pose_cif(
                self.output_dir
                / "out"
                / str(ligand_idx)
                / "docked_ligands"
                / f"docked_ligand_{pose_idx}_{self.ligand_chain_id}_complex_fix.cif",
                pose_idx,
            )
        )

    def _ingest_cropper_status_csv(self, path: Path) -> None:
        if not path.exists():
            return
        with path.open("r", newline="") as f:
            for row in csv.DictReader(f):
                record_id = row.get("record_id")
                if not record_id:
                    continue
                cropper_failed = str(row.get("cropper_failed", "")).lower() == "true"
                used_fallback = str(row.get("used_uncropped_fallback", "")).lower() == "true"
                self.cropper_status.setdefault(record_id, {})
                self.cropper_status[record_id].update(
                    {
                        "cropper_failed": cropper_failed,
                        "used_uncropped_fallback": used_fallback,
                        "cropper_failure_reason": row.get("cropper_failure_reason"),
                    }
                )
                if cropper_failed:
                    ligand_idx, pose_idx = self._parse_record_id(record_id)
                    self._record_pose_failure(
                        ligand_idx=ligand_idx,
                        ligand_name=self._ligand_name_for_idx(ligand_idx),
                        pose_rank=pose_idx,
                        record_id=record_id,
                        stage=row.get("stage") or "affinity_cropper_runtime",
                        failure_reason=row.get("cropper_failure_reason") or "cropper_failed",
                        file_path=None,
                        complex_cif=self._complex_cif_for_record(ligand_idx, pose_idx),
                        pre_affinity_path=(
                            self.output_dir
                            / "boltz_out"
                            / "predictions"
                            / record_id
                            / f"pre_affinity_{record_id}.npz"
                        ),
                        used_uncropped_fallback=used_fallback,
                    )

    def _write_cropper_status_sidecar(self) -> None:
        suffix = f"_{self.chunk_id}" if self.chunk_id else ""
        path = self.output_dir / f"boltzina_cropper_status{suffix}.csv"
        fieldnames = [
            "run_id",
            "run_timestamp",
            "record_id",
            "cropper_failed",
            "used_uncropped_fallback",
            "cropper_failure_reason",
            "pre_affinity_validation_pass",
            "pocket_repair_mode",
        ]
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for record_id, status in sorted(self.cropper_status.items()):
                writer.writerow(
                    {
                        "run_id": self.run_id,
                        "run_timestamp": self.run_timestamp,
                        "record_id": record_id,
                        "cropper_failed": status.get("cropper_failed", False),
                        "used_uncropped_fallback": status.get("used_uncropped_fallback", False),
                        "cropper_failure_reason": status.get("cropper_failure_reason"),
                        "pre_affinity_validation_pass": status.get("pre_affinity_validation_pass"),
                        "pocket_repair_mode": status.get("pocket_repair_mode"),
                    }
                )
        print(f"Cropper status saved to {path}")

    def _validate_cropper_records(self, record_ids: list[str]) -> list[str]:
        """Run the installed tokenizer+affinity cropper once before GPU scoring."""
        if not record_ids:
            return []
        manifest_path = (
            self.output_dir
            / "boltz_out"
            / "processed"
            / (f"manifest_{self.chunk_id}.json" if self.chunk_id else "manifest.json")
        )
        output_dir = self.output_dir / "boltz_out" / "predictions"
        constraints_dir = self.output_dir / "boltz_out" / "processed" / "constraints"
        extra_mols_dir = self.output_dir / "boltz_out" / "processed" / "mols"
        try:
            from boltz.data.crop.affinity import AffinityCropper
            from boltz.data.tokenize.boltz2 import Boltz2Tokenizer
            from boltz.data.types import Manifest
            from boltzina.data.module.inferencev2 import load_input
        except Exception as e:
            report = {
                "validation_pass": False,
                "failure_reason": f"cropper_validation_import_failed:{type(e).__name__}:{e}",
                "record_count": len(record_ids),
            }
            self._write_validation_report("cropper", "dry_run_validation", report)
            raise RuntimeError(report["failure_reason"]) from e

        manifest = Manifest.load(manifest_path)
        record_by_id = {record.id: record for record in manifest.records}
        tokenizer = Boltz2Tokenizer()
        cropper = AffinityCropper()
        valid_record_ids: list[str] = []
        stage_start = time.perf_counter()
        total_records = len(record_ids)

        for completed, record_id in enumerate(record_ids, start=1):
            ligand_idx, pose_idx = self._parse_record_id(record_id)
            pre_affinity_path = output_dir / record_id / f"pre_affinity_{record_id}.npz"
            report = {
                "record_id": record_id,
                "validation_pass": True,
                "failure_reason": None,
                "pre_affinity_path": str(pre_affinity_path),
                "used_uncropped_fallback": False,
            }
            try:
                record = record_by_id[record_id]
                input_data = load_input(
                    record=record,
                    target_dir=output_dir,
                    msa_dir=self.work_dir / "processed" / "msa",
                    constraints_dir=constraints_dir,
                    template_dir=self.work_dir / "processed" / "templates",
                    extra_mols_dir=extra_mols_dir,
                    affinity=True,
                )
                tokenized = tokenizer.tokenize(input_data)
                cropped = cropper.crop(tokenized, max_tokens=256, max_atoms=2048)
                report["token_count_before_crop"] = int(tokenized.tokens.shape[0])
                report["token_count_after_crop"] = int(cropped.tokens.shape[0])
                report["validation_pass"] = True
                self.cropper_status.setdefault(record_id, {})
                self.cropper_status[record_id].update(
                    {
                        "cropper_failed": False,
                        "used_uncropped_fallback": False,
                        "cropper_failure_reason": None,
                    }
                )
                valid_record_ids.append(record_id)
            except Exception as e:  # noqa: BLE001
                reason = f"{type(e).__name__}:{e}"
                report["validation_pass"] = False
                report["failure_reason"] = reason
                self.cropper_status.setdefault(record_id, {})
                self.cropper_status[record_id].update(
                    {
                        "cropper_failed": True,
                        "used_uncropped_fallback": self.allow_uncropped_fallback,
                        "cropper_failure_reason": reason,
                    }
                )
                if self.allow_uncropped_fallback:
                    report["used_uncropped_fallback"] = True
                    valid_record_ids.append(record_id)
                else:
                    self._record_pose_failure(
                        ligand_idx=ligand_idx,
                        ligand_name=self._ligand_name_for_idx(ligand_idx),
                        pose_rank=pose_idx,
                        record_id=record_id,
                        stage="affinity_cropper_validation",
                        failure_reason=reason,
                        file_path=pre_affinity_path,
                        complex_cif=self._complex_cif_for_record(ligand_idx, pose_idx),
                        pre_affinity_path=pre_affinity_path,
                        used_uncropped_fallback=False,
                    )
            self._write_validation_report(record_id, "cropper_validation", report)
            self._maybe_log_staging_progress(
                "affinity cropper validation",
                completed,
                total_records,
                stage_start,
            )

        skipped = len(record_ids) - len(valid_record_ids)
        self._log_stage_timing("affinity cropper validation", stage_start, total_records)
        if skipped:
            print(f"Cropper validation skipped {skipped} records before scoring.")
        return valid_record_ids

    def _score_poses(self, record_ids: Optional[list[str]] = None):
        """Score a single pose"""
        work_dir = self.work_dir
        output_dir = self.output_dir / "boltz_out" / "predictions"
        extra_mols_dir = self.output_dir / "boltz_out" / "processed" / "mols"
        constraints_dir = self.output_dir / "boltz_out" / "processed" / "constraints"
        cropper_status_path = self.output_dir / "boltz_out" / "validation" / "cropper_runtime_status.csv"
        checkpoint_metadata = {}
        for record_id in record_ids or []:
            metadata = self._record_metadata(record_id, include_docking_score=True)
            metadata.update(self.cropper_status.get(record_id, {}))
            checkpoint_metadata[record_id] = metadata
        # Run Boltzina scoring directly with predict_affinity
        self.boltz_model = load_boltz2_model(skip_run_structure = self.skip_run_structure, use_kernels=self.use_kernels, run_trunk_and_structure=self.run_trunk_and_structure, predict_affinity_args=self.predict_affinity_args, pairformer_args=self.pairformer_args, msa_args=self.msa_args, steering_args=self.steering_args, diffusion_process_args=self.diffusion_process_args)
        predict_affinity(
            work_dir,
            model_module=self.boltz_model,
            output_dir=str(output_dir),  # boltz_out directory
            structures_dir=str(output_dir),
            constraints_dir=str(constraints_dir),
            extra_mols_dir=extra_mols_dir,
            manifest_path = self.output_dir / "boltz_out" / "processed" / (f"manifest_{self.chunk_id}.json" if self.chunk_id else "manifest.json"),
            num_workers=self.num_workers,
            batch_size=self.batch_size,
            seed = self.seed,
            checkpoint_csv=self.results_checkpoint_csv,
            checkpoint_metadata=checkpoint_metadata,
            allow_uncropped_fallback=self.allow_uncropped_fallback,
            cropper_status_path=cropper_status_path,
            diagnostics=self.affinity_diagnostics,
        )
        self._ingest_cropper_status_csv(cropper_status_path)

    def _score_poses_dispatch(self, record_ids: Optional[list[str]] = None) -> None:
        record_ids = list(record_ids or [])
        if self.num_gpus <= 1:
            self._score_poses(record_ids)
            return
        self._score_poses_multigpu(record_ids)

    def _shard_suffix(self, gpu_id: int) -> str:
        chunk_part = f"_{self.chunk_id}" if self.chunk_id else ""
        return f"{chunk_part}_gpu{gpu_id}"

    def _write_json_arg_file(self, path: Path, data: Optional[dict]) -> Optional[Path]:
        if data is None:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2))
        return path

    def _collect_results_for_record_ids(self, record_ids: list[str]) -> list[dict]:
        rows: list[dict] = []
        for record_id in record_ids:
            pose_output_dir = self.output_dir / "boltz_out" / "predictions" / record_id
            affinity_path = pose_output_dir / f"affinity_{record_id}.json"
            if not affinity_path.exists():
                continue
            with affinity_path.open("r") as f:
                affinity = json.load(f)
            ligand_idx, pose_idx = self._parse_record_id(record_id)
            crop_status = self.cropper_status.get(record_id, {})
            metadata = self._record_metadata(record_id)
            affinity.update(metadata)
            affinity["ligand_idx"] = ligand_idx if ligand_idx is not None else ""
            affinity["docking_rank"] = pose_idx or ""
            affinity["pose_idx"] = pose_idx or ""
            affinity["record_id"] = record_id
            affinity["cropper_failed"] = bool(crop_status.get("cropper_failed", False))
            affinity["used_uncropped_fallback"] = bool(crop_status.get("used_uncropped_fallback", False))
            affinity["cropper_failure_reason"] = crop_status.get("cropper_failure_reason")
            affinity["pre_affinity_validation_pass"] = crop_status.get("pre_affinity_validation_pass")
            affinity["pocket_repair_mode"] = crop_status.get("pocket_repair_mode")
            if self.scoring_only or ligand_idx is None or pose_idx is None:
                affinity["docking_score"] = None
            else:
                affinity["docking_score"] = self._extract_docking_score(
                    self.output_dir / "out" / str(ligand_idx) / "docked.pdbqt",
                    int(pose_idx),
                )
            rows.append(affinity)
        return rows

    def _result_csv_fieldnames(self) -> list[str]:
        fieldnames = [
            'compound_id', 'pose_idx', 'docking_score',
            'affinity_pred_value', 'affinity_probability_binary',
            'affinity_pred_value1', 'affinity_probability_binary1',
            'affinity_pred_value2', 'affinity_probability_binary2',
            'cropper_failed', 'used_uncropped_fallback', 'cropper_failure_reason',
            'pre_affinity_validation_pass', 'pocket_repair_mode',
        ]
        if self.include_debug_identity_columns:
            fieldnames.extend(self._debug_identity_fieldnames())
        return fieldnames

    def _write_result_rows_csv(self, rows: list[dict], output_file: Path) -> None:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with output_file.open("w", newline="") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=self._result_csv_fieldnames(), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def _count_checkpoint_rows(path: Path) -> int:
        """Count data rows in a checkpoint CSV without modifying it."""
        if not path.exists():
            return 0
        try:
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                lines = f.read().splitlines()
        except OSError:
            return 0
        if not lines:
            return 0
        return max(0, len(lines) - 1)

    @staticmethod
    def _read_worker_status(path: Path) -> dict:
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return {}

    @staticmethod
    def _format_elapsed(seconds: float) -> str:
        seconds = max(0, int(seconds))
        hours, rem = divmod(seconds, 3600)
        minutes, secs = divmod(rem, 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"

    def _resolve_progress_mode(self) -> str:
        mode = self.rescoring_progress
        if mode == "auto":
            return "bar" if sys.stderr.isatty() else "plain"
        return mode

    def _progress_status_text(self, processes: list[dict], completed: int, total: int, elapsed: float) -> str:
        percent = (completed / total * 100.0) if total else 100.0
        parts = []
        now = time.monotonic()
        for item in processes:
            done = self._count_checkpoint_rows(item["checkpoint_csv"])
            state = "active"
            if item.get("returncode") is not None:
                state = f"exited {item['returncode']}"
            elif item.get("stale_since"):
                state = f"stale {self._format_elapsed(now - item['stale_since'])}"
            status = self._read_worker_status(item.get("status_json", Path()))
            current = status.get("current_record_id") if status else ""
            current_text = f" current={current}" if current else ""
            parts.append(f"gpu{item['gpu_id']} {done}/{item['expected_count']} {state}{current_text}")
        return (
            f"Rescoring: {completed}/{total} records [{percent:.1f}%] | "
            + " | ".join(parts)
            + f" | elapsed {self._format_elapsed(elapsed)}"
        )

    def _terminate_running_shards(self, processes: list[dict], reason: str) -> None:
        for item in processes:
            proc = item["proc"]
            if proc.poll() is None:
                try:
                    item["log_handle"].write(f"\nparent_terminating_worker_reason={reason}\n")
                    item["log_handle"].flush()
                except Exception:
                    pass
                proc.terminate()
        deadline = time.monotonic() + 30
        for item in processes:
            proc = item["proc"]
            if proc.poll() is None:
                timeout = max(0.0, deadline - time.monotonic())
                try:
                    proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            self._finalize_shard_process_if_done(item)

    def _finalize_shard_process_if_done(self, item: dict) -> Optional[int]:
        if item.get("done_logged"):
            return item.get("returncode")
        returncode = item["proc"].poll()
        if returncode is None:
            return None
        end_time = datetime.now().isoformat(timespec="seconds")
        item["log_handle"].write(f"\nworker_end_time={end_time}\n")
        item["log_handle"].write(f"return_code={returncode}\n")
        if returncode != 0:
            item["log_handle"].write("exception_traceback=captured above if emitted by worker\n")
        item["log_handle"].close()
        item["returncode"] = returncode
        item["done_logged"] = True
        return returncode

    def _monitor_multigpu_progress(self, processes: list[dict], total_records: int) -> list[tuple[int, int, Path]]:
        """Read shard checkpoint CSVs while workers run; never writes shard outputs."""
        mode = self._resolve_progress_mode()
        interval = self.progress_interval
        start = time.monotonic()
        failures: list[tuple[int, int, Path]] = []

        if mode == "none":
            for item in processes:
                item["proc"].wait()
                returncode = self._finalize_shard_process_if_done(item)
                if returncode:
                    failures.append((item["gpu_id"], returncode, item["log_path"]))
            return failures

        bar = None
        last_completed = 0
        last_print = 0.0
        last_plain_status = None
        fatal_reason = ""
        for item in processes:
            item["last_done_count"] = self._count_checkpoint_rows(item["checkpoint_csv"])
            item["last_done_time"] = time.monotonic()
            item["stale_since"] = None
        if mode == "bar":
            bar = tqdm(total=total_records, desc="Rescoring", unit="record", file=sys.stderr)

        try:
            while True:
                now = time.monotonic()
                for item in processes:
                    done = self._count_checkpoint_rows(item["checkpoint_csv"])
                    if done > item.get("last_done_count", 0):
                        item["last_done_count"] = done
                        item["last_done_time"] = now
                        item["stale_since"] = None
                    elif (
                        item["proc"].poll() is None
                        and done < item["expected_count"]
                        and now - item.get("last_done_time", now) >= self.rescoring_stale_timeout
                    ):
                        if item.get("stale_since") is None:
                            item["stale_since"] = item.get("last_done_time", now)
                        status = self._read_worker_status(item.get("status_json", Path()))
                        current = status.get("current_record_id", "")
                        fatal_reason = (
                            f"gpu{item['gpu_id']} stale for "
                            f"{self._format_elapsed(now - item['stale_since'])}; "
                            f"checkpoint_rows={done}/{item['expected_count']}; "
                            f"current_record_id={current or 'unknown'}; "
                            f"status_json={item.get('status_json')}"
                        )
                        break
                if fatal_reason:
                    self._terminate_running_shards(processes, fatal_reason)
                    break

                completed = sum(self._count_checkpoint_rows(item["checkpoint_csv"]) for item in processes)
                completed = min(completed, total_records)
                elapsed = now - start

                if bar is not None:
                    delta = max(0, completed - last_completed)
                    if delta:
                        bar.update(delta)
                        last_completed = completed
                    postfix = " | ".join(
                        f"gpu{item['gpu_id']} {self._count_checkpoint_rows(item['checkpoint_csv'])}/{item['expected_count']}"
                        for item in processes
                    )
                    bar.set_postfix_str(postfix)
                elif time.monotonic() - last_print >= interval:
                    status = self._progress_status_text(processes, completed, total_records, elapsed)
                    if status != last_plain_status:
                        print(status, flush=True)
                        last_plain_status = status
                    last_print = time.monotonic()

                all_done = True
                for item in processes:
                    returncode = self._finalize_shard_process_if_done(item)
                    if returncode not in (None, 0):
                        done = self._count_checkpoint_rows(item["checkpoint_csv"])
                        status = self._read_worker_status(item.get("status_json", Path()))
                        fatal_reason = (
                            f"gpu{item['gpu_id']} exited with code {returncode}; "
                            f"checkpoint_rows={done}/{item['expected_count']}; "
                            f"current_record_id={status.get('current_record_id', 'unknown')}; "
                            f"log={item['log_path']}"
                        )
                        break
                    if returncode is None:
                        all_done = False
                if fatal_reason:
                    self._terminate_running_shards(processes, fatal_reason)
                    break
                if all_done:
                    completed = sum(self._count_checkpoint_rows(item["checkpoint_csv"]) for item in processes)
                    completed = min(completed, total_records)
                    if bar is not None:
                        delta = max(0, completed - last_completed)
                        if delta:
                            bar.update(delta)
                    else:
                        status = self._progress_status_text(
                            processes,
                            completed,
                            total_records,
                            time.monotonic() - start,
                        )
                        if status != last_plain_status:
                            print(status, flush=True)
                    break

                time.sleep(min(1.0, interval))
        finally:
            if bar is not None:
                bar.close()

        for item in processes:
            returncode = item.get("returncode", 0)
            if returncode:
                failures.append((item["gpu_id"], returncode, item["log_path"]))
        if fatal_reason and not failures:
            failures.append((-1, 1, Path(fatal_reason)))
        return failures

    def _score_poses_multigpu(
        self,
        record_ids: list[str],
        *,
        recovery_attempt: int = 0,
        gpu_ids: Optional[list[int]] = None,
    ) -> None:
        """Run validated affinity records in independent GPU-bound subprocess shards."""
        if not record_ids:
            return
        self._validate_gpu_options()
        active_gpu_ids = list(gpu_ids or self.gpu_ids)
        processed_dir = self.output_dir / "boltz_out" / "processed"
        validation_dir = self.output_dir / "boltz_out" / "validation"
        predictions_dir = self.output_dir / "boltz_out" / "predictions"
        extra_mols_dir = processed_dir / "mols"
        constraints_dir = processed_dir / "constraints"
        validation_dir.mkdir(parents=True, exist_ok=True)

        shards = []
        for shard_idx, gpu_id in enumerate(active_gpu_ids):
            shard_record_ids = record_ids[shard_idx::len(active_gpu_ids)]
            if shard_record_ids:
                shards.append((gpu_id, shard_record_ids))
        if not shards:
            return

        print(
            "Launching multi-GPU rescoring workers: "
            + ", ".join(f"gpu{gpu_id}={len(ids)} records" for gpu_id, ids in shards)
        )

        arg_paths = {
            "predict": self._write_json_arg_file(validation_dir / "predict_affinity_args.json", self.predict_affinity_args),
            "pairformer": self._write_json_arg_file(validation_dir / "pairformer_args.json", self.pairformer_args),
            "msa": self._write_json_arg_file(validation_dir / "msa_args.json", self.msa_args),
            "steering": self._write_json_arg_file(validation_dir / "steering_args.json", self.steering_args),
            "diffusion": self._write_json_arg_file(validation_dir / "diffusion_process_args.json", self.diffusion_process_args),
        }

        processes = []
        for gpu_id, shard_record_ids in shards:
            if recovery_attempt:
                chunk_part = f"_{self.chunk_id}" if self.chunk_id else ""
                suffix = f"{chunk_part}_recovery{recovery_attempt}_gpu{gpu_id}"
            else:
                suffix = self._shard_suffix(gpu_id)
            manifest_path = processed_dir / f"manifest{suffix}.json"
            self._write_manifest_for_records(shard_record_ids, manifest_path)
            metadata_path = validation_dir / f"checkpoint_metadata{suffix}.json"
            checkpoint_metadata = {}
            for record_id in shard_record_ids:
                metadata = self._record_metadata(record_id, include_docking_score=True)
                metadata.update(self.cropper_status.get(record_id, {}))
                checkpoint_metadata[record_id] = metadata
            metadata_path.write_text(json.dumps(checkpoint_metadata, indent=2))

            checkpoint_csv = self.output_dir / f"boltzina_results.checkpoint{suffix}.csv"
            cropper_status_path = validation_dir / f"cropper_runtime_status{suffix}.csv"
            result_csv = self.output_dir / f"boltzina_results{suffix}.csv"
            log_path = validation_dir / (f"scoring_recovery{recovery_attempt}_gpu{gpu_id}.log" if recovery_attempt else f"scoring_gpu{gpu_id}.log")
            status_json = self.output_dir / "worker_status" / f"worker_status{suffix}.json"
            cmd = [
                sys.executable,
                "-m",
                "boltzina.scripts.score_shard",
                "--work-dir",
                str(self.work_dir),
                "--output-dir",
                str(predictions_dir),
                "--structures-dir",
                str(predictions_dir),
                "--constraints-dir",
                str(constraints_dir),
                "--extra-mols-dir",
                str(extra_mols_dir),
                "--manifest-path",
                str(manifest_path),
                "--checkpoint-csv",
                str(checkpoint_csv),
                "--metadata-json",
                str(metadata_path),
                "--cropper-status-path",
                str(cropper_status_path),
                "--status-json",
                str(status_json),
                "--gpu-id",
                str(gpu_id),
                "--batch-size",
                str(self.batch_size),
                "--num-workers",
                str(self.num_workers),
            ]
            if self.seed is not None:
                cmd.extend(["--seed", str(self.seed)])
            if self.use_kernels:
                cmd.append("--use-kernels")
            if self.skip_run_structure:
                cmd.append("--skip-run-structure")
            if self.run_trunk_and_structure:
                cmd.append("--run-trunk-and-structure")
            if self.allow_uncropped_fallback:
                cmd.append("--allow-uncropped-fallback")
            if self.affinity_diagnostics:
                cmd.append("--affinity-diagnostics")
            json_arg_flags = [
                ("--predict-affinity-args-json", arg_paths["predict"]),
                ("--pairformer-args-json", arg_paths["pairformer"]),
                ("--msa-args-json", arg_paths["msa"]),
                ("--steering-args-json", arg_paths["steering"]),
                ("--diffusion-process-args-json", arg_paths["diffusion"]),
            ]
            for flag, path in json_arg_flags:
                if path is not None:
                    cmd.extend([flag, str(path)])

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            start_time = datetime.now().isoformat(timespec="seconds")
            log_handle = log_path.open("w")
            log_handle.write(f"worker_start_time={start_time}\n")
            log_handle.write(f"gpu_id={gpu_id}\n")
            log_handle.write(f"CUDA_VISIBLE_DEVICES={gpu_id}\n")
            log_handle.write(f"record_count={len(shard_record_ids)}\n")
            log_handle.write(f"first_record_id={shard_record_ids[0] if shard_record_ids else ''}\n")
            log_handle.write(f"last_record_id={shard_record_ids[-1] if shard_record_ids else ''}\n")
            log_handle.write(f"output_csv={result_csv}\n")
            log_handle.write(f"checkpoint_csv={checkpoint_csv}\n")
            log_handle.write(f"cropper_status_path={cropper_status_path}\n")
            log_handle.write(f"status_json={status_json}\n")
            log_handle.write("Command: " + " ".join(cmd) + "\n\n")
            log_handle.flush()
            proc = subprocess.Popen(
                cmd,
                cwd=str(Path(__file__).resolve().parent),
                env=env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                text=True,
            )
            processes.append(
                {
                    "gpu_id": gpu_id,
                    "record_ids": shard_record_ids,
                    "proc": proc,
                    "log_handle": log_handle,
                    "log_path": log_path,
                    "start_time": start_time,
                    "checkpoint_csv": checkpoint_csv,
                    "expected_count": len(shard_record_ids),
                    "cropper_status_path": cropper_status_path,
                    "result_csv": result_csv,
                    "status_json": status_json,
                }
            )

        failures = self._monitor_multigpu_progress(processes, len(record_ids))
        if failures:
            for item in processes:
                self._ingest_cropper_status_csv(item["cropper_status_path"])
            failure_record_ids = {row.get("record_id") for row in self.pose_failures if row.get("record_id")}
            record_to_gpu = {
                record_id: item["gpu_id"]
                for item in processes
                for record_id in item["record_ids"]
            }
            missing = [
                record_id
                for record_id in record_ids
                if not (predictions_dir / record_id / f"affinity_{record_id}.json").exists()
                and record_id not in failure_record_ids
            ]
            rescore_failure_rows = []
            failed_gpu_details = "; ".join(
                f"gpu{gpu_id} exit={returncode} log={log_path}"
                for gpu_id, returncode, log_path in failures
            )
            for record_id in missing:
                ligand_idx, pose_idx = self._record_id_ligand_pose(record_id)
                rescore_failure_rows.append(
                    {
                        "record_id": record_id,
                        "ligand_idx": ligand_idx,
                        "pose_idx": pose_idx,
                        "gpu_id": record_to_gpu.get(record_id, ""),
                        "stage": "affinity_rescoring_requeue" if recovery_attempt < 1 else "affinity_rescoring_failed",
                        "error_type": "worker_failed",
                        "error_message": failed_gpu_details,
                        "traceback": "",
                    }
                )
            if rescore_failure_rows:
                path = self._write_rescore_failures_csv(rescore_failure_rows, append=True)
                print(f"Rescore worker failure audit saved to {path}")
            if missing and recovery_attempt < 1:
                failed_gpus = {gpu_id for gpu_id, _, _ in failures if gpu_id >= 0}
                recovery_gpus = [gpu_id for gpu_id in active_gpu_ids if gpu_id not in failed_gpus]
                if not recovery_gpus:
                    recovery_gpus = [active_gpu_ids[0]]
                print(
                    f"Multi-GPU rescoring shard failure detected; requeueing {len(missing)} "
                    f"unfinished records on gpu{recovery_gpus[0]} with recovery_attempt=1"
                )
                self._score_poses_multigpu(
                    missing,
                    recovery_attempt=recovery_attempt + 1,
                    gpu_ids=[recovery_gpus[0]],
                )
                return
            raise RuntimeError(f"multi-GPU rescoring shard failed: {failed_gpu_details}")

        for item in processes:
            self._ingest_cropper_status_csv(item["cropper_status_path"])

        failure_record_ids = {row.get("record_id") for row in self.pose_failures if row.get("record_id")}
        missing = []
        for record_id in record_ids:
            affinity_path = predictions_dir / record_id / f"affinity_{record_id}.json"
            if not affinity_path.exists() and record_id not in failure_record_ids:
                missing.append(record_id)
        if missing:
            preview = ", ".join(missing[:10])
            failure_rows = []
            for record_id in missing:
                ligand_idx, pose_idx = self._record_id_ligand_pose(record_id)
                failure_rows.append(
                    {
                        "record_id": record_id,
                        "ligand_idx": ligand_idx,
                        "pose_idx": pose_idx,
                        "gpu_id": "",
                        "stage": "affinity_rescoring_missing_output",
                        "error_type": "missing_affinity_json",
                        "error_message": "record has no affinity output and no failure row",
                        "traceback": "",
                    }
                )
            path = self._write_rescore_failures_csv(failure_rows, append=True)
            print(f"Rescore missing-output audit saved to {path}")
            raise RuntimeError(
                f"multi-GPU rescoring finished but {len(missing)} records have no affinity output "
                f"and no failure row. First missing: {preview}"
            )

        for item in processes:
            rows = self._collect_results_for_record_ids(item["record_ids"])
            self._write_result_rows_csv(rows, item["result_csv"])
            print(f"Shard results saved to {item['result_csv']}")

    def _extract_docking_score(self, docked_pdbqt: Path, pose_idx: int) -> Optional[float]:
        try:
            with open(docked_pdbqt, 'r') as f:
                lines = f.readlines()

            current_model: Optional[int] = None
            remark_count = 0
            for line in lines:
                if line.startswith("MODEL"):
                    parts = line.split()
                    try:
                        current_model = int(parts[1]) if len(parts) > 1 else remark_count + 1
                    except ValueError:
                        current_model = remark_count + 1
                elif line.startswith("REMARK VINA RESULT:"):
                    remark_count += 1
                    score_model = current_model if current_model is not None else remark_count
                    if score_model == pose_idx:
                        parts = line.split()
                        if len(parts) >= 4:
                            return float(parts[3])
            return None
        except:
            return None

    def _extract_results(self):
        record_ids = []
        for ligand_idx, ligand_file in enumerate(self.ligand_files, start=self.ligand_idx_offset):
            for pose_idx in self.pose_idxs:
                fname = f"{self.fname}_{ligand_idx}_{pose_idx}"
                pose_output_dir = self.output_dir / "boltz_out" / "predictions" / fname
                if not (pose_output_dir / f"affinity_{fname}.json").exists():
                    print(f"Skipping {fname} because it doesn't exist")
                    continue
                record_ids.append(fname)
        self.results = self._collect_results_for_record_ids(record_ids)

    def _cleanup_vina_intermediates(self, ligand_output_dir: Path) -> None:
        """Clean up intermediate files after Vina docking, keeping docked.pdbqt"""
        # Remove ligand.pdbqt
        ligand_pdbqt = ligand_output_dir / "ligand.pdbqt"
        if ligand_pdbqt.exists():
            try:
                ligand_pdbqt.unlink()
            except OSError:
                pass
        docked_ligands_dir = ligand_output_dir / "docked_ligands"
        if docked_ligands_dir.exists():
            for file_path in docked_ligands_dir.iterdir():
                if not file_path.name.endswith(f"_{self.ligand_chain_id}_complex_fix.cif"):
                    if file_path.is_file():
                        file_path.unlink()
                    elif file_path.is_dir():
                        shutil.rmtree(file_path)

    def _cleanup_preaffinity_intermediates(self, pose_idx: str, ligand_idx: int) -> None:
        """Clean up intermediate files after pre-affinity calculation"""
        # Check if pre_affinity file exists in predictions directory
        fname = f"{self.fname}_{ligand_idx}_{pose_idx}"
        predictions_dir = self.output_dir / "boltz_out" / "predictions" / fname
        pre_affinity_file = predictions_dir / f"pre_affinity_{fname}.npz"

        if pre_affinity_file.exists():
            # Get the ligand output directory
            ligand_output_dir = self.output_dir / "out" / str(ligand_idx)

            # Remove boltz_out directory under the ligand output directory
            ligand_boltz_out = ligand_output_dir / "boltz_out"
            if ligand_boltz_out.exists():
                try:
                    shutil.rmtree(ligand_boltz_out)
                except OSError:
                    pass

            # Remove docked_ligands directory
            docked_ligands_dir = ligand_output_dir / "docked_ligands"
            if docked_ligands_dir.exists():
                try:
                    shutil.rmtree(docked_ligands_dir)
                except OSError:
                    pass

    def _cleanup_scoring_intermediates(self) -> None:
        """Clean up intermediate files after scoring"""
        boltz_output_dir = self.output_dir / "boltz_out"

        # Remove processed directory and all its contents
        processed_dir = boltz_output_dir / "processed"
        if processed_dir.exists():
            try:
                import shutil
                shutil.rmtree(processed_dir)
            except OSError:
                pass

        # Remove pre_affinity files from predictions directory
        predictions_dir = boltz_output_dir / "predictions"
        if predictions_dir.exists():
            for pre_affinity_file in predictions_dir.glob("*/pre_affinity_*.npz"):
                # Extract the base name to check for corresponding affinity file
                affinity_file = pre_affinity_file.parent / pre_affinity_file.name.replace("pre_affinity_", "affinity_").replace(".npz", ".json")
                if affinity_file.exists():
                    try:
                        pre_affinity_file.unlink()
                    except OSError:
                        pass

    def _save_pose_failures_csv(self) -> None:
        """Write pose-level validation failures for auditability."""
        suffix = f"_{self.chunk_id}" if self.chunk_id else ""
        output_path = self.output_dir / f"boltzina_pose_failures{suffix}.csv"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "run_id",
            "run_timestamp",
            "ligand_idx",
            "ligand_name",
            "pose_rank",
            "record_id",
            "stage",
            "failure_reason",
            "file_path",
            "complex_cif",
            "pre_affinity_path",
            "used_uncropped_fallback",
        ]
        with open(output_path, "w", newline="") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            for row in self.pose_failures:
                out = dict(row)
                out["run_id"] = self.run_id
                out["run_timestamp"] = self.run_timestamp
                writer.writerow(out)
        print(f"Pose failures saved to {output_path}")

    def _write_rescore_failures_csv(
        self,
        rows: list[dict],
        *,
        append: bool = True,
    ) -> Path:
        """Write affinity-rescoring worker failures without changing pose failure semantics."""
        suffix = f"_{self.chunk_id}" if self.chunk_id else ""
        output_path = self.output_dir / f"boltzina_rescore_failures{suffix}.csv"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "run_id",
            "run_timestamp",
            "record_id",
            "ligand_idx",
            "pose_idx",
            "gpu_id",
            "stage",
            "error_type",
            "error_message",
            "traceback",
        ]
        mode = "a" if append and output_path.exists() else "w"
        with output_path.open(mode, newline="") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames, extrasaction="ignore")
            if mode == "w":
                writer.writeheader()
            for row in rows:
                out = dict(row)
                out["run_id"] = self.run_id
                out["run_timestamp"] = self.run_timestamp
                writer.writerow(out)
        return output_path

    @staticmethod
    def _record_id_ligand_pose(record_id: str) -> tuple[str, str]:
        try:
            _, ligand_idx, pose_idx = record_id.rsplit("_", 2)
            return ligand_idx, pose_idx
        except ValueError:
            return "", ""


    def save_results_csv(self, output_file: Optional[str] = None) -> None:
        if output_file is None:
            suffix = f"_{self.chunk_id}" if self.chunk_id else ""
            output_file = self.output_dir / f"boltzina_results{suffix}.csv"
        else:
            output_file = Path(output_file)

        if not self.results:
            print("No results to save")
            return

        self._write_result_rows_csv(self.results, output_file)

        print(f"Results saved to {output_file}")
        self._write_runtime_metrics()

    def _write_runtime_metrics(self) -> None:
        suffix = f"_{self.chunk_id}" if self.chunk_id else ""
        path = self.output_dir / f"boltzina_runtime_metrics{suffix}.json"
        payload = dict(self.runtime_metrics)
        payload["result_rows"] = len(self.results)
        payload["pose_failures"] = len(self.pose_failures)
        path.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"Runtime metrics saved to {path}")

    def _save_aggregated_results_csv(self) -> None:
        """Write per-ligand aggregated pose results (does not modify per-pose CSV)."""
        if not self.results:
            return

        import numpy as _np

        suffix = f"_{self.chunk_id}" if self.chunk_id else ""
        output_path = self.output_dir / f"boltzina_results_aggregated{suffix}.csv"

        # Group by ligand_idx for deterministic aggregation.
        by_ligand: dict[int, list[dict]] = {}
        for row in self.results:
            by_ligand.setdefault(int(row["ligand_idx"]), []).append(row)

        agg_method = self.pose_aggregation
        topn = int(self.aggregate_top_n)

        fieldnames = [
            "compound_id",
            "n_poses_scored",
            "aggregation_method",
            "aggregate_affinity_pred_value",
            "aggregate_affinity_probability_binary",
            "selected_pose_idx",
            "selected_pose_docking_score",
            "selected_pose_affinity_pred_value",
            "selected_pose_affinity_probability_binary",
            "pose_affinity_std",
            "pose_probability_std",
            "n_uncropped_fallback_poses",
        ]
        if self.include_debug_identity_columns:
            fieldnames.extend(self._debug_identity_fieldnames())

        aggregated_rows: list[dict] = []

        for ligand_idx, all_rows in sorted(by_ligand.items(), key=lambda x: x[0]):
            n_uncropped_fallback = sum(
                1 for r in all_rows if bool(r.get("used_uncropped_fallback", False))
            )
            rows = [
                r for r in all_rows if not bool(r.get("used_uncropped_fallback", False))
            ]
            if not rows:
                self._record_pose_failure(
                    ligand_idx=ligand_idx,
                    ligand_name=self._ligand_name_for_idx(ligand_idx),
                    pose_rank=None,
                    record_id=f"{self.fname}_{ligand_idx}",
                    stage="affinity_cropper_validation",
                    failure_reason="no_successfully_cropped_scored_poses_for_aggregation",
                    used_uncropped_fallback=n_uncropped_fallback > 0,
                )
                continue
            # Normalize dtypes
            affinities = _np.array([float(r["affinity_pred_value"]) for r in rows], dtype=float)
            probs = _np.array([float(r["affinity_probability_binary"]) for r in rows], dtype=float)
            docking_ranks = _np.array([int(r["docking_rank"]) for r in rows], dtype=int)

            n_poses = len(rows)
            pose_affinity_std = float(_np.std(affinities))
            pose_probability_std = float(_np.std(probs))

            # Helper: pick "best" pose for reporting selected_pose_*.
            best_aff_idx = int(_np.argmin(affinities))
            best_pose = rows[best_aff_idx]

            # Pose aggregation logic
            if agg_method == "best_affinity":
                selected = best_pose
                aggregate_aff = float(selected["affinity_pred_value"])
                aggregate_prob = float(selected["affinity_probability_binary"])
            elif agg_method == "best_probability":
                best_prob_idx = int(_np.argmax(probs))
                selected = rows[best_prob_idx]
                aggregate_aff = float(selected["affinity_pred_value"])
                aggregate_prob = float(selected["affinity_probability_binary"])
            elif agg_method == "mean":
                aggregate_aff = float(_np.mean(affinities))
                aggregate_prob = float(_np.mean(probs))
                selected = best_pose
            elif agg_method == "median":
                aggregate_aff = float(_np.median(affinities))
                aggregate_prob = float(_np.median(probs))
                selected = best_pose
            elif agg_method == "topn_mean":
                # Use docking_rank ordering: smaller rank is better (pose 1 is best).
                order = _np.argsort(docking_ranks)
                sel_idx = order[: min(topn, len(order))]
                aggregate_aff = float(_np.mean(affinities[sel_idx]))
                aggregate_prob = float(_np.mean(probs[sel_idx]))
                # For selected_pose_* report the best overall (min affinity).
                selected = best_pose
            else:
                raise ValueError(f"Unexpected pose_aggregation={agg_method}")

            aggregated_rows.append(
                {
                    "compound_id": best_pose.get("compound_id", ""),
                    "n_poses_scored": n_poses,
                    "aggregation_method": agg_method,
                    "aggregate_affinity_pred_value": aggregate_aff,
                    "aggregate_affinity_probability_binary": aggregate_prob,
                    "selected_pose_idx": int(selected["pose_idx"]),
                    "selected_pose_docking_score": selected.get("docking_score"),
                    "selected_pose_affinity_pred_value": float(selected["affinity_pred_value"]),
                    "selected_pose_affinity_probability_binary": float(selected["affinity_probability_binary"]),
                    "pose_affinity_std": pose_affinity_std,
                    "pose_probability_std": pose_probability_std,
                    "n_uncropped_fallback_poses": n_uncropped_fallback,
                    "record_id": best_pose.get("record_id", ""),
                    "target": best_pose.get("target", ""),
                    "ligand_idx": best_pose.get("ligand_idx", ""),
                    "ligand_file": best_pose.get("ligand_file", ""),
                    "ligand_name": best_pose.get("ligand_name", ""),
                }
            )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", newline="") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(aggregated_rows)

        print(f"Aggregated results saved to {output_path}")

    def get_results_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.results)

    def run_scoring_only(self, ligand_files: List[str]) -> None:
        """
        Run scoring-only mode for ligands with existing poses (no docking).
        Based on scoring_only.py logic.
        """
        run_start = time.perf_counter()
        self.ligand_files = ligand_files
        self._prepare_run_outputs()
        print(f"Running scoring-only mode for {len(self.ligand_files)} ligand poses...")
        print(
            "Scoring-only staging settings: "
            f"num_workers={self.num_workers}, "
            f"validation_report_mode={self.validation_report_mode}, "
            f"staging_progress_interval={self.staging_progress_interval}, "
            f"validate_cropper={self.validate_cropper}, "
            f"affinity_diagnostics={self.affinity_diagnostics}"
        )

        if self.ccd is None:
            self.ccd = self._load_ccd()

        if self.prepared_mols_file:
            with open(self.prepared_mols_file, "rb") as f:
                self.mol_dict = pickle.load(f)

        # Process pose files
        stage_start = time.perf_counter()
        for completed, (ligand_idx, pdb_file) in enumerate(
            enumerate(self.ligand_files, start=self.ligand_idx_offset),
            start=1,
        ):
            ligand_path = Path(pdb_file)
            ligand_output_dir = self.output_dir / "out" / str(ligand_idx)
            ligand_output_dir.mkdir(parents=True, exist_ok=True)
            base_name = ligand_path.stem
            self._process_pose(ligand_output_dir, base_name, ligand_path)
            self._maybe_log_staging_progress(
                "pose PDB to complex CIF staging",
                completed,
                len(self.ligand_files),
                stage_start,
            )
        self.runtime_metrics["pose_cif_staging_seconds"] = self._log_stage_timing(
            "pose PDB to complex CIF staging",
            stage_start,
            len(self.ligand_files),
        )

        # Update CCD for each ligand
        stage_start = time.perf_counter()
        for completed, (ligand_idx, pdb_file) in enumerate(
            enumerate(self.ligand_files, start=self.ligand_idx_offset),
            start=1,
        ):
            ligand_path = Path(pdb_file)
            ligand_output_dir = self.output_dir / "out" / str(ligand_idx)
            all_exist = True
            for pose_idx in self.pose_idxs:
                fname = f"{self.fname}_{ligand_idx}_{pose_idx}"
                if not (self.output_dir / "boltz_out" / "predictions" / fname / f"affinity_{fname}.json").exists():
                    all_exist = False
                    break
            if not all_exist:
                ligand_output_dir = self.output_dir / "out" / str(ligand_idx)
                self._update_ccd_for_ligand(ligand_output_dir, ligand_path)
            self._maybe_log_staging_progress(
                "CCD/mol artifact staging",
                completed,
                len(self.ligand_files),
                stage_start,
            )
        self.runtime_metrics["ccd_staging_seconds"] = self._log_stage_timing(
            "CCD/mol artifact staging",
            stage_start,
            len(self.ligand_files),
        )

        # Process boltz input and prepare structures
        record_ids = []
        stage_start = time.perf_counter()
        preaffinity_checked = 0
        total_preaffinity_expected = len(self.ligand_files) * len(self.pose_idxs)
        for ligand_idx, pdb_file in enumerate(self.ligand_files, start=self.ligand_idx_offset):
            ligand_path = Path(pdb_file)
            base_name = ligand_path.stem
            ligand_output_dir = self.output_dir / "out" / str(ligand_idx)
            complex_file = ligand_output_dir / "docked_ligands" / f"{base_name}_{self.ligand_chain_id}_complex_fix.cif"

            for pose_idx in self.pose_idxs:
                preaffinity_checked += 1
                fname = f"{self.fname}_{ligand_output_dir.stem}_{pose_idx}"
                affinity_file = self.output_dir / "boltz_out" / "predictions" / fname / f"affinity_{fname}.json"
                pre_affinity_file = self.output_dir / "boltz_out" / "predictions" / fname / f"pre_affinity_{fname}.npz"
                if affinity_file.exists() and not self.boltz_override:
                    continue
                self._prepare_structure(complex_file, pose_idx, ligand_idx)
                if not pre_affinity_file.exists():
                    continue
                if not self._validate_record_pre_affinity(
                    pre_affinity_path=pre_affinity_file,
                    record_id=fname,
                    ligand_idx=ligand_idx,
                    pose_idx=pose_idx,
                    ligand_name=str(pdb_file),
                    complex_cif=complex_file,
                ):
                    continue
                record_ids.append(fname)
                self._maybe_log_staging_progress(
                    "pre_affinity generation/validation",
                    preaffinity_checked,
                    total_preaffinity_expected,
                    stage_start,
                )
        self.runtime_metrics["preaffinity_seconds"] = self._log_stage_timing(
            "pre_affinity generation/validation",
            stage_start,
            preaffinity_checked,
        )
        print(
            "[timing] pocket repair inside pre_affinity validation: "
            f"{self._format_seconds(self.runtime_metrics.get('pocket_repair_seconds', 0.0))}"
        )
        print(
            "[timing] pre_affinity artifact validation: "
            f"{self._format_seconds(self.runtime_metrics.get('pre_affinity_validation_seconds', 0.0))}"
        )
        print(
            "[timing] validation JSON writes: "
            f"{self._format_seconds(self.runtime_metrics.get('validation_json_write_seconds', 0.0))}"
        )

        if len(record_ids) == 0:
            raise RuntimeError(
                "No valid poses remain after pre_affinity validation / artifact checks "
                "(scoring-only mode)."
            )

        if self.clean_intermediate_files:
            for ligand_idx, pdb_file in enumerate(self.ligand_files, start=self.ligand_idx_offset):
                for pose_idx in self.pose_idxs:
                    self._cleanup_preaffinity_intermediates(pose_idx, ligand_idx)

        # Update manifest and link constraints
        stage_start = time.perf_counter()
        self._update_manifest(record_ids)
        self._link_constraints(record_ids)
        self.runtime_metrics["boltz_input_staging_seconds"] = self._log_stage_timing(
            "Boltz input manifest/constraint staging",
            stage_start,
            len(record_ids),
        )
        record_ids = self._validate_molecule_records(record_ids)
        if len(record_ids) == 0:
            self._save_pose_failures_csv()
            raise RuntimeError(
                "No valid poses remain after molecule conformer validation "
                "(scoring-only mode)."
            )
        self._update_manifest(record_ids)
        if self.validate_cropper:
            record_ids = self._validate_cropper_records(record_ids)
            if len(record_ids) == 0:
                self._save_pose_failures_csv()
                raise RuntimeError(
                    "No valid poses remain after affinity cropper validation "
                    "(scoring-only mode)."
                )
            self._update_manifest(record_ids)

        # Score poses
        print("Scoring poses with BoltzDock...")
        scoring_start = time.perf_counter()
        self._score_poses_dispatch(record_ids)
        self.runtime_metrics["scoring_seconds"] = self._log_stage_timing(
            "actual GPU affinity inference",
            scoring_start,
            len(record_ids),
        )

        # Extract results
        aggregation_start = time.perf_counter()
        self._extract_results()
        self._write_cropper_status_sidecar()
        self._save_aggregated_results_csv()
        self._save_pose_failures_csv()
        self.runtime_metrics["aggregation_seconds"] = self._log_stage_timing(
            "result extraction/aggregation",
            aggregation_start,
            len(self.results),
        )
        self.runtime_metrics["total_run_seconds"] = self._log_stage_timing("total scoring-only run", run_start)

        # Clean up intermediate files after scoring
        if self.clean_intermediate_files:
            self._cleanup_scoring_intermediates()



def main():
    import argparse

    parser = argparse.ArgumentParser(description="Boltzina: Vina docking + Boltz scoring pipeline")
    parser.add_argument("--receptor", required=True, help="Receptor PDB file")
    parser.add_argument("--ligands", required=True, nargs="+", help="Ligand files (SDF/MOL2/SMI)")
    parser.add_argument("--output_dir", required=True, help="Output directory")
    parser.add_argument("--config", required=True, help="Vina config file")
    parser.add_argument("--work_dir", help="Working directory for Boltz results")
    parser.add_argument("--vina_override", action="store_true", help="Override existing Vina output directory")
    parser.add_argument("--boltz_override", action="store_true", help="Override existing Boltz output directory")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of workers for parallel processing")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for Boltz parallel processing")
    parser.add_argument("--num_boltz_poses", type=int, default=1, help="Number of Boltz poses to score")
    parser.add_argument("--allow-uncropped-fallback", action="store_true", help="Allow affinity cropper failures to score with uncropped tokens and mark outputs")
    parser.add_argument("--no-validate-cropper", dest="validate_cropper", action="store_false", help="Disable cropper dry-run validation")
    parser.set_defaults(validate_cropper=True)
    args = parser.parse_args()

    # Initialize Boltzina
    boltzina = Boltzina(
        receptor_pdb=args.receptor,
        output_dir=args.output_dir,
        config=args.config,
        work_dir=args.work_dir,
        vina_override=args.vina_override,
        boltz_override=args.boltz_override,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        num_boltz_poses=args.num_boltz_poses,
        allow_uncropped_fallback=args.allow_uncropped_fallback,
        validate_cropper=args.validate_cropper,
    )

    # Run the pipeline
    boltzina.run(args.ligands)

    # Save results
    boltzina.save_results_csv()

    # Print summary
    df = boltzina.get_results_dataframe()
    print(f"\nProcessed {len(df)} poses from {df['ligand_idx'].nunique()} ligands")
    print(f"Best affinity score: {df['affinity_pred_value'].max():.4f}")


if __name__ == "__main__":
    main()
