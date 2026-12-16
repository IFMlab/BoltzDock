#!/usr/bin/env python3
"""Production BoltzDock CLI modeled on Boltzina's ``boltzina run``."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import logging
import os
import platform
import shlex
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from config import UniDockConfig
from utils.boltzdock_adapter import (
    BoltzDockScoreConfig,
    score_pose_pdbs_with_boltzdock,
    score_unidock_with_boltzdock,
)
from utils.diffdock_runner import DiffDockConfig, run_diffdock_on_sdfs
from utils.ligand_prep_runner import LigandPrepConfig, run_ligand_prep
from utils.original_boltzina_ligand_runner import (
    PreparedMolsLigandPrepResult,
    prepare_from_prepared_mols,
    read_ligand_entries,
)
from utils.unidock_runner import run_unidock_on_sdfs
from utils.vina_runner import VinaDockConfig, run_vina_on_sdfs


SEARCH_PROFILES = {
    "fast": {"exhaustiveness": 128, "max_step": 20},
    "balance": {"exhaustiveness": 384, "max_step": 40},
    "detail": {"exhaustiveness": 512, "max_step": 40},
}
SCORER_NAME = "Boltz-2 affinity head"
REPO_ROOT = Path(__file__).resolve().parent
VENDORED_BOLTZ_AFFINITY_ROOT = REPO_ROOT / "vendor" / "boltz_affinity_backend"
COMMON_SOLVENT_IONS = {"HOH", "WAT", "NA", "CL", "K", "MG", "CA", "ZN", "MN", "FE", "CU"}

log = logging.getLogger(__name__)


def ensure_active_python_bin_on_path() -> None:
    """Make console tools installed beside the running Python visible to subprocesses."""
    current = os.environ.get("PATH", "")
    entries = [entry for entry in current.split(os.pathsep) if entry]
    prepend: list[str] = []
    for path in (Path(sys.executable).resolve().parent, Path(sys.prefix).resolve() / "bin"):
        path_str = str(path)
        if path.is_dir() and path_str not in entries and path_str not in prepend:
            prepend.append(path_str)
    if prepend:
        os.environ["PATH"] = os.pathsep.join(prepend + entries)


def boltz_optimized_kernels_available() -> bool:
    return (
        importlib.util.find_spec("cuequivariance_torch") is not None
        and importlib.util.find_spec("cuequivariance_ops_torch") is not None
    )


@dataclass
class ResolvedRun:
    ligands: Path
    work_dir: Path
    fresh_target: bool
    output_dir: Path
    fname: str
    receptor_pdb: Path
    receptor_pdbqt: Optional[Path]
    receptor_for_docking: Path
    grid: dict[str, Any]
    vina_config: Path
    ligand_prep: str
    prepared_mols: Optional[Path]
    docking_engine: str
    boltzina_root: Optional[Path]
    boltzina_python: Optional[Path]
    boltz_affinity_kernels: bool
    search_mode: str
    exhaustiveness: int
    max_step: int
    num_poses: int
    score_top_n: int
    pose_aggregation: str
    batch_size_unidock: int
    unidock_run_batch_size: int
    unidock_cpu_workers: int
    num_gpus: int
    gpu_ids: Optional[str]
    unidock_binary: Optional[Path]
    vina_binary: Optional[Path]
    vina_cpu: int
    diffdock_root: Optional[Path]
    diffdock_python: Optional[Path]
    scoring_function: str
    seed: int
    skip_rescoring: bool
    command: str


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="boltzdock")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser(
        "run",
        help="Dock ligands with a selected pose-generation backend and rescore poses with the Boltz-2 affinity head",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    run.add_argument("ligands", help="Input ligands.smi/.txt/.csv/.sdf")
    target = run.add_mutually_exclusive_group(required=False)
    target.add_argument("--work-dir", type=Path, help="Existing Boltz-2 workdir")
    target.add_argument("--sequence", help="Protein sequence string")
    target.add_argument("--sequence-file", type=Path, help="Protein FASTA file")
    target.add_argument("--yaml", dest="yaml_input", type=Path, help="Boltz-compatible target YAML")
    run.add_argument("--output-dir", "-o", default=None, type=Path, help="BoltzDock output directory")

    run.add_argument("--reference-ligand", default=None, help="Reference ligand SMILES for fresh-target prediction")
    run.add_argument("--use-msa-server", action="store_true", help="Pass --use_msa_server to Boltz-2 prediction")
    run.add_argument("--boltz-bin", default=None, help="Boltz executable for fresh-target prediction")
    run.add_argument(
        "--boltz-no-kernels",
        action="store_true",
        help="Pass --no_kernels to boltz predict; useful on systems without cuequivariance_torch.",
    )
    run.add_argument("--recycling-steps", type=int, default=3)
    run.add_argument("--sampling-steps", type=int, default=200)
    run.add_argument("--diffusion-samples", type=int, default=1)

    run.add_argument(
        "--docking-engine",
        choices=["unidock", "vina", "diffdock"],
        default=None,
        help="Pose-generation backend. Scoring remains the Boltz-2 affinity head.",
    )
    run.add_argument("--search-mode", choices=["fast", "balance", "detail"], default=None, help="Uni-Dock search profile")
    run.add_argument("--num-poses", type=int, default=None, help="Number of docking poses generated per ligand")
    run.add_argument("--score-top-n", type=int, default=None, help="Boltz-2 affinity aggregation Top-N; default equals --num-poses")
    run.add_argument(
        "--pose-aggregation",
        choices=["mean", "median", "best_probability", "best_affinity"],
        default=None,
        help=(
            "Ligand-level aggregation across rescored poses. mean/median aggregate all selected poses; "
            "best_probability selects the pose with highest affinity_probability_binary; "
            "best_affinity selects the pose with lowest affinity_pred_value."
        ),
    )
    run.add_argument("--batch-size-unidock", type=int, default=None)
    run.add_argument(
        "--unidock-run-batch-size",
        type=int,
        default=None,
        help=(
            "Maximum ligands passed to one Uni-Dock Python process per GPU. "
            "Lower values reduce RAM pressure by forcing worker processes to exit between batches."
        ),
    )
    run.add_argument(
        "--unidock-cpu-workers",
        type=int,
        default=None,
        help=(
            "CPU worker cap inside unidock_tools topology/postprocessing pools. "
            "Prevents the wrapper from using os.cpu_count() workers per GPU shard."
        ),
    )
    run.add_argument("--num-gpus", type=int, default=None)
    run.add_argument("--gpu-ids", default=None, help="Comma-separated CUDA ids, e.g. 0,1")
    run.add_argument(
        "--unidock-binary",
        default=None,
        help="Path to Uni-Dock executable; its parent directory is prepended to PATH",
    )
    run.add_argument("--vina-binary", type=Path, default=None, help="Path to AutoDock Vina executable")
    run.add_argument("--vina-cpu", type=int, default=None, help="CPU threads per Vina ligand process")
    run.add_argument("--diffdock-root", type=Path, default=None, help="DiffDock repository root for --docking-engine diffdock")
    run.add_argument("--diffdock-python", type=Path, default=None, help="Python executable for the DiffDock environment")
    run.add_argument("--scoring-function", choices=["vina"], default=None)
    run.add_argument("--seed", type=int, default=None)

    run.add_argument(
        "--boltz-affinity-root",
        "--boltzina-root",
        dest="boltzina_root",
        type=Path,
        default=None,
        help="Boltz affinity backend root; default is BOLTZDOCK_BOLTZ_AFFINITY_ROOT or the vendored backend",
    )
    run.add_argument(
        "--boltz-python",
        "--boltzina-python",
        dest="boltzina_python",
        type=Path,
        default=None,
        help="Python executable for Boltz affinity scoring; default is BOLTZDOCK_BOLTZ_PYTHON or the current Python",
    )
    run.add_argument("--batch-size", type=int, default=None)
    run.add_argument("--num-workers", type=int, default=None)
    run.add_argument(
        "--boltz-affinity-kernels",
        action="store_true",
        help=(
            "Enable optimized Boltz-2 affinity kernels during rescoring. "
            "Requires compatible kernel packages in the active environment; independent of --boltz-no-kernels."
        ),
    )
    run.add_argument("--rescoring-progress", choices=["auto", "bar", "plain", "none"], default=None)
    run.add_argument("--progress-interval", type=float, default=None)
    run.add_argument(
        "--validation-report-mode",
        choices=["all", "failures", "none"],
        default=None,
        help="Per-pose validation JSON writing during Boltz-2 rescoring; failures reduces filesystem overhead.",
    )
    run.add_argument(
        "--staging-progress-interval",
        type=int,
        default=None,
        help="Progress log interval for CPU-side pose staging/validation; 0 disables staging progress logs.",
    )
    run.add_argument(
        "--rescoring-validation",
        choices=["preaffinity", "full"],
        default=None,
        help=(
            "Boltz-2 rescoring validation level. preaffinity validates generated pre_affinity artifacts "
            "and uses the normal inference cropper path; full also runs a separate pre-inference "
            "cropper validation pass for diagnostics."
        ),
    )
    run.add_argument(
        "--affinity-diagnostics",
        action="store_true",
        help="Enable detailed Boltz-2 affinity runtime diagnostics and first-batch CUDA synchronization logs.",
    )
    run.add_argument(
        "--affinity-recycling-steps",
        type=int,
        default=None,
        help="Boltz-2 affinity-head recycling/cycle count used during pose rescoring.",
    )
    run.add_argument(
        "--affinity-sampling-steps",
        type=int,
        default=None,
        help="Boltz-2 affinity-head sampling steps used during pose rescoring.",
    )
    run.add_argument(
        "--affinity-diffusion-samples",
        type=int,
        default=None,
        help="Boltz-2 affinity-head diffusion samples used during pose rescoring.",
    )
    run.add_argument("--keep-intermediate-files", action="store_true")
    run.add_argument("--boltz-override", action="store_true")
    run.add_argument(
        "--skip-rescoring",
        dest="skip_rescoring",
        action="store_true",
        default=None,
        help="Run Uni-Dock only and stop after writing docking/results/unidock_results.csv.",
    )
    run.add_argument(
        "--no-skip-rescoring",
        dest="skip_rescoring",
        action="store_false",
        help="Override skip_rescoring=true from --config and run Boltz-2 affinity rescoring.",
    )
    run.add_argument("--setup-only", action="store_true")
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--force", action="store_true")

    run.add_argument("--fname", default=None)
    run.add_argument("--config", type=Path, default=None, help="Existing target config.json")
    run.add_argument("--receptor-pdb", type=Path, default=None)
    run.add_argument("--receptor-pdbqt", type=Path, default=None)
    run.add_argument(
        "--grid-config",
        "--docking-config",
        "--vina-config",
        dest="vina_config",
        type=Path,
        default=None,
        help=(
            "Docking grid config containing center_x/y/z and size_x/y/z. "
            "--docking-config and --vina-config are accepted as legacy aliases."
        ),
    )
    run.add_argument(
        "--grid-source",
        choices=["auto", "grid-config", "docking-config", "vina-config", "cif", "manual"],
        default="auto",
    )
    run.add_argument("--grid-center", default=None, help='Docking center as "x,y,z"')
    run.add_argument("--grid-size", default=None, help='Docking box size as FLOAT or "x,y,z"')
    run.add_argument("--center-x", type=float, default=None)
    run.add_argument("--center-y", type=float, default=None)
    run.add_argument("--center-z", type=float, default=None)
    run.add_argument("--size-x", type=float, default=None)
    run.add_argument("--size-y", type=float, default=None)
    run.add_argument("--size-z", type=float, default=None)

    run.add_argument(
        "--ligand-prep",
        choices=["original-boltzina", "rdkit-preserve"],
        default=None,
    )
    run.add_argument("--prepared-mols", type=Path, default=None)
    run.add_argument("--allow-ligand-prep-fallback", action="store_true")
    run.add_argument("--ligand-start", type=int, default=0)
    run.add_argument("--ligand-end", type=int, default=-1)
    run.add_argument("--chunk-id", default=None)
    run.set_defaults(func=run_command)

    prepare = subparsers.add_parser(
        "prepare",
        help="Prepare ligands for BoltzDock",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    prepare.add_argument("ligands", help="Input ligands.smi/.txt/.csv")
    prepare.add_argument("--output-dir", "-o", required=True, type=Path)
    prepare.add_argument(
        "--ligand-prep",
        choices=["original-boltzina", "rdkit-preserve"],
        default="original-boltzina",
    )
    prepare.add_argument("--prepared-mols", type=Path, default=None)
    prepare.add_argument("--ligand-start", type=int, default=0)
    prepare.add_argument("--ligand-end", type=int, default=-1)
    prepare.add_argument("--force", action="store_true")
    prepare.set_defaults(func=prepare_command)

    grid = subparsers.add_parser(
        "grid",
        help="Compute or inspect the docking grid",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    grid.add_argument("--work-dir", required=True, type=Path, help="Existing Boltz-2 workdir")
    grid.add_argument("--fname", default=None)
    grid.add_argument("--output-dir", "-o", required=True, type=Path)
    grid.add_argument(
        "--grid-config",
        "--docking-config",
        "--vina-config",
        dest="vina_config",
        type=Path,
        default=None,
        help="Existing docking grid config; --docking-config and --vina-config are accepted as legacy aliases.",
    )
    grid.add_argument("--grid-center", default=None)
    grid.add_argument("--grid-size", default="20")
    grid.set_defaults(func=grid_command)

    config_cmd = subparsers.add_parser(
        "config",
        help="Write a target config.json for reusable BoltzDock runs",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    config_cmd.add_argument("--output", "-o", required=True, type=Path, help="Config JSON path to write")
    config_cmd.add_argument("--work-dir", type=Path, default=None, help="Existing Boltz-2 workdir for fname/receptor inference")
    config_cmd.add_argument("--sequence", default=None, help="Protein sequence string (fresh-target). Multi-chain: colon-separated.")
    config_cmd.add_argument("--sequence-file", type=Path, default=None, help="Protein FASTA file (fresh-target)")
    config_cmd.add_argument("--yaml", dest="yaml_input", type=Path, default=None, help="Boltz-compatible target YAML (fresh-target)")
    config_cmd.add_argument("--fname", default=None, help="Target record name")
    config_cmd.add_argument(
        "--grid-config",
        "--docking-config",
        "--vina-config",
        dest="vina_config",
        type=Path,
        default=None,
        help="Existing docking grid config; --docking-config and --vina-config are accepted as legacy aliases.",
    )
    config_cmd.add_argument("--receptor-pdb", type=Path, default=None, help="Receptor PDB path")
    config_cmd.add_argument("--receptor-pdbqt", type=Path, default=None, help="Receptor PDBQT path")
    config_cmd.add_argument("--prepared-mols-file", type=Path, default=None, help="Optional prepared_mols.pkl path")
    config_cmd.add_argument("--output-dir", type=Path, default=None, help="Default BoltzDock run output directory")
    config_cmd.add_argument("--docking-engine", choices=["unidock", "vina", "diffdock"], default=None)
    config_cmd.add_argument("--search-mode", choices=["fast", "balance", "detail"], default=None)
    config_cmd.add_argument("--num-poses", type=int, default=None)
    config_cmd.add_argument("--score-top-n", type=int, default=None)
    config_cmd.add_argument(
        "--pose-aggregation",
        choices=["mean", "median", "best_probability", "best_affinity"],
        default=None,
    )
    config_cmd.add_argument("--num-gpus", type=int, default=None)
    config_cmd.add_argument("--gpu-ids", default=None)
    config_cmd.add_argument("--batch-size", type=int, default=None)
    config_cmd.add_argument("--num-workers", type=int, default=None)
    config_cmd.add_argument("--batch-size-unidock", type=int, default=None)
    config_cmd.add_argument("--unidock-run-batch-size", type=int, default=None)
    config_cmd.add_argument("--unidock-cpu-workers", type=int, default=None)
    config_cmd.add_argument("--ligand-prep", choices=["original-boltzina", "rdkit-preserve"], default=None)
    config_cmd.add_argument("--skip-rescoring", action="store_true", default=None)
    config_cmd.set_defaults(func=config_command)

    setup = subparsers.add_parser(
        "setup",
        help="Check BoltzDock external tools",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    setup.add_argument("--output-dir", "-o", default=Path("boltzdock_setup"), type=Path)
    setup.add_argument("--all", action="store_true", help="Install/check default BoltzDock workflow requirements, then write setup reports")
    setup.add_argument("--download-models", action="store_true", help="Download Boltz-1/Boltz-2 model weights into the Boltz cache")
    setup.add_argument("--install-unidock", action="store_true", help="Install/check the Uni-Dock executable with conda-forge")
    setup.add_argument("--install-vina", action="store_true", help="Install/check AutoDock Vina with conda-forge")
    setup.add_argument("--install-maxit", action="store_true", help="Download/build RCSB MAXIT under --maxit-dir")
    setup.add_argument("--install-openbabel", action="store_true", help="Install/check Open Babel obabel with conda-forge")
    setup.add_argument("--install-meeko", action="store_true", help="Install/check Meeko receptor preparation tools with conda-forge")
    setup.add_argument("--install-diffdock", action="store_true", help="Check a DiffDock checkout and Python executable")
    setup.add_argument("--cache", type=Path, default=None, help="Boltz model cache; default is BOLTZ_CACHE or ~/.boltz")
    setup.add_argument("--maxit-dir", type=Path, default=None, help="MAXIT install parent; default is ~/.boltzdock/tools")
    setup.add_argument("--dry-run", action="store_true", help="Print setup actions without downloading/building")
    setup.set_defaults(func=setup_command)
    return parser


def run_command(args: argparse.Namespace) -> int:
    target_config = load_target_config(args.config)
    apply_target_config_defaults(args, target_config)
    apply_run_defaults(args)
    validate_target_and_output_args(args)

    if args.dry_run and args.work_dir is None:
        return fresh_target_dry_run(args)

    preliminary_output_dir = args.output_dir.expanduser().resolve()
    preliminary_output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(preliminary_output_dir / "run.log")
    if args.force:
        purge_generated_outputs(preliminary_output_dir)
    resolved = resolve_run(args)
    write_command_file(resolved.output_dir / "command.sh", resolved.command)
    write_resolved_config(resolved)
    link_boltz_work(resolved)
    write_receptor_outputs(resolved)
    write_grid_outputs(resolved)
    write_run_config(resolved)
    write_staging_config(resolved, args)

    print_summary(resolved)
    if args.dry_run:
        log.info("Dry run complete. No ligand preparation, docking, or scoring launched.")
        return 0

    prep_result = prepare_ligands(resolved, args)
    write_run_config(resolved, prep_result=prep_result)
    if args.setup_only:
        log.info("Setup-only complete. No Uni-Dock docking or Boltz-2 affinity scoring launched.")
        return 0

    score_cfg = None
    if not args.skip_rescoring:
        if resolved.boltzina_root is None:
            raise RuntimeError("Boltz affinity backend was not resolved")
        score_cfg = BoltzDockScoreConfig(
            work_dir=resolved.work_dir,
            receptor_pdb=resolved.receptor_pdb,
            fname=resolved.fname,
            vina_config=resolved.vina_config,
            prepared_mols_file=prep_result.prepared_mols_file,
            boltzina_root=resolved.boltzina_root,
            boltzina_python=resolved.boltzina_python or Path(sys.executable),
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            num_gpus=resolved.num_gpus,
            gpu_ids=resolved.gpu_ids,
            score_top_n=resolved.score_top_n,
            pose_aggregation=resolved.pose_aggregation,
            ligand_chain_id=resolve_ligand_chain_id(resolved.receptor_pdb),
            keep_intermediate_files=args.keep_intermediate_files,
            boltz_override=args.boltz_override,
            rescoring_progress=args.rescoring_progress,
            progress_interval=args.progress_interval,
            validation_report_mode=args.validation_report_mode,
            staging_progress_interval=args.staging_progress_interval,
            validate_cropper=args.rescoring_validation == "full",
            affinity_diagnostics=args.affinity_diagnostics,
            affinity_recycling_steps=args.affinity_recycling_steps,
            affinity_sampling_steps=args.affinity_sampling_steps,
            affinity_diffusion_samples=args.affinity_diffusion_samples,
            use_kernels=args.boltz_affinity_kernels,
            force=args.force,
        )
    if resolved.docking_engine == "unidock":
        unidock_cfg = UniDockConfig(
            center_x=float(resolved.grid["center_x"]),
            center_y=float(resolved.grid["center_y"]),
            center_z=float(resolved.grid["center_z"]),
            size_x=float(resolved.grid["size_x"]),
            size_y=float(resolved.grid["size_y"]),
            size_z=float(resolved.grid["size_z"]),
            scoring_function=resolved.scoring_function,
            search_mode=resolved.search_mode,
            exhaustiveness=resolved.exhaustiveness,
            max_step=resolved.max_step,
            num_modes=resolved.num_poses,
            batch_size=resolved.batch_size_unidock,
            run_batch_size=resolved.unidock_run_batch_size,
            cpu_workers=resolved.unidock_cpu_workers,
            num_gpus=resolved.num_gpus,
            seed=resolved.seed,
        )
        setattr(unidock_cfg, "gpu_ids", resolved.gpu_ids)
        log.info("Uni-Dock search_mode: %s", unidock_cfg.search_mode)
        log.info("Uni-Dock exhaustiveness: %s", unidock_cfg.exhaustiveness)
        log.info("Uni-Dock max_step: %s", unidock_cfg.max_step)
        raw_results = run_unidock_on_sdfs(
            sdf_paths=prep_result.sdf_paths,
            receptor=resolved.receptor_for_docking,
            cfg=unidock_cfg,
            workdir=resolved.output_dir / "docking" / "workdir",
            save_dir=resolved.output_dir / "docking" / "results",
        )
        if raw_results.empty:
            raise RuntimeError(
                "Uni-Dock produced 0 valid docking rows. Check docking logs, receptor preparation, "
                "and the Uni-Dock Python wrapper API before rerunning."
            )
        raw_results.to_csv(resolved.output_dir / "docking" / "results" / "unidock_results.csv", index=False)
        write_run_config(resolved, prep_result=prep_result)
        if args.skip_rescoring:
            summary = (
                f"ligands_docked = {len(raw_results)}\n"
                "scorer = none\n"
                "scoring_backend = skipped\n"
                f"ligand_prep = {resolved.ligand_prep}\n"
                f"docking_engine = {resolved.docking_engine}\n"
                f"search_mode = {resolved.search_mode}\n"
                f"num_poses = {resolved.num_poses}\n"
                f"unidock_results = {resolved.output_dir / 'docking' / 'results' / 'unidock_results.csv'}\n"
            )
            (resolved.output_dir / "summary_metrics.txt").write_text(summary)
            log.info(
                "Skipping Boltz-2 affinity rescoring. Uni-Dock results written: %s",
                resolved.output_dir / "docking" / "results" / "unidock_results.csv",
            )
            return 0
        assert score_cfg is not None
        dataset = score_unidock_with_boltzdock(
            save_dir=resolved.output_dir / "docking" / "results",
            output_dir=resolved.output_dir / "boltzdock",
            cfg=score_cfg,
            unidock_num_gpus=resolved.num_gpus,
        )
    elif resolved.docking_engine == "vina":
        vina_cfg = VinaDockConfig(
            center_x=float(resolved.grid["center_x"]),
            center_y=float(resolved.grid["center_y"]),
            center_z=float(resolved.grid["center_z"]),
            size_x=float(resolved.grid["size_x"]),
            size_y=float(resolved.grid["size_y"]),
            size_z=float(resolved.grid["size_z"]),
            vina_config=resolved.vina_config,
            receptor_pdb=resolved.receptor_pdb,
            receptor_pdbqt=resolved.receptor_pdbqt,
            work_dir=resolved.work_dir,
            fname=resolved.fname,
            vina_binary=resolved.vina_binary,
            vina_cpu=resolved.vina_cpu,
            num_modes=resolved.num_poses,
            seed=resolved.seed,
            num_workers=args.num_workers,
            force=args.force,
        )
        pose_pdb_dir = resolved.output_dir / "boltzdock" / "pose_pdbs"
        pose_map = run_vina_on_sdfs(
            sdf_paths=prep_result.sdf_paths,
            cfg=vina_cfg,
            workdir=resolved.output_dir / "docking" / "workdir",
            results_dir=resolved.output_dir / "docking" / "results",
            pose_pdb_dir=pose_pdb_dir,
        )
        copy_generated_receptor_pdbqt(resolved)
        write_run_config(resolved, prep_result=prep_result)
        dataset = score_pose_pdbs_with_boltzdock(
            pose_map=pose_map,
            output_dir=resolved.output_dir / "boltzdock",
            cfg=score_cfg,
            pose_pdb_dir=pose_pdb_dir,
        )
    elif resolved.docking_engine == "diffdock":
        if resolved.diffdock_root is None:
            raise RuntimeError("DiffDock root was not resolved")
        diffdock_cfg = DiffDockConfig(
            receptor_pdb=resolved.receptor_pdb,
            diffdock_root=resolved.diffdock_root,
            diffdock_python=resolved.diffdock_python,
            num_poses=resolved.num_poses,
            seed=resolved.seed,
            force=args.force,
        )
        pose_pdb_dir = resolved.output_dir / "boltzdock" / "pose_pdbs"
        pose_map = run_diffdock_on_sdfs(
            sdf_paths=prep_result.sdf_paths,
            cfg=diffdock_cfg,
            workdir=resolved.output_dir / "docking" / "workdir",
            results_dir=resolved.output_dir / "docking" / "results",
            pose_pdb_dir=pose_pdb_dir,
        )
        write_run_config(resolved, prep_result=prep_result)
        dataset = score_pose_pdbs_with_boltzdock(
            pose_map=pose_map,
            output_dir=resolved.output_dir / "boltzdock",
            cfg=score_cfg,
            pose_pdb_dir=pose_pdb_dir,
        )
    else:
        raise RuntimeError(f"Unsupported docking engine: {resolved.docking_engine}")
    dataset_csv = resolved.output_dir / "dataset.csv"
    dataset.to_csv(dataset_csv, index=False)
    (resolved.output_dir / "summary_metrics.txt").write_text(
        f"ligands_scored = {len(dataset)}\n"
        f"scorer = {SCORER_NAME}\n"
        f"scoring_backend = current boltz affinity implementation\n"
        f"ligand_prep = {resolved.ligand_prep}\n"
        f"docking_engine = {resolved.docking_engine}\n"
        f"search_mode = {resolved.search_mode}\n"
        f"num_poses = {resolved.num_poses}\n"
        f"score_top_n = {resolved.score_top_n}\n"
        f"pose_aggregation = {resolved.pose_aggregation}\n"
    )
    log.info("BoltzDock complete: %s", dataset_csv)
    return 0


def fresh_target_dry_run(args: argparse.Namespace) -> int:
    ligands = args.ligands.expanduser().resolve() if isinstance(args.ligands, Path) else Path(args.ligands).expanduser().resolve()
    if not ligands.is_file():
        raise RuntimeError(f"ligands file missing: {ligands}")
    target_config = load_target_config(args.config)
    apply_target_config_defaults(args, target_config)
    apply_run_defaults(args)
    validate_target_and_output_args(args)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(output_dir / "run.log")
    write_command_file(output_dir / "command.sh", shlex.join(["boltzdock", *sys.argv[1:]]))

    fresh_dir = output_dir / "fresh_target"
    yaml_path = prepare_fresh_target_yaml(args, fresh_dir)
    boltz_out = output_dir / "boltz_prediction"
    boltz_cmd = build_boltz_predict_command(args, yaml_path, boltz_out)
    (output_dir / "boltz_predict_command.sh").write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n" + shlex.join(boltz_cmd) + "\n"
    )

    score_top_n = args.score_top_n if args.score_top_n is not None else args.num_poses
    ligand_prep = args.ligand_prep or ("original-boltzina" if args.prepared_mols else "rdkit-preserve")
    planned_fname = args.fname or yaml_path.stem
    planned = {
        "dry_run": True,
        "fresh_target": True,
        "ligands": str(ligands),
        "output_dir": str(output_dir),
        "fresh_target_yaml": str(yaml_path),
        "planned_boltz_output": str(boltz_out),
        "planned_boltz_predict_command": boltz_cmd,
        "planned_work_dir": str(boltz_out / f"boltz_results_{planned_fname}"),
        "fname": planned_fname,
        "docking_engine": args.docking_engine,
        "search_mode": args.search_mode,
        "num_poses": args.num_poses,
        "score_top_n": score_top_n,
        "pose_aggregation": args.pose_aggregation,
        "ligand_prep": ligand_prep,
    }
    (output_dir / "resolved_config.json").write_text(json.dumps(planned, indent=2) + "\n")
    log.info("Fresh-target dry run complete. Boltz prediction, ligand prep, docking, and scoring were not launched.")
    log.info("Planned Boltz command: %s", shlex.join(boltz_cmd))
    log.info("Resolved config: %s", output_dir / "resolved_config.json")
    return 0


def resolve_run(args: argparse.Namespace) -> ResolvedRun:
    ligands = args.ligands.expanduser().resolve() if isinstance(args.ligands, Path) else Path(args.ligands).expanduser().resolve()
    if not ligands.is_file():
        raise RuntimeError(f"ligands file missing: {ligands}")
    target_config = load_target_config(args.config)
    apply_target_config_defaults(args, target_config)
    apply_run_defaults(args)
    validate_target_and_output_args(args)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    fresh_target = args.work_dir is None
    work_dir = resolve_fresh_work_dir(args, output_dir) if fresh_target else args.work_dir.expanduser().resolve()
    if not (work_dir / "processed" / "manifest.json").is_file():
        raise RuntimeError(f"Boltz work_dir manifest missing: {work_dir / 'processed' / 'manifest.json'}")
    if args.skip_rescoring and args.docking_engine != "unidock":
        raise RuntimeError("--skip-rescoring is currently supported only with --docking-engine unidock")

    fname = resolve_fname(work_dir, args.fname)
    receptor_pdb = resolve_receptor_pdb(work_dir, fname, args.receptor_pdb)
    grid, vina_config = resolve_grid(args, work_dir, fname, output_dir, ligands, fresh_target=fresh_target)
    receptor_pdbqt = resolve_receptor_pdbqt(args, output_dir, ligands, fname, fresh_target=fresh_target)
    if args.docking_engine == "unidock" and receptor_pdbqt is None and not args.dry_run:
        receptor_pdbqt = prepare_receptor_pdbqt_for_unidock(
            output_dir=output_dir,
            work_dir=work_dir,
            fname=fname,
            receptor_pdb=receptor_pdb,
            vina_config=vina_config,
            grid=grid,
        )
    elif args.docking_engine == "vina" and receptor_pdbqt is None and not args.dry_run:
        receptor_pdbqt = prepare_receptor_pdbqt_for_vina(
            output_dir=output_dir,
            work_dir=work_dir,
            fname=fname,
            receptor_pdb=receptor_pdb,
            vina_config=vina_config,
            grid=grid,
        )
    receptor_for_docking = receptor_pdb if args.docking_engine == "diffdock" else (receptor_pdbqt or receptor_pdb)
    ligand_prep, prepared_mols = resolve_ligand_prep(args, ligands)
    score_top_n = args.score_top_n if args.score_top_n is not None else args.num_poses
    if score_top_n < 1 or args.num_poses < 1:
        raise RuntimeError("--num-poses and --score-top-n must be positive")
    if score_top_n > args.num_poses:
        raise RuntimeError("--score-top-n must be <= --num-poses")
    if args.affinity_recycling_steps < 1 or args.affinity_sampling_steps < 1 or args.affinity_diffusion_samples < 1:
        raise RuntimeError("--affinity-recycling-steps, --affinity-sampling-steps, and --affinity-diffusion-samples must be positive")
    if args.vina_cpu < 1:
        raise RuntimeError("--vina-cpu must be >= 1")
    if args.batch_size_unidock < 1:
        raise RuntimeError("--batch-size-unidock must be >= 1")
    if args.unidock_run_batch_size < 1:
        raise RuntimeError("--unidock-run-batch-size must be >= 1")
    if args.unidock_cpu_workers < 1:
        raise RuntimeError("--unidock-cpu-workers must be >= 1")
    profile = SEARCH_PROFILES[args.search_mode]
    validate_gpu_ids(args.num_gpus, args.gpu_ids)
    unidock_binary = resolve_unidock_binary(args.unidock_binary) if args.docking_engine == "unidock" else None
    vina_binary = args.vina_binary.expanduser().resolve() if args.vina_binary else None
    diffdock_root = resolve_diffdock_root(args.diffdock_root) if args.docking_engine == "diffdock" else None
    diffdock_python = args.diffdock_python.expanduser().resolve() if args.diffdock_python else None
    if args.skip_rescoring:
        boltz_affinity_root = None
        boltz_python = None
    else:
        boltz_affinity_root = resolve_boltz_affinity_root(args.boltzina_root)
        boltz_python = resolve_boltz_python(args.boltzina_python)
        validate_boltz_affinity_backend(boltz_affinity_root, boltz_python)

    return ResolvedRun(
        ligands=ligands,
        work_dir=work_dir,
        fresh_target=fresh_target,
        output_dir=output_dir,
        fname=fname,
        receptor_pdb=receptor_pdb,
        receptor_pdbqt=receptor_pdbqt,
        receptor_for_docking=receptor_for_docking,
        grid=grid,
        vina_config=vina_config,
        ligand_prep=ligand_prep,
        prepared_mols=prepared_mols,
        docking_engine=args.docking_engine,
        boltzina_root=boltz_affinity_root,
        boltzina_python=boltz_python,
        boltz_affinity_kernels=args.boltz_affinity_kernels,
        search_mode=args.search_mode,
        exhaustiveness=profile["exhaustiveness"],
        max_step=profile["max_step"],
        num_poses=args.num_poses,
        score_top_n=score_top_n,
        pose_aggregation=args.pose_aggregation,
        batch_size_unidock=args.batch_size_unidock,
        unidock_run_batch_size=args.unidock_run_batch_size,
        unidock_cpu_workers=args.unidock_cpu_workers,
        num_gpus=args.num_gpus,
        gpu_ids=args.gpu_ids,
        unidock_binary=unidock_binary,
        vina_binary=vina_binary,
        vina_cpu=args.vina_cpu,
        diffdock_root=diffdock_root,
        diffdock_python=diffdock_python,
        scoring_function=args.scoring_function,
        seed=args.seed,
        skip_rescoring=args.skip_rescoring,
        command=shlex.join(["boltzdock", *sys.argv[1:]]),
    )


def load_target_config(path: Optional[Path]) -> dict[str, Any]:
    if path is None:
        return {}
    cfg_path = path.expanduser().resolve()
    if not cfg_path.is_file():
        raise RuntimeError(f"config.json missing: {cfg_path}")
    return json.loads(cfg_path.read_text())


RUN_DEFAULTS: dict[str, Any] = {
    "docking_engine": "unidock",
    "search_mode": "detail",
    "num_poses": 1,
    "pose_aggregation": "mean",
    "batch_size_unidock": 10000,
    "unidock_run_batch_size": 5000,
    "unidock_cpu_workers": 4,
    "num_gpus": 1,
    "vina_cpu": 1,
    "scoring_function": "vina",
    "seed": 181129,
    "batch_size": 1,
    "num_workers": 20,
    "rescoring_progress": "auto",
    "progress_interval": 10.0,
    "validation_report_mode": "failures",
    "staging_progress_interval": 500,
    "rescoring_validation": "full",
    "affinity_recycling_steps": 1,
    "affinity_sampling_steps": 200,
    "affinity_diffusion_samples": 1,
    "skip_rescoring": False,
}

CONFIG_PATH_DEFAULTS = {
    "work_dir": "work_dir",
    "yaml_input": "yaml",
    "sequence_file": "sequence_file",
    "output_dir": "output_dir",
    "receptor_pdb": "receptor_pdb",
    "receptor_pdbqt": "receptor_pdbqt",
    "prepared_mols": "prepared_mols_file",
    "vina_config": "grid_config",
    "unidock_binary": "unidock_binary",
    "vina_binary": "vina_binary",
    "diffdock_root": "diffdock_root",
    "diffdock_python": "diffdock_python",
    "boltzina_root": "boltz_affinity_root",
    "boltzina_python": "boltz_python",
}

CONFIG_VALUE_DEFAULTS = {
    "fname": "fname",
    "sequence": "sequence",
    "docking_engine": "docking_engine",
    "search_mode": "search_mode",
    "num_poses": "num_poses",
    "score_top_n": "score_top_n",
    "pose_aggregation": "pose_aggregation",
    "batch_size_unidock": "batch_size_unidock",
    "unidock_run_batch_size": "unidock_run_batch_size",
    "unidock_cpu_workers": "unidock_cpu_workers",
    "num_gpus": "num_gpus",
    "gpu_ids": "gpu_ids",
    "vina_cpu": "vina_cpu",
    "scoring_function": "scoring_function",
    "seed": "seed",
    "batch_size": "batch_size",
    "num_workers": "num_workers",
    "rescoring_progress": "rescoring_progress",
    "progress_interval": "progress_interval",
    "validation_report_mode": "validation_report_mode",
    "staging_progress_interval": "staging_progress_interval",
    "rescoring_validation": "rescoring_validation",
    "affinity_recycling_steps": "affinity_recycling_steps",
    "affinity_sampling_steps": "affinity_sampling_steps",
    "affinity_diffusion_samples": "affinity_diffusion_samples",
    "ligand_prep": "ligand_prep",
    "skip_rescoring": "skip_rescoring",
}


def apply_target_config_defaults(args: argparse.Namespace, cfg: dict[str, Any]) -> None:
    if not cfg:
        return

    cli_target_supplied = any(
        getattr(args, attr, None) is not None
        for attr in ("work_dir", "sequence", "sequence_file", "yaml_input")
    )
    target_attrs = {"work_dir", "sequence", "sequence_file", "yaml_input"}

    for attr, key in CONFIG_PATH_DEFAULTS.items():
        if attr in target_attrs and cli_target_supplied:
            continue
        if getattr(args, attr, None) is None and cfg.get(key):
            setattr(args, attr, Path(cfg[key]))

    if args.vina_config is None and cfg.get("docking_config"):
        args.vina_config = Path(cfg["docking_config"])
    if args.vina_config is None and cfg.get("vina_config"):
        args.vina_config = Path(cfg["vina_config"])

    for attr, key in CONFIG_VALUE_DEFAULTS.items():
        if attr in target_attrs and cli_target_supplied:
            continue
        if getattr(args, attr, None) is None and key in cfg and cfg[key] not in (None, ""):
            setattr(args, attr, cfg[key])


def apply_run_defaults(args: argparse.Namespace) -> None:
    for attr, default in RUN_DEFAULTS.items():
        if getattr(args, attr, None) is None:
            setattr(args, attr, default)
    if args.ligand_prep is None and args.prepared_mols is None:
        args.ligand_prep = "rdkit-preserve"


def validate_target_and_output_args(args: argparse.Namespace) -> None:
    if args.output_dir is None:
        raise RuntimeError("--output-dir is required unless supplied by --config")
    target_count = sum(
        value is not None
        for value in (args.work_dir, args.sequence, args.sequence_file, args.yaml_input)
    )
    if target_count != 1:
        raise RuntimeError("exactly one target input is required: --work-dir, --sequence, --sequence-file, or --yaml; it may be supplied by --config")


def resolve_fname(work_dir: Path, supplied: Optional[str]) -> str:
    manifest_path = work_dir / "processed" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    records = manifest.get("records", [])
    record_ids = [str(record.get("id")) for record in records if record.get("id")]
    if supplied:
        if record_ids and supplied not in record_ids:
            raise RuntimeError(f"--fname {supplied!r} not found in manifest record ids: {record_ids}")
        return supplied
    if len(record_ids) == 1:
        return record_ids[0]
    raise RuntimeError(f"Manifest has {len(record_ids)} records; pass --fname explicitly")


# BoltzDock-generated artifacts under --output-dir. Removed by --force so a
# rerun into an existing output dir cannot inherit stale docked SDFs / pose PDBs
# / prepared_mols from a previous (differently-sized) run. Only these exact
# names directly under output_dir are touched; user inputs and run.log are kept.
GENERATED_OUTPUT_SUBDIRS = (
    "boltz_prediction",
    "fresh_target",
    "docking",
    "boltzdock",
    "ligands",
    "receptor",
)
GENERATED_OUTPUT_FILES = (
    "dataset.csv",
    "summary_metrics.txt",
    "grid_config.txt",
    "vina_config.txt",
    "resolved_config.json",
    "run_config.json",
    "staging_config.json",
    "boltz_predict_command.sh",
    "pose_map.csv",
)


def purge_generated_outputs(output_dir: Path) -> None:
    """Remove BoltzDock-generated subdirs/files under ``output_dir`` (for --force).

    Prevents stale artifacts (e.g. docked SDFs or pose PDBs from a previous run
    with a different ligand set) from contaminating a fresh run. Scoped to the
    known generated names directly under ``output_dir``; nothing outside it and
    no unrecognized user files are touched.
    """
    removed: list[str] = []
    for name in GENERATED_OUTPUT_SUBDIRS:
        path = output_dir / name
        if path.is_dir():
            shutil.rmtree(path)
            removed.append(name + "/")
    for name in GENERATED_OUTPUT_FILES:
        path = output_dir / name
        if path.is_file():
            path.unlink()
            removed.append(name)
    if removed:
        log.info("--force: removed stale generated outputs under %s: %s", output_dir, ", ".join(removed))


def resolve_fresh_work_dir(args: argparse.Namespace, output_dir: Path) -> Path:
    fresh_dir = output_dir / "fresh_target"
    yaml_path = prepare_fresh_target_yaml(args, fresh_dir)
    boltz_out = output_dir / "boltz_prediction"
    if boltz_out.exists() and any(boltz_out.iterdir()):
        if not args.force:
            raise RuntimeError(f"Fresh-target Boltz output exists; pass --force to replace it: {boltz_out}")
        shutil.rmtree(boltz_out)
    boltz_out.mkdir(parents=True, exist_ok=True)
    cmd = build_boltz_predict_command(args, yaml_path, boltz_out)
    (output_dir / "boltz_predict_command.sh").write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + shlex.join(cmd) + "\n")
    subprocess.run(cmd, check=True)

    candidates = sorted(boltz_out.glob("boltz_results*")) + [boltz_out]
    valid = [p for p in candidates if (p / "processed" / "manifest.json").is_file()]
    if not valid:
        raise RuntimeError(f"Boltz prediction finished but no valid boltz_results workdir was found under {boltz_out}")
    if len(valid) > 1 and args.fname is None:
        raise RuntimeError(f"Multiple Boltz workdirs found; pass --fname or clean output: {[str(p) for p in valid]}")
    return valid[0].resolve()


def build_boltz_predict_command(args: argparse.Namespace, yaml_path: Path, boltz_out: Path) -> list[str]:
    boltz_exe = resolve_boltz_executable(args.boltz_bin)
    cmd = [boltz_exe, "predict", str(yaml_path), "--out_dir", str(boltz_out)]
    if args.use_msa_server:
        cmd.append("--use_msa_server")
    if args.boltz_no_kernels:
        cmd.append("--no_kernels")
    elif not boltz_optimized_kernels_available():
        log.warning(
            "Boltz optimized kernel packages are missing; passing --no_kernels to boltz predict. "
            "Install cuequivariance_torch/cuequivariance_ops_torch for the optimized path."
        )
        cmd.append("--no_kernels")
    cmd.extend(
        [
            "--recycling_steps",
            str(args.recycling_steps),
            "--sampling_steps",
            str(args.sampling_steps),
            "--diffusion_samples",
            str(args.diffusion_samples),
        ]
    )
    return cmd


def resolve_boltz_executable(supplied: Optional[Path]) -> str:
    candidates: list[Path] = []
    if supplied:
        candidates.append(supplied.expanduser())
    env_boltz = os.environ.get("BOLTZDOCK_BOLTZ_BINARY") or os.environ.get("BOLTZ_BINARY")
    if env_boltz:
        candidates.append(Path(env_boltz).expanduser())
    found = shutil.which("boltz")
    if found:
        candidates.append(Path(found))
    boltz_python = resolve_optional_boltz_python()
    if boltz_python:
        candidates.append(boltz_python.parent / "boltz")
    for candidate in candidates:
        executable = candidate.expanduser()
        if not executable.is_absolute():
            executable = executable.absolute()
        if executable.is_file() and os.access(executable, os.X_OK):
            return str(executable)
    checked = ", ".join(str(path) for path in candidates)
    raise RuntimeError(
        "Fresh-target mode requires a Boltz executable. Install boltz on PATH, "
        "set BOLTZDOCK_BOLTZ_BINARY, or pass --boltz-bin PATH. "
        f"Checked: {checked}"
    )


def prepare_fresh_target_yaml(args: argparse.Namespace, fresh_dir: Path) -> Path:
    fresh_dir.mkdir(parents=True, exist_ok=True)
    if args.yaml_input:
        src = args.yaml_input.expanduser().resolve()
        if not src.is_file():
            raise RuntimeError(f"--yaml missing: {src}")
        dst = fresh_dir / src.name
        if dst != src:
            shutil.copy2(src, dst)
        return dst

    if args.sequence_file:
        sequences = parse_fasta(args.sequence_file.expanduser().resolve())
    elif args.sequence:
        # Multi-chain proteins are supplied as colon-separated sequences
        # ("CHAIN_A_SEQ:CHAIN_B_SEQ"); each part becomes its own protein chain.
        parts = [part.strip() for part in args.sequence.split(":") if part.strip()]
        if not parts:
            raise RuntimeError("--sequence is empty")
        sequences = [(boltz_chain_id(index), part) for index, part in enumerate(parts)]
    else:
        raise RuntimeError("Fresh-target mode requires --sequence, --sequence-file, or --yaml")

    reference_ligand = args.reference_ligand or read_first_ligand_smiles(Path(args.ligands))
    if not reference_ligand:
        raise RuntimeError(
            "Fresh-target sequence mode needs a reference ligand for Boltz-2 prediction. "
            "Pass --reference-ligand SMILES, or use a .smi/.txt/.csv ligand file whose first row contains a SMILES."
        )
    yaml_path = fresh_dir / "target.yaml"
    rows = ["version: 1", "sequences:"]
    # Boltz expects simple chain identifiers (its schema uses A, B, ...); arbitrary
    # FASTA-header tokens like "5WIU_1" make its parser raise KeyError. Assign
    # canonical positional ids and ignore the header-derived name here.
    for index, (_, sequence) in enumerate(sequences):
        rows.extend(
            [
                "  - protein:",
                f"      id: {boltz_chain_id(index)}",
                f"      sequence: {sequence}",
            ]
        )
    rows.extend(
        [
            "  - ligand:",
            "      id: L",
            f"      smiles: '{reference_ligand}'",
            "properties:",
            "  - affinity:",
            "      binder: L",
            "",
        ]
    )
    yaml_path.write_text("\n".join(rows))
    return yaml_path


def read_first_ligand_smiles(path: Path) -> Optional[str]:
    ligand_path = path.expanduser().resolve()
    if not ligand_path.is_file():
        return None
    suffix = ligand_path.suffix.lower()
    if suffix in {".smi", ".txt", ".can"}:
        for raw in ligand_path.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            return line.split()[0]
        return None
    if suffix == ".csv":
        with ligand_path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                return None
            smiles_col = next(
                (col for col in reader.fieldnames if col.lower() in {"smiles", "smile", "smi", "canonical_smiles"}),
                None,
            )
            if not smiles_col:
                return None
            for row in reader:
                value = (row.get(smiles_col) or "").strip()
                if value:
                    return value
        return None
    return None


def boltz_chain_id(index: int) -> str:
    """Return a Boltz-safe positional chain id: A, B, ... Z, AA, AB, ..."""
    if index < 26:
        return chr(ord("A") + index)
    first, second = divmod(index, 26)
    return chr(ord("A") + first - 1) + chr(ord("A") + second)


def resolve_ligand_chain_id(receptor_pdb: Path) -> str:
    """Pick a single-letter chain id for the docked ligand that does not collide
    with the receptor's protein chains. Affinity rescoring inserts the ligand as
    this chain (removing any existing chain of the same name first); a fixed "B"
    would overwrite protein chain B in a multi-chain complex. Returns "B" for a
    single-chain receptor (chains={A}) to preserve prior behavior."""
    used: set[str] = set()
    try:
        for line in receptor_pdb.read_text().splitlines():
            if line[:6].strip() in ("ATOM", "HETATM") and len(line) > 21:
                cid = line[21].strip()
                if cid:
                    used.add(cid)
    except OSError:
        pass
    for letter in "BCDEFGHIJKLMNOPQRSTUVWXYZA":
        if letter not in used:
            return letter
    return "B"


def parse_fasta(path: Path) -> list[tuple[str, str]]:
    if not path.is_file():
        raise RuntimeError(f"--sequence-file missing: {path}")
    records: list[tuple[str, str]] = []
    current_id: Optional[str] = None
    seq: list[str] = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if current_id is not None:
                records.append((current_id, "".join(seq)))
            # RCSB/PDB FASTA headers look like ">5WIU_1|Chain A|Description|Organism";
            # treat '|' as a delimiter too so the chain id is the first token
            # ("5WIU_1") instead of "5WIU_1|Chain". Falls back to a positional id
            # for empty/blank headers.
            header_tokens = line[1:].strip().replace("|", " ").split()
            current_id = header_tokens[0] if header_tokens else f"chain{len(records) + 1}"
            seq = []
        else:
            seq.append(line)
    if current_id is not None:
        records.append((current_id, "".join(seq)))
    if not records:
        raise RuntimeError(f"No FASTA records found in {path}")
    return records


def resolve_receptor_pdb(work_dir: Path, fname: str, supplied: Optional[Path]) -> Path:
    if supplied:
        receptor = supplied.expanduser().resolve()
        if not receptor.is_file() or receptor.stat().st_size == 0:
            raise RuntimeError(f"receptor PDB missing or empty: {receptor}")
        return receptor

    receptor = work_dir / "predictions" / fname / f"{fname}_model_0_protein.pdb"
    if not receptor.is_file() or receptor.stat().st_size == 0 or not is_standard_protein_pdb(receptor):
        receptor = ensure_receptor_pdb_from_boltz_output(work_dir, fname, receptor)
    return receptor.resolve()


def ensure_receptor_pdb_from_boltz_output(work_dir: Path, fname: str, expected_pdb: Path) -> Path:
    predictions_dir = work_dir / "predictions" / fname
    cif_candidates = find_boltz_receptor_cif_candidates(predictions_dir, fname)
    maxit = resolve_optional_maxit()
    obabel = shutil.which("obabel")
    conversion_errors: list[str] = []

    for cif_path in cif_candidates:
        try:
            convert_boltz_cif_to_pdb(cif_path, expected_pdb, maxit, obabel)
        except Exception as exc:
            conversion_errors.append(f"{cif_path}: {exc}")
            continue
        if expected_pdb.is_file() and expected_pdb.stat().st_size > 0:
            return expected_pdb.resolve()
        conversion_errors.append(f"{cif_path}: conversion produced missing/empty PDB at {expected_pdb}")

    nearby_files = list_nearby_prediction_files(predictions_dir)
    maxit_status = str(maxit) if maxit else (
        "not found via BOLTZDOCK_MAXIT_ROOT, RCSBROOT, PATH, or ~/.boltzina/maxit-v11.300-prod-src"
    )
    obabel_status = obabel or "not found on PATH"
    detail = [
        "receptor PDB missing or empty and CIF fallback conversion failed",
        f"searched Boltz results directory: {work_dir}",
        f"expected PDB path: {expected_pdb}",
        "CIF candidates found:",
        *(f"  - {path}" for path in cif_candidates),
        f"MAXIT: {maxit_status}",
        f"Open Babel: {obabel_status}",
        "nearby files under predictions/<TARGET>:",
        *(f"  - {path}" for path in nearby_files),
    ]
    if conversion_errors:
        detail.extend(["conversion errors:", *(f"  - {err}" for err in conversion_errors)])
    raise RuntimeError("\n".join(detail))


def find_boltz_receptor_cif_candidates(predictions_dir: Path, fname: str) -> list[Path]:
    patterns = [
        f"{fname}_model_0.cif",
        "*_model_0.cif",
        f"{fname}_model_*.cif",
        "*_model_*.cif",
        "*.cif",
    ]
    candidates: list[Path] = []
    seen: set[Path] = set()
    for pattern in patterns:
        for path in sorted(predictions_dir.glob(pattern)):
            resolved = path.resolve()
            if resolved in seen or not path.is_file() or path.stat().st_size == 0:
                continue
            candidates.append(path)
            seen.add(resolved)
    return candidates


def convert_boltz_cif_to_pdb(cif_path: Path, output_pdb: Path, maxit: Optional[Path], obabel: Optional[str]) -> None:
    output_pdb.parent.mkdir(parents=True, exist_ok=True)
    try:
        write_protein_only_pdb_from_cif(cif_path, output_pdb)
        return
    except Exception:
        if output_pdb.exists():
            output_pdb.unlink()

    tmp_pdb = output_pdb.with_name(f"{output_pdb.stem}.tmp_conversion{output_pdb.suffix}")
    if tmp_pdb.exists():
        tmp_pdb.unlink()

    conversion_errors: list[str] = []
    if maxit:
        try:
            env = os.environ.copy()
            maxit_root = maxit.parent.parent
            env.setdefault("RCSBROOT", str(maxit_root))
            env.setdefault("BOLTZDOCK_MAXIT_ROOT", str(maxit_root))
            subprocess.run(
                [str(maxit), "-input", str(cif_path), "-output", str(tmp_pdb), "-o", "2"],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            write_protein_only_pdb(tmp_pdb, output_pdb)
            if tmp_pdb.exists():
                tmp_pdb.unlink()
            return
        except subprocess.CalledProcessError as exc:
            msg = (exc.stderr or exc.stdout or str(exc)).strip()
            conversion_errors.append(f"MAXIT conversion failed: {msg}")
            if obabel is None:
                raise RuntimeError(f"MAXIT conversion failed: {msg}") from exc
            if tmp_pdb.exists():
                tmp_pdb.unlink()
        except Exception as exc:
            conversion_errors.append(f"MAXIT conversion failed: {exc}")
            if tmp_pdb.exists():
                tmp_pdb.unlink()
    if obabel:
        try:
            subprocess.run(
                [obabel, str(cif_path), "-O", str(tmp_pdb)],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            write_protein_only_pdb(tmp_pdb, output_pdb)
            return
        except subprocess.CalledProcessError as exc:
            msg = (exc.stderr or exc.stdout or str(exc)).strip()
            conversion_errors.append(f"Open Babel conversion failed: {msg}")
        except Exception as exc:
            conversion_errors.append(f"Open Babel conversion failed: {exc}")
        finally:
            if tmp_pdb.exists():
                tmp_pdb.unlink()
    if conversion_errors:
        raise RuntimeError("; ".join(conversion_errors))
    raise RuntimeError("no CIF-to-PDB converter available")


def write_protein_only_pdb(input_pdb: Path, output_pdb: Path) -> None:
    atom_lines: list[str] = []
    with input_pdb.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("ATOM"):
                atom_lines.append(line.rstrip("\n"))
    if not atom_lines:
        raise RuntimeError(f"converted PDB has no protein ATOM records: {input_pdb}")
    with output_pdb.open("w", encoding="utf-8") as handle:
        for line in atom_lines:
            handle.write(f"{line}\n")
        handle.write("TER\nEND\n")


def is_standard_protein_pdb(pdb_path: Path, sample_size: int = 25) -> bool:
    checked = 0
    try:
        with pdb_path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if not line.startswith("ATOM"):
                    continue
                checked += 1
                if len(line) < 54:
                    return False
                resname = line[17:20].strip()
                chain_id = line[21:22]
                try:
                    int(line[22:26])
                    float(line[30:38])
                    float(line[38:46])
                    float(line[46:54])
                except ValueError:
                    return False
                if len(resname) != 3 or not chain_id.strip():
                    return False
                if checked >= sample_size:
                    return True
    except OSError:
        return False
    return checked > 0


def write_protein_only_pdb_from_cif(cif_path: Path, output_pdb: Path) -> None:
    fields: list[str] = []
    chain_map: dict[str, str] = {}
    chain_ids = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    serial = 1
    wrote = 0

    output_pdb.parent.mkdir(parents=True, exist_ok=True)
    with cif_path.open("r", encoding="utf-8", errors="replace") as inp, output_pdb.open(
        "w", encoding="utf-8"
    ) as out:
        in_atom_loop = False
        for raw in inp:
            line = raw.strip()
            if not line:
                continue
            if line == "loop_":
                in_atom_loop = False
                fields = []
                continue
            if line.startswith("_atom_site."):
                in_atom_loop = True
                fields.append(line)
                continue
            if not in_atom_loop:
                continue
            if line.startswith("_"):
                continue
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                if fields:
                    break
                continue

            values = shlex.split(line)
            if len(values) < len(fields):
                continue
            row = {field.removeprefix("_atom_site."): values[i] for i, field in enumerate(fields)}
            if row.get("group_PDB") != "ATOM":
                continue

            atom_name = _clean_cif_value(row.get("label_atom_id") or row.get("auth_atom_id") or "")
            resname = _clean_cif_value(row.get("auth_comp_id") or row.get("label_comp_id") or "")
            chain_key = _clean_cif_value(row.get("auth_asym_id") or row.get("label_asym_id") or "A")
            resseq_text = _clean_cif_value(row.get("auth_seq_id") or row.get("label_seq_id") or "1")
            element = _clean_cif_value(row.get("type_symbol") or atom_name[:1] or "C")
            if not atom_name or len(resname) != 3:
                continue
            try:
                resseq = int(float(resseq_text))
                x = float(row["Cartn_x"])
                y = float(row["Cartn_y"])
                z = float(row["Cartn_z"])
                occupancy = float(_clean_cif_value(row.get("occupancy") or "1.00"))
                bfactor = float(_clean_cif_value(row.get("B_iso_or_equiv") or "0.00"))
            except (KeyError, ValueError):
                continue

            if chain_key not in chain_map:
                chain_map[chain_key] = chain_ids[len(chain_map) % len(chain_ids)]
            chain_id = chain_map[chain_key]
            out.write(
                _format_pdb_atom_line(
                    serial=serial,
                    atom_name=atom_name,
                    resname=resname,
                    chain_id=chain_id,
                    resseq=resseq,
                    x=x,
                    y=y,
                    z=z,
                    occupancy=occupancy,
                    bfactor=bfactor,
                    element=element,
                )
            )
            serial += 1
            wrote += 1
        if wrote == 0:
            raise RuntimeError(f"no protein ATOM rows found in CIF: {cif_path}")
        out.write("TER\nEND\n")


def _clean_cif_value(value: str) -> str:
    if value in {".", "?"}:
        return ""
    return value.strip("'\"")


def _format_pdb_atom_line(
    *,
    serial: int,
    atom_name: str,
    resname: str,
    chain_id: str,
    resseq: int,
    x: float,
    y: float,
    z: float,
    occupancy: float,
    bfactor: float,
    element: str,
) -> str:
    atom = atom_name[:4]
    if len(atom) < 4 and not atom[0].isdigit():
        atom_field = f" {atom:<3}"
    else:
        atom_field = f"{atom:<4}"
    return (
        f"ATOM  {serial:5d} {atom_field} {resname[:3]:>3} {chain_id[:1]}{resseq:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{bfactor:6.2f}          {element[:2].upper():>2}\n"
    )


def list_nearby_prediction_files(predictions_dir: Path, limit: int = 30) -> list[Path]:
    if not predictions_dir.is_dir():
        return []
    return sorted(path for path in predictions_dir.iterdir() if path.is_file())[:limit]


def resolve_grid(
    args: argparse.Namespace,
    work_dir: Path,
    fname: str,
    output_dir: Path,
    ligands: Path,
    fresh_target: bool = False,
) -> tuple[dict[str, Any], Path]:
    if getattr(args, "grid_center", None):
        center = parse_xyz(args.grid_center, "--grid-center")
        size = parse_grid_size(getattr(args, "grid_size", None))
        grid = {
            "source": "manual",
            "center_x": center[0],
            "center_y": center[1],
            "center_z": center[2],
            "size_x": size[0],
            "size_y": size[1],
            "size_z": size[2],
        }
        vina_config = output_dir / "grid_config.txt"
        write_vina_config(vina_config, grid)
        return grid, vina_config

    manual_values = [args.center_x, args.center_y, args.center_z, args.size_x, args.size_y, args.size_z]
    manual_complete = all(value is not None for value in manual_values)
    if args.grid_source == "manual" or manual_complete:
        if not manual_complete:
            raise RuntimeError("manual grid requires center-x/y/z and size-x/y/z")
        grid = {
            "source": "manual",
            "center_x": args.center_x,
            "center_y": args.center_y,
            "center_z": args.center_z,
            "size_x": args.size_x,
            "size_y": args.size_y,
            "size_z": args.size_z,
        }
    else:
        if args.vina_config:
            vina_source = args.vina_config.expanduser().resolve()
        elif fresh_target:
            vina_source = None
        else:
            vina_source = locate_nearby_vina_config(ligands, work_dir)
        if args.grid_source in {"auto", "grid-config", "docking-config", "vina-config"} and vina_source:
            grid = parse_vina_config(vina_source)
            grid["source"] = str(vina_source)
        elif args.grid_source in {"auto", "cif"}:
            grid = infer_grid_from_cif(work_dir / "predictions" / fname / f"{fname}_model_0.cif")
            grid["source"] = "native_cif_ligand_centroid"
        else:
            raise RuntimeError("No docking grid config found and grid inference was not allowed")

    vina_config = output_dir / "grid_config.txt"
    write_vina_config(vina_config, grid)
    return grid, vina_config


def parse_xyz(value: str, label: str) -> tuple[float, float, float]:
    parts = [p.strip() for p in str(value).split(",") if p.strip()]
    if len(parts) != 3:
        raise RuntimeError(f"{label} must be x,y,z")
    return (float(parts[0]), float(parts[1]), float(parts[2]))


def parse_grid_size(value: Optional[str]) -> tuple[float, float, float]:
    if value is None:
        return (20.0, 20.0, 20.0)
    if "," in str(value):
        return parse_xyz(str(value), "--grid-size")
    size = float(value)
    return (size, size, size)


def locate_nearby_vina_config(ligands: Path, work_dir: Path) -> Optional[Path]:
    candidates = [
        ligands.parent / "grid_config.txt",
        work_dir.parent.parent / "grid_config.txt",
        ligands.parent / "results_boltzdock" / "grid_config.txt",
        ligands.parent / "results_boltzdock_single_gpu" / "grid_config.txt",
        work_dir.parent.parent / "results_boltzdock" / "grid_config.txt",
        work_dir.parent.parent / "results_boltzdock_single_gpu" / "grid_config.txt",
        ligands.parent / "results_boltzdock" / "vina_config.txt",
        ligands.parent / "results_boltzdock_single_gpu" / "vina_config.txt",
        ligands.parent / "vina_config.txt",
        work_dir.parent.parent / "results_boltzdock" / "vina_config.txt",
        work_dir.parent.parent / "results_boltzdock_single_gpu" / "vina_config.txt",
        work_dir.parent.parent / "vina_config.txt",
    ]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    return None


def parse_vina_config(path: Path) -> dict[str, Any]:
    values: dict[str, float] = {}
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key in {"center_x", "center_y", "center_z", "size_x", "size_y", "size_z"}:
            values[key] = float(value.strip().split()[0])
    missing = {"center_x", "center_y", "center_z", "size_x", "size_y", "size_z"} - values.keys()
    if missing:
        raise RuntimeError(f"vina config missing {sorted(missing)}: {path}")
    return values


def infer_grid_from_cif(cif_path: Path) -> dict[str, Any]:
    if not cif_path.is_file():
        raise RuntimeError(f"native model CIF missing for grid inference: {cif_path}")
    coords: list[tuple[float, float, float]] = []
    try:
        import gemmi

        structure = gemmi.read_structure(str(cif_path))
        for model in structure:
            for chain in model:
                for residue in chain:
                    if residue.entity_type == gemmi.EntityType.NonPolymer or residue.het_flag == "H":
                        if residue.name.upper() in COMMON_SOLVENT_IONS:
                            continue
                        coords.extend((atom.pos.x, atom.pos.y, atom.pos.z) for atom in residue)
    except ModuleNotFoundError:
        coords = infer_ligand_coords_from_atom_site_loop(cif_path)
    if not coords:
        raise RuntimeError(f"no reference ligand atoms found in {cif_path}")
    cx = sum(x for x, _, _ in coords) / len(coords)
    cy = sum(y for _, y, _ in coords) / len(coords)
    cz = sum(z for _, _, z in coords) / len(coords)
    return {
        "center_x": cx,
        "center_y": cy,
        "center_z": cz,
        "size_x": 20.0,
        "size_y": 20.0,
        "size_z": 20.0,
        "reference_ligand_atom_count": len(coords),
    }


def infer_ligand_coords_from_atom_site_loop(cif_path: Path) -> list[tuple[float, float, float]]:
    """Read reference ligand coordinates from an mmCIF _atom_site loop.

    This is a dependency-light fallback for CLI environments where gemmi is not
    installed. It targets Boltz prediction CIFs, where the reference ligand is
    represented as HETATM rows in the _atom_site loop.
    """
    lines = cif_path.read_text(errors="replace").splitlines()
    coords: list[tuple[float, float, float]] = []
    i = 0
    while i < len(lines):
        if lines[i].strip() != "loop_":
            i += 1
            continue
        i += 1
        tags: list[str] = []
        while i < len(lines) and lines[i].strip().startswith("_"):
            tags.append(lines[i].strip())
            i += 1
        if not tags or not any(tag.startswith("_atom_site.") for tag in tags):
            continue
        tag_index = {tag: idx for idx, tag in enumerate(tags)}
        required = ["_atom_site.group_PDB", "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z"]
        if any(tag not in tag_index for tag in required):
            continue
        comp_idx = tag_index.get("_atom_site.label_comp_id")
        group_idx = tag_index["_atom_site.group_PDB"]
        x_idx = tag_index["_atom_site.Cartn_x"]
        y_idx = tag_index["_atom_site.Cartn_y"]
        z_idx = tag_index["_atom_site.Cartn_z"]
        while i < len(lines):
            line = lines[i].strip()
            if not line:
                i += 1
                continue
            if line == "#" or line == "loop_" or line.startswith("_") or line.startswith("data_"):
                break
            parts = shlex.split(line)
            if len(parts) >= len(tags):
                group = parts[group_idx].upper()
                comp = parts[comp_idx].upper() if comp_idx is not None and comp_idx < len(parts) else ""
                if group == "HETATM" and comp not in COMMON_SOLVENT_IONS:
                    try:
                        coords.append((float(parts[x_idx]), float(parts[y_idx]), float(parts[z_idx])))
                    except (ValueError, IndexError):
                        pass
            i += 1
        if coords:
            return coords
    return coords


def write_vina_config(path: Path, grid: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"center_x = {float(grid['center_x']):.3f}\n"
        f"center_y = {float(grid['center_y']):.3f}\n"
        f"center_z = {float(grid['center_z']):.3f}\n"
        f"size_x = {float(grid['size_x']):.1f}\n"
        f"size_y = {float(grid['size_y']):.1f}\n"
        f"size_z = {float(grid['size_z']):.1f}\n"
        "num_modes = 5\n"
        "cpu = 1\n"
    )


def resolve_receptor_pdbqt(
    args: argparse.Namespace,
    output_dir: Path,
    ligands: Path,
    fname: str,
    fresh_target: bool = False,
) -> Optional[Path]:
    if args.receptor_pdbqt:
        path = args.receptor_pdbqt.expanduser().resolve()
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"receptor PDBQT missing or empty: {path}")
        validate_receptor_pdbqt_for_docking(path, context="explicit --receptor-pdbqt")
        return path
    if fresh_target:
        path = output_dir / "receptor" / "receptor.pdbqt"
        if path.is_file() and path.stat().st_size > 0:
            invalid_reason = receptor_pdbqt_invalid_reason(path)
            if invalid_reason:
                log.warning("Ignoring invalid fresh-target receptor PDBQT %s: %s", path, invalid_reason)
                return None
            return path.resolve()
        return None
    candidates = [
        output_dir / "receptor" / "receptor.pdbqt",
        output_dir.parent / "receptor" / "receptor.pdbqt",
        ligands.parent / "receptor.pdbqt",
        ligands.parent.parent / "receptor" / "receptor.pdbqt",
        ligands.parent / "docking" / "workdir" / "gpu0" / f"{fname}_model_0_protein.pdbqt",
        ligands.parent / "docking" / "workdir" / f"{fname}_model_0_protein.pdbqt",
        ligands.parent / "results_boltzdock" / "receptor.pdbqt",
        output_dir.parent / fname / "docking" / "workdir" / "gpu0" / f"{fname}_model_0_protein.pdbqt",
        output_dir.parent / fname / "docking" / "workdir" / f"{fname}_model_0_protein.pdbqt",
    ]
    for path in candidates:
        if path.is_file() and path.stat().st_size > 0:
            invalid_reason = receptor_pdbqt_invalid_reason(path)
            if invalid_reason:
                log.warning("Ignoring invalid auto-discovered receptor PDBQT %s: %s", path, invalid_reason)
                continue
            return path.resolve()
    return None


def receptor_pdbqt_invalid_reason(path: Path) -> Optional[str]:
    if not path.is_file() or path.stat().st_size == 0:
        return "file is missing or empty"
    atom_count = 0
    charge_count = 0
    nonzero_charge_count = 0
    for line in path.read_text(errors="replace").splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        atom_count += 1
        parts = line.split()
        for token in reversed(parts[:-1]):
            try:
                charge_count += 1
                if abs(float(token)) > 1e-8:
                    nonzero_charge_count += 1
                break
            except ValueError:
                continue
    if atom_count == 0:
        return "contains no ATOM/HETATM receptor atoms"
    if charge_count == 0:
        return "contains no parseable atom charges"
    if nonzero_charge_count == 0:
        return "all atom charges are zero"
    return None


def validate_receptor_pdbqt_for_docking(path: Path, *, context: str) -> None:
    invalid_reason = receptor_pdbqt_invalid_reason(path)
    if invalid_reason:
        raise RuntimeError(f"Invalid receptor PDBQT for docking ({context}): {path}: {invalid_reason}")


def prepare_receptor_pdbqt_for_unidock(
    *,
    output_dir: Path,
    work_dir: Path,
    fname: str,
    receptor_pdb: Path,
    vina_config: Path,
    grid: dict[str, Any],
) -> Path:
    return prepare_receptor_pdbqt_for_docking_backend(
        output_dir=output_dir,
        work_dir=work_dir,
        fname=fname,
        receptor_pdb=receptor_pdb,
        vina_config=vina_config,
        grid=grid,
        backend_label="Uni-Dock",
    )


def prepare_receptor_pdbqt_for_docking_backend(
    *,
    output_dir: Path,
    work_dir: Path,
    fname: str,
    receptor_pdb: Path,
    vina_config: Path,
    grid: dict[str, Any],
    backend_label: str,
) -> Path:
    receptor_dir = output_dir / "receptor"
    receptor_dir.mkdir(parents=True, exist_ok=True)
    source_complex_cif = work_dir / "predictions" / fname / f"{fname}_model_0.cif"
    pocket_center: tuple[float, float, float] | None = None
    try:
        pocket_center = (
            float(grid["center_x"]),
            float(grid["center_y"]),
            float(grid["center_z"]),
        )
    except (KeyError, TypeError, ValueError):
        pocket_center = None

    try:
        from vendor.boltz_affinity_backend.boltzina.scripts.receptor_prep import (  # noqa: PLC0415
            prepare_receptor_pdbqt_auto,
        )
    except Exception as exc:  # noqa: BLE001
        log.info("Preparing %s receptor PDBQT via Boltz Python subprocess", backend_label)
        log.debug("CLI Python receptor-prep import unavailable; using subprocess fallback: %s", exc)
        return prepare_receptor_pdbqt_for_unidock_subprocess(
            output_dir=output_dir,
            fname=fname,
            receptor_pdb=receptor_pdb,
            source_complex_cif=source_complex_cif,
            vina_config=vina_config,
            pocket_center=pocket_center,
        )

    receptor_pdbqt = prepare_receptor_pdbqt_auto(
        source_protein_pdb=receptor_pdb,
        output_prefix=receptor_dir / "receptor",
        output_dir=receptor_dir,
        target=fname,
        source_complex_cif=source_complex_cif if source_complex_cif.exists() else None,
        receptor_pdbqt_override=None,
        pocket_center=pocket_center,
        pocket_radius=12.0,
    ).resolve()
    validate_receptor_pdbqt_for_docking(receptor_pdbqt, context=f"generated {backend_label} receptor")
    return receptor_pdbqt


def prepare_receptor_pdbqt_for_vina(
    *,
    output_dir: Path,
    work_dir: Path,
    fname: str,
    receptor_pdb: Path,
    vina_config: Path,
    grid: dict[str, Any],
) -> Path:
    receptor_pdbqt = prepare_receptor_pdbqt_for_docking_backend(
        output_dir=output_dir,
        work_dir=work_dir,
        fname=fname,
        receptor_pdb=receptor_pdb,
        vina_config=vina_config,
        grid=grid,
        backend_label="Vina",
    )
    validate_receptor_pdbqt_for_docking(receptor_pdbqt, context="generated Vina receptor")
    return receptor_pdbqt


def prepare_receptor_pdbqt_for_unidock_subprocess(
    *,
    output_dir: Path,
    fname: str,
    receptor_pdb: Path,
    source_complex_cif: Path,
    vina_config: Path,
    pocket_center: Optional[tuple[float, float, float]],
) -> Path:
    receptor_dir = output_dir / "receptor"
    receptor_dir.mkdir(parents=True, exist_ok=True)
    receptor_prep_script = (
        REPO_ROOT / "vendor" / "boltz_affinity_backend" / "boltzina" / "scripts" / "receptor_prep.py"
    )
    boltz_python = resolve_boltz_python(None)
    cmd = [
        str(boltz_python),
        str(receptor_prep_script),
        "--source-protein-pdb",
        str(receptor_pdb),
        "--output-dir",
        str(receptor_dir),
        "--output-prefix",
        str(receptor_dir / "receptor"),
        "--target",
        fname,
        "--pocket-radius",
        "12.0",
    ]
    if source_complex_cif.is_file():
        cmd.extend(["--source-complex-cif", str(source_complex_cif)])
    if pocket_center is not None:
        cmd.extend(["--grid-center", *(f"{value:.6f}" for value in pocket_center)])
    elif vina_config.is_file():
        cmd.extend(["--vina-config", str(vina_config)])

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_ROOT}:{env.get('PYTHONPATH', '')}"
    env["PATH"] = f"{boltz_python.parent}:{env.get('PATH', '')}"
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    receptor_pdbqt = receptor_dir / "receptor.pdbqt"
    if proc.returncode != 0 or not receptor_pdbqt.is_file() or receptor_pdbqt.stat().st_size == 0:
        stderr = proc.stderr.strip()[-4000:]
        stdout = proc.stdout.strip()[-1000:]
        raise RuntimeError(
            "Uni-Dock receptor PDBQT preparation failed via Boltz Python "
            f"({boltz_python}, exit {proc.returncode}). stdout: {stdout} stderr: {stderr}"
        )
    validate_receptor_pdbqt_for_docking(receptor_pdbqt, context="generated Uni-Dock receptor")
    return receptor_pdbqt.resolve()


def resolve_ligand_prep(args: argparse.Namespace, ligands: Path) -> tuple[str, Optional[Path]]:
    prep = args.ligand_prep
    prepared = args.prepared_mols.expanduser().resolve() if args.prepared_mols else None
    if prep is None:
        prep = "original-boltzina" if prepared else "rdkit-preserve"
    if prep == "rdkit-preserve":
        return prep, None
    if prep == "original-boltzina":
        prepared = prepared or autodetect_prepared_mols(ligands)
        if not prepared:
            raise RuntimeError("--ligand-prep original-boltzina requires --prepared-mols or a detected prepared_mols.pkl")
        if not prepared.is_file():
            raise RuntimeError(f"prepared_mols.pkl missing: {prepared}")
        return prep, prepared
    raise RuntimeError(f"Unsupported ligand preparation mode: {prep}")


def autodetect_prepared_mols(ligands: Path) -> Optional[Path]:
    candidates = [
        ligands.parent / "ligands_prepared" / "prepared_mols.pkl",
        ligands.parent / "results_boltzdock" / "ligands_prepared" / "prepared_mols.pkl",
    ]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    return None


def validate_gpu_ids(num_gpus: int, gpu_ids: Optional[str]) -> None:
    if num_gpus < 1:
        raise RuntimeError("--num-gpus must be >= 1")
    if gpu_ids:
        ids = [part.strip() for part in gpu_ids.split(",") if part.strip()]
        if len(ids) != num_gpus:
            raise RuntimeError(f"--num-gpus={num_gpus} but --gpu-ids has {len(ids)} entries")
        if len(set(ids)) != len(ids):
            raise RuntimeError(f"duplicate --gpu-ids entries: {gpu_ids}")


def resolve_boltz_affinity_root(supplied: Optional[Path]) -> Path:
    candidates: list[Path] = []
    if supplied:
        candidates.append(supplied.expanduser())
    env_root = os.environ.get("BOLTZDOCK_BOLTZ_AFFINITY_ROOT") or os.environ.get("BOLTZINA_ROOT")
    if env_root:
        candidates.append(Path(env_root).expanduser())
    candidates.append(VENDORED_BOLTZ_AFFINITY_ROOT)
    for candidate in candidates:
        root = candidate.resolve()
        if (root / "boltzina_main.py").is_file() and (root / "boltzina").is_dir():
            return root
    checked = ", ".join(str(path) for path in candidates)
    raise RuntimeError(
        "Boltz affinity backend not found. Install the vendored backend, set "
        "BOLTZDOCK_BOLTZ_AFFINITY_ROOT, or pass --boltz-affinity-root. "
        f"Checked: {checked}"
    )


def resolve_boltz_python(supplied: Optional[Path]) -> Path:
    candidates: list[Path] = []
    if supplied:
        candidates.append(supplied.expanduser())
    env_python = os.environ.get("BOLTZDOCK_BOLTZ_PYTHON")
    if env_python:
        candidates.append(Path(env_python).expanduser())
    candidates.append(Path(sys.executable))
    legacy_env_python = os.environ.get("BOLTZINA_PYTHON")
    if legacy_env_python:
        candidates.append(Path(legacy_env_python).expanduser())
    for candidate in candidates:
        python = candidate.expanduser()
        if not python.is_absolute():
            python = python.absolute()
        if python.is_file() and os.access(python, os.X_OK):
            if _python_has_boltz_runtime(python):
                return python
    checked = ", ".join(str(path) for path in candidates)
    raise RuntimeError(
        "No Python executable with the Boltz runtime was found. Activate the "
        "BoltzDock environment, set BOLTZDOCK_BOLTZ_PYTHON, or pass --boltz-python. "
        f"Checked: {checked}"
    )


def _python_has_boltz_runtime(python: Path) -> bool:
    probe = "import torch, rdkit, pandas, boltz, gemmi"
    try:
        subprocess.run(
            [str(python), "-c", probe],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=20,
        )
        return True
    except Exception:
        return False


def validate_boltz_affinity_backend(root: Path, python: Path) -> None:
    if not (root / "boltzina_main.py").is_file():
        raise RuntimeError(f"Boltz affinity backend does not contain boltzina_main.py: {root}")
    if not python.is_file():
        raise RuntimeError(f"Boltz Python missing: {python}")


def resolve_unidock_binary(supplied: Optional[str]) -> Path:
    candidates: list[Path] = []
    if supplied:
        candidates.append(Path(supplied).expanduser())
    env_binary = os.environ.get("BOLTZDOCK_UNIDOCK_BINARY") or os.environ.get("UNIDOCK_BINARY")
    if env_binary:
        candidates.append(Path(env_binary).expanduser())
    # Match resolve_optional_unidock()/`boltzdock setup`: Uni-Dock is installed into
    # the active env or the isolated tool env, neither of which is on PATH, so
    # shutil.which("unidock") alone misses the copy setup just installed.
    candidates.append(Path(sys.prefix) / "bin" / "unidock")
    candidates.append(default_unidock_tool_env() / "bin" / "unidock")
    found = shutil.which("unidock")
    if found:
        candidates.append(Path(found))
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            os.environ["PATH"] = os.pathsep.join([str(candidate.parent), os.environ.get("PATH", "")])
            return candidate.resolve()
    raise RuntimeError(
        "Uni-Dock binary not found. Install unidock on PATH, set "
        "BOLTZDOCK_UNIDOCK_BINARY, or pass --unidock-binary /path/to/unidock."
    )


def resolve_diffdock_root(supplied: Optional[Path]) -> Path:
    candidates: list[Path] = []
    if supplied:
        candidates.append(supplied.expanduser())
    env_root = os.environ.get("BOLTZDOCK_DIFFDOCK_ROOT")
    if env_root:
        candidates.append(Path(env_root).expanduser())
    candidates.extend([REPO_ROOT.parent / "DiffDock", Path.home() / "methods" / "DiffDock"])
    for candidate in candidates:
        root = candidate.resolve()
        if (root / "inference.py").is_file() and (root / "default_inference_args.yaml").is_file():
            return root
    raise RuntimeError("DiffDock root not found. Pass --diffdock-root or set BOLTZDOCK_DIFFDOCK_ROOT.")


def setup_logging(log_file: Path) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.FileHandler(log_file, mode="w"), logging.StreamHandler(sys.stdout)],
        force=True,
    )


def write_command_file(path: Path, command: str) -> None:
    path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + command + "\n")
    try:
        path.chmod(0o755)
    except OSError:
        pass


def link_boltz_work(resolved: ResolvedRun) -> None:
    link = resolved.output_dir / "boltz_work"
    if link.exists():
        return
    try:
        link.symlink_to(resolved.work_dir, target_is_directory=True)
    except OSError:
        shutil.copytree(resolved.work_dir, link, dirs_exist_ok=True)


def write_resolved_config(resolved: ResolvedRun) -> None:
    data = asdict(resolved)
    for key, value in list(data.items()):
        if isinstance(value, Path):
            data[key] = str(value)
    data["boltz_affinity_root"] = data.pop("boltzina_root")
    data["boltz_python"] = data.pop("boltzina_python")
    path = resolved.output_dir / "resolved_config.json"
    path.write_text(json.dumps(data, indent=2, default=str) + "\n")


def write_receptor_outputs(resolved: ResolvedRun) -> None:
    receptor_dir = resolved.output_dir / "receptor"
    receptor_dir.mkdir(parents=True, exist_ok=True)
    target_pdb = receptor_dir / "receptor.pdb"
    if not target_pdb.exists() or target_pdb.resolve() != resolved.receptor_pdb:
        shutil.copy2(resolved.receptor_pdb, target_pdb)
    if resolved.receptor_pdbqt:
        target_pdbqt = receptor_dir / "receptor.pdbqt"
        if not target_pdbqt.exists() or target_pdbqt.resolve() != resolved.receptor_pdbqt:
            shutil.copy2(resolved.receptor_pdbqt, target_pdbqt)
    write_receptor_audit(resolved, receptor_dir / "receptor_audit.csv")


def copy_generated_receptor_pdbqt(resolved: ResolvedRun) -> None:
    generated = resolved.output_dir / "docking" / "workdir" / "receptor" / "receptor.pdbqt"
    if not generated.is_file() or generated.stat().st_size == 0:
        return
    receptor_dir = resolved.output_dir / "receptor"
    receptor_dir.mkdir(parents=True, exist_ok=True)
    target = receptor_dir / "receptor.pdbqt"
    if not target.exists() or target.stat().st_size != generated.stat().st_size:
        shutil.copy2(generated, target)
    row = {
        "receptor_pdb": str(resolved.receptor_pdb),
        "receptor_pdbqt": str(target),
        "receptor_for_docking": str(target),
        "pdb_atom_count": count_pdb_atoms(resolved.receptor_pdb),
        "pdbqt_atom_count": "",
        "pdbqt_charge_sum": "",
        "pdbqt_atom_types": "",
        "status": "generated_from_run_receptor_pdb",
    }
    row.update(audit_pdbqt(target))
    audit_csv = receptor_dir / "receptor_audit.csv"
    with audit_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def write_receptor_audit(resolved: ResolvedRun, audit_csv: Path) -> None:
    row = {
        "receptor_pdb": str(resolved.receptor_pdb),
        "receptor_pdbqt": str(resolved.receptor_pdbqt or ""),
        "receptor_for_docking": str(resolved.receptor_for_docking),
        "pdb_atom_count": count_pdb_atoms(resolved.receptor_pdb),
        "pdbqt_atom_count": "",
        "pdbqt_charge_sum": "",
        "pdbqt_atom_types": "",
        "status": "using_supplied_or_discovered_pdbqt" if resolved.receptor_pdbqt else "pdbqt_will_be_generated_by_unidock_if_required",
    }
    if resolved.receptor_pdbqt:
        pdbqt = audit_pdbqt(resolved.receptor_pdbqt)
        row.update(pdbqt)
    audit_csv.parent.mkdir(parents=True, exist_ok=True)
    with audit_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def count_pdb_atoms(path: Path) -> int:
    return sum(1 for line in path.read_text(errors="replace").splitlines() if line.startswith(("ATOM", "HETATM")))


def audit_pdbqt(path: Path) -> dict[str, Any]:
    atom_count = 0
    charge_sum = 0.0
    atom_types: dict[str, int] = {}
    for line in path.read_text(errors="replace").splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        atom_count += 1
        parts = line.split()
        if parts:
            atom_types[parts[-1]] = atom_types.get(parts[-1], 0) + 1
        for token in reversed(parts[:-1]):
            try:
                charge_sum += float(token)
                break
            except ValueError:
                continue
    return {
        "pdbqt_atom_count": atom_count,
        "pdbqt_charge_sum": f"{charge_sum:.4f}",
        "pdbqt_atom_types": json.dumps(atom_types, sort_keys=True),
    }


def write_grid_outputs(resolved: ResolvedRun) -> None:
    (resolved.output_dir / "grid_config.json").write_text(json.dumps(resolved.grid, indent=2) + "\n")


def write_run_config(resolved: ResolvedRun, prep_result: Optional[PreparedMolsLigandPrepResult] = None) -> None:
    """Write a reusable config.json that points at files created by this run.

    This file is intentionally run-local. It is for convenient later
    --work-dir/--config reuse and must not point to auto-discovered sibling
    outputs unless the user explicitly supplied those paths.
    """
    receptor_dir = resolved.output_dir / "receptor"
    local_receptor_pdb = receptor_dir / "receptor.pdb"
    local_receptor_pdbqt = receptor_dir / "receptor.pdbqt"
    generated_vina_pdbqt = resolved.output_dir / "docking" / "workdir" / "receptor" / "receptor.pdbqt"
    if local_receptor_pdbqt.is_file() and local_receptor_pdbqt.stat().st_size > 0:
        receptor_pdbqt = local_receptor_pdbqt
    elif generated_vina_pdbqt.is_file() and generated_vina_pdbqt.stat().st_size > 0:
        receptor_pdbqt = generated_vina_pdbqt
    elif resolved.receptor_pdbqt:
        receptor_pdbqt = resolved.receptor_pdbqt
    else:
        receptor_pdbqt = None

    prepared_mols = prep_result.prepared_mols_file if prep_result else resolved.prepared_mols
    config = {
        "fname": resolved.fname,
        "work_dir": str(resolved.work_dir),
        "output_dir": str(resolved.output_dir),
        "receptor_pdb": str(local_receptor_pdb if local_receptor_pdb.is_file() else resolved.receptor_pdb),
        "receptor_pdbqt": str(receptor_pdbqt) if receptor_pdbqt else "",
        "grid_config": str(resolved.output_dir / "grid_config.txt"),
        "prepared_mols_file": str(prepared_mols) if prepared_mols else "",
        "ligand_prep": resolved.ligand_prep,
        "docking_engine": resolved.docking_engine,
        "search_mode": resolved.search_mode,
        "num_poses": resolved.num_poses,
        "score_top_n": resolved.score_top_n,
        "pose_aggregation": resolved.pose_aggregation,
        "batch_size_unidock": resolved.batch_size_unidock,
        "unidock_run_batch_size": resolved.unidock_run_batch_size,
        "unidock_cpu_workers": resolved.unidock_cpu_workers,
        "num_gpus": resolved.num_gpus,
        "gpu_ids": resolved.gpu_ids,
        "skip_rescoring": resolved.skip_rescoring,
        "grid_config_json": str(resolved.output_dir / "grid_config.json"),
        "resolved_config": str(resolved.output_dir / "resolved_config.json"),
        "dataset": "" if resolved.skip_rescoring else str(resolved.output_dir / "dataset.csv"),
        "boltz_work_link": str(resolved.output_dir / "boltz_work"),
    }
    (resolved.output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")


def write_staging_config(resolved: ResolvedRun, args: argparse.Namespace) -> None:
    if resolved.skip_rescoring:
        return
    staging_dir = resolved.output_dir / "boltzdock"
    staging_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "scorer": SCORER_NAME,
        "implementation_backend": "current boltz affinity implementation",
        "boltz_affinity_root": str(resolved.boltzina_root),
        "boltz_python": str(resolved.boltzina_python or ""),
        "boltz_affinity_kernels": resolved.boltz_affinity_kernels,
        "work_dir": str(resolved.work_dir),
        "fname": resolved.fname,
        "receptor_pdb": str(resolved.receptor_pdb),
        "prepared_mols": str(resolved.prepared_mols or ""),
        "skip_docking": True,
        "skip_rescoring": False,
        "docking_engine": resolved.docking_engine,
        "native_template_cif_cleanup": True,
        "score_top_n": resolved.score_top_n,
        "pose_aggregation": resolved.pose_aggregation,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "num_gpus": resolved.num_gpus,
        "gpu_ids": resolved.gpu_ids,
    }
    (staging_dir / "staging_config.json").write_text(json.dumps(config, indent=2) + "\n")


def prepare_ligands(resolved: ResolvedRun, args: argparse.Namespace) -> PreparedMolsLigandPrepResult:
    if resolved.ligand_prep != "original-boltzina":
        result = run_ligand_prep(
            input_smi=resolved.ligands,
            output_dir=resolved.output_dir / "ligands",
            cfg=LigandPrepConfig(method="original_boltzina", num_workers=max(1, args.num_workers)),
        )
        if result.prepared_mols_file is None:
            raise RuntimeError(f"{resolved.ligand_prep} ligand prep did not write prepared_mols.pkl")
        if not result.sdf_paths:
            raise RuntimeError(f"{resolved.ligand_prep} ligand prep prepared 0 ligands; see {result.audit_csv}")
        return PreparedMolsLigandPrepResult(
            sdf_paths=result.sdf_paths,
            prepared_mols_file=result.prepared_mols_file,
            audit_csv=result.audit_csv,
            selected_count=len(result.sdf_paths),
            ok_count=len(result.sdf_paths),
        )
    assert resolved.prepared_mols is not None
    result = prepare_from_prepared_mols(
        ligands=resolved.ligands,
        prepared_mols=resolved.prepared_mols,
        output_dir=resolved.output_dir / "ligands",
        ligand_start=args.ligand_start,
        ligand_end=args.ligand_end,
        force=args.force,
    )
    log.info(
        "RDKit-preserve ligand chemistry prepared: %d/%d SDFs; audit: %s",
        result.ok_count,
        result.selected_count,
        result.audit_csv,
    )
    return result


def prepare_command(args: argparse.Namespace) -> int:
    setup_logging(args.output_dir.expanduser().resolve() / "prepare.log")
    if args.ligand_prep != "original-boltzina":
        raise RuntimeError(
            f"boltzdock prepare currently supports original-boltzina production mode; "
            f"{args.ligand_prep} is reserved for explicit future/non-parity use"
        )
    if args.prepared_mols is None:
        raise RuntimeError("--ligand-prep original-boltzina requires --prepared-mols")
    result = prepare_from_prepared_mols(
        ligands=Path(args.ligands).expanduser().resolve(),
        prepared_mols=args.prepared_mols.expanduser().resolve(),
        output_dir=args.output_dir.expanduser().resolve(),
        ligand_start=args.ligand_start,
        ligand_end=args.ligand_end,
        force=args.force,
    )
    log.info("Prepared %d/%d ligands; audit: %s", result.ok_count, result.selected_count, result.audit_csv)
    return 0


def grid_command(args: argparse.Namespace) -> int:
    setup_logging(args.output_dir.expanduser().resolve() / "grid.log")
    work_dir = args.work_dir.expanduser().resolve()
    fname = resolve_fname(work_dir, args.fname)
    receptor_pdb = resolve_receptor_pdb(work_dir, fname, None)
    shim = argparse.Namespace(
        vina_config=args.vina_config,
        grid_source="manual" if args.grid_center else "auto",
        grid_center=args.grid_center,
        grid_size=args.grid_size,
        center_x=None,
        center_y=None,
        center_z=None,
        size_x=None,
        size_y=None,
        size_z=None,
    )
    grid, vina_config = resolve_grid(
        shim,
        work_dir=work_dir,
        fname=fname,
        output_dir=args.output_dir.expanduser().resolve(),
        ligands=work_dir,
    )
    (args.output_dir.expanduser().resolve() / "grid_config.json").write_text(json.dumps(grid, indent=2) + "\n")
    log.info("Grid written: %s", vina_config)
    return 0


def config_command(args: argparse.Namespace) -> int:
    output = args.output.expanduser().resolve()
    cfg: dict[str, Any] = {}
    work_dir = args.work_dir.expanduser().resolve() if args.work_dir else None
    fname = args.fname
    if work_dir:
        cfg["work_dir"] = str(work_dir)
        fname = resolve_fname(work_dir, fname)
    if fname:
        cfg["fname"] = fname

    # Fresh-target inputs. Keys match what `run --config` reads back
    # (see CONFIG_PATH_DEFAULTS/CONFIG_VALUE_DEFAULTS): sequence_file, yaml, sequence.
    if args.sequence:
        cfg["sequence"] = args.sequence
    if args.sequence_file:
        cfg["sequence_file"] = str(args.sequence_file.expanduser().resolve())
    if args.yaml_input:
        cfg["yaml"] = str(args.yaml_input.expanduser().resolve())

    receptor_pdb = args.receptor_pdb.expanduser().resolve() if args.receptor_pdb else None
    if receptor_pdb is None and work_dir and fname:
        inferred = work_dir / "predictions" / fname / f"{fname}_model_0_protein.pdb"
        if inferred.is_file():
            receptor_pdb = inferred.resolve()
    if receptor_pdb:
        cfg["receptor_pdb"] = str(receptor_pdb)

    optional_paths = {
        "grid_config": args.vina_config,
        "receptor_pdbqt": args.receptor_pdbqt,
        "prepared_mols_file": args.prepared_mols_file,
        "output_dir": args.output_dir,
    }
    for key, value in optional_paths.items():
        if value:
            cfg[key] = str(value.expanduser().resolve())

    optional_values = {
        "docking_engine": args.docking_engine,
        "search_mode": args.search_mode,
        "num_poses": args.num_poses,
        "score_top_n": args.score_top_n,
        "pose_aggregation": args.pose_aggregation,
        "num_gpus": args.num_gpus,
        "gpu_ids": args.gpu_ids,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "batch_size_unidock": args.batch_size_unidock,
        "unidock_run_batch_size": args.unidock_run_batch_size,
        "unidock_cpu_workers": args.unidock_cpu_workers,
        "ligand_prep": args.ligand_prep,
        "skip_rescoring": args.skip_rescoring,
    }
    for key, value in optional_values.items():
        if value is not None:
            cfg[key] = value

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"Wrote {output}")
    return 0


def setup_command(args: argparse.Namespace) -> int:
    output_dir = args.output_dir.expanduser().resolve()
    setup_logging(output_dir / "setup.log")
    output_dir.mkdir(parents=True, exist_ok=True)
    actions: list[dict[str, str]] = []
    if args.all:
        actions.append(setup_python_runtime(args, phase="pre_tools"))
    if args.all or args.download_models:
        actions.append(setup_boltz_model_cache(args))
    if args.all or args.install_unidock:
        actions.append(setup_unidock(args))
    if args.all or args.install_vina:
        actions.append(setup_vina(args))
    if args.all or args.install_maxit:
        actions.append(setup_maxit(args))
    if args.all or args.install_openbabel:
        actions.append(setup_openbabel(args))
    if args.all or args.install_meeko:
        actions.append(setup_meeko(args))
    if args.all or args.install_diffdock:
        actions.append(setup_diffdock(args))
    if args.all:
        actions.append(setup_python_runtime(args, phase="post_tools"))

    rows = build_setup_report_rows()
    for row in rows:
        log.info(
            "%-18s %-7s %-24s %s",
            row["tool"],
            "OK" if row["ok"] else "MISSING",
            row["category"],
            row["resolved"],
        )

    report = output_dir / "setup_report.csv"
    with report.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["tool", "category", "required", "resolved", "ok", "message"])
        writer.writeheader()
        writer.writerows(rows)
    if actions:
        action_report = output_dir / "setup_actions.csv"
        with action_report.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["action", "status", "path", "message"])
            writer.writeheader()
            writer.writerows(actions)

    if args.dry_run:
        return 0

    failed_actions = [row for row in actions if row["status"] == "failed"]
    missing_required = [row for row in rows if row["required"] == "yes" and not row["ok"]] if args.all else []
    if failed_actions or missing_required:
        log.error("BoltzDock setup did not complete the requested requirements.")
        for row in failed_actions:
            log.error("Failed action: %s (%s)", row["action"], row["message"])
        for row in missing_required:
            log.error("Missing required tool: %s (%s)", row["tool"], row["message"])
        return 1

    if args.all:
        log.info("BoltzDock setup complete: all requested BoltzDock workflow requirements are OK.")
    else:
        log.info("BoltzDock setup check complete.")
    return 0


def python_module_import_status(python: Optional[Path], module: str) -> str:
    if not python:
        return ""
    try:
        subprocess.run(
            [str(python), "-c", f"import {module}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return f"importable via {python}"


def build_setup_report_rows() -> list[dict[str, Any]]:
    boltz_python = resolve_optional_boltz_python()
    python_runtime = python_runtime_status()
    checks = [
        ("python_runtime", "required_default", True, python_runtime, "Active Python must import numpy, numba, gemmi, and boltz"),
        ("boltz", "required_default", True, _optional_boltz_executable_for_setup(), "Boltz executable for fresh-target prediction"),
        ("boltz_python", "required_default", True, str(boltz_python or ""), "Python executable with Boltz runtime"),
        ("boltz_affinity_root", "required_default", True, str(resolve_optional_boltz_affinity_root() or ""), "Boltz-2 affinity backend root"),
        ("gemmi_python_module", "required_default", True, python_module_import_status(boltz_python, "gemmi"), "Python gemmi module for mmCIF/PDB handling in boltz_python"),
        ("unidock", "required_default", True, resolve_optional_unidock(), "Uni-Dock executable for the default docking engine"),
        ("unidock_tools_python", "required_default", True, resolve_optional_unidock_tools_python(), "Uni-Dock Python wrapper API unidock_tools.application.unidock_pipeline"),
        ("maxit", "required_default", True, str(resolve_optional_maxit() or ""), "MAXIT executable for full Boltz-2 rescoring structure conversion/validation"),
        ("obabel", "required_default", True, resolve_optional_obabel(), "Open Babel executable for structure conversion fallback and ligand/receptor format handling"),
        ("meeko", "required_default", True, resolve_optional_meeko(), "Meeko receptor preparation tools including mk_prepare_receptor.py and ProDy"),
        ("cuda", "required_default", True, shutil.which("nvidia-smi") or "", "CUDA/NVIDIA runtime visible through nvidia-smi"),
        ("vina", "required_engine", True, resolve_optional_vina(), "AutoDock Vina executable for --docking-engine vina"),
        ("diffdock_root", "required_engine", True, str(resolve_optional_diffdock_root() or ""), "DiffDock checkout for --docking-engine diffdock"),
        ("diffdock_python", "required_engine", True, str(resolve_optional_diffdock_python() or ""), "DiffDock Python executable for --docking-engine diffdock"),
    ]
    rows: list[dict[str, Any]] = []
    for tool, category, required, value, message in checks:
        ok = setup_value_ok(str(value))
        rows.append({
            "tool": tool,
            "category": category,
            "required": "yes" if required else "no",
            "resolved": str(value),
            "ok": ok,
            "message": "" if ok else message,
        })
    return rows


def setup_value_ok(value: str) -> bool:
    if not value:
        return False
    if value.startswith("MISSING:"):
        return False
    if value.startswith("/"):
        return Path(value).expanduser().exists()
    return True


def python_runtime_status() -> str:
    code = """
import sys
from importlib.metadata import requires

import numpy
from packaging.requirements import Requirement

for requirement in map(Requirement, requires("boltz") or []):
    if requirement.name.lower() == "numpy" and numpy.__version__ not in requirement.specifier:
        raise RuntimeError(f"Boltz requires {requirement}; found numpy {numpy.__version__}")

# Exercise compiled extensions as well as importing the packages.
import pandas as pd
pd.DataFrame({'a': [1, 2], 'b': ['x', 'y']}).to_dict()

from scipy.interpolate import make_interp_spline
make_interp_spline([0, 1, 2, 3], [0, 1, 4, 9])

import numba
@numba.njit
def _numba_smoke(x):
    total = 0.0
    for i in range(x.shape[0]):
        total += x[i]
    return total
_numba_smoke(numpy.arange(3.0))

import gemmi
import boltz.main
print(f'python={sys.executable}; numpy={numpy.__version__}; scipy={__import__("scipy").__version__}; pandas={pd.__version__}; numba={numba.__version__}; gemmi={getattr(gemmi, "__version__", "unknown")}')
"""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        detail = ""
        if isinstance(exc, subprocess.CalledProcessError):
            detail = (exc.stderr or exc.stdout or "").strip().splitlines()[-1:]
            detail = detail[0] if detail else str(exc)
        else:
            detail = str(exc)
        return f"MISSING: {detail}"
    return proc.stdout.strip() or f"python={sys.executable}"


def setup_python_runtime(args: argparse.Namespace, phase: str) -> dict[str, str]:
    status = python_runtime_status()
    action = f"repair_python_runtime_{phase}"
    if not status.startswith("MISSING:"):
        log.info("Python runtime OK (%s): %s", phase, status)
        return {"action": action, "status": "ok", "path": sys.executable, "message": status}

    # Use the same dependency constraints as the documented installation.
    install_cmd = [sys.executable, "-m", "pip", "install", "-e", str(REPO_ROOT)]
    if args.dry_run:
        message = f"would run `{shlex.join(install_cmd)}`; current status: {status}"
        log.info(message)
        return {"action": action, "status": "dry_run", "path": sys.executable, "message": message}

    log.warning("Python runtime check failed (%s): %s", phase, status)
    try:
        log.info("Installing BoltzDock dependencies: %s", shlex.join(install_cmd))
        subprocess.run(install_cmd, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        message = f"Python runtime repair failed: {exc}"
        log.error(message)
        return {"action": action, "status": "failed", "path": sys.executable, "message": message}

    repaired = python_runtime_status()
    if repaired.startswith("MISSING:"):
        message = f"Python runtime is still invalid after repair: {repaired}"
        log.error(message)
        return {"action": action, "status": "failed", "path": sys.executable, "message": message}
    log.info("Python runtime repaired (%s): %s", phase, repaired)
    return {"action": action, "status": "ok", "path": sys.executable, "message": repaired}


def _optional_boltz_executable_for_setup() -> str:
    try:
        return resolve_boltz_executable(None)
    except RuntimeError:
        return ""


def quarantine_incompatible_boltz_ccd_cache(cache: Path, python: Path) -> Optional[str]:
    ccd = cache / "ccd.pkl"
    if not ccd.exists():
        return None
    probe = (
        "import pickle, sys\n"
        "from pathlib import Path\n"
        "from boltz.data.mol import get_symmetries\n"
        f"ccd = Path({str(ccd)!r})\n"
        "with ccd.open('rb') as handle:\n"
        "    mols = pickle.load(handle)\n"
        "sample = dict(list(mols.items())[:64]) if isinstance(mols, dict) else {}\n"
        "if sample:\n"
        "    get_symmetries(sample)\n"
    )
    proc = subprocess.run(
        [str(python), "-c", probe],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=60,
    )
    combined = f"{proc.stdout}\n{proc.stderr}"
    incompatible_markers = (
        "Depickling from a version number",
        "higher than our version",
        "probably won't work",
    )
    if proc.returncode == 0 and not any(marker in combined for marker in incompatible_markers):
        return None

    replacement = ccd.with_name(f"{ccd.name}.incompatible.{os.getpid()}")
    counter = 1
    while replacement.exists():
        replacement = ccd.with_name(f"{ccd.name}.incompatible.{os.getpid()}.{counter}")
        counter += 1
    ccd.replace(replacement)
    reason = combined.strip().splitlines()[-1] if combined.strip() else f"exit {proc.returncode}"
    return f"moved incompatible Boltz CCD cache {ccd} -> {replacement}; reason: {reason}"


def setup_boltz_model_cache(args: argparse.Namespace) -> dict[str, str]:
    cache = (
        args.cache.expanduser().resolve()
        if args.cache
        else Path(os.environ.get("BOLTZ_CACHE", Path.home() / ".boltz")).expanduser().resolve()
    )
    if args.dry_run:
        log.info("Would download Boltz model weights into %s", cache)
        return {"action": "download_boltz_models", "status": "dry_run", "path": str(cache), "message": ""}
    cache.mkdir(parents=True, exist_ok=True)
    python = resolve_boltz_python(None)
    cache_message = ""
    try:
        cache_message = quarantine_incompatible_boltz_ccd_cache(cache, python) or ""
        if cache_message:
            log.warning(cache_message)
    except Exception as exc:
        log.warning("Could not validate Boltz CCD cache before setup: %s", exc)

    code = (
        "from pathlib import Path\n"
        "from boltz.main import download_boltz1, download_boltz2\n"
        f"cache = Path({str(cache)!r})\n"
        "download_boltz1(cache)\n"
        "download_boltz2(cache)\n"
    )
    try:
        subprocess.run([str(python), "-c", code], check=True)
        post_message = quarantine_incompatible_boltz_ccd_cache(cache, python) or ""
        if post_message:
            log.warning(post_message)
            subprocess.run([str(python), "-c", code], check=True)
        log.info("Boltz model cache ready: %s", cache)
        return {"action": "download_boltz_models", "status": "ok", "path": str(cache), "message": cache_message}
    except Exception as exc:
        log.error("Boltz model download failed: %s", exc)
        return {"action": "download_boltz_models", "status": "failed", "path": str(cache), "message": str(exc)}



def setup_openbabel(args: argparse.Namespace) -> dict[str, str]:
    existing = resolve_optional_obabel()
    if existing:
        log.info("Open Babel already available: %s", existing)
        return {"action": "install_openbabel", "status": "ok", "path": existing, "message": "already installed"}

    installer = resolve_conda_installer()
    if args.dry_run:
        message = "" if installer else "conda, mamba, or micromamba not found"
        log.info("Would install Open Babel with conda-forge into the active environment")
        return {"action": "install_openbabel", "status": "dry_run", "path": installer or "", "message": message}

    if not installer:
        message = (
            "Open Babel `obabel` is missing and no conda/mamba/micromamba installer was found. "
            "Install manually with `conda install -y -c conda-forge openbabel`, or set "
            "BOLTZDOCK_OBABEL_BINARY=/path/to/obabel."
        )
        log.error(message)
        return {"action": "install_openbabel", "status": "failed", "path": "", "message": message}

    cmd = [installer, "install", "-y", "-p", sys.prefix, "-c", "conda-forge", "openbabel"]
    try:
        log.info("Installing Open Babel: %s", shlex.join(cmd))
        subprocess.run(cmd, check=True)
        installed = resolve_optional_obabel()
        if not installed:
            raise RuntimeError(
                "conda-forge install completed, but `obabel` was not found. "
                "Activate the target environment or set BOLTZDOCK_OBABEL_BINARY."
            )
        subprocess.run([installed, "-V"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=30)
        log.info("Open Babel ready: %s", installed)
        return {"action": "install_openbabel", "status": "ok", "path": installed, "message": ""}
    except Exception as exc:  # noqa: BLE001
        message = (
            f"Open Babel installation failed: {exc}. Install manually with "
            "`conda install -y -c conda-forge openbabel`, or set "
            "BOLTZDOCK_OBABEL_BINARY=/path/to/obabel."
        )
        log.error(message)
        return {"action": "install_openbabel", "status": "failed", "path": installer, "message": message}


def setup_vina(args: argparse.Namespace) -> dict[str, str]:
    existing = resolve_optional_vina()
    if existing:
        log.info("AutoDock Vina already available: %s", existing)
        return {"action": "install_vina", "status": "ok", "path": existing, "message": "already installed"}

    installer = resolve_conda_installer()
    if args.dry_run:
        message = "" if installer else "conda, mamba, or micromamba not found"
        log.info("Would install AutoDock Vina with conda-forge into the active environment")
        return {"action": "install_vina", "status": "dry_run", "path": installer or "", "message": message}

    if not installer:
        message = (
            "AutoDock Vina is missing and no conda/mamba/micromamba installer was found. "
            "Install manually with `conda install -y -c conda-forge vina`, or set "
            "BOLTZDOCK_VINA_BINARY=/path/to/vina."
        )
        log.error(message)
        return {"action": "install_vina", "status": "failed", "path": "", "message": message}

    cmd = [installer, "install", "-y", "-p", sys.prefix, "-c", "conda-forge", "vina"]
    try:
        log.info("Installing AutoDock Vina: %s", shlex.join(cmd))
        subprocess.run(cmd, check=True)
        installed = resolve_optional_vina()
        if not installed:
            raise RuntimeError(
                "conda-forge install completed, but `vina` was not found. "
                "Activate the target environment or set BOLTZDOCK_VINA_BINARY."
            )
        subprocess.run([installed, "--help"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=30)
        log.info("AutoDock Vina ready: %s", installed)
        return {"action": "install_vina", "status": "ok", "path": installed, "message": ""}
    except Exception as exc:  # noqa: BLE001
        message = (
            f"AutoDock Vina installation failed: {exc}. Install manually with "
            "`conda install -y -c conda-forge vina`, or set "
            "BOLTZDOCK_VINA_BINARY=/path/to/vina."
        )
        log.error(message)
        return {"action": "install_vina", "status": "failed", "path": installer, "message": message}


def setup_diffdock(args: argparse.Namespace) -> dict[str, str]:
    root = resolve_optional_diffdock_root()
    python = resolve_optional_diffdock_python()
    if root and python:
        log.info("DiffDock checkout available: %s", root)
        log.info("DiffDock Python available: %s", python)
        return {"action": "check_diffdock", "status": "ok", "path": str(root), "message": f"python={python}"}

    if args.dry_run:
        log.info("Would check DiffDock root and Python executable")
        return {
            "action": "check_diffdock",
            "status": "dry_run",
            "path": str(root or ""),
            "message": "DiffDock root/Python must be supplied or installed separately",
        }

    missing = []
    if not root:
        missing.append("DiffDock checkout containing inference.py")
    if not python:
        missing.append("DiffDock Python executable")
    message = (
        "DiffDock setup is missing: "
        + ", ".join(missing)
        + ". Install DiffDock from https://github.com/gcorso/DiffDock, create its environment from "
        "DiffDock/environment.yml, then set BOLTZDOCK_DIFFDOCK_ROOT and BOLTZDOCK_DIFFDOCK_PYTHON."
    )
    log.error(message)
    return {"action": "check_diffdock", "status": "failed", "path": str(root or ""), "message": message}


def setup_unidock(args: argparse.Namespace) -> dict[str, str]:
    existing = resolve_optional_unidock()
    if existing:
        log.info("Uni-Dock already available: %s", existing)
        return {"action": "install_unidock", "status": "ok", "path": existing, "message": "already installed"}

    installer = resolve_conda_installer()
    tool_env = default_unidock_tool_env()
    if args.dry_run:
        message = "" if installer else "conda, mamba, or micromamba not found"
        log.info("Would install Uni-Dock with conda-forge into isolated tool environment: %s", tool_env)
        return {"action": "install_unidock", "status": "dry_run", "path": str(tool_env), "message": message}

    if not installer:
        message = (
            "Uni-Dock executable is missing and no conda/mamba/micromamba installer was found. "
            "Install Uni-Dock in a separate environment, then set "
            "BOLTZDOCK_UNIDOCK_BINARY=/path/to/unidock."
        )
        log.error(message)
        return {"action": "install_unidock", "status": "failed", "path": "", "message": message}

    tool_env.parent.mkdir(parents=True, exist_ok=True)
    cmd = [installer, "create", "-y", "-p", str(tool_env), "-c", "conda-forge", "unidock"]
    if tool_env.exists():
        cmd = [installer, "install", "-y", "-p", str(tool_env), "-c", "conda-forge", "unidock"]
    try:
        log.info("Installing Uni-Dock into isolated tool environment: %s", shlex.join(cmd))
        subprocess.run(cmd, check=True)
        installed = resolve_optional_unidock()
        if not installed:
            candidate = tool_env / "bin" / "unidock"
            if candidate.is_file() and os.access(candidate, os.X_OK):
                installed = str(candidate.resolve())
        if not installed:
            raise RuntimeError(
                "conda-forge install completed, but `unidock` was not found. "
                "Set BOLTZDOCK_UNIDOCK_BINARY=/path/to/unidock."
            )
        subprocess.run([installed, "--help"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=30)
        log.info("Uni-Dock ready: %s", installed)
        return {"action": "install_unidock", "status": "ok", "path": installed, "message": ""}
    except Exception as exc:  # noqa: BLE001
        message = (
            f"Uni-Dock installation failed: {exc}. Install Uni-Dock in a separate environment, "
            "or set BOLTZDOCK_UNIDOCK_BINARY=/path/to/unidock."
        )
        log.error(message)
        return {"action": "install_unidock", "status": "failed", "path": str(tool_env), "message": message}


def default_unidock_tool_env() -> Path:
    return Path(os.environ.get("BOLTZDOCK_UNIDOCK_ENV", Path.home() / ".boltzdock" / "tools" / "unidock-env")).expanduser()


def resolve_conda_installer() -> str:
    for name in ("mamba", "micromamba", "conda"):
        found = shutil.which(name)
        if found:
            return found
    return ""



def setup_meeko(args: argparse.Namespace) -> dict[str, str]:
    existing = resolve_optional_meeko()
    if existing:
        log.info("Meeko ready: %s", existing)
        return {"action": "install_meeko", "status": "ok", "path": existing, "message": "already installed"}
    installer = resolve_conda_installer()
    if args.dry_run:
        message = "would install meeko and prody from conda-forge" if installer else "no conda/mamba installer found"
        return {"action": "install_meeko", "status": "dry_run", "path": installer or "", "message": message}
    if installer is None:
        message = (
            "Meeko `mk_prepare_receptor.py` is missing and no conda/mamba/micromamba installer was found. "
            "Install manually with `conda install -y -c conda-forge meeko prody`, or ensure mk_prepare_receptor.py is on PATH."
        )
        log.error(message)
        return {"action": "install_meeko", "status": "failed", "path": "", "message": message}
    cmd = [installer, "install", "-y", "-p", sys.prefix, "-c", "conda-forge", "meeko", "prody"]
    try:
        subprocess.run(cmd, check=True)
        ensure_active_python_bin_on_path()
        installed = resolve_optional_meeko()
        if not installed:
            message = (
                "conda-forge install completed, but `mk_prepare_receptor.py` was not found. "
                "Install manually with `conda install -y -c conda-forge meeko prody`, or ensure it is on PATH."
            )
            log.error(message)
            return {"action": "install_meeko", "status": "failed", "path": "", "message": message}
        log.info("Meeko ready: %s", installed)
        return {"action": "install_meeko", "status": "ok", "path": installed, "message": ""}
    except Exception as exc:  # noqa: BLE001
        message = (
            f"Meeko installation failed: {exc}. Try `conda install -y -c conda-forge meeko prody`, "
            "or ensure mk_prepare_receptor.py is on PATH."
        )
        log.error(message)
        return {"action": "install_meeko", "status": "failed", "path": installer, "message": message}


def resolve_optional_meeko() -> str:
    for name in ("mk_prepare_receptor.py", "mk_prepare_receptor"):
        active_env_binary = Path(sys.prefix) / "bin" / name
        if active_env_binary.is_file() and os.access(active_env_binary, os.X_OK):
            return str(active_env_binary.resolve())
        found = shutil.which(name)
        if found:
            return found
    return ""


def resolve_optional_obabel() -> str:
    env_binary = os.environ.get("BOLTZDOCK_OBABEL_BINARY") or os.environ.get("OBABEL_BINARY")
    if env_binary:
        path = Path(env_binary).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return str(path.resolve())
    active_env_binary = Path(sys.prefix) / "bin" / "obabel"
    if active_env_binary.is_file() and os.access(active_env_binary, os.X_OK):
        return str(active_env_binary.resolve())
    found = shutil.which("obabel")
    return str(Path(found).resolve()) if found else ""


def resolve_optional_unidock_tools_python() -> str:
    vendor_api = REPO_ROOT / "vendor" / "unidock_tools" / "application" / "unidock_pipeline.py"
    if vendor_api.is_file():
        return str(vendor_api.resolve())
    try:
        spec = importlib.util.find_spec("unidock_tools.application.unidock_pipeline")
    except (ImportError, ModuleNotFoundError, AttributeError):
        spec = None
    if spec and spec.origin:
        return str(spec.origin)
    return ""


def resolve_optional_unidock() -> str:
    env_binary = os.environ.get("BOLTZDOCK_UNIDOCK_BINARY") or os.environ.get("UNIDOCK_BINARY")
    if env_binary:
        path = Path(env_binary).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return str(path.resolve())
    active_env_binary = Path(sys.prefix) / "bin" / "unidock"
    if active_env_binary.is_file() and os.access(active_env_binary, os.X_OK):
        return str(active_env_binary.resolve())
    isolated_binary = default_unidock_tool_env() / "bin" / "unidock"
    if isolated_binary.is_file() and os.access(isolated_binary, os.X_OK):
        return str(isolated_binary.resolve())
    found = shutil.which("unidock")
    return str(Path(found).resolve()) if found else ""


def resolve_optional_vina() -> str:
    env_binary = os.environ.get("BOLTZDOCK_VINA_BINARY")
    if env_binary:
        path = Path(env_binary).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return str(path.resolve())
    active_env_binary = Path(sys.prefix) / "bin" / "vina"
    if active_env_binary.is_file() and os.access(active_env_binary, os.X_OK):
        return str(active_env_binary.resolve())
    found = shutil.which("vina")
    return str(Path(found).resolve()) if found else ""


def setup_maxit(args: argparse.Namespace) -> dict[str, str]:
    install_parent = (
        args.maxit_dir.expanduser().resolve()
        if args.maxit_dir
        else (Path.home() / ".boltzdock" / "tools").resolve()
    )
    maxit_root = install_parent / "maxit-v11.300-prod-src"
    maxit_bin = maxit_root / "bin" / "maxit"
    if maxit_bin.is_file() and os.access(maxit_bin, os.X_OK):
        log.info("MAXIT already installed: %s", maxit_bin)
        return {"action": "install_maxit", "status": "ok", "path": str(maxit_root), "message": "already installed"}
    if args.dry_run:
        log.info("Would download/build MAXIT under %s", install_parent)
        return {"action": "install_maxit", "status": "dry_run", "path": str(maxit_root), "message": ""}
    install_parent.mkdir(parents=True, exist_ok=True)
    archive = install_parent / "maxit-v11.300-prod-src.tar.gz"
    url = "https://sw-tools.rcsb.org/apps/MAXIT/maxit-v11.300-prod-src.tar.gz"
    try:
        if not archive.is_file():
            log.info("Downloading MAXIT: %s", url)
            urllib.request.urlretrieve(url, archive)
        if not maxit_root.is_dir():
            log.info("Extracting MAXIT: %s", archive)
            with tarfile.open(archive) as tar:
                tar.extractall(install_parent)
        tools_ok, tools_message = ensure_maxit_build_tools(args)
        if not tools_ok:
            raise RuntimeError(tools_message)
        prepare_maxit_platform(maxit_root)
        log.info("Building MAXIT in %s", maxit_root)
        subprocess.run(["make"], cwd=maxit_root, check=True)
        if not maxit_bin.is_file():
            raise RuntimeError(f"MAXIT build did not produce {maxit_bin}")
        log.info("MAXIT ready: %s", maxit_bin)
        log.info("Set BOLTZDOCK_MAXIT_ROOT=%s", maxit_root)
        return {"action": "install_maxit", "status": "ok", "path": str(maxit_root), "message": ""}
    except Exception as exc:
        message = (
            f"MAXIT installation failed: {exc}. Source directory: {maxit_root}. "
            f"Try `cd {maxit_root} && make`, install system build tools if needed, "
            f"then set BOLTZDOCK_MAXIT_ROOT={maxit_root}."
        )
        log.error(message)
        return {"action": "install_maxit", "status": "failed", "path": str(maxit_root), "message": message}


def ensure_maxit_build_tools(args: argparse.Namespace) -> tuple[bool, str]:
    """Ensure MAXIT source-build tools are available.

    RCSB MAXIT is distributed as source and its parser build needs bison/flex
    in addition to make and C/C++ compilers. Minimal user environments often
    have gcc/make but not bison/flex, so setup --all installs missing tools
    into the active Conda environment when possible.
    """
    required = {
        "make": "make",
        "gcc": "c-compiler",
        "g++": "cxx-compiler",
        "bison": "bison",
        "flex": "flex",
        "perl": "perl",
    }
    missing = [cmd for cmd in required if not shutil.which(cmd)]
    if not missing:
        return True, ""

    installer = resolve_conda_installer()
    packages = list(dict.fromkeys(required[cmd] for cmd in missing))
    install_hint = f"conda install -y -c conda-forge {' '.join(packages)}"
    if args.dry_run:
        log.info("Would install MAXIT build tools: %s", ", ".join(packages))
        return True, ""
    if not installer:
        return (
            False,
            "MAXIT build tools are missing: "
            f"{', '.join(missing)}. Install them with `{install_hint}` or system packages, "
            "then rerun `boltzdock setup --all`.",
        )

    cmd = [installer, "install", "-y", "-p", sys.prefix, "-c", "conda-forge", *packages]
    log.info("Installing MAXIT build tools: %s", shlex.join(cmd))
    subprocess.run(cmd, check=True)
    still_missing = [cmd for cmd in required if not shutil.which(cmd)]
    if still_missing:
        return (
            False,
            "MAXIT build tool installation completed, but these commands are still missing from PATH: "
            f"{', '.join(still_missing)}. Reactivate the environment or install them manually with `{install_hint}`.",
        )
    return True, ""



def prepare_maxit_platform(maxit_root: Path) -> None:
    """Work around RCSB MAXIT platform detection on modern Linux GCC.

    MAXIT v11.300's ``etc/platform.sh`` maps Linux GCC 8-11 to the bundled
    ``make.platform.gnu8`` file but leaves newer GCC versions as ``unknown``.
    Patch that script so the top-level MAXIT ``make`` can rerun platform
    detection successfully on GCC 12+.
    """
    if platform.system().lower() != "linux":
        return
    etc_dir = maxit_root / "etc"
    platform_script = etc_dir / "platform.sh"
    gnu8 = etc_dir / "make.platform.gnu8"
    if not platform_script.is_file() or not gnu8.is_file():
        return

    gnu8_text = gnu8.read_text(errors="replace")
    warning_marker = "BoltzDock setup disables MAXIT warnings-as-errors"
    if warning_marker not in gnu8_text and "WARNINGS_AS_ERRORS=-Werror" in gnu8_text:
        gnu8.write_text(
            gnu8_text.replace(
                "WARNINGS_AS_ERRORS=-Werror",
                f"# {warning_marker} for modern compilers.\nWARNINGS_AS_ERRORS=",
            ),
            encoding="utf-8",
        )

    marker = "BoltzDock setup fallback for modern Linux/GCC"
    text = platform_script.read_text(errors="replace")
    if marker not in text:
        needle = 'if [ "$sysid" = "unknown" ] ; then\n'
        fallback = (
            '# BoltzDock setup fallback for modern Linux/GCC.\n'
            'if [ "$sysid" = "unknown" ] && [ "$(uname -s)" = "Linux" ]; then\n'
            '   gcc_major=$(gcc -dumpversion 2>/dev/null | cut -d. -f1)\n'
            '   case "$gcc_major" in\n'
            '      1[2-9]|[2-9][0-9]*) sysid="gnu8" ;;\n'
            '   esac\n'
            'fi\n\n'
        )
        if needle in text:
            platform_script.write_text(text.replace(needle, fallback + needle), encoding="utf-8")
            platform_script.chmod(0o755)
        else:
            log.info("MAXIT platform.sh layout was unexpected; using Makefile.platform fallback only")

    try:
        subprocess.run(["bash", "platform.sh"], cwd=etc_dir, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        platform_file = etc_dir / "Makefile.platform"
        log.info("MAXIT platform.sh did not recognize this Linux/GCC version; using bundled make.platform.gnu8")
        shutil.copyfile(gnu8, platform_file)
        with platform_file.open("a") as handle:
            handle.write("\n# Added by BoltzDock setup fallback for modern Linux/GCC\n")
            handle.write("EXPORT=perl ../../etc/fileUpdate.pl\n")
            handle.write("EXPORT_LIST=../../etc/export_list\n")
            handle.write("EXPORT_DIR=export_dir\n")


def resolve_optional_boltz_affinity_root() -> Optional[Path]:
    try:
        return resolve_boltz_affinity_root(None)
    except RuntimeError:
        return None


def resolve_optional_boltz_python() -> Optional[Path]:
    try:
        return resolve_boltz_python(None)
    except RuntimeError:
        return None


def resolve_optional_maxit() -> Optional[Path]:
    candidates: list[Path] = []
    env_root = os.environ.get("BOLTZDOCK_MAXIT_ROOT") or os.environ.get("RCSBROOT")
    if env_root:
        root = Path(env_root).expanduser()
        candidates.extend([root / "bin" / "maxit", root / "maxit-v10.1" / "bin" / "maxit"])
    found = shutil.which("maxit")
    if found:
        candidates.append(Path(found))
    setup_root = Path.home() / ".boltzdock" / "tools" / "maxit-v11.300-prod-src"
    legacy_root = Path.home() / ".boltzina" / "maxit-v11.300-prod-src"
    for default_root in (setup_root, legacy_root):
        candidates.extend([default_root / "bin" / "maxit", default_root / "maxit-v10.1" / "bin" / "maxit"])
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()
    return None


def resolve_optional_diffdock_root() -> Optional[Path]:
    candidates: list[Path] = []
    env_root = os.environ.get("BOLTZDOCK_DIFFDOCK_ROOT")
    if env_root:
        candidates.append(Path(env_root).expanduser())
    candidates.extend([
        REPO_ROOT.parent / "DiffDock",
        Path.home() / "methods" / "DiffDock",
        Path.home() / ".boltzdock" / "tools" / "DiffDock",
    ])
    for candidate in candidates:
        if (candidate / "inference.py").is_file() and (candidate / "default_inference_args.yaml").is_file():
            return candidate.resolve()
    return None


def resolve_optional_diffdock_python() -> Optional[Path]:
    candidates: list[Path] = []
    env_python = os.environ.get("BOLTZDOCK_DIFFDOCK_PYTHON")
    if env_python:
        candidates.append(Path(env_python).expanduser())
    candidates.append(Path.home() / "miniconda3" / "envs" / "diffdock" / "bin" / "python")
    candidates.append(Path(sys.executable))
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()
    return None


def print_summary(resolved: ResolvedRun) -> None:
    log.info("BoltzDock run resolved")
    log.info("  ligands: %s", resolved.ligands)
    log.info("  work_dir: %s", resolved.work_dir)
    log.info("  output_dir: %s", resolved.output_dir)
    log.info("  fname: %s", resolved.fname)
    log.info("  receptor_pdb: %s", resolved.receptor_pdb)
    log.info("  receptor_for_docking: %s", resolved.receptor_for_docking)
    log.info("  ligand_prep: %s", resolved.ligand_prep)
    log.info("  scorer: %s", "none (rescoring skipped)" if resolved.skip_rescoring else SCORER_NAME)
    log.info("  docking_engine: %s", resolved.docking_engine)
    if resolved.docking_engine == "unidock":
        log.info("  unidock_binary: %s", resolved.unidock_binary)
        log.info("  Uni-Dock search_mode: %s", resolved.search_mode)
        log.info("  Uni-Dock exhaustiveness: %s", resolved.exhaustiveness)
        log.info("  Uni-Dock max_step: %s", resolved.max_step)
        log.info("  Uni-Dock internal batch_size: %s", resolved.batch_size_unidock)
        log.info("  Uni-Dock memory-safe run batch_size: %s", resolved.unidock_run_batch_size)
        log.info("  Uni-Dock CPU worker cap: %s", resolved.unidock_cpu_workers)
    elif resolved.docking_engine == "vina":
        log.info("  vina_binary: %s", resolved.vina_binary or "auto")
        log.info("  Vina num_modes: %s", resolved.num_poses)
        log.info("  Vina cpu per ligand: %s", resolved.vina_cpu)
    elif resolved.docking_engine == "diffdock":
        log.info("  diffdock_root: %s", resolved.diffdock_root)
        log.info("  diffdock_python: %s", resolved.diffdock_python or "auto")
        log.info("  DiffDock samples_per_complex: %s", resolved.num_poses)
    log.info(
        "  num_poses: %s; score_top_n: %s; pose_aggregation: %s",
        resolved.num_poses,
        resolved.score_top_n,
        resolved.pose_aggregation,
    )


def main(argv: list[str] | None = None) -> int:
    ensure_active_python_bin_on_path()
    parser = build_parser()
    raw_argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(strip_deprecated_scorer_arg(raw_argv))
    try:
        return args.func(args)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


def strip_deprecated_scorer_arg(argv: list[str]) -> list[str]:
    """Ignore the removed legacy scorer switch from already-running launchers."""
    option = "--" + "scorer"
    cleaned: list[str] = []
    skip_next = False
    for item in argv:
        if skip_next:
            skip_next = False
            continue
        if item == option:
            skip_next = True
            continue
        if item.startswith(option + "="):
            continue
        cleaned.append(item)
    return cleaned


if __name__ == "__main__":
    raise SystemExit(main())
