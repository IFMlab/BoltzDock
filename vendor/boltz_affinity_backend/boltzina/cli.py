#!/usr/bin/env python3
"""Production Boltzina CLI."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from boltzina.scripts.setup_boltzina_target import setup_target  # noqa: E402
from boltzina_main import Boltzina  # noqa: E402

RCSBROOT = Path(os.environ.get("RCSBROOT", Path.home() / ".boltzina/maxit-v11.300-prod-src"))
RUNTIME_PATH_PREFIX = [
    RCSBROOT / "bin",
    Path(sys.executable).parent,
    ROOT / "bin",
]


def _ensure_runtime_environment() -> None:
    os.environ["RCSBROOT"] = str(RCSBROOT)
    existing = os.environ.get("PATH", "")
    parts = [str(path) for path in RUNTIME_PATH_PREFIX]
    os.environ["PATH"] = ":".join(parts + ([existing] if existing else []))


def _strict_runtime_preflight(vina_binary: str | None) -> None:
    errors: list[str] = []

    print("Runtime preflight:")
    print(f"  RCSBROOT={os.environ.get('RCSBROOT', '') or 'NOT SET'}")
    if os.environ.get("RCSBROOT") != str(RCSBROOT):
        errors.append(f"RCSBROOT must be {RCSBROOT}")
    elif not RCSBROOT.is_dir():
        errors.append(f"RCSBROOT directory missing: {RCSBROOT}")

    mk_prepare = shutil.which("mk_prepare_receptor.py")
    print(f"  which mk_prepare_receptor.py: {mk_prepare or 'NOT FOUND'}")
    if not mk_prepare:
        errors.append("mk_prepare_receptor.py not found on PATH")

    maxit = shutil.which("maxit")
    print(f"  which maxit: {maxit or 'NOT FOUND'}")
    if not maxit:
        errors.append("maxit not found on PATH")
    else:
        proc = subprocess.run([maxit, "-h"], capture_output=True, text=True, timeout=10, check=False)
        text = (proc.stdout or proc.stderr or "").strip()
        first_line = text.splitlines()
        print(f"  maxit -h exit code: {proc.returncode}")
        if first_line:
            print(f"  maxit -h: {first_line[0]}")
        if not text:
            errors.append("maxit -h produced no output")

    env_vina = os.environ.get("BOLTZINA_VINA_BIN")
    vina = Path(vina_binary or env_vina).expanduser() if (vina_binary or env_vina) else None
    if vina is not None:
        print(f"  configured vina: {vina}")
        if not vina.is_file() or not os.access(vina, os.X_OK):
            errors.append(f"configured Vina missing or not executable: {vina}")
    else:
        found_vina = shutil.which("vina")
        print(f"  which vina: {found_vina or 'NOT FOUND'}")
        if not found_vina:
            errors.append("vina not found on PATH and no --vina-binary was configured")

    if errors:
        raise RuntimeError("Runtime preflight failed:\n- " + "\n- ".join(errors))


def _read_record_ids_file(path: str | None) -> set[str] | None:
    if not path:
        return None
    record_path = Path(path).expanduser().resolve()
    if not record_path.is_file():
        raise RuntimeError(f"--record-ids-file missing: {record_path}")
    record_ids = {
        line.strip().split(",", 1)[0]
        for line in record_path.read_text().splitlines()
        if line.strip() and not line.startswith("#") and not line.startswith("record_id")
    }
    if not record_ids:
        raise RuntimeError(f"--record-ids-file contains no record ids: {record_path}")
    print(f"Filtered recovery record ids: {len(record_ids)} from {record_path}")
    return record_ids


def _parse_gpu_ids(gpu_ids: str | None, num_gpus: int) -> list[int]:
    if gpu_ids:
        ids = [int(part.strip()) for part in gpu_ids.split(",") if part.strip()]
    else:
        ids = list(range(max(1, int(num_gpus or 1))))
    if not ids:
        ids = list(range(max(1, int(num_gpus or 1))))
    if num_gpus and len(ids) != int(num_gpus):
        raise RuntimeError(f"--num-gpus={num_gpus} but --gpu-ids has {len(ids)} entries: {ids}")
    if len(set(ids)) != len(ids):
        raise RuntimeError(f"duplicate GPU ids requested: {ids}")
    return ids


def _validate_gpu_request(num_gpus: int, gpu_ids: str | None) -> list[int]:
    ids = _parse_gpu_ids(gpu_ids, num_gpus)
    if int(num_gpus or 1) <= 1:
        return ids
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("multi-GPU rescoring requested but torch.cuda.is_available() is False")
    visible = torch.cuda.device_count()
    if num_gpus > visible:
        raise RuntimeError(
            f"requested {num_gpus} GPUs but torch sees only {visible} visible CUDA devices"
        )
    invalid = [gpu_id for gpu_id in ids if gpu_id < 0 or gpu_id >= visible]
    if invalid:
        raise RuntimeError(f"requested GPU ids {invalid}, but valid visible ids are 0..{visible - 1}")
    return ids


def run_command(args: argparse.Namespace) -> int:
    _ensure_runtime_environment()
    _strict_runtime_preflight(args.vina_binary)
    ligand_input = Path(args.ligands).expanduser().resolve()
    if not ligand_input.is_file():
        raise RuntimeError(f"ligands.smi missing or empty: {ligand_input}")
    if args.work_dir is None:
        raise RuntimeError("--work-dir is required for production 'boltzina run'")

    work_dir = Path(args.work_dir).expanduser().resolve()
    target_dir = args.target_dir
    if target_dir is None:
        target_dir = ligand_input.parent
    target_dir = Path(target_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else target_dir / "results_boltzina2"

    setup_args = argparse.Namespace(
        target_dir=str(target_dir),
        target_name=args.target_name,
        output_dir=str(output_dir),
        work_dir=str(work_dir),
        ligands_smi=str(ligand_input),
        vina_config=args.vina_config,
        vina_binary=args.vina_binary,
        python=sys.executable,
        ligand_chain_id=args.ligand_chain_id,
        input_ligand_name=args.input_ligand_name,
        box_size=args.box_size,
        grid_center=args.grid_center,
        force_vina_config=args.force_vina_config,
        receptor_pdbqt=args.receptor_pdbqt,
        use_existing_receptor=args.use_existing_receptor,
    )
    report = setup_target(setup_args)
    print("SETUP OK")
    print(f"Resolved Vina: {report['vina_binary']}")
    print(report["vina_version"])
    print(f"Config: {report['config_path']}")
    print(f"Prepared ligand files: {report['ligand_file_count']}")
    print(f"Vina config: {report['vina_config']}")
    print(f"Receptor PDB: {report['receptor_pdb']}")
    gpu_ids = _validate_gpu_request(args.num_gpus, args.gpu_ids)
    if args.num_gpus > 1:
        print(f"Multi-GPU rescoring request validated: gpu_ids={gpu_ids}")

    if args.setup_only:
        return 0

    config = json.loads(Path(report["config_path"]).read_text())
    ligand_files = list(config["ligand_files"])
    ligand_start = args.ligand_start
    ligand_end = args.ligand_end if args.ligand_end >= 0 else len(ligand_files)
    if ligand_start > 0 or ligand_end < len(ligand_files):
        print(
            f"Slicing ligand_files[{ligand_start}:{ligand_end}] "
            f"({ligand_end - ligand_start} of {len(ligand_files)} ligands)"
        )
        ligand_files = ligand_files[ligand_start:ligand_end]

    pose_aggregation = args.pose_aggregation or config.get("pose_aggregation", "best_affinity")
    aggregate_top_n = args.aggregate_top_n or config.get("aggregate_top_n", 5)

    boltzina = Boltzina(
        receptor_pdb=config["receptor_pdb"],
        output_dir=str(output_dir),
        config=config["vina_config"],
        work_dir=config["work_dir"],
        input_ligand_name=config.get("input_ligand_name", "UNL"),
        fname=config["fname"],
        seed=config.get("seed"),
        vina_override=args.vina_override,
        boltz_override=args.boltz_override,
        num_workers=args.num_workers,
        vina_cpu=args.vina_cpu,
        batch_size=args.batch_size,
        float32_matmul_precision=config.get("float32_matmul_precision", args.float32_matmul_precision),
        ligand_chain_id=config.get("ligand_chain_id", args.ligand_chain_id),
        scoring_only=False,
        prepared_mols_file=config.get("prepared_mols_file"),
        use_kernels=args.use_kernels,
        predict_affinity_args=config.get("predict_affinity_args"),
        pairformer_args=config.get("pairformer_args"),
        msa_args=config.get("msa_args"),
        steering_args=config.get("steering_args"),
        diffusion_process_args=config.get("diffusion_process_args"),
        skip_docking=args.skip_docking,
        docking_only=args.docking_only,
        num_boltz_poses=args.num_boltz_poses,
        run_trunk_and_structure=not args.skip_trunk_and_structure,
        clean_intermediate_files=not args.keep_intermediate_files,
        ligand_idx_offset=ligand_start,
        chunk_id=args.chunk_id,
        pose_aggregation=pose_aggregation,
        aggregate_top_n=aggregate_top_n,
        native_replay_record=args.native_replay_record,
        allow_uncropped_fallback=args.allow_uncropped_fallback,
        validate_cropper=args.validate_cropper,
        allow_large_molecule_skip_fraction=args.allow_large_molecule_skip_fraction,
        include_debug_identity_columns=args.include_debug_identity_columns,
        vina_binary=config.get("vina_binary") or args.vina_binary,
        receptor_pdbqt=config.get("receptor_pdbqt") or args.receptor_pdbqt,
        receptor_prep_backend=args.receptor_prep_backend,
        record_ids_filter=_read_record_ids_file(args.record_ids_file),
        num_gpus=args.num_gpus,
        gpu_ids=args.gpu_ids,
        rescoring_progress=args.rescoring_progress,
        progress_interval=args.progress_interval,
        rescoring_stale_timeout=args.rescoring_stale_timeout,
    )
    boltzina.run(ligand_files)
    print("Saving results to CSV...")
    boltzina.save_results_csv()
    print(f"Results CSV: {output_dir / ('boltzina_results' + (f'_{args.chunk_id}' if args.chunk_id else '') + '.csv')}")
    print(f"Checkpoint CSV: {boltzina.results_checkpoint_csv}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="boltzina")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="Run Boltzina from ligands.smi and Boltz work_dir")
    run.add_argument("ligands", help="Input ligands.smi")
    run.add_argument("--work-dir", "--work_dir", required=True)
    run.add_argument("--output-dir", "--output_dir", default=None)
    run.add_argument("--target-dir", "--target_dir", default=None)
    run.add_argument("--target-name", "--target_name", default=None)
    run.add_argument("--vina-config", "--vina_config", default=None, help="Reserved for compatibility; setup writes output_dir/vina_config.txt when absent")
    run.add_argument("--vina-binary", "--vina_binary", default=None)
    run.add_argument("--receptor-pdbqt", "--receptor_pdbqt", default=None, help="Use a prebuilt receptor PDBQT instead of running Meeko")
    run.add_argument("--use-existing-receptor", "--use_existing_receptor", action="store_true", help="Use output_dir/receptor.pdbqt if it already exists")
    run.add_argument("--receptor-prep-backend", "--receptor_prep_backend", choices=["auto", "meeko", "meeko_sanitized", "openbabel"], default="auto")
    run.add_argument("--force-vina-config", action="store_true")
    run.add_argument("--box-size", type=float, default=20.0)
    run.add_argument("--grid-center", nargs=3, type=float, default=None, metavar=("X", "Y", "Z"))
    run.add_argument("--setup-only", action="store_true")
    run.add_argument("--input-ligand-name", default="UNL")
    run.add_argument("--ligand-chain-id", default="L")
    run.add_argument("--batch-size", "--batch_size", type=int, default=1)
    run.add_argument("--num-workers", "--num_workers", type=int, default=1)
    run.add_argument("--num-gpus", "--num_gpus", type=int, default=1, help="Number of GPUs to use for affinity rescoring")
    run.add_argument("--gpu-ids", "--gpu_ids", default=None, help="Comma-separated visible CUDA GPU ids for affinity rescoring, e.g. 0,1")
    run.add_argument("--rescoring-progress", "--rescoring_progress", choices=["auto", "bar", "plain", "none"], default="auto", help="Parent-side multi-GPU rescoring progress display mode")
    run.add_argument("--progress-interval", "--progress_interval", type=float, default=10.0, help="Seconds between plain progress updates")
    run.add_argument("--rescoring-stale-timeout", "--rescoring_stale_timeout", type=float, default=300.0, help="Seconds without shard checkpoint progress before parent treats rescoring worker as stale")
    run.add_argument("--vina-cpu", "--vina_cpu", type=int, default=1)
    run.add_argument("--seed", type=int, default=None)
    run.add_argument("--vina-override", "--vina_override", action="store_true")
    run.add_argument("--boltz-override", "--boltz_override", action="store_true")
    run.add_argument("--use-kernels", "--use_kernels", action="store_true")
    run.add_argument("--skip-docking", "--skip_docking", action="store_true")
    run.add_argument("--float32-matmul-precision", "--float32_matmul_precision", default="highest", choices=["highest", "high", "medium"])
    run.add_argument("--skip-trunk-and-structure", "--skip_trunk_and_structure", action="store_true")
    run.add_argument("--keep-intermediate-files", "--keep_intermediate_files", action="store_true")
    run.add_argument("--docking-only", "--docking_only", action="store_true")
    run.add_argument("--include-debug-identity-columns", "--include_debug_identity_columns", action="store_true")
    run.add_argument("--allow-uncropped-fallback", "--allow_uncropped_fallback", action="store_true")
    run.add_argument("--allow-large-molecule-skip-fraction", "--allow_large_molecule_skip_fraction", action="store_true")
    run.add_argument("--no-validate-cropper", dest="validate_cropper", action="store_false")
    run.set_defaults(validate_cropper=True)
    run.add_argument("--num-boltz-poses", "--num_boltz_poses", type=int, default=1)
    run.add_argument("--ligand-start", "--ligand_start", type=int, default=0)
    run.add_argument("--ligand-end", "--ligand_end", type=int, default=-1)
    run.add_argument("--chunk-id", "--chunk_id", default=None)
    run.add_argument("--pose-aggregation", "--pose_aggregation", default=None)
    run.add_argument("--aggregate-top-n", "--aggregate_top_n", type=int, default=None)
    run.add_argument("--native-replay-record", "--native_replay_record", default=None)
    run.add_argument("--record-ids-file", "--record_ids_file", default=None, help="Score only these record ids; used for missing-only recovery")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            return run_command(args)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
