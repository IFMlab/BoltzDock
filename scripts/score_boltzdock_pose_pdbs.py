#!/usr/bin/env python3
"""Score prepared pose PDBs with the Boltz-2 affinity head for ``boltzdock run``."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.native_template_cif import make_native_template_boltzina  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose-pdb-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--output-csv", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--receptor-pdb", required=True, type=Path)
    parser.add_argument("--fname", required=True)
    parser.add_argument("--vina-config", required=True, type=Path)
    parser.add_argument("--prepared-mols-file", required=True, type=Path)
    parser.add_argument("--idx-to-query-id-json", required=True, type=Path)
    parser.add_argument("--boltzina-root", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=20)
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--gpu-ids", default=None)
    parser.add_argument("--input-ligand-name", default="UNL")
    parser.add_argument("--ligand-chain-id", default="B")
    parser.add_argument("--rescoring-progress", choices=["auto", "bar", "plain", "none"], default="auto")
    parser.add_argument("--progress-interval", type=float, default=10.0)
    parser.add_argument("--validation-report-mode", choices=["all", "failures", "none"], default="failures")
    parser.add_argument("--staging-progress-interval", type=int, default=500)
    parser.add_argument("--validate-cropper", dest="validate_cropper", action="store_true", default=True)
    parser.add_argument("--no-validate-cropper", dest="validate_cropper", action="store_false")
    parser.add_argument("--affinity-diagnostics", action="store_true")
    parser.add_argument("--affinity-recycling-steps", type=int, default=5)
    parser.add_argument("--affinity-sampling-steps", type=int, default=200)
    parser.add_argument("--affinity-diffusion-samples", type=int, default=1)
    parser.add_argument("--use-kernels", action="store_true", help="Enable optimized Boltz-2 affinity kernels")
    parser.add_argument("--keep-intermediate-files", action="store_true")
    parser.add_argument("--boltz-override", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _configure_torch_matmul_precision_from_env()
    boltzina_root = args.boltzina_root.expanduser().resolve()
    if not (boltzina_root / "boltzina_main.py").is_file():
        raise RuntimeError(f"Invalid BoltzDock root: {boltzina_root}")
    sys.path[:] = [p for p in sys.path if p != str(boltzina_root)]
    sys.path.insert(0, str(boltzina_root))
    from boltzina_main import Boltzina  # noqa: E402

    with args.idx_to_query_id_json.open() as handle:
        idx_to_query_id = {int(k): str(v) for k, v in json.load(handle).items()}
    discovery_start = time.perf_counter()
    pdb_paths = sorted(args.pose_pdb_dir.glob("pose_*.pdb"))
    if not pdb_paths:
        raise RuntimeError(f"No pose_*.pdb files found in {args.pose_pdb_dir}")
    print(
        f"[timing] pose PDB discovery/count: {time.perf_counter() - discovery_start:.1f}s "
        f"for {len(pdb_paths)} poses in {args.pose_pdb_dir}",
        flush=True,
    )

    BoltzinaClass = make_native_template_boltzina(Boltzina, idx_to_query_id)
    scorer = BoltzinaClass(
        **_boltzina_kwargs(
            BoltzinaClass,
            {
                "receptor_pdb": str(args.receptor_pdb),
                "output_dir": str(args.output_dir),
                "config": str(args.vina_config),
                "work_dir": str(args.work_dir),
                "fname": args.fname,
                "scoring_only": True,
                "skip_docking": True,
                "batch_size": args.batch_size,
                "input_ligand_name": args.input_ligand_name,
                "ligand_chain_id": args.ligand_chain_id,
                "num_workers": args.num_workers,
                "num_gpus": args.num_gpus,
                "gpu_ids": args.gpu_ids,
                "run_trunk_and_structure": True,
                "clean_intermediate_files": not args.keep_intermediate_files,
                "prepared_mols_file": str(args.prepared_mols_file),
                "num_boltz_poses": 1,
                "boltz_override": args.boltz_override,
                "validate_cropper": args.validate_cropper,
                "allow_uncropped_fallback": False,
                "include_debug_identity_columns": True,
                "rescoring_progress": args.rescoring_progress,
                "progress_interval": args.progress_interval,
                "validation_report_mode": args.validation_report_mode,
                "staging_progress_interval": args.staging_progress_interval,
                "affinity_diagnostics": args.affinity_diagnostics,
                "use_kernels": args.use_kernels,
                "predict_affinity_args": {
                    "recycling_steps": args.affinity_recycling_steps,
                    "sampling_steps": args.affinity_sampling_steps,
                    "diffusion_samples": args.affinity_diffusion_samples,
                    "max_parallel_samples": 1,
                    "write_confidence_summary": False,
                    "write_full_pae": False,
                    "write_full_pde": False,
                },
            },
        )
    )
    scoring_start = time.perf_counter()
    scorer.run_scoring_only([str(path) for path in pdb_paths])
    print(f"[timing] scorer.run_scoring_only total: {time.perf_counter() - scoring_start:.1f}s", flush=True)
    result_start = time.perf_counter()
    raw = scorer.get_results_dataframe()
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(args.output_csv, index=False)
    if hasattr(scorer, "save_results_csv"):
        scorer.save_results_csv()
    print(f"[timing] scoring subprocess result CSV write: {time.perf_counter() - result_start:.1f}s", flush=True)
    return 0


def _boltzina_kwargs(cls, kwargs: dict) -> dict:
    params = inspect.signature(cls.__init__).parameters
    return {key: value for key, value in kwargs.items() if key in params}


def _configure_torch_matmul_precision_from_env() -> None:
    precision = os.environ.get("BOLTZDOCK_TORCH_MATMUL_PRECISION", "").strip().lower()
    if not precision:
        return
    if precision not in {"highest", "high", "medium"}:
        print(
            "WARNING: ignoring BOLTZDOCK_TORCH_MATMUL_PRECISION="
            f"{precision!r}; expected one of highest, high, medium",
            flush=True,
        )
        return
    try:
        import torch

        torch.set_float32_matmul_precision(precision)
        print(f"torch float32 matmul precision set to: {precision}", flush=True)
    except Exception as exc:
        print(f"WARNING: failed to set torch matmul precision: {exc}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
