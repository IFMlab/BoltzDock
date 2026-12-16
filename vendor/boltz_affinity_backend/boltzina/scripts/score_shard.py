#!/usr/bin/env python3
"""Score one Boltzina affinity shard on one visible GPU."""

from __future__ import annotations

import argparse
import json
import os
import traceback
from datetime import datetime
from pathlib import Path

from boltzina.affinity.predict_affinity import load_boltz2_model, predict_affinity


def load_json(path: str | None):
    if not path:
        return None
    return json.loads(Path(path).read_text())


def write_status(
    path: str | None,
    *,
    gpu_id: str | int | None,
    state: str,
    completed: int,
    total: int,
    current_record_id: str = "",
    last_success_record_id: str = "",
    errors: int = 0,
    error_message: str = "",
) -> None:
    if not path:
        return
    status_path = Path(path)
    status_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "gpu_id": gpu_id,
        "pid": os.getpid(),
        "state": state,
        "completed": completed,
        "total": total,
        "current_record_id": current_record_id,
        "last_success_record_id": last_success_record_id,
        "last_update_time": datetime.now().isoformat(timespec="seconds"),
        "errors": errors,
    }
    if error_message:
        payload["error_message"] = error_message
    tmp = status_path.with_suffix(status_path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(status_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--structures-dir", required=True)
    parser.add_argument("--constraints-dir", required=True)
    parser.add_argument("--extra-mols-dir", required=True)
    parser.add_argument("--manifest-path", required=True)
    parser.add_argument("--checkpoint-csv", required=True)
    parser.add_argument("--metadata-json", required=True)
    parser.add_argument("--cropper-status-path", required=True)
    parser.add_argument("--status-json", default=None)
    parser.add_argument("--gpu-id", default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--use-kernels", action="store_true")
    parser.add_argument("--skip-run-structure", action="store_true", default=True)
    parser.add_argument("--run-trunk-and-structure", action="store_true")
    parser.add_argument("--allow-uncropped-fallback", action="store_true")
    parser.add_argument("--affinity-diagnostics", action="store_true")
    parser.add_argument("--predict-affinity-args-json", default=None)
    parser.add_argument("--pairformer-args-json", default=None)
    parser.add_argument("--msa-args-json", default=None)
    parser.add_argument("--steering-args-json", default=None)
    parser.add_argument("--diffusion-process-args-json", default=None)
    args = parser.parse_args()

    metadata = json.loads(Path(args.metadata_json).read_text())
    record_ids = list(metadata.keys())
    write_status(
        args.status_json,
        gpu_id=args.gpu_id,
        state="starting",
        completed=0,
        total=len(record_ids),
        current_record_id=record_ids[0] if record_ids else "",
    )
    try:
        model = load_boltz2_model(
            skip_run_structure=args.skip_run_structure,
            use_kernels=args.use_kernels,
            run_trunk_and_structure=args.run_trunk_and_structure,
            predict_affinity_args=load_json(args.predict_affinity_args_json),
            pairformer_args=load_json(args.pairformer_args_json),
            msa_args=load_json(args.msa_args_json),
            steering_args=load_json(args.steering_args_json),
            diffusion_process_args=load_json(args.diffusion_process_args_json),
        )
        write_status(
            args.status_json,
            gpu_id=args.gpu_id,
            state="running",
            completed=0,
            total=len(record_ids),
            current_record_id=record_ids[0] if record_ids else "",
        )
        predict_affinity(
            args.work_dir,
            model_module=model,
            output_dir=args.output_dir,
            structures_dir=args.structures_dir,
            constraints_dir=args.constraints_dir,
            extra_mols_dir=Path(args.extra_mols_dir),
            manifest_path=Path(args.manifest_path),
            num_workers=args.num_workers,
            batch_size=args.batch_size,
            seed=args.seed,
            checkpoint_csv=Path(args.checkpoint_csv),
            checkpoint_metadata=metadata,
            allow_uncropped_fallback=args.allow_uncropped_fallback,
            cropper_status_path=Path(args.cropper_status_path),
            worker_status_json=Path(args.status_json) if args.status_json else None,
            gpu_id=args.gpu_id,
            diagnostics=args.affinity_diagnostics,
        )
    except BaseException as exc:
        write_status(
            args.status_json,
            gpu_id=args.gpu_id,
            state="failed",
            completed=0,
            total=len(record_ids),
            current_record_id="",
            errors=1,
            error_message=f"{type(exc).__name__}: {exc}",
        )
        traceback.print_exc()
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
