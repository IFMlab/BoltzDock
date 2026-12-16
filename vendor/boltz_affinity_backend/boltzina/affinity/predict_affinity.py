from pathlib import Path
from dataclasses import asdict
import importlib.util
import math
import os
import time
from boltz.main import Boltz2DiffusionParams, PairformerArgsV2, MSAModuleArgs, get_cache_path
from pytorch_lightning import Callback, Trainer, seed_everything
from boltz.data.types import Manifest
import torch

from boltzina.model.models.boltz2 import Boltz2
from boltzina.data.module.inferencev2 import Boltz2InferenceDataModule
from boltzina.data.write.writer import BoltzAffinityWriter


_MATMUL_PRECISION_LOGGED = False


def configure_torch_runtime_from_env() -> None:
    """Apply optional BoltzDock torch runtime knobs and print current state."""
    global _MATMUL_PRECISION_LOGGED
    precision = os.environ.get("BOLTZDOCK_TORCH_MATMUL_PRECISION", "").strip().lower()
    if precision:
        if precision in {"highest", "high", "medium"}:
            try:
                torch.set_float32_matmul_precision(precision)
                if not _MATMUL_PRECISION_LOGGED:
                    print(f"torch float32 matmul precision set to: {precision}", flush=True)
            except Exception as exc:
                print(f"WARNING: failed to set torch matmul precision: {exc}", flush=True)
        else:
            print(
                "WARNING: ignoring BOLTZDOCK_TORCH_MATMUL_PRECISION="
                f"{precision!r}; expected one of highest, high, medium",
                flush=True,
            )
    _MATMUL_PRECISION_LOGGED = True


def log_scoring_runtime_diagnostics(
    *,
    label: str,
    record_count: int,
    batch_size: int,
    num_workers: int,
    devices,
    use_kernels: bool | None,
) -> None:
    print(f"[diagnostics] {label}", flush=True)
    print(f"[diagnostics] torch version: {torch.__version__}", flush=True)
    print(f"[diagnostics] cuda available: {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        device_index = torch.cuda.current_device()
        print(f"[diagnostics] current cuda device: {device_index}", flush=True)
        print(f"[diagnostics] device name: {torch.cuda.get_device_name(device_index)}", flush=True)
        print(f"[diagnostics] device capability: {torch.cuda.get_device_capability(device_index)}", flush=True)
        print(f"[diagnostics] cuda device count: {torch.cuda.device_count()}", flush=True)
        print(f"[diagnostics] cuda memory allocated MB: {torch.cuda.memory_allocated(device_index) / 1e6:.1f}", flush=True)
        print(f"[diagnostics] cuda memory reserved MB: {torch.cuda.memory_reserved(device_index) / 1e6:.1f}", flush=True)
    print(f"[diagnostics] torch float32 matmul precision: {torch.get_float32_matmul_precision()}", flush=True)
    print(f"[diagnostics] torch.backends.cuda.matmul.allow_tf32: {torch.backends.cuda.matmul.allow_tf32}", flush=True)
    print(f"[diagnostics] torch.backends.cudnn.allow_tf32: {torch.backends.cudnn.allow_tf32}", flush=True)
    print(f"[diagnostics] BOLTZDOCK_TORCH_MATMUL_PRECISION: {os.environ.get('BOLTZDOCK_TORCH_MATMUL_PRECISION', '')}", flush=True)
    print(f"[diagnostics] cuequivariance_torch importable: {importlib.util.find_spec('cuequivariance_torch') is not None}", flush=True)
    print(f"[diagnostics] cuequivariance importable: {importlib.util.find_spec('cuequivariance') is not None}", flush=True)
    print(f"[diagnostics] affinity use_kernels: {use_kernels}", flush=True)
    print(f"[diagnostics] records: {record_count}", flush=True)
    print(f"[diagnostics] batch_size: {batch_size}", flush=True)
    print(f"[diagnostics] estimated batches: {math.ceil(record_count / batch_size) if batch_size else 0}", flush=True)
    print(f"[diagnostics] dataloader num_workers: {num_workers}", flush=True)
    print(f"[diagnostics] trainer devices: {devices}", flush=True)


class FirstBatchTimingCallback(Callback):
    """Log first-batch timing and memory to diagnose CPU/GPU starvation."""

    def __init__(self, *, max_batches: int = 10):
        self.max_batches = max_batches
        self._starts: dict[int, float] = {}
        self._last_end: float | None = None

    def on_predict_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0):
        if batch_idx >= self.max_batches:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        now = time.perf_counter()
        input_wait = now - self._last_end if self._last_end is not None else 0.0
        self._starts[batch_idx] = now
        batch_records = _count_batch_records(batch)
        allocated = torch.cuda.memory_allocated() / 1e6 if torch.cuda.is_available() else 0.0
        reserved = torch.cuda.memory_reserved() / 1e6 if torch.cuda.is_available() else 0.0
        print(
            f"[diagnostics] batch {batch_idx} start: records={batch_records}, "
            f"seconds_since_previous_batch_end={input_wait:.3f}, "
            f"cuda_allocated_mb={allocated:.1f}, cuda_reserved_mb={reserved:.1f}, "
            f"matmul_precision={torch.get_float32_matmul_precision()}",
            flush=True,
        )

    def on_predict_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if batch_idx >= self.max_batches:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - self._starts.get(batch_idx, time.perf_counter())
        self._last_end = time.perf_counter()
        allocated = torch.cuda.memory_allocated() / 1e6 if torch.cuda.is_available() else 0.0
        reserved = torch.cuda.memory_reserved() / 1e6 if torch.cuda.is_available() else 0.0
        batch_records = _count_batch_records(batch)
        per_record = elapsed / batch_records if batch_records else 0.0
        print(
            f"[diagnostics] batch {batch_idx} end: seconds={elapsed:.3f}, "
            f"records={batch_records}, seconds_per_record={per_record:.3f}, "
            f"cuda_allocated_mb={allocated:.1f}, cuda_reserved_mb={reserved:.1f}",
            flush=True,
        )


def _count_batch_records(batch) -> int:
    if isinstance(batch, dict):
        records = batch.get("record")
        if records is not None:
            try:
                return len(records)
            except TypeError:
                return 1
    try:
        return len(batch)
    except TypeError:
        return 0


def load_boltz2_model(affinity_checkpoint=None, sampling_steps_affinity=200, diffusion_samples_affinity=5, subsample_msa=True, num_subsampled_msa=1024, model="boltz2", step_scale=None, affinity_mw_correction=False, skip_run_structure=True, confidence_prediction=False, use_kernels=False, run_trunk_and_structure=True, predict_affinity_args = None, pairformer_args = None, msa_args = None, steering_args = None, diffusion_process_args = None):
    """Load and return a Boltz2 model for affinity prediction.

    Args:
        affinity_checkpoint: Path to the affinity checkpoint file
        sampling_steps_affinity: Number of sampling steps
        diffusion_samples_affinity: Number of diffusion samples
        subsample_msa: Whether to subsample MSA
        num_subsampled_msa: Number of MSA sequences to subsample
        model: Model type ("boltz2")
        step_scale: Step scale for diffusion
        affinity_mw_correction: Whether to apply molecular weight correction

    Returns:
        Loaded Boltz2 model instance ready for inference
    """
    configure_torch_runtime_from_env()
    cache_dir = get_cache_path()
    cache_dir = Path(cache_dir)

    if affinity_checkpoint is None:
        affinity_checkpoint = cache_dir / "boltz2_aff.ckpt"

    if not affinity_checkpoint.exists():
        raise FileNotFoundError(f"Affinity checkpoint not found at {affinity_checkpoint}")

    predict_affinity_args = {
        "recycling_steps": 5,
        "sampling_steps": sampling_steps_affinity,
        "diffusion_samples": diffusion_samples_affinity,
        "max_parallel_samples": 1,
        "write_confidence_summary": False,
        "write_full_pae": False,
        "write_full_pde": False,
    } if predict_affinity_args is None else predict_affinity_args

    diffusion_params = asdict(Boltz2DiffusionParams()) if diffusion_process_args is None else diffusion_process_args
    step_scale = 1.5 if step_scale is None else step_scale
    diffusion_params["step_scale"] = step_scale

    pairformer_args = asdict(PairformerArgsV2()) if pairformer_args is None else pairformer_args

    msa_args = asdict(MSAModuleArgs(
        subsample_msa=subsample_msa,
        num_subsampled_msa=num_subsampled_msa,
        use_paired_feature=model == "boltz2",
    )) if msa_args is None else msa_args

    model_module = Boltz2.load_from_checkpoint(
        affinity_checkpoint,
        strict=True,
        predict_args=predict_affinity_args,
        map_location="cpu",
        diffusion_process_args=diffusion_params,
        ema=False,
        pairformer_args=pairformer_args,
        msa_args=msa_args,
        steering_args={"fk_steering": False, "physical_guidance_update": False, "contact_guidance_update": False, "guidance_update": False} if steering_args is None else steering_args,
        affinity_mw_correction=affinity_mw_correction,
        skip_run_structure = skip_run_structure,
        run_trunk_and_structure = run_trunk_and_structure,
        confidence_prediction = True,
        use_kernels=use_kernels,
    )
    model_module.confidence_prediction = confidence_prediction
    model_module.eval()

    return model_module

def predict_affinity(out_dir, model_module=None, output_dir = None, structures_dir = None, msa_dir = None, constraints_dir = None, template_dir = None, extra_mols_dir = None, manifest_path = None, affinity_checkpoint = None, sampling_steps_affinity=200, diffusion_samples_affinity=5, subsample_msa=True, num_subsampled_msa=1024, model="boltz2", step_scale=None, override=False, num_workers=1, strategy="auto", accelerator="gpu", devices=1, affinity_mw_correction=False, seed=None, batch_size=1, checkpoint_csv=None, checkpoint_metadata=None, allow_uncropped_fallback=False, cropper_status_path=None, worker_status_json=None, gpu_id=None, diagnostics=False):

    configure_torch_runtime_from_env()
    out_dir = Path(out_dir)

    cache_dir = get_cache_path()
    cache_dir = Path(cache_dir)
    mol_dir = cache_dir/'mols'

    if seed is not None:
        seed_everything(seed)

    if model_module is None:
        model_module = load_boltz2_model(
            affinity_checkpoint=affinity_checkpoint,
            sampling_steps_affinity=sampling_steps_affinity,
            diffusion_samples_affinity=diffusion_samples_affinity,
            subsample_msa=subsample_msa,
            num_subsampled_msa=num_subsampled_msa,
            model=model,
            step_scale=step_scale,
            affinity_mw_correction=affinity_mw_correction
        )
    structures_dir = out_dir/"processed"/"structures" if structures_dir is None else Path(structures_dir)
    msa_dir = out_dir/"processed"/"msa" if msa_dir is None else Path(msa_dir)
    constraints_dir = out_dir/"processed"/"constraints" if constraints_dir is None else Path(constraints_dir)
    template_dir = out_dir/"processed"/"templates" if template_dir is None else Path(template_dir)

    manifest = Manifest.load(out_dir / "processed" / "manifest.json" if manifest_path is None else Path(manifest_path))

    output_dir = out_dir / "predictions" if output_dir is None else Path(output_dir)
    extra_mols_dir = output_dir / "mols" if extra_mols_dir is None else Path(extra_mols_dir)

    pred_writer = BoltzAffinityWriter(
        data_dir=structures_dir,
        output_dir=output_dir,
        checkpoint_csv=checkpoint_csv,
        checkpoint_metadata=checkpoint_metadata,
        status_json=worker_status_json,
        gpu_id=gpu_id,
        record_order=[record.id for record in manifest.records],
    )

    data_module = Boltz2InferenceDataModule(
        manifest=manifest,
        target_dir=output_dir,
        msa_dir=msa_dir,
        mol_dir=mol_dir,
        num_workers=num_workers,
        constraints_dir=constraints_dir,
        template_dir=template_dir,
        extra_mols_dir=extra_mols_dir,
        override_method="other",
        affinity=True,
        batch_size=batch_size,
        allow_uncropped_fallback=allow_uncropped_fallback,
        cropper_status_path=cropper_status_path,
    )
    callbacks = [pred_writer]
    if diagnostics:
        model_use_kernels = getattr(model_module, "use_kernels", None)
        log_scoring_runtime_diagnostics(
            label="before Trainer.predict",
            record_count=len(manifest.records),
            batch_size=batch_size,
            num_workers=num_workers,
            devices=devices,
            use_kernels=model_use_kernels,
        )
        callbacks.append(FirstBatchTimingCallback(max_batches=10))

    trainer = Trainer(
        default_root_dir=out_dir,
        strategy=strategy,
        callbacks=callbacks,
        accelerator=accelerator,
        devices=devices,
        precision=32 if model == "boltz1" else "bf16-mixed",
    )
    return trainer.predict(
        model_module,
        datamodule=data_module,
        return_predictions=True,
    )
