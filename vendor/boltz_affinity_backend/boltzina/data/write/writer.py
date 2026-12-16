from pytorch_lightning.callbacks import BasePredictionWriter
from pathlib import Path
import json
import csv
import os
from datetime import datetime
from torch import Tensor
from pytorch_lightning import Trainer, LightningModule

class BoltzAffinityWriter(BasePredictionWriter):
    """Custom writer for predictions."""

    CHECKPOINT_BASE_FIELDNAMES = [
        "compound_id",
        "pose_idx",
        "docking_score",
        "affinity_pred_value",
        "affinity_probability_binary",
        "affinity_pred_value1",
        "affinity_probability_binary1",
        "affinity_pred_value2",
        "affinity_probability_binary2",
    ]
    CHECKPOINT_AUDIT_FIELDNAMES = [
        "cropper_failed",
        "used_uncropped_fallback",
        "cropper_failure_reason",
        "pre_affinity_validation_pass",
        "pocket_repair_mode",
    ]

    def __init__(
        self,
        data_dir: str,
        output_dir: str,
        checkpoint_csv: str | Path | None = None,
        checkpoint_metadata: dict[str, dict] | None = None,
        status_json: str | Path | None = None,
        gpu_id: int | str | None = None,
        record_order: list[str] | None = None,
    ) -> None:
        """Initialize the writer.

        Parameters
        ----------
        output_dir : str
            The directory to save the predictions.

        """
        super().__init__(write_interval="batch")
        self.failed = 0
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_csv = Path(checkpoint_csv) if checkpoint_csv else None
        self.checkpoint_metadata = checkpoint_metadata or {}
        self.status_json = Path(status_json) if status_json else None
        self.gpu_id = gpu_id
        self.record_order = list(record_order or self.checkpoint_metadata.keys())
        self.total_records = len(self.record_order)
        self.completed_records = 0
        self.last_success_record_id = ""
        self.checkpoint_fieldnames = list(self.CHECKPOINT_BASE_FIELDNAMES)
        if any(
            key in metadata
            for metadata in self.checkpoint_metadata.values()
            for key in self.CHECKPOINT_AUDIT_FIELDNAMES
        ):
            self.checkpoint_fieldnames.extend(self.CHECKPOINT_AUDIT_FIELDNAMES)
        self._seen_record_ids = set()
        if self.checkpoint_csv is not None:
            self.checkpoint_csv.parent.mkdir(parents=True, exist_ok=True)
            if self.checkpoint_csv.exists():
                with self.checkpoint_csv.open("r", newline="") as f:
                    reader = csv.DictReader(f)
                    rows = list(reader)
                    existing_fieldnames = list(reader.fieldnames or [])
                    if any(col in existing_fieldnames for col in self.CHECKPOINT_AUDIT_FIELDNAMES):
                        for col in self.CHECKPOINT_AUDIT_FIELDNAMES:
                            if col not in self.checkpoint_fieldnames:
                                self.checkpoint_fieldnames.append(col)
                    for row in rows:
                        rec_id = row.get("record_id", "")
                        if rec_id:
                            self._seen_record_ids.add(rec_id)
                        else:
                            compound_id = row.get("compound_id", "")
                            pose_idx = row.get("pose_idx", "")
                            if compound_id and pose_idx:
                                self._seen_record_ids.add(f"{compound_id}:{pose_idx}")
                    self.completed_records = len(rows)
                    if rows:
                        last_row = rows[-1]
                        rec_id = last_row.get("record_id", "")
                        if rec_id:
                            self.last_success_record_id = rec_id
                        else:
                            compound_id = last_row.get("compound_id", "")
                            pose_idx = last_row.get("pose_idx", "")
                            if compound_id and pose_idx:
                                self.last_success_record_id = f"{compound_id}:{pose_idx}"
                if existing_fieldnames != self.checkpoint_fieldnames:
                    upgraded_rows = []
                    for row in rows:
                        rec_id = row.get("record_id", "")
                        metadata = self.checkpoint_metadata.get(rec_id, {})
                        upgraded_rows.append(
                            {
                                "compound_id": row.get("compound_id") or metadata.get("compound_id", ""),
                                "pose_idx": row.get("pose_idx") or metadata.get("pose_idx", ""),
                                "docking_score": row.get("docking_score") or metadata.get("docking_score", ""),
                                "affinity_pred_value": row.get("affinity_pred_value"),
                                "affinity_probability_binary": row.get("affinity_probability_binary"),
                                "affinity_pred_value1": row.get("affinity_pred_value1"),
                                "affinity_probability_binary1": row.get("affinity_probability_binary1"),
                                "affinity_pred_value2": row.get("affinity_pred_value2"),
                                "affinity_probability_binary2": row.get("affinity_probability_binary2"),
                                "cropper_failed": row.get("cropper_failed") or metadata.get("cropper_failed", ""),
                                "used_uncropped_fallback": row.get("used_uncropped_fallback") or metadata.get("used_uncropped_fallback", ""),
                                "cropper_failure_reason": row.get("cropper_failure_reason") or metadata.get("cropper_failure_reason", ""),
                                "pre_affinity_validation_pass": row.get("pre_affinity_validation_pass") or metadata.get("pre_affinity_validation_pass", ""),
                                "pocket_repair_mode": row.get("pocket_repair_mode") or metadata.get("pocket_repair_mode", ""),
                            }
                        )
                    with self.checkpoint_csv.open("w", newline="") as f:
                        writer = csv.DictWriter(f, fieldnames=self.checkpoint_fieldnames, extrasaction="ignore")
                        writer.writeheader()
                        writer.writerows(upgraded_rows)
            else:
                with self.checkpoint_csv.open("w", newline="") as f:
                    writer = csv.DictWriter(
                        f,
                        fieldnames=self.checkpoint_fieldnames,
                    )
                    writer.writeheader()
        if self.status_json is not None:
            self._write_status("running")

    def _write_status(
        self,
        state: str,
        current_record_id: str | None = None,
        error_message: str | None = None,
    ) -> None:
        if self.status_json is None:
            return
        self.status_json.parent.mkdir(parents=True, exist_ok=True)
        next_idx = min(self.completed_records, self.total_records - 1) if self.total_records else 0
        if current_record_id is None and self.record_order and self.completed_records < self.total_records:
            current_record_id = self.record_order[next_idx]
        payload = {
            "gpu_id": self.gpu_id,
            "pid": os.getpid(),
            "state": state,
            "completed": self.completed_records,
            "total": self.total_records,
            "current_record_id": current_record_id or "",
            "last_success_record_id": self.last_success_record_id,
            "last_update_time": datetime.now().isoformat(timespec="seconds"),
            "errors": self.failed,
        }
        if error_message:
            payload["error_message"] = error_message
        tmp = self.status_json.with_suffix(self.status_json.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2))
        tmp.replace(self.status_json)

    def _append_checkpoint_row(self, record_id: str, affinity_summary: dict) -> None:
        metadata = self.checkpoint_metadata.get(record_id, {})
        fallback_seen_key = f"{metadata.get('compound_id', '')}:{metadata.get('pose_idx', '')}"
        if (
            self.checkpoint_csv is None
            or record_id in self._seen_record_ids
            or fallback_seen_key in self._seen_record_ids
        ):
            return
        with self.checkpoint_csv.open("a", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=self.checkpoint_fieldnames,
                extrasaction="ignore",
            )
            row = {
                "compound_id": metadata.get("compound_id", ""),
                "pose_idx": metadata.get("pose_idx", ""),
                "docking_score": metadata.get("docking_score", ""),
                "affinity_pred_value": affinity_summary.get("affinity_pred_value"),
                "affinity_probability_binary": affinity_summary.get("affinity_probability_binary"),
                "affinity_pred_value1": affinity_summary.get("affinity_pred_value1"),
                "affinity_probability_binary1": affinity_summary.get("affinity_probability_binary1"),
                "affinity_pred_value2": affinity_summary.get("affinity_pred_value2"),
                "affinity_probability_binary2": affinity_summary.get("affinity_probability_binary2"),
                "cropper_failed": metadata.get("cropper_failed", ""),
                "used_uncropped_fallback": metadata.get("used_uncropped_fallback", ""),
                "cropper_failure_reason": metadata.get("cropper_failure_reason", ""),
                "pre_affinity_validation_pass": metadata.get("pre_affinity_validation_pass", ""),
                "pocket_repair_mode": metadata.get("pocket_repair_mode", ""),
            }
            writer.writerow(row)
        self._seen_record_ids.add(record_id)
        self.completed_records += 1
        self.last_success_record_id = record_id
        self._write_status("running")

    def write_on_batch_end(
        self,
        trainer: Trainer,  # noqa: ARG002
        pl_module: LightningModule,  # noqa: ARG002
        prediction: dict[str, Tensor],
        batch_indices: list[int],  # noqa: ARG002
        batch: dict[str, Tensor],
        batch_idx: int,  # noqa: ARG002
        dataloader_idx: int,  # noqa: ARG002
    ) -> None:
        """Write the predictions to disk."""
        if prediction["exception"]:
            self.failed += 1
            self._write_status("running", error_message="prediction exception")
            return

        # Handle batch size > 1
        batch_size = len(batch["record"])

        for i in range(batch_size):
            # Dump affinity summary for each item in batch
            affinity_summary = {}
            pred_affinity_value = prediction["affinity_pred_value"][i]
            pred_affinity_probability = prediction["affinity_probability_binary"][i]
            affinity_summary = {
                "affinity_pred_value": pred_affinity_value.item(),
                "affinity_probability_binary": pred_affinity_probability.item(),
            }
            if "affinity_pred_value1" in prediction:
                pred_affinity_value1 = prediction["affinity_pred_value1"][i]
                pred_affinity_probability1 = prediction["affinity_probability_binary1"][i]
                pred_affinity_value2 = prediction["affinity_pred_value2"][i]
                pred_affinity_probability2 = prediction["affinity_probability_binary2"][i]
                affinity_summary["affinity_pred_value1"] = pred_affinity_value1.item()
                affinity_summary["affinity_probability_binary1"] = (
                    pred_affinity_probability1.item()
                )
                affinity_summary["affinity_pred_value2"] = pred_affinity_value2.item()
                affinity_summary["affinity_probability_binary2"] = (
                    pred_affinity_probability2.item()
                )

            # Save the affinity summary
            struct_dir = self.output_dir / batch["record"][i].id
            struct_dir.mkdir(exist_ok=True)
            path = struct_dir / f"affinity_{batch['record'][i].id}.json"

            with path.open("w") as f:
                f.write(json.dumps(affinity_summary, indent=4))
            self._append_checkpoint_row(batch["record"][i].id, affinity_summary)

    def on_predict_epoch_end(
        self,
        trainer: Trainer,  # noqa: ARG002
        pl_module: LightningModule,  # noqa: ARG002
    ) -> None:
        """Print the number of failed examples."""
        # Print number of failed examples
        print(f"Number of failed examples: {self.failed}")  # noqa: T201
        self._write_status("completed")
