"""Prepared-mols ligand adapter for production BoltzDock.

This runner consumes an existing Boltzina ``prepared_mols.pkl`` and writes one
Uni-Dock-ready SDF per query_id without pH, tautomer, or protonation
enumeration.
"""

from __future__ import annotations

import csv
import pickle
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from rdkit import Chem

Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)


@dataclass(frozen=True)
class LigandEntry:
    index: int
    smiles: str
    query_id: str


@dataclass(frozen=True)
class PreparedMolsLigandPrepResult:
    sdf_paths: list[Path]
    prepared_mols_file: Path
    audit_csv: Path
    selected_count: int
    ok_count: int


AUDIT_COLUMNS = [
    "query_id",
    "input_source",
    "input_smiles",
    "original_formal_charge",
    "output_formal_charge",
    "charge_match",
    "original_atom_count",
    "output_atom_count",
    "atom_count_match",
    "has_conformer",
    "sdf_path",
    "status",
    "failure_reason",
]


def read_ligand_entries(
    ligands: Path,
    *,
    ligand_start: int = 0,
    ligand_end: Optional[int] = None,
) -> list[LigandEntry]:
    """Read ordered ``(smiles, query_id)`` records from SMI/TXT/CAN/CSV input."""
    ligands = Path(ligands).expanduser().resolve()
    suffix = ligands.suffix.lower()
    entries: list[LigandEntry] = []

    if suffix in {".smi", ".can", ".txt"}:
        with ligands.open() as handle:
            for raw_idx, line in enumerate(handle):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                smiles = parts[0]
                query_id = parts[1] if len(parts) > 1 else f"mol_{raw_idx}"
                entries.append(LigandEntry(len(entries), smiles, str(query_id)))
    elif suffix == ".csv":
        with ligands.open(newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ValueError(f"CSV has no header: {ligands}")
            smiles_col = next(
                (c for c in ("smiles", "SMILES", "Smiles", "smi") if c in reader.fieldnames),
                None,
            )
            id_col = next(
                (c for c in ("query_id", "name", "Name", "id", "ID", "zincid", "zinc_id") if c in reader.fieldnames),
                None,
            )
            if smiles_col is None:
                raise ValueError(f"Cannot detect SMILES column in {ligands}")
            for row_idx, row in enumerate(reader):
                smiles = (row.get(smiles_col) or "").strip()
                if not smiles:
                    continue
                query_id = (row.get(id_col) or f"mol_{row_idx}") if id_col else f"mol_{row_idx}"
                entries.append(LigandEntry(len(entries), smiles, str(query_id).strip()))
    else:
        raise ValueError(f"Unsupported ligand input format: {ligands.suffix}")

    if ligand_start < 0:
        raise ValueError("--ligand-start must be >= 0")
    end = len(entries) if ligand_end is None or ligand_end < 0 else ligand_end
    if end < ligand_start:
        raise ValueError("--ligand-end must be >= --ligand-start")
    selected = entries[ligand_start:end]

    seen: set[str] = set()
    duplicates: list[str] = []
    for entry in selected:
        if entry.query_id in seen:
            duplicates.append(entry.query_id)
        seen.add(entry.query_id)
    if duplicates:
        raise ValueError(f"Duplicate query_id values in selected ligand range: {duplicates[:10]}")
    return selected


def prepare_from_prepared_mols(
    *,
    ligands: Path,
    prepared_mols: Path,
    output_dir: Path,
    ligand_start: int = 0,
    ligand_end: Optional[int] = None,
    force: bool = False,
) -> PreparedMolsLigandPrepResult:
    """Write charge-preserving SDFs from an existing ``prepared_mols.pkl``."""
    output_dir = Path(output_dir).expanduser().resolve()
    sdf_dir = output_dir / "sdf"
    audit_csv = output_dir / "ligand_prep_audit.csv"
    out_prepared_mols = output_dir / "prepared_mols.pkl"
    prepared_mols = Path(prepared_mols).expanduser().resolve()
    if not prepared_mols.is_file():
        raise FileNotFoundError(f"prepared_mols.pkl not found: {prepared_mols}")

    entries = read_ligand_entries(
        Path(ligands),
        ligand_start=ligand_start,
        ligand_end=ligand_end,
    )

    if output_dir.exists() and any(output_dir.iterdir()) and not force:
        reused = _reuse_existing_prepared_outputs(
            entries=entries,
            output_dir=output_dir,
            sdf_dir=sdf_dir,
            audit_csv=audit_csv,
            out_prepared_mols=out_prepared_mols,
        )
        if reused is not None:
            return reused
        existing = [str(p) for p in sorted(output_dir.iterdir())[:6]]
        raise FileExistsError(
            "Ligand output directory already contains files. "
            f"Use --force to overwrite generated ligand outputs: {output_dir} ({existing})"
        )
    if force and output_dir.exists():
        for child in output_dir.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    sdf_dir.mkdir(parents=True, exist_ok=True)

    mols = _load_prepared_mols(prepared_mols, entries)

    rows: list[dict] = []
    sdf_paths: list[Path] = []
    selected_mols: dict[str, Chem.Mol] = {}
    for entry in entries:
        row = _row_template(entry, prepared_mols)
        mol = mols.get(entry.query_id)
        if mol is None:
            row["status"] = "failed"
            row["failure_reason"] = "query_id missing from prepared_mols.pkl"
            rows.append(row)
            continue

        try:
            original_charge = int(Chem.GetFormalCharge(mol))
            original_atoms = int(mol.GetNumAtoms())
            has_conformer = bool(mol.GetNumConformers() > 0)
            row["original_formal_charge"] = original_charge
            row["original_atom_count"] = original_atoms
            row["has_conformer"] = has_conformer
            if not has_conformer:
                raise ValueError("prepared molecule has no conformer")

            out_mol = Chem.Mol(mol)
            out_mol.SetProp("_Name", entry.query_id)
            out_mol.SetProp("query_id", entry.query_id)
            out_mol.SetProp("SMILES", entry.smiles)
            out_mol.SetProp("smiles", entry.smiles)
            out_mol.SetProp("ligand_prep_method", "original-boltzina-prepared-mols")
            sdf_path = sdf_dir / f"{_safe_file_stem(entry.query_id, entry.index)}.sdf"

            writer = Chem.SDWriter(str(sdf_path))
            writer.write(out_mol)
            writer.close()

            readback = _read_single_sdf(sdf_path)
            output_charge = int(Chem.GetFormalCharge(readback))
            output_atoms = int(readback.GetNumAtoms())
            row["output_formal_charge"] = output_charge
            row["output_atom_count"] = output_atoms
            row["charge_match"] = bool(output_charge == original_charge)
            row["atom_count_match"] = bool(output_atoms == original_atoms)
            row["sdf_path"] = str(sdf_path)
            if not row["charge_match"]:
                raise ValueError(f"formal charge changed: {original_charge} -> {output_charge}")
            if not row["atom_count_match"]:
                raise ValueError(f"atom count changed: {original_atoms} -> {output_atoms}")

            row["status"] = "ok"
            sdf_paths.append(sdf_path)
            selected_mols[entry.query_id] = mol
        except Exception as exc:  # noqa: BLE001
            row["status"] = "failed"
            row["failure_reason"] = str(exc)
        rows.append(row)

    _write_audit(audit_csv, rows)

    failures = [row for row in rows if row["status"] != "ok"]
    if failures:
        raise RuntimeError(
            "Original Boltzina ligand prep audit failed for "
            f"{len(failures)}/{len(rows)} selected ligands; audit: {audit_csv}"
        )
    with out_prepared_mols.open("wb") as handle:
        pickle.dump(selected_mols, handle)

    return PreparedMolsLigandPrepResult(
        sdf_paths=sdf_paths,
        prepared_mols_file=out_prepared_mols,
        audit_csv=audit_csv,
        selected_count=len(entries),
        ok_count=len(sdf_paths),
    )


def _reuse_existing_prepared_outputs(
    *,
    entries: list[LigandEntry],
    output_dir: Path,
    sdf_dir: Path,
    audit_csv: Path,
    out_prepared_mols: Path,
) -> Optional[PreparedMolsLigandPrepResult]:
    """Reuse a complete previous ligand-prep output for resume workflows."""
    if not audit_csv.is_file() or not out_prepared_mols.is_file() or not sdf_dir.is_dir():
        return None

    expected = {entry.query_id for entry in entries}
    rows_by_query_id: dict[str, dict] = {}
    with audit_csv.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            return None
        for row in reader:
            query_id = str(row.get("query_id") or "")
            if query_id:
                rows_by_query_id[query_id] = row

    if set(rows_by_query_id) != expected:
        return None

    sdf_paths: list[Path] = []
    for entry in entries:
        row = rows_by_query_id[entry.query_id]
        if row.get("status") != "ok":
            return None
        sdf_path = Path(row.get("sdf_path") or "")
        if not sdf_path.is_file():
            fallback = sdf_dir / f"{_safe_file_stem(entry.query_id, entry.index)}.sdf"
            if not fallback.is_file():
                return None
            sdf_path = fallback
        sdf_paths.append(sdf_path)

    return PreparedMolsLigandPrepResult(
        sdf_paths=sdf_paths,
        prepared_mols_file=out_prepared_mols,
        audit_csv=audit_csv,
        selected_count=len(entries),
        ok_count=len(sdf_paths),
    )


def _load_prepared_mols(path: Path, entries: list[LigandEntry]) -> dict[str, Chem.Mol]:
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    if isinstance(payload, dict):
        return {str(key): value for key, value in payload.items()}
    if isinstance(payload, (list, tuple)):
        if len(payload) < len(entries):
            raise ValueError(
                f"prepared_mols sequence has {len(payload)} molecules but "
                f"{len(entries)} selected ligands were requested"
            )
        return {entry.query_id: payload[i] for i, entry in enumerate(entries)}
    raise TypeError(f"Unsupported prepared_mols.pkl payload type: {type(payload).__name__}")


def _row_template(entry: LigandEntry, prepared_mols: Path) -> dict:
    return {
        "query_id": entry.query_id,
        "input_source": str(prepared_mols),
        "input_smiles": entry.smiles,
        "original_formal_charge": "",
        "output_formal_charge": "",
        "charge_match": False,
        "original_atom_count": "",
        "output_atom_count": "",
        "atom_count_match": False,
        "has_conformer": False,
        "sdf_path": "",
        "status": "failed",
        "failure_reason": "",
    }


def _write_audit(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=AUDIT_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in AUDIT_COLUMNS})


def _read_single_sdf(path: Path) -> Chem.Mol:
    supplier = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True)
    mols = [mol for mol in supplier if mol is not None]
    if len(mols) != 1:
        raise ValueError(f"expected exactly one readable SDF record, found {len(mols)}")
    return mols[0]


def _safe_file_stem(query_id: str, idx: int) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(query_id)).strip("._")
    return stem or f"mol_{idx:06d}"
