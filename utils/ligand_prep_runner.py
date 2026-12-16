"""
utils/ligand_prep_runner.py
===========================
RDKit-preserve ligand preparation for BoltzDock.
"""

from __future__ import annotations

import csv
import logging
import multiprocessing as mp
import pickle
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

try:
    from boltz.data.parse.schema import compute_3d_conformer
except Exception as exc:  # noqa: BLE001
    _BOLTZ_IMPORT_ERROR = exc

    def compute_3d_conformer(mol: Chem.Mol, version: str = "v3") -> bool:
        """Vendored fallback matching boltz.data.parse.schema.compute_3d_conformer."""
        if version == "v3":
            options = AllChem.ETKDGv3()
        elif version == "v2":
            options = AllChem.ETKDGv2()
        else:
            options = AllChem.ETKDGv2()

        options.clearConfs = False
        conf_id = -1
        try:
            conf_id = AllChem.EmbedMolecule(mol, options)
            if conf_id == -1:
                options.useRandomCoords = True
                conf_id = AllChem.EmbedMolecule(mol, options)
            AllChem.UFFOptimizeMolecule(mol, confId=conf_id, maxIters=1000)
        except RuntimeError:
            pass
        except ValueError:
            pass

        if conf_id != -1:
            conformer = mol.GetConformer(conf_id)
            conformer.SetProp("name", "Computed")
            conformer.SetProp("coord_generation", f"ETKDG{version}")
            return True
        return False

    _CONFORMER_SOURCE = "vendored_boltz_schema"
else:
    _BOLTZ_IMPORT_ERROR = None
    _CONFORMER_SOURCE = "boltz.data.parse.schema"

Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from config import LigandPrepConfig  # noqa: E402

log = logging.getLogger(__name__)


@dataclass
class LigandPrepResult:
    sdf_paths: List[Path]
    prepared_mols_file: Optional[Path]
    input_pdb_dir: Optional[Path]
    audit_csv: Path


def run_ligand_prep(
    input_smi: Path,
    output_dir: Path,
    cfg: LigandPrepConfig,
) -> LigandPrepResult:
    """Prepare ligand SDFs for Uni-Dock using the configured ligand source."""
    output_dir.mkdir(parents=True, exist_ok=True)
    audit_csv = output_dir / "ligand_prep_audit.csv"

    if cfg.method == "prepared_sdf":
        if cfg.prepared_sdf_dir is None:
            raise ValueError("LigandPrepConfig.method='prepared_sdf' requires prepared_sdf_dir")
        return _use_prepared_sdfs(
            prepared_sdf_dir=cfg.prepared_sdf_dir,
            prepared_mols_file=cfg.prepared_mols_file,
            output_dir=output_dir,
            audit_csv=audit_csv,
        )

    if cfg.method != "original_boltzina":
        raise ValueError(f"Unsupported ligand prep method: {cfg.method}")

    entries = list(_read_smi(input_smi))
    log.info(
        "Ligand prep: RDKitPreserveLigandPrepRunner "
        f"({len(entries):,} input molecules)"
    )

    if not entries:
        _write_empty_audit(audit_csv)
        return LigandPrepResult([], None, None, audit_csv)

    prep_dir = output_dir / "original_boltzina"
    input_pdb_dir = prep_dir / "input_pdbs"
    sdf_out_dir = output_dir / "unidock_sdf"
    input_pdb_dir.mkdir(parents=True, exist_ok=True)
    sdf_out_dir.mkdir(parents=True, exist_ok=True)

    n_workers = mp.cpu_count() if cfg.num_workers == -1 else max(1, cfg.num_workers)
    args = [
        (i, smiles, query_id, input_pdb_dir, sdf_out_dir)
        for i, (smiles, query_id) in enumerate(entries)
    ]
    if n_workers == 1:
        rows = [_prepare_one_original_boltzina(arg) for arg in args]
    else:
        with mp.Pool(processes=min(n_workers, len(args))) as pool:
            rows = pool.map(_prepare_one_original_boltzina, args)

    audit = pd.DataFrame(rows)
    audit.to_csv(audit_csv, index=False)

    mols_dict = {}
    sdf_paths: List[Path] = []
    for row in rows:
        if row["status"] != "ok":
            continue
        mol_pkl = Path(row["mol_pickle_path"])
        try:
            with mol_pkl.open("rb") as fh:
                mols_dict[row["query_id"]] = pickle.load(fh)
        finally:
            if mol_pkl.exists():
                mol_pkl.unlink()
        sdf_paths.append(Path(row["sdf_path"]))

    prepared_mols_file = prep_dir / "prepared_mols.pkl"
    with prepared_mols_file.open("wb") as fh:
        pickle.dump(mols_dict, fh)

    ok = audit[audit["status"] == "ok"].copy()
    charge_drift = ok[~ok["charge_match"]]
    if not charge_drift.empty:
        log.warning(
            "RDKit-preserve ligand prep changed formal charge for %d/%d prepared ligands; "
            "audit -> %s",
            len(charge_drift),
            len(ok),
            audit_csv,
        )

    log.info(
        "RDKit-preserve ligand prep finished: %d/%d SDFs; prepared_mols -> %s; audit -> %s",
        len(sdf_paths),
        len(entries),
        prepared_mols_file,
        audit_csv,
    )
    return LigandPrepResult(sdf_paths, prepared_mols_file, input_pdb_dir, audit_csv)


def _read_smi(path: Path) -> Iterable[tuple[str, str]]:
    if path.suffix.lower() == ".csv":
        with path.open(newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                return
            smiles_col = next(
                (col for col in reader.fieldnames if col.lower() in {"smiles", "smile", "smi", "canonical_smiles"}),
                None,
            )
            id_col = next(
                (col for col in reader.fieldnames if col.lower() in {"zincid", "zinc_id", "id", "name", "compound_id", "ligand_id"}),
                None,
            )
            if smiles_col is None:
                raise ValueError(f"CSV ligand input has no SMILES column. Columns: {reader.fieldnames}")
            for i, row in enumerate(reader):
                smiles = (row.get(smiles_col) or "").strip()
                if not smiles:
                    continue
                query_id = (row.get(id_col) or "").strip() if id_col else ""
                yield smiles, query_id or f"mol_{i}"
        return

    with path.open() as fh:
        for i, line in enumerate(fh):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            smiles = parts[0]
            query_id = parts[1] if len(parts) > 1 else f"mol_{i}"
            yield smiles, query_id


def _prepare_one_original_boltzina(args: tuple[int, str, str, Path, Path]) -> dict:
    idx, smiles, query_id, input_pdb_dir, sdf_out_dir = args
    safe_id = _safe_file_stem(query_id, idx)
    pdb_path = input_pdb_dir / f"{safe_id}.pdb"
    sdf_path = sdf_out_dir / f"mol_{idx:06d}.sdf"
    mol_pickle_path = sdf_out_dir / f"mol_{idx:06d}.mol.pkl"
    row = {
        "query_id": query_id,
        "input_smiles": smiles,
        "input_formal_charge": None,
        "generated_formal_charge": None,
        "charge_match": False,
        "atom_count_input": None,
        "atom_count_generated": None,
        "status": "failed",
        "failure_reason": "",
        "pdb_path": str(pdb_path),
        "sdf_path": str(sdf_path),
        "mol_pickle_path": str(mol_pickle_path),
        "ligand_prep_method": "rdkit_preserve",
    }

    try:
        mol_2d = Chem.MolFromSmiles(smiles)
        if mol_2d is None:
            row["failure_reason"] = "RDKit MolFromSmiles returned None"
            return row

        input_charge = Chem.GetFormalCharge(mol_2d)
        row["input_formal_charge"] = input_charge
        row["atom_count_input"] = mol_2d.GetNumAtoms()

        mol_add_h = Chem.AddHs(mol_2d)
        success = compute_3d_conformer(mol_add_h)
        if not success:
            row["failure_reason"] = "Boltz compute_3d_conformer returned False"
            return row

        mol_3d = Chem.RemoveHs(mol_add_h)
        Chem.AssignStereochemistry(mol_3d, force=True, cleanIt=True)
        _assign_original_boltzina_pdb_atom_names(mol_3d, query_id)

        generated_charge = Chem.GetFormalCharge(mol_3d)
        row["generated_formal_charge"] = generated_charge
        row["atom_count_generated"] = mol_3d.GetNumAtoms()
        row["charge_match"] = bool(generated_charge == input_charge)

        mol_3d.SetProp("_Name", query_id)
        mol_3d.SetProp("query_id", query_id)
        mol_3d.SetProp("SMILES", smiles)
        mol_3d.SetProp("input_formal_charge", str(input_charge))
        mol_3d.SetProp("generated_formal_charge", str(generated_charge))
        mol_3d.SetProp("ligand_prep_method", "rdkit_preserve")

        Chem.MolToPDBFile(mol_3d, str(pdb_path))
        writer = Chem.SDWriter(str(sdf_path))
        writer.write(mol_3d)
        writer.close()

        with mol_pickle_path.open("wb") as fh:
            pickle.dump(mol_3d, fh)

        row["status"] = "ok"
        return row
    except Exception as exc:  # noqa: BLE001
        row["failure_reason"] = repr(exc)
        return row


def _assign_original_boltzina_pdb_atom_names(mol: Chem.Mol, query_id: str) -> None:
    canonical_order = AllChem.CanonicalRankAtoms(mol)
    pdb_resn, pdb_chain, pdb_resi = "UNL", "A", 1
    for atom, can_idx in zip(mol.GetAtoms(), canonical_order):
        atom_name = atom.GetSymbol().upper() + str(can_idx + 1)
        if len(atom_name) > 4:
            raise ValueError(
                f"{query_id} has an atom name longer than 4 characters: {atom_name}"
            )
        atom.SetProp("name", atom_name)
        info = atom.GetPDBResidueInfo()
        if info is None:
            info = Chem.AtomPDBResidueInfo()
        info.SetName(atom_name.rjust(4))
        info.SetResidueName(pdb_resn)
        info.SetResidueNumber(pdb_resi)
        info.SetChainId(pdb_chain)
        info.SetIsHeteroAtom(True)
        atom.SetMonomerInfo(info)


def _safe_file_stem(query_id: str, idx: int) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", query_id).strip("._")
    return stem or f"mol_{idx:06d}"


def _use_prepared_sdfs(
    prepared_sdf_dir: Path,
    prepared_mols_file: Optional[Path],
    output_dir: Path,
    audit_csv: Path,
) -> LigandPrepResult:
    """Use curated SDFs directly, copying them into the run workdir."""
    sdf_files = sorted(
        p for p in prepared_sdf_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".sdf", ".sd"}
    )
    rows = []
    copied: List[Path] = []
    for i, src in enumerate(sdf_files):
        dst = output_dir / "unidock_sdf" / f"mol_{i:06d}.sdf"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.append(dst)
        rows.append({
            "query_id": src.stem,
            "input_smiles": "",
            "input_formal_charge": None,
            "generated_formal_charge": None,
            "charge_match": True,
            "atom_count_input": None,
            "atom_count_generated": None,
            "status": "ok",
            "failure_reason": "",
            "pdb_path": "",
            "sdf_path": str(dst),
            "source_sdf": str(src),
            "ligand_prep_method": "prepared_sdf",
        })

    pd.DataFrame(rows).to_csv(audit_csv, index=False)
    log.info(
        "Ligand prep: using %d preprepared SDF files directly from %s; audit -> %s",
        len(copied),
        prepared_sdf_dir,
        audit_csv,
    )
    return LigandPrepResult(copied, prepared_mols_file, None, audit_csv)


def _write_empty_audit(audit_csv: Path) -> None:
    with audit_csv.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "query_id",
            "input_smiles",
            "input_formal_charge",
            "generated_formal_charge",
            "charge_match",
            "atom_count_input",
            "atom_count_generated",
            "status",
            "failure_reason",
            "pdb_path",
            "sdf_path",
            "mol_pickle_path",
            "ligand_prep_method",
        ])
