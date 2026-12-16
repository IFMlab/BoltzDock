"""Native Boltz CIF pose assembly for Boltzina2 scoring-only runs."""

from __future__ import annotations

import shutil
from pathlib import Path


def make_native_template_boltzina(base_cls, idx_to_query_id: dict[int, str]):
    """Return a Boltzina subclass that inserts docked poses into native CIFs.

    The native Boltz CIF keeps polymer/entity metadata that current Boltzina2's
    parser expects. The adapter removes the native template ligand, inserts the
    docked ligand as the scoring component, and keeps topology/atom names from
    ``prepared_mols.pkl`` through query-id-stable mapping.
    """

    class NativeTemplateCifBoltzina(base_cls):
        def _query_id_for_pose(self, ligand_output_dir: Path, pdb_file: Path) -> str:
            try:
                ligand_idx = int(Path(ligand_output_dir).name)
            except ValueError:
                ligand_idx = -1
            if ligand_idx in idx_to_query_id:
                return idx_to_query_id[ligand_idx]
            stem = Path(pdb_file).stem
            if self.mol_dict and stem in self.mol_dict:
                return stem
            return stem

        def _ensure_pose_stem_mol_alias(self, ligand_output_dir: Path, pdb_file: Path) -> str:
            query_id = self._query_id_for_pose(ligand_output_dir, pdb_file)
            if self.mol_dict and query_id in self.mol_dict:
                self.mol_dict.setdefault(Path(pdb_file).stem, self.mol_dict[query_id])
            return query_id

        def _update_ccd_for_ligand(self, ligand_output_dir: Path, ligand_path: Path | None = None):
            if ligand_path is not None:
                self._ensure_pose_stem_mol_alias(ligand_output_dir, Path(ligand_path))
            return super()._update_ccd_for_ligand(ligand_output_dir, ligand_path)

        def _process_pose(self, ligand_output_dir: Path, base_name: str, pdb_file: Path) -> None:
            import gemmi

            docked_ligands_dir = ligand_output_dir / "docked_ligands"
            docked_ligands_dir.mkdir(parents=True, exist_ok=True)
            complex_cif = docked_ligands_dir / f"{base_name}_{self.ligand_chain_id}_complex.cif"
            complex_fix_cif = docked_ligands_dir / f"{base_name}_{self.ligand_chain_id}_complex_fix.cif"
            if complex_fix_cif.exists() and not self.vina_override:
                return

            query_id = self._ensure_pose_stem_mol_alias(ligand_output_dir, pdb_file)
            if not self.mol_dict or query_id not in self.mol_dict:
                raise RuntimeError(
                    "prepared_mols.pkl has no molecule for "
                    f"query_id={query_id} (pose={pdb_file}, ligand_idx={ligand_output_dir.name})"
                )
            mol = self.mol_dict[query_id]

            atom_names = [
                atom.GetProp("name") if atom.HasProp("name") else f"{atom.GetSymbol()}{i + 1}"
                for i, atom in enumerate(mol.GetAtoms())
            ]
            pose_atoms = _read_pose_atoms(Path(pdb_file))
            if len(pose_atoms) != len(atom_names):
                raise RuntimeError(
                    f"Pose atom count mismatch for {query_id}: "
                    f"pose={len(pose_atoms)} prepared_mol={len(atom_names)}"
                )

            native_cif = self.work_dir / "predictions" / self.fname / f"{self.fname}_model_0.cif"
            if not native_cif.exists():
                raise FileNotFoundError(native_cif)
            structure = gemmi.read_structure(str(native_cif))
            model = structure[0]
            model.remove_ligands_and_waters()
            for existing_chain in list(model):
                if len(list(existing_chain)) == 0:
                    model.remove_chain(existing_chain.name)
            try:
                model.remove_chain(self.ligand_chain_id)
            except Exception:
                pass

            chain = gemmi.Chain(self.ligand_chain_id)
            residue = gemmi.Residue()
            residue.name = self.base_ligand_name
            residue.seqid = gemmi.SeqId(1, " ")
            for name, (element, xyz) in zip(atom_names, pose_atoms):
                atom = gemmi.Atom()
                atom.name = name
                atom.element = gemmi.Element(element)
                atom.pos = gemmi.Position(*xyz)
                atom.occ = 1.0
                atom.b_iso = 0.0
                residue.add_atom(atom)
            chain.add_residue(residue)
            model.add_chain(chain)

            structure.setup_entities()
            structure.assign_label_seq_id()
            doc = structure.make_mmcif_document()
            doc.write_file(str(complex_cif))
            shutil.copy(complex_cif, complex_fix_cif)

    return NativeTemplateCifBoltzina


def _read_pose_atoms(pdb_file: Path) -> list[tuple[str, tuple[float, float, float]]]:
    atoms: list[tuple[str, tuple[float, float, float]]] = []
    for raw in pdb_file.read_text(errors="replace").splitlines():
        if not raw.startswith(("ATOM", "HETATM")):
            continue
        element = raw[76:78].strip() or raw[12:16].strip()[0]
        xyz = (
            float(raw[30:38]),
            float(raw[38:46]),
            float(raw[46:54]),
        )
        if xyz == (0.0, 0.0, 0.0):
            raise RuntimeError(f"zero-coordinate ligand atom in {pdb_file}")
        atoms.append((element, xyz))
    if not atoms:
        raise RuntimeError(f"no ligand atoms found in pose PDB: {pdb_file}")
    return atoms
