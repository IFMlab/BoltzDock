#!/usr/bin/env python3
"""Set up a fresh Boltzina target folder from minimal inputs."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import gemmi


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TARGET_ROOT = Path.cwd() / "targets"
COMMON_SOLVENT_IONS = {"HOH", "WAT", "NA", "CL", "K", "MG", "CA", "ZN", "MN", "FE", "CU"}


def natural_key(path: Path) -> list[Any]:
    parts = re.split(r"(\d+)", path.name)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def require_file(path: Path, label: str) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"{label} missing or empty: {path}")


def require_dir(path: Path, label: str) -> None:
    if not path.is_dir():
        raise RuntimeError(f"{label} missing: {path}")


def resolve_vina(explicit: str | None = None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    env_value = os.environ.get("BOLTZINA_VINA_BIN")
    if env_value:
        candidates.append(Path(env_value).expanduser())
    candidates.append(ROOT / "bin" / "vina")
    found = shutil.which("vina")
    if found:
        candidates.append(Path(found))
    for root in (
        Path(sys.executable).parent,
    ):
        candidates.append(root / "vina")

    seen = set()
    for candidate in candidates:
        candidate = candidate.expanduser()
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()
    raise RuntimeError(
        "AutoDock Vina executable not found. Set --vina-binary, BOLTZINA_VINA_BIN, "
        "or install Vina on PATH."
    )


def vina_version(vina: Path) -> str:
    proc = subprocess.run([str(vina), "--version"], capture_output=True, text=True, check=False, timeout=10)
    text = (proc.stdout or proc.stderr or "").strip()
    return text.splitlines()[0] if text else "version unavailable"


def locate_yaml(target_dir: Path, target_name: str) -> Path:
    preferred = target_dir / f"{target_name}.yml"
    if preferred.is_file():
        return preferred
    yamls = sorted([*target_dir.glob("*.yml"), *target_dir.glob("*.yaml")])
    if len(yamls) == 1:
        return yamls[0]
    raise RuntimeError(f"Could not locate target YAML. Expected {preferred} or exactly one *.yml/*.yaml in {target_dir}")


def locate_work_dir(target_dir: Path, target_name: str) -> tuple[Path, str]:
    preferred = target_dir / "boltz_work" / f"boltz_results_{target_name}"
    candidates = []
    if (preferred / "processed" / "manifest.json").is_file():
        candidates = [preferred]
    else:
        candidates = sorted(
            p.parent.parent
            for p in (target_dir / "boltz_work").glob("boltz_results_*/processed/manifest.json")
        )
    if not candidates:
        raise RuntimeError(f"no usable boltz_results_* work_dir found under {target_dir / 'boltz_work'}")
    if len(candidates) > 1:
        raise RuntimeError(f"multiple usable boltz_results_* work_dirs found: {[str(p) for p in candidates]}")
    work_dir = candidates[0]
    manifest = json.loads((work_dir / "processed" / "manifest.json").read_text())
    records = manifest.get("records", [])
    if len(records) != 1:
        raise RuntimeError(f"manifest must contain exactly one record, found {len(records)}")
    fname = records[0].get("id")
    if not fname:
        raise RuntimeError(f"manifest record id missing in {work_dir / 'processed' / 'manifest.json'}")
    return work_dir, str(fname)


def extract_receptor_pdb(cif_path: Path, receptor_pdb: Path) -> int:
    st = gemmi.read_structure(str(cif_path))
    receptor_pdb.parent.mkdir(parents=True, exist_ok=True)
    atom_count = 0
    serial = 1
    with receptor_pdb.open("w") as fh:
        for model in st:
            for chain in model:
                for residue in chain:
                    if residue.entity_type != gemmi.EntityType.Polymer:
                        continue
                    for atom in residue:
                        elem = atom.element.name.upper().rjust(2)
                        name = atom.name[:4].rjust(4)
                        resn = residue.name[:3].rjust(3)
                        chain_id = (chain.name or "A")[:1]
                        seqid = residue.seqid.num if residue.seqid.num is not None else 1
                        pos = atom.pos
                        fh.write(
                            f"ATOM  {serial:5d} {name} {resn} {chain_id}{seqid:4d}    "
                            f"{pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}"
                            f"  1.00  0.00          {elem}\n"
                        )
                        serial += 1
                        atom_count += 1
        fh.write("END\n")
    if atom_count == 0:
        raise RuntimeError(f"no protein atoms extracted from {cif_path}")
    return atom_count


def ligand_coords_from_cif(cif_path: Path) -> list[tuple[float, float, float]]:
    st = gemmi.read_structure(str(cif_path))
    coords = []
    for model in st:
        for chain in model:
            for residue in chain:
                if residue.entity_type == gemmi.EntityType.NonPolymer or residue.het_flag == "H":
                    if residue.name.upper() in COMMON_SOLVENT_IONS:
                        continue
                    for atom in residue:
                        coords.append((atom.pos.x, atom.pos.y, atom.pos.z))
    return coords


def write_vina_config(cif_path: Path, vina_config: Path, box_size: float) -> dict[str, Any]:
    coords = ligand_coords_from_cif(cif_path)
    if not coords:
        raise RuntimeError(f"no non-polymer reference ligand atoms found in {cif_path}")
    cx = sum(x for x, _, _ in coords) / len(coords)
    cy = sum(y for _, y, _ in coords) / len(coords)
    cz = sum(z for _, _, z in coords) / len(coords)
    vina_config.parent.mkdir(parents=True, exist_ok=True)
    text = (
        f"center_x = {cx:.3f}\n"
        f"center_y = {cy:.3f}\n"
        f"center_z = {cz:.3f}\n"
        f"size_x = {box_size:.1f}\n"
        f"size_y = {box_size:.1f}\n"
        f"size_z = {box_size:.1f}\n"
        "num_modes = 5\n"
        "cpu = 1\n"
    )
    vina_config.write_text(text)
    return {"ligand_atom_count": len(coords), "center": [cx, cy, cz], "box_size": box_size}


def write_vina_config_from_center(center: list[float], vina_config: Path, box_size: float) -> dict[str, Any]:
    cx, cy, cz = center
    vina_config.parent.mkdir(parents=True, exist_ok=True)
    vina_config.write_text(
        f"center_x = {cx:.3f}\n"
        f"center_y = {cy:.3f}\n"
        f"center_z = {cz:.3f}\n"
        f"size_x = {box_size:.1f}\n"
        f"size_y = {box_size:.1f}\n"
        f"size_z = {box_size:.1f}\n"
        "num_modes = 5\n"
        "cpu = 1\n"
    )
    return {"ligand_atom_count": None, "center": [cx, cy, cz], "box_size": box_size, "source": "explicit_grid_center"}


def validate_vina_config(path: Path) -> None:
    require_file(path, "vina_config")
    keys = set()
    for line in path.read_text().splitlines():
        line = line.split("#")[0].strip()
        if "=" in line:
            keys.add(line.partition("=")[0].strip())
    missing = {"center_x", "center_y", "center_z", "size_x", "size_y", "size_z"} - keys
    if missing:
        raise RuntimeError(f"vina_config missing keys {sorted(missing)}: {path}")


def prepare_ligands_if_needed(ligands_smi: Path, ligand_prep_dir: Path, python: Path) -> list[Path]:
    input_dir = ligand_prep_dir / "input_pdbs"
    existing = sorted(input_dir.glob("*.pdb"), key=natural_key) if input_dir.is_dir() else []
    if existing:
        return existing
    ligand_prep_dir.mkdir(parents=True, exist_ok=True)
    cmd = [str(python), str(ROOT / "ligand_preparation.py"), str(ligands_smi), "--output_dir", str(ligand_prep_dir)]
    proc = subprocess.run(cmd, cwd=str(ROOT), text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ligand preparation failed with exit code {proc.returncode}: {' '.join(cmd)}")
    ligand_files = sorted(input_dir.glob("*.pdb"), key=natural_key)
    if not ligand_files:
        raise RuntimeError(f"ligand preparation produced no PDB files under {input_dir}")
    return ligand_files


def count_smiles(path: Path) -> int:
    count = 0
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                count += 1
    return count


def write_config(
    config_path: Path,
    work_dir: Path,
    vina_config: Path,
    fname: str,
    output_dir: Path,
    receptor_pdb: Path,
    ligand_files: list[Path],
    ligand_chain_id: str,
    input_ligand_name: str,
    vina_binary: Path,
    receptor_pdbqt: Path | None = None,
) -> dict[str, Any]:
    config = {
        "work_dir": str(work_dir),
        "vina_config": str(vina_config),
        "fname": fname,
        "input_ligand_name": input_ligand_name,
        "ligand_chain_id": ligand_chain_id,
        "output_dir": str(output_dir),
        "receptor_pdb": str(receptor_pdb),
        "ligand_files": [str(p) for p in ligand_files],
        "vina_binary": str(vina_binary),
    }
    if receptor_pdbqt is not None:
        config["receptor_pdbqt"] = str(receptor_pdbqt)
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    return config


def validate_setup(config: dict[str, Any]) -> None:
    work_dir = Path(config["work_dir"])
    fname = config["fname"]
    required = {
        "config work_dir": work_dir,
        "manifest": work_dir / "processed" / "manifest.json",
        "constraints": work_dir / "processed" / "constraints" / f"{fname}.npz",
        "mols": work_dir / "processed" / "mols" / f"{fname}.pkl",
        "native pre_affinity": work_dir / "predictions" / fname / f"pre_affinity_{fname}.npz",
        "receptor_pdb": Path(config["receptor_pdb"]),
        "vina_config": Path(config["vina_config"]),
        "output_dir": Path(config["output_dir"]),
        "vina_binary": Path(config["vina_binary"]),
    }
    if config.get("receptor_pdbqt"):
        required["receptor_pdbqt"] = Path(config["receptor_pdbqt"])
    for label, path in required.items():
        if label in {"config work_dir", "output_dir"}:
            require_dir(path, label)
        elif label == "vina_binary":
            if not path.is_file() or not os.access(path, os.X_OK):
                raise RuntimeError(f"{label} missing or not executable: {path}")
        else:
            require_file(path, label)
    validate_vina_config(Path(config["vina_config"]))
    ligand_files = [Path(p) for p in config.get("ligand_files", [])]
    if not ligand_files:
        raise RuntimeError("ligand_files is empty after setup")
    missing = [str(p) for p in ligand_files if not p.is_file()]
    if missing:
        raise RuntimeError(f"missing ligand files after setup: {missing[:10]}")


def setup_target(args: argparse.Namespace) -> dict[str, Any]:
    target_dir = Path(args.target_dir).expanduser().resolve()
    target_name = args.target_name or target_dir.name
    require_dir(target_dir, "target_dir")
    yaml_path = locate_yaml(target_dir, target_name)
    ligands_smi = Path(args.ligands_smi).expanduser().resolve() if getattr(args, "ligands_smi", None) else target_dir / "ligands.smi"
    require_file(ligands_smi, "ligands.smi")
    require_dir(target_dir / "boltz_work", "boltz_work")
    ligand_count = count_smiles(ligands_smi)
    if ligand_count == 0:
        raise RuntimeError(f"ligands.smi has zero usable ligands: {ligands_smi}")

    if getattr(args, "work_dir", None):
        work_dir = Path(args.work_dir).expanduser().resolve()
        require_file(work_dir / "processed" / "manifest.json", "manifest")
        manifest = json.loads((work_dir / "processed" / "manifest.json").read_text())
        records = manifest.get("records", [])
        if len(records) != 1:
            raise RuntimeError(f"manifest must contain exactly one record, found {len(records)}")
        fname = str(records[0].get("id"))
        if not fname:
            raise RuntimeError(f"manifest record id missing in {work_dir / 'processed' / 'manifest.json'}")
    else:
        work_dir, fname = locate_work_dir(target_dir, target_name)
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else target_dir / "results_boltzina2"
    output_dir.mkdir(parents=True, exist_ok=True)

    predictions_dir = work_dir / "predictions" / fname
    cif_path = predictions_dir / f"{fname}_model_0.cif"
    require_file(cif_path, "model CIF")
    receptor_pdb = predictions_dir / f"{fname}_model_0_protein.pdb"
    receptor_atoms = None
    if not receptor_pdb.is_file() or receptor_pdb.stat().st_size == 0:
        receptor_atoms = extract_receptor_pdb(cif_path, receptor_pdb)

    vina_config = Path(args.vina_config).expanduser().resolve() if getattr(args, "vina_config", None) else output_dir / "vina_config.txt"
    vina_info = None
    if args.force_vina_config or not vina_config.is_file() or vina_config.stat().st_size == 0:
        if getattr(args, "grid_center", None):
            vina_info = write_vina_config_from_center([float(v) for v in args.grid_center], vina_config, args.box_size)
        else:
            vina_info = write_vina_config(cif_path, vina_config, args.box_size)
    validate_vina_config(vina_config)

    vina_binary = resolve_vina(args.vina_binary)
    receptor_pdbqt = None
    if getattr(args, "receptor_pdbqt", None):
        receptor_pdbqt = Path(args.receptor_pdbqt).expanduser().resolve()
        require_file(receptor_pdbqt, "receptor_pdbqt")
    elif getattr(args, "use_existing_receptor", False):
        receptor_pdbqt = output_dir / "receptor.pdbqt"
        require_file(receptor_pdbqt, "existing receptor_pdbqt")
    python = Path(args.python).expanduser().resolve()
    require_file(python, "python executable")
    ligand_prep_dir = output_dir / "ligands_prepared"
    ligand_files = prepare_ligands_if_needed(ligands_smi, ligand_prep_dir, python)
    ligand_files = sorted(ligand_files, key=natural_key)

    config_path = target_dir / "config.json"
    config = write_config(
        config_path=config_path,
        work_dir=work_dir,
        vina_config=vina_config,
        fname=fname,
        output_dir=output_dir,
        receptor_pdb=receptor_pdb,
        ligand_files=ligand_files,
        ligand_chain_id=args.ligand_chain_id,
        input_ligand_name=args.input_ligand_name,
        vina_binary=vina_binary,
        receptor_pdbqt=receptor_pdbqt,
    )
    validate_setup(config)

    report = {
        "ok": True,
        "target_dir": str(target_dir),
        "target_name": target_name,
        "target_yaml": str(yaml_path),
        "ligands_smi": str(ligands_smi),
        "ligand_smiles_count": ligand_count,
        "ligand_file_count": len(ligand_files),
        "work_dir": str(work_dir),
        "fname": fname,
        "output_dir": str(output_dir),
        "config_path": str(config_path),
        "receptor_pdb": str(receptor_pdb),
        "receptor_pdbqt": str(receptor_pdbqt) if receptor_pdbqt else None,
        "receptor_atoms_extracted": receptor_atoms,
        "vina_config": str(vina_config),
        "vina_config_generated": vina_info is not None,
        "vina_info": vina_info,
        "vina_binary": str(vina_binary),
        "vina_version": vina_version(vina_binary),
    }
    report_path = target_dir / "config_validation_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-dir", required=True)
    parser.add_argument("--target-name", default=None)
    parser.add_argument("--work-dir", "--work_dir", default=None)
    parser.add_argument("--ligands-smi", "--ligands_smi", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--vina-config", "--vina_config", default=None)
    parser.add_argument("--vina-binary", "--vina_binary", default=None)
    parser.add_argument("--receptor-pdbqt", "--receptor_pdbqt", default=None, help="Use a prebuilt receptor PDBQT instead of running Meeko")
    parser.add_argument("--use-existing-receptor", "--use_existing_receptor", action="store_true", help="Use output_dir/receptor.pdbqt if it already exists")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--ligand-chain-id", default="L")
    parser.add_argument("--input-ligand-name", default="UNL")
    parser.add_argument("--box-size", type=float, default=20.0)
    parser.add_argument("--grid-center", nargs=3, type=float, default=None, metavar=("X", "Y", "Z"))
    parser.add_argument("--force-vina-config", action="store_true")
    args = parser.parse_args()
    try:
        report = setup_target(args)
    except Exception as exc:  # noqa: BLE001
        print(f"SETUP ERROR: {exc}", file=sys.stderr)
        return 1
    print("SETUP OK")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
