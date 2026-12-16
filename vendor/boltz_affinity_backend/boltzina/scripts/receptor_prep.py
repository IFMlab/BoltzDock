#!/usr/bin/env python3
"""Robust receptor PDBQT preparation from the current Boltz target receptor."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import gemmi


PROTEIN_RESIDUES = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "SEC", "PYL", "ASX", "GLX", "HID", "HIE", "HIP", "MSE",
}


def stderr_tail(text: str, max_chars: int = 4000) -> str:
    text = text.strip()
    return text[-max_chars:] if len(text) > max_chars else text


def parse_atom_coords(path: Path, *, pdbqt: bool = False) -> list[tuple[float, float, float]]:
    coords: list[tuple[float, float, float]] = []
    if not path.is_file():
        return coords
    for line in path.read_text(errors="ignore").splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        try:
            coords.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
        except ValueError:
            if pdbqt:
                parts = line.split()
                try:
                    coords.append((float(parts[5]), float(parts[6]), float(parts[7])))
                except (IndexError, ValueError):
                    pass
    return coords


def parse_pdbqt_atom_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.is_file():
        return records
    for line in path.read_text(errors="ignore").splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        parts = line.split()
        try:
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
        except ValueError:
            try:
                x, y, z = float(parts[5]), float(parts[6]), float(parts[7])
            except (IndexError, ValueError):
                continue
        charge = None
        atom_type = ""
        if len(parts) >= 2:
            atom_type = parts[-1]
            try:
                charge = float(parts[-2])
            except (ValueError, IndexError):
                charge = None
        records.append({"x": x, "y": y, "z": z, "charge": charge, "atom_type": atom_type})
    return records


def charge_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    charges = [float(record["charge"]) for record in records if record.get("charge") is not None]
    atom_types = Counter(str(record.get("atom_type") or "") for record in records)
    if not charges:
        return {
            "charge_count": 0,
            "charge_sum": None,
            "charge_mean": None,
            "charge_std": None,
            "zero_charge_count": None,
            "zero_charge_fraction": None,
            "atom_type_counts": dict(atom_types),
        }
    mean = sum(charges) / len(charges)
    variance = sum((value - mean) ** 2 for value in charges) / len(charges)
    zero_count = sum(1 for value in charges if abs(value) < 1e-8)
    selected_types = {key: atom_types.get(key, 0) for key in ["HD", "OA", "NA", "SA", "A", "C"]}
    return {
        "charge_count": len(charges),
        "charge_sum": round(sum(charges), 6),
        "charge_mean": round(mean, 6),
        "charge_std": round(math.sqrt(variance), 6),
        "zero_charge_count": zero_count,
        "zero_charge_fraction": round(zero_count / len(charges), 6),
        "atom_type_counts": dict(atom_types),
        "selected_atom_type_counts": selected_types,
    }


def pocket_records(
    records: list[dict[str, Any]],
    center: tuple[float, float, float] | None,
    radius: float,
) -> list[dict[str, Any]]:
    if center is None:
        return []
    cx, cy, cz = center
    radius_sq = radius * radius
    return [
        record for record in records
        if (record["x"] - cx) ** 2 + (record["y"] - cy) ** 2 + (record["z"] - cz) ** 2 <= radius_sq
    ]


def coord_stats(coords: list[tuple[float, float, float]]) -> dict[str, Any]:
    if not coords:
        return {"atom_count": 0, "centroid": None, "minmax": None}
    mins = [min(c[i] for c in coords) for i in range(3)]
    maxs = [max(c[i] for c in coords) for i in range(3)]
    centroid = [sum(c[i] for c in coords) / len(coords) for i in range(3)]
    return {
        "atom_count": len(coords),
        "centroid": [round(v, 4) for v in centroid],
        "minmax": {
            "min": [round(v, 4) for v in mins],
            "max": [round(v, 4) for v in maxs],
        },
    }


def centroid_distance(a: list[float] | None, b: list[float] | None) -> float | None:
    if a is None or b is None:
        return None
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def sanitize_protein_pdb(source_pdb: Path, sanitized_pdb: Path, default_altloc: str = "A") -> int:
    sanitized_pdb.parent.mkdir(parents=True, exist_ok=True)
    atom_count = 0
    with source_pdb.open("r", errors="ignore") as src, sanitized_pdb.open("w") as out:
        for raw in src:
            if not raw.startswith("ATOM"):
                continue
            line = raw.rstrip("\n")
            if len(line) < 54:
                continue
            altloc = line[16] if len(line) > 16 else " "
            if altloc not in (" ", default_altloc):
                continue
            resname = line[17:20].strip().upper()
            if resname not in PROTEIN_RESIDUES:
                continue
            if altloc == default_altloc:
                line = line[:16] + " " + line[17:]
            out.write(line[:80].ljust(80) + "\n")
            atom_count += 1
        out.write("END\n")
    if atom_count == 0:
        raise RuntimeError(f"sanitized protein PDB has zero atoms: {sanitized_pdb}")
    return atom_count


def extract_protein_pdb_from_cif(source_cif: Path, protein_pdb: Path) -> int:
    st = gemmi.read_structure(str(source_cif))
    protein_pdb.parent.mkdir(parents=True, exist_ok=True)
    atom_count = 0
    serial = 1
    with protein_pdb.open("w") as out:
        for model in st:
            for chain in model:
                for residue in chain:
                    if residue.entity_type != gemmi.EntityType.Polymer:
                        continue
                    resname = residue.name[:3].rjust(3)
                    chain_id = (chain.name or "A")[:1]
                    seqid = residue.seqid.num if residue.seqid.num is not None else 1
                    for atom in residue:
                        elem = atom.element.name.upper().rjust(2)
                        name = atom.name[:4].rjust(4)
                        pos = atom.pos
                        out.write(
                            f"ATOM  {serial:5d} {name} {resname} {chain_id}{seqid:4d}    "
                            f"{pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}"
                            f"  1.00  0.00          {elem}\n"
                        )
                        serial += 1
                        atom_count += 1
        out.write("END\n")
    if atom_count == 0:
        raise RuntimeError(f"no polymer atoms extracted from {source_cif}")
    return atom_count


def run_command(cmd: list[str], cwd: Path | None = None) -> dict[str, Any]:
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True, check=False)
    return {
        "cmd": cmd,
        "returncode": proc.returncode,
        "stdout_tail": stderr_tail(proc.stdout),
        "stderr_tail": stderr_tail(proc.stderr),
    }


def parse_excess_inter_residue_delete_arg(stderr: str) -> str | None:
    residues: dict[str, list[str]] = {}
    for chain, resnum in re.findall(r"matched with excess inter-residue bond\(s\):\s*([^:\s]+):(\d+)", stderr):
        residues.setdefault(chain, [])
        if resnum not in residues[chain]:
            residues[chain].append(resnum)
    if not residues:
        return None
    return ",".join(f"{chain}:{','.join(nums)}" for chain, nums in residues.items())


def retry_meeko_deleting_excess_bond_residues(result: dict[str, Any]) -> dict[str, Any]:
    delete_arg = parse_excess_inter_residue_delete_arg(result.get("stderr_tail", ""))
    if not delete_arg:
        return result
    cmd = list(result["cmd"]) + ["-d", delete_arg]
    retry = run_command(cmd)
    retry["stderr_tail"] = (
        f"Retry after deleting residues with excess inter-residue bonds ({delete_arg}).\n"
        f"{retry.get('stderr_tail', '')}"
    ).strip()
    return retry


def parse_grid_center_from_vina_config(path: Path | None) -> tuple[float, float, float] | None:
    if path is None or not path.is_file():
        return None
    values: dict[str, float] = {}
    for raw in path.read_text().splitlines():
        if "=" not in raw:
            continue
        key, value = raw.split("=", 1)
        key = key.strip()
        if key in {"center_x", "center_y", "center_z"}:
            values[key] = float(value.strip())
    if {"center_x", "center_y", "center_z"}.issubset(values):
        return (values["center_x"], values["center_y"], values["center_z"])
    return None


def infer_ligand_center_from_cif(cif_path: Path | None) -> tuple[float, float, float] | None:
    if cif_path is None or not cif_path.is_file():
        return None
    st = gemmi.read_structure(str(cif_path))
    coords: list[tuple[float, float, float]] = []
    solvent_ions = {"HOH", "WAT", "NA", "CL", "K", "MG", "CA", "ZN", "MN", "FE", "CU"}
    for model in st:
        for chain in model:
            for residue in chain:
                if residue.entity_type != gemmi.EntityType.NonPolymer and residue.het_flag != "H":
                    continue
                if residue.name.upper() in solvent_ions:
                    continue
                coords.extend((atom.pos.x, atom.pos.y, atom.pos.z) for atom in residue)
    if not coords:
        return None
    return (
        sum(x for x, _, _ in coords) / len(coords),
        sum(y for _, y, _ in coords) / len(coords),
        sum(z for _, _, z in coords) / len(coords),
    )


def validate_receptor_pdbqt(
    source_pdb: Path,
    receptor_pdbqt: Path,
    *,
    allow_zero_receptor_charges: bool = False,
    pocket_center: tuple[float, float, float] | None = None,
    pocket_radius: float = 12.0,
    backend_used: str | None = None,
    warning_text: str = "",
) -> dict[str, Any]:
    source_coords = parse_atom_coords(source_pdb)
    receptor_coords = parse_atom_coords(receptor_pdbqt, pdbqt=True)
    receptor_records = parse_pdbqt_atom_records(receptor_pdbqt)
    source_stats = coord_stats(source_coords)
    receptor_stats = coord_stats(receptor_coords)
    receptor_charge_stats = charge_stats(receptor_records)
    local_records = pocket_records(receptor_records, pocket_center, pocket_radius)
    pocket_charge_stats = charge_stats(local_records)
    distance = centroid_distance(source_stats["centroid"], receptor_stats["centroid"])
    failure_reason = ""
    production_failures: list[str] = []
    if not receptor_pdbqt.is_file() or receptor_pdbqt.stat().st_size == 0:
        failure_reason = f"receptor PDBQT missing or empty: {receptor_pdbqt}"
    elif receptor_stats["atom_count"] == 0:
        failure_reason = "receptor PDBQT contains no parseable ATOM/HETATM coordinates"
    elif source_stats["atom_count"] == 0:
        failure_reason = "source protein PDB contains no parseable ATOM coordinates"
    elif receptor_stats["atom_count"] < max(20, int(source_stats["atom_count"] * 0.2)):
        failure_reason = (
            f"receptor atom count unexpectedly low: {receptor_stats['atom_count']} "
            f"vs source {source_stats['atom_count']}"
        )
    elif distance is not None and distance > 5.0:
        failure_reason = f"receptor/source centroid mismatch too large: {distance:.3f} A"

    if failure_reason:
        production_failures.append(failure_reason)
    charge_std = receptor_charge_stats.get("charge_std")
    zero_fraction = receptor_charge_stats.get("zero_charge_fraction")
    if receptor_charge_stats.get("charge_count", 0) == 0:
        production_failures.append("receptor PDBQT has no parseable charges")
    elif not allow_zero_receptor_charges:
        if charge_std is not None and charge_std <= 0:
            production_failures.append("receptor charge_std is zero")
        if zero_fraction is not None and zero_fraction >= 1.0:
            production_failures.append("all receptor charges are zero")
    if pocket_center is not None and receptor_records:
        pocket_zero_fraction = pocket_charge_stats.get("zero_charge_fraction")
        pocket_charge_std = pocket_charge_stats.get("charge_std")
        if not local_records:
            production_failures.append(f"no receptor atoms within {pocket_radius:g} A of grid center")
        elif not allow_zero_receptor_charges:
            if pocket_charge_std is not None and pocket_charge_std <= 0:
                production_failures.append("pocket charge_std is zero")
            if pocket_zero_fraction is not None and pocket_zero_fraction >= 1.0:
                production_failures.append("all pocket-local receptor charges are zero")
    if "Failed to kekulize aromatic bonds" in warning_text:
        production_failures.append("OpenBabel failed to kekulize aromatic bonds")

    return {
        "validation_pass": not failure_reason,
        "failure_reason": failure_reason,
        "production_valid": not production_failures,
        "validation_failure_reason": "; ".join(production_failures),
        "backend_used_for_validation": backend_used,
        "source_atom_count": source_stats["atom_count"],
        "receptor_atom_count": receptor_stats["atom_count"],
        "receptor_charge_stats": receptor_charge_stats,
        "pocket_center": [round(v, 4) for v in pocket_center] if pocket_center is not None else None,
        "pocket_radius": pocket_radius if pocket_center is not None else None,
        "pocket_atom_count": len(local_records) if pocket_center is not None else None,
        "pocket_charge_stats": pocket_charge_stats if pocket_center is not None else None,
        "coordinate_centroid_source": source_stats["centroid"],
        "coordinate_centroid_pdbqt": receptor_stats["centroid"],
        "coordinate_minmax_source": source_stats["minmax"],
        "coordinate_minmax_pdbqt": receptor_stats["minmax"],
        "centroid_distance": round(distance, 4) if distance is not None else None,
    }


def candidate_backends(backend: str) -> list[str]:
    if backend == "auto":
        return ["meeko_raw", "meeko_sanitized", "openbabel_fallback"]
    if backend == "meeko":
        return ["meeko_raw"]
    if backend == "meeko_sanitized":
        return ["meeko_sanitized"]
    if backend == "openbabel":
        return ["openbabel_fallback"]
    raise ValueError(f"unsupported receptor prep backend: {backend}")


def prepare_receptor_pdbqt_auto(
    source_protein_pdb: str | Path,
    output_prefix: str | Path,
    output_dir: str | Path,
    *,
    target: str = "",
    source_complex_cif: str | Path | None = None,
    default_altloc: str = "A",
    backend: str = "auto",
    receptor_pdbqt_override: str | Path | None = None,
    allow_zero_receptor_charges: bool = False,
    pocket_center: tuple[float, float, float] | None = None,
    pocket_radius: float = 12.0,
) -> Path:
    source_pdb = Path(source_protein_pdb).expanduser().resolve()
    out_prefix = Path(output_prefix).expanduser().resolve()
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "receptor_prep_report.json"
    receptor_pdbqt = out_dir / "receptor.pdbqt"
    report: dict[str, Any] = {
        "target": target,
        "source_protein_pdb": str(source_pdb),
        "source_complex_cif": str(source_complex_cif) if source_complex_cif else None,
        "backend_requested": backend,
        "backend_used": None,
        "commands_attempted": [],
        "return_codes": [],
        "stderr_tail": [],
        "receptor_pdbqt_path": str(receptor_pdbqt),
        "validation_pass": False,
        "production_valid": False,
        "allow_zero_receptor_charges": allow_zero_receptor_charges,
        "failure_reason": "",
        "validation_failure_reason": "",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }

    try:
        if not source_pdb.is_file() or source_pdb.stat().st_size == 0:
            if source_complex_cif:
                source_cif = Path(source_complex_cif).expanduser().resolve()
                if not source_cif.is_file() or source_cif.stat().st_size == 0:
                    raise RuntimeError(f"source protein PDB and source complex CIF are missing: {source_pdb}, {source_cif}")
                extract_protein_pdb_from_cif(source_cif, source_pdb)
                report["source_protein_extracted_from_cif"] = True
            else:
                raise RuntimeError(f"source protein PDB missing or empty: {source_pdb}")

        if receptor_pdbqt_override:
            override = Path(receptor_pdbqt_override).expanduser().resolve()
            if not override.is_file() or override.stat().st_size == 0:
                raise RuntimeError(f"manual receptor PDBQT override missing or empty: {override}")
            if override != receptor_pdbqt:
                shutil.copy2(override, receptor_pdbqt)
            validation = validate_receptor_pdbqt(
                source_pdb,
                receptor_pdbqt,
                allow_zero_receptor_charges=allow_zero_receptor_charges,
                pocket_center=pocket_center,
                pocket_radius=pocket_radius,
                backend_used="manual_override",
            )
            report.update(validation)
            report["backend_used"] = "manual_override"
            if not validation["production_valid"]:
                raise RuntimeError(validation["validation_failure_reason"])
            report_path.write_text(json.dumps(report, indent=2) + "\n")
            return receptor_pdbqt

        mk_prepare = shutil.which("mk_prepare_receptor.py") or shutil.which("mk_prepare_receptor")
        obabel = shutil.which("obabel")
        sanitized_pdb = out_dir / "receptor_input.sanitized.pdb"

        for stage in candidate_backends(backend):
            if stage in {"meeko_sanitized", "openbabel_fallback"} and not sanitized_pdb.exists():
                sanitize_protein_pdb(source_pdb, sanitized_pdb, default_altloc=default_altloc)

            if stage == "meeko_raw":
                if not mk_prepare:
                    result = {"cmd": ["mk_prepare_receptor.py"], "returncode": 127, "stderr_tail": "mk_prepare_receptor.py not found"}
                else:
                    result = run_command([
                        mk_prepare,
                        "-i", str(source_pdb),
                        "-o", str(out_prefix),
                        "-p",
                        "--default_altloc", default_altloc,
                    ])
                    if result["returncode"] != 0:
                        result = retry_meeko_deleting_excess_bond_residues(result)
            elif stage == "meeko_sanitized":
                if not mk_prepare:
                    result = {"cmd": ["mk_prepare_receptor.py"], "returncode": 127, "stderr_tail": "mk_prepare_receptor.py not found"}
                else:
                    result = run_command([
                        mk_prepare,
                        "-i", str(sanitized_pdb),
                        "-o", str(out_prefix),
                        "-p",
                        "--default_altloc", default_altloc,
                    ])
                    if result["returncode"] != 0:
                        result = retry_meeko_deleting_excess_bond_residues(result)
            elif stage == "openbabel_fallback":
                if not obabel:
                    result = {"cmd": ["obabel"], "returncode": 127, "stderr_tail": "obabel not found"}
                else:
                    result = run_command([obabel, str(sanitized_pdb), "-O", str(receptor_pdbqt), "-xr"])
            else:
                raise AssertionError(stage)

            report["commands_attempted"].append(result["cmd"])
            report["return_codes"].append(result["returncode"])
            report["stderr_tail"].append(result.get("stderr_tail", ""))

            produced = out_prefix.with_suffix(".pdbqt")
            if produced.exists() and produced != receptor_pdbqt:
                produced.replace(receptor_pdbqt)

            validation = validate_receptor_pdbqt(
                sanitized_pdb if stage != "meeko_raw" else source_pdb,
                receptor_pdbqt,
                allow_zero_receptor_charges=allow_zero_receptor_charges,
                pocket_center=pocket_center,
                pocket_radius=pocket_radius,
                backend_used=stage,
                warning_text=result.get("stderr_tail", ""),
            )
            report.update(validation)
            if result["returncode"] == 0 and validation["production_valid"]:
                report["backend_used"] = stage
                report_path.write_text(json.dumps(report, indent=2) + "\n")
                return receptor_pdbqt
            report["failure_reason"] = (
                validation["validation_failure_reason"]
                or validation["failure_reason"]
                or f"{stage} failed with return code {result['returncode']}"
            )

        raise RuntimeError(report["failure_reason"] or "all receptor preparation backends failed")
    except Exception as exc:
        report["failure_reason"] = f"{type(exc).__name__}: {exc}"
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-protein-pdb", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--output-prefix", default=None)
    parser.add_argument("--target", default="")
    parser.add_argument("--source-complex-cif", default=None)
    parser.add_argument("--default-altloc", default="A")
    parser.add_argument("--backend", choices=["auto", "meeko", "meeko_sanitized", "openbabel"], default="auto")
    parser.add_argument("--receptor-pdbqt", default=None, help="Explicit debug override; not used in normal production")
    parser.add_argument("--allow-zero-receptor-charges", action="store_true")
    parser.add_argument("--grid-source-cif", action="store_true", help="Infer pocket center directly from source complex CIF ligand coordinates")
    parser.add_argument("--grid-center", nargs=3, type=float, default=None, metavar=("X", "Y", "Z"))
    parser.add_argument("--vina-config", default=None)
    parser.add_argument("--pocket-radius", type=float, default=12.0)
    args = parser.parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_prefix = Path(args.output_prefix).expanduser().resolve() if args.output_prefix else output_dir / "receptor"
    source_cif = Path(args.source_complex_cif).expanduser().resolve() if args.source_complex_cif else None
    if args.grid_center:
        pocket_center = tuple(args.grid_center)
    elif args.grid_source_cif:
        pocket_center = infer_ligand_center_from_cif(source_cif)
        if pocket_center is None:
            raise RuntimeError("--grid-source-cif requested but no non-solvent ligand coordinates were found")
    else:
        pocket_center = parse_grid_center_from_vina_config(
            Path(args.vina_config).expanduser().resolve() if args.vina_config else None
        )
    path = prepare_receptor_pdbqt_auto(
        args.source_protein_pdb,
        output_prefix,
        output_dir,
        target=args.target,
        source_complex_cif=source_cif,
        default_altloc=args.default_altloc,
        backend=args.backend,
        receptor_pdbqt_override=args.receptor_pdbqt,
        allow_zero_receptor_charges=args.allow_zero_receptor_charges,
        pocket_center=pocket_center,
        pocket_radius=args.pocket_radius,
    )
    print(path)
    print(output_dir / "receptor_prep_report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
