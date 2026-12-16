#!/usr/bin/env python3
"""Calculate BoltzDock consensus scores for a single target and library."""

from __future__ import annotations

import argparse
import csv
import gzip
import math
from pathlib import Path


REQUIRED = {"query_id", "smiles", "docking_score", "affinity_probability_binary"}


def open_csv(path: Path, mode: str):
    opener = gzip.open if path.suffix == ".gz" else open
    return opener(path, mode, encoding="utf-8", newline="")


def parse_score(row: dict[str, str]) -> tuple[float, float] | None:
    try:
        docking = -float(row["docking_score"])
        affinity = float(row["affinity_probability_binary"])
    except (ValueError, TypeError):
        return None
    if not (math.isfinite(docking) and math.isfinite(affinity)):
        return None
    return docking, affinity


def normalize(value: float, low: float, high: float) -> float:
    return (value - low) / (high - low) if high > low else 0.0


def scan(path: Path, allow_repeated_ids: bool) -> dict:
    lows = [math.inf, math.inf]
    highs = [-math.inf, -math.inf]
    rows = valid = 0
    ids: set[str] = set()
    with open_csv(path, "rt") as handle:
        reader = csv.DictReader(handle)
        if not REQUIRED.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing columns: {sorted(REQUIRED - set(reader.fieldnames or []))}")
        for row in reader:
            rows += 1
            compound_id = row["query_id"]
            if not compound_id or (not allow_repeated_ids and compound_id in ids):
                raise ValueError(f"Blank or duplicate query_id at row {rows}: {compound_id!r}")
            if not allow_repeated_ids:
                ids.add(compound_id)
            scores = parse_score(row)
            if scores is None:
                continue
            valid += 1
            for i, score in enumerate(scores):
                lows[i] = min(lows[i], score)
                highs[i] = max(highs[i], score)
    if not valid:
        raise ValueError("No rows have both finite scores")
    return {
        "input_rows": rows,
        "valid_rows": valid,
        "excluded_nonfinite_rows": rows - valid,
        "docking_oriented_min": lows[0],
        "docking_oriented_max": highs[0],
        "affinity_probability_min": lows[1],
        "affinity_probability_max": highs[1],
    }


def build(input_path: Path, output_path: Path, allow_repeated_ids: bool = False) -> dict:
    if output_path.exists() or input_path.resolve() == output_path.resolve():
        raise FileExistsError(output_path)
    stats = scan(input_path, allow_repeated_ids)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open_csv(input_path, "rt") as source, open_csv(output_path, "xt") as sink:
        reader = csv.DictReader(source)
        fields = list(reader.fieldnames or [])
        score = "paper_consensus_0p5_0p5"
        if score in fields:
            raise ValueError(f"{score} already in input")
        if allow_repeated_ids:
            if "source_row" in fields:
                raise ValueError("source_row already in input")
            fields.append("source_row")
        writer = csv.DictWriter(sink, fieldnames=[*fields, score])
        writer.writeheader()
        for i, row in enumerate(reader):
            scores = parse_score(row)
            if scores is None:
                continue
            d, a = scores
            dock = normalize(d, stats["docking_oriented_min"], stats["docking_oriented_max"])
            prob = normalize(a, stats["affinity_probability_min"], stats["affinity_probability_max"])
            if allow_repeated_ids:
                row["source_row"] = i
            writer.writerow({**row, score: format(0.5 * dock + 0.5 * prob, ".17g")})
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-repeated-ids", action="store_true",
                        help="Distinguish repeated IDs by zero-based source row")
    args = parser.parse_args()
    stats = build(args.input, args.output, args.allow_repeated_ids)
    print(f"Scored {stats['valid_rows']} of {stats['input_rows']} rows")
