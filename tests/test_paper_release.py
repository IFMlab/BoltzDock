import csv
import gzip
import tempfile
import unittest
from pathlib import Path

from scripts.paper_consensus import build


def write_csv(path, rows):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class PaperReleaseTests(unittest.TestCase):
    def test_paper_consensus_and_ranges(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "joined.csv.gz"
            output = root / "paper.csv.gz"
            write_csv(source, [
                {"query_id": "a", "smiles": "CC", "is_active": "1", "docking_score": "-10", "affinity_probability_binary": "0.2"},
                {"query_id": "b", "smiles": "CCC", "is_active": "0", "docking_score": "-5", "affinity_probability_binary": "0.8"},
            ])
            stats = build(source, output)
            with gzip.open(output, "rt") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(stats["valid_rows"], 2)
            self.assertEqual(stats["docking_oriented_min"], 5)
            self.assertEqual(stats["affinity_probability_max"], 0.8)
            self.assertAlmostEqual(float(rows[0]["paper_consensus_0p5_0p5"]), 0.5)
            self.assertAlmostEqual(float(rows[1]["paper_consensus_0p5_0p5"]), 0.5)
            self.assertEqual(rows[0]["is_active"], "1")
            self.assertEqual(stats["excluded_nonfinite_rows"], 0)

    def test_duplicate_id_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "joined.csv"
            row = {"query_id": "same", "smiles": "CC", "docking_score": "-5", "affinity_probability_binary": "0.2"}
            write_csv(source, [row, row])
            with self.assertRaisesRegex(ValueError, "duplicate query_id"):
                build(source, root / "paper.csv")

    def test_repeated_ids_in_input_order(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "scores.csv"
            output = source.with_name("consensus.csv")
            write_csv(source, [
                {"query_id": "a", "smiles": "CC", "docking_score": "-5", "affinity_probability_binary": "0.2"},
                {"query_id": "a", "smiles": "CC", "docking_score": "-10", "affinity_probability_binary": "0.8"},
            ])
            build(source, output, allow_repeated_ids=True)
            with output.open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([r["query_id"] for r in rows], ["a", "a"])
            self.assertEqual([r["source_row"] for r in rows], ["0", "1"])
            self.assertEqual([float(r["paper_consensus_0p5_0p5"]) for r in rows], [0., 1.])


if __name__ == "__main__":
    unittest.main()
