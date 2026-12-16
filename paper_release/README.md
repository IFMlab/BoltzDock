# Study settings

[Campaigns](indexes/campaign_index.csv) lists the 15 target and library combinations with their score files in the data archive. Use `score_consensus_0p5_0p5` for the six 1M libraries and `consensus_score` for the AmpC combined tables and `derived/CNR1_10M_filtered.csv.gz`. The 100K comparator scores, including LigUnity, are in `sources_100k/` in the archive.

## Paper consensus

Within each target and library, retain rows with finite docking and affinity scores. Reverse the sign of the docking score. Scale each component independently to [0, 1] using its range over those rows; a constant component maps to zero.

```
consensus = 0.5 * minmax(-docking_score) + 0.5 * minmax(affinity_probability_binary)
```

For this calculation on a joined table from one target and one library, run the following from the repository root:

```sh
python scripts/paper_consensus.py --input joined.csv --output scores.csv
```

The required columns are `query_id`, `smiles`, `docking_score` and `affinity_probability_binary`. For repeated identifiers, add `--allow-repeated-ids` to keep each input row. Use the paper calculation for both components; the general CLI adapter scales only the docking component.

## Compound identity

The 100K score joins use SMILES. When a SMILES has multiple docking scores in a larger library, the join also uses occurrence order. The AmpC exports retain the first occurrences for each SMILES. For AmpC 10M, identify each record by its source row: 9,988,849 scored rows represent 9,988,783 unique IDs. Activity labels use exact matches to active SMILES.

[Reference ligands](indexes/reference_ligand_candidates.csv) links the YAML inputs to matching activity labels. [Campaign settings](production_config_candidates/README.md) gives the 1M and 10M parameter templates.
