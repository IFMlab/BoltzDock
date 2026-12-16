# BoltzDock

BoltzDock generates ligand poses with Uni-Dock, AutoDock Vina or DiffDock and scores them with the Boltz-2 affinity head. The default engine is Uni-Dock. The workflow builds on [Boltzina](https://github.com/ohuelab/boltzina); the affinity backend is in `vendor/boltz_affinity_backend/`.

## Installation

```sh
git clone https://github.com/IFMlab/BoltzDock.git
cd BoltzDock
conda env create -f environment.yml
conda activate boltzdock
pip install -e .
boltzdock setup --all --dry-run --output-dir setup_check
```

The last command previews the tools and model downloads. Remove `--dry-run` to install them. The full setup checks CUDA, the docking programs and the external DiffDock installation. Use `BOLTZDOCK_DIFFDOCK_ROOT` and `BOLTZDOCK_DIFFDOCK_PYTHON` for DiffDock. Model weights use `BOLTZ_CACHE` or `~/.boltz`.

## Example

```sh
boltzdock run example/ligands.smi --yaml example/DRD4.yml --use-msa-server --output-dir results
```

This example requests an alignment from the MSA server, predicts the reference complex, docks the ligands and writes the scores to `results/dataset.csv`. Use `boltzdock run --help` for FASTA and sequence input options.

## Paper

The [study settings and scoring formula](paper_release/README.md) describe the two-component consensus used for the paper. [BetterNN](https://github.com/IFMlab/BetterNN) contains the surrogate and the scripts for analyzing the data archive.

## Acknowledgements

BoltzDock builds on scientific software and methods from several projects:

- [Boltzina](https://github.com/ohuelab/boltzina): the primary workflow inspiration and source of the Boltz-2 affinity-head scoring approach used by BoltzDock.
- [Boltz-2](https://github.com/jwohlwend/boltz): structure prediction and affinity-head scoring. The bundled backend includes [Boltz code](vendor/boltz_affinity_backend/LICENSE.boltz) and [Boltzina code](vendor/boltz_affinity_backend/LICENSE). Model weights use the Boltz cache.
- [Uni-Dock](https://github.com/dptech-corp/Uni-Dock): GPU docking engine. The bundled Python tools are adapted for BoltzDock under the [Apache License 2.0](vendor/unidock_tools/LICENSE).
- [DiffDock](https://github.com/gcorso/DiffDock): optional learned pose-generation backend. If you use DiffDock through BoltzDock, cite the DiffDock paper; if you use DiffDock-L models, also cite the DiffDock-L paper:

```bibtex
@inproceedings{corso2023diffdock,
    title={DiffDock: Diffusion Steps, Twists, and Turns for Molecular Docking},
    author={Corso, Gabriele and Stärk, Hannes and Jing, Bowen and Barzilay, Regina and Jaakkola, Tommi},
    booktitle={International Conference on Learning Representations (ICLR)},
    year={2023}
}

@inproceedings{corso2024discovery,
    title={Deep Confident Steps to New Pockets: Strategies for Docking Generalization},
    author={Corso, Gabriele and Deng, Arthur and Polizzi, Nicholas and Barzilay, Regina and Jaakkola, Tommi},
    booktitle={International Conference on Learning Representations (ICLR)},
    year={2024}
}
```
- RCSB MAXIT: PDB/mmCIF conversion and validation used during Boltz-2 affinity rescoring.
- RDKit: ligand parsing, molecule handling, conformer generation, and SDF I/O.
- PyTorch: neural-network runtime used by the Boltz/Boltz-2 stack.
