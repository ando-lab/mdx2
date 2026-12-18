[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.10519718.svg)](https://doi.org/10.5281/zenodo.10519718)
[![Anaconda-Server Badge](https://anaconda.org/conda-forge/mdx2/badges/version.svg)](https://anaconda.org/conda-forge/mdx2)

# *mdx2*: macromolecular diffuse scattering data reduction in python

New here? Have a look at our recent [Blog post](https://prismscience.org/research/mdx2). See also [Examples](#examples) and [References](#references), below.

## Examples

- Introductory walkthrough using a small insulin dataset: [examples/insulin-tutorial](examples/insulin-tutorial/README.md)
- Scripts and notebooks to regenerate the figures from Meisburger & Ando, Acta Cryst. D (2024): [examples/insulin-multi-crystal](examples/insulin-multi-crystal).
- External repo that batch reprocesses the Mac1 datasets in Zielinski et al., The Stacks (2026): [github.com/prism-science/diffuse-processing-mac1-east-west](https://github.com/prism-science/diffuse-processing-mac1-east-west)

## Versions

### What's new in 2.0

- **Much faster.** The slow steps run compiled, multi-threaded code: `mdx2.scale` is 20–30x faster on large datasets and needs about half the memory (two Eiger 16M sweeps: 30 min → 1 min), and importing, peak finding, integration, corrections and merging are all faster, with less memory. Files are compressed with Blosc instead of gzip, so they are written and read several times faster.
- **Good defaults, fewer options to remember.** Every command uses all available CPU cores (`--nproc N` limits it to N). `mdx2.scale` refines all four scaling models (what `--mca2020` used to do). `mdx2.merge` rejects outliers and splits the data into random half-datasets for CC<sub>1/2</sub>. So, for example, `mdx2.merge corrected.nxs --scale scales.nxs` now does what needed `--outlier 5 --split randomHalf --nproc -1` before.
- **Better statistics for weak data.** Scaling and merging treat the counts as Poisson-distributed, which matters where voxels record only a few photons.

Data processed with 1.x: re-run the *mdx2* steps from `mdx2.import_geometry` on (scaling and merging need geometry and corrected files from 2.0, and say so if given older ones). Scripts written for 1.x: see the options marked *removed* in the CHANGELOG. 2.0 needs Python ≥ 3.11 and DIALS/dxtbx ≥ 3.28.1.

Release notes for each version, including changes not yet released (in `dev`): [CHANGELOG.md](CHANGELOG.md).

## Installation

### Prerequisites

You'll need package manager for conda environments. If you don't have one already, we recommend installing [miniforge](https://github.com/conda-forge/miniforge), which includes conda and mamba commands, and has the conda-forge channel as its default. If you use a different manager, you'll need to add the flag `-c conda-forge`.

### User install (miniforge)

Minimal install:

```bash
mamba create -n mdx2
mamba activate mdx2
mamba install mdx2
```

Recommended: add packages for Bragg processing, jupyter notebooks, and nexus visualization

```bash
mamba install jupyterlab dials xia2 nexpy
```

## Performance notes

`mdx2.scale` runs its passes over the data on multiple threads (numba). Typical memory: about 150 bytes per observation (17 GB for 112M observations).

- CPU cores: every command takes `--nproc N`, use at most N cores (default -1: all available CPUs, respecting the affinity mask and container quotas). On shared machines, choose fewer.
- Threading layer: mdx2 uses numba's `workqueue` layer. Set `NUMBA_THREADING_LAYER` to override; numba's OpenMP layer gave wrong results on some multi-core Linux nodes, and mdx2 stops with an error if a parallel pass miscounts observations.
- Transparent huge pages: on Linux machines where huge pages are allocated with direct compaction (`/sys/kernel/mm/transparent_hugepage/defrag` set to `madvise`) and most memory is page cache, large numpy allocations can stall. If loading and grouping are unexpectedly slow (see `--profile`), try `NUMPY_MADVISE_HUGEPAGE=0`; on one shared node this made the run 2x faster. Where plenty of memory is free, huge pages help, so leave it on.
- To check a new machine: `pytest tests/test_scaling_engines.py`, and on real data `MDX2_TEST_HKL=corrected.nxs pytest -s tests/test_scaling_real_data.py`.

## Contributing

Mdx2 is being developed in collaboration with [The Diffuse Project](https://diffuse.science), and the `dev` branch in the org's fork contains the latest changes: [prism-science/mdx2/tree/dev](https://github.com/prism-science/mdx2/tree/dev).

Contributions can be made by branching from `dev`, and submitting PRs to that branch. When it is time for a new release, the `dev` branch is merged upstream to the `ando-lab/mdx2` repo.

### Developer install (conda + pip from dev branch of prism-science fork)

```bash
git clone -b dev https://github.com/prism-science/mdx2.git
cd mdx2
mamba create -f env.yaml -n mdx2-dev
mamba activate mdx2-dev
pip install -e ".[dev]"
```

The last line installs mdx2 in editable mode, with optional development tools including pytest and ruff.

CI runs the tests and ruff (pinned in the `dev` extra; notebooks are excluded). Before pushing:

```bash
ruff check . && ruff format --check .
pytest -q
```

## References

Publications describing [ando-lab/mdx2](https://github.com/ando-lab/mdx2):

- Meisburger SP & Ando N. Scaling and merging macromolecular diffuse scattering with *mdx2*. Acta Cryst. D **80**, 299–313 (2024). [DOI](https://doi.org/10.1107/S2059798324002705)
- Meisburger SP & Ando N. Chapter Two - Processing macromolecular diffuse scattering data. In *Methods in Enzymology* Volume **688**, 43–86 (2023). [DOI](https://doi.org/10.1016/bs.mie.2023.06.010), [BioRxiv](https://www.biorxiv.org/content/10.1101/2023.06.04.543637v1)

Publications using *mdx2*:

- Zielinski K, Meisburger SP, Lu K, Bassim V, Holton J, Fraser JS & Ando N. Iterating diffuse scattering protocols in parallel leads to reproducible, high-quality data from Mac1. *The Stacks* (2026). [DOI](https://doi.org/10.82153/hrpy-t681)

*Mdx2* is based on algorithms and general philosophy of [ando-lab/mdx-lib](https://github.com/ando-lab/mdx-lib), described here:

- Meisburger SP, Case DA & Ando N. Diffuse X-ray scattering from correlated motions in a protein crystal. *Nature Communications* **11**, 1271 (2020). [DOI](https://doi.org/10.1038/s41467-020-14933-6)
- Meisburger SP, Case DA, & Ando N. Robust total X-ray scattering workflow to study correlated motion of proteins in crystals. *Nature Communications* **14**, 1228 (2023). [DOI](https://doi.org/10.1038/s41467-023-36734-3)