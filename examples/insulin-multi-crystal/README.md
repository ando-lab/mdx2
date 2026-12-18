# Multi-crystal example

This example reproduces the data processing and analysis described here:

> Meisburger SP & Ando N. Scaling and merging macromolecular diffuse scattering with *mdx2*. Acta Cryst. D **80**, 299–313 (2024). [DOI](https://doi.org/10.1107/S2059798324002705)

## Download the raw data

First, download the raw diffraction images from Zenodo (doi:10.5281/zenodo.10515006) and extract the `*.tgz` files.

## Data processing

Data processing is orchestrated by chaining together *DIALS* and *mdx2* command-line programs using the Bourne Again Shell (BASH) scripting language. The scripts `1-*.sh` through `7-*.sh` should be executed sequentially; `7-mdx2_report.sh` writes the summary reports copied in [reports/](reports). Scripts `1-dials_all.sh` and `2-dials_background.sh` require a `dials` installation and read the images from the folder given by the `DATADIR` environment variable (e.g. `DATADIR=/path/to/insulin bash 1-dials_all.sh`). The remaining scripts should be run after activating the `mdx2` environment. The *mdx2* programs use all available CPU cores by default (`--nproc` limits them). All scripts are run from the same base processing directory, and they produce the following output directory structure containing ~54 Gb of processed data:

```
. (project root)
├── dials
│   ├── 1_1
│   ├── 1_2
│   ├── 1_3
│   ├── 1_4
│   ├── 1_5
│   ├── 1_6
│   ├── 1_7
│   ├── 1_8
│   ├── 1_9
│   ├── 1_bkg
│   ├── 2_1
│   ├── 2_2
│   ├── 2_3
│   ├── 2_4
│   ├── 2_5
│   ├── 2_6
│   ├── 2_7
│   ├── 2_8
│   └── 2_bkg
└── mdx2
    ├── 1_bkg
    ├── 2_bkg
    ├── partial_merge
    ├── split_00
    ├── split_01
    ├── split_02
    ├── split_03
    ├── split_04
    ├── split_05
    ├── split_06
    ├── split_07
    ├── split_08
    ├── split_09
    ├── split_10
    ├── split_11
    ├── split_12
    ├── split_13
    ├── split_14
    ├── split_15
    └── split_16
```

## Data analysis

Statistical analysis of scattering and visualization tasks are performed in Python using the *mdx2* package and standard tools such as *pandas* and *numpy*. The included Jupyter notebooks contain all pre-processing and plotting steps for the figures in Meisburger & Ando 2024:

- Figure 2 -- [dials_scale_factors.ipynb](dials_scale_factors.ipynb)
- Figure 3 -- [scaling_model.ipynb](scaling_model.ipynb)
- Figure 4 -- [map_statistics.ipynb](map_statistics.ipynb)
- Figure 5 -- [visualization.ipynb](visualization.ipynb)
- Figure S1 -- [scale_factor_mdx2_vs_dials.ipynb](scale_factor_mdx2_vs_dials.ipynb)
- Figure S2 -- [cchalf_vs_redundancy.ipynb](cchalf_vs_redundancy.ipynb)

The figures in the paper were made with *mdx2* 1.0. The scripts and notebooks here have been updated for *mdx2* 2.0, which changed how observations are scaled and merged (Poisson statistics, outlier rejection and random half-datasets), so the plots differ slightly from the published ones; the conclusions are unchanged. To reproduce the published figures exactly, use the version of this example at tag [`v1.0.5`](https://github.com/prism-science/mdx2/tree/v1.0.5/examples/insulin-multi-crystal) with *mdx2* 1.0.5.
