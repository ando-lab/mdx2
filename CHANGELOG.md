# Changelog

Release notes for mdx2. Versions before 1.0.2 are not listed.

## 2.0.0 (in `dev`, not yet released)

File format, command line and dependencies change in 2.0: see the entries below, and the *removed* markers for what scripts written for 1.x need to change.

Dependencies.

- dxtbx >= 3.28.1 (DIALS >= 3.28.1), the first release that reads NXmx files whose `depends_on` chain is broken, such as the CHESS Eiger 16M master files (cctbx/dxtbx#866). dxtbx 3.28.1 is built for Python >= 3.11, so mdx2 now requires Python >= 3.11 (previously 3.10, which `env.yaml` pinned).
- CHESS Eiger data no longer need the dials-extensions format class to be read. Its header gives the rotation axis as (1, 0, 0), but the CHESS goniometer rotates the other way: pass `geometry.goniometer.axis=-1,0,0` to `dials.import` (which dials-extensions did automatically). `mdx2.import_data` is unaffected: it takes the geometry from the `.expt` file. For CHESS Eiger data recorded with detector firmware older than 2022.1.2, whose module size dials-extensions also corrects, the extension can still be installed.
- xarray and matplotlib are now required (`pyproject.toml`; `env.yaml` already listed them). `mdx2.report` imports both, so a pip-only install could not run it.

Examples.

- Both examples regenerated with 2.0. Multi-crystal: the scripts use the new defaults (no `--nproc`, `--mca2020` or `--outlier 5 --split randomHalf`), `DATADIR` is an environment variable, `dials.import` takes a frame template and an explicit image range (in the tutorial too), a new `7-mdx2_report.sh` writes the reports, and the Figure 5 notebook uses `mdx2.report.visualization.extract_central_slice` instead of the removed `mdx2.map`. The figures stay close to the published ones; the README points to tag `v1.0.5` for the exact versions. Tutorial: Parts 5–7 rewritten around `mdx2.report` (scaling with the scale factor _b_ only, as in the book chapter; the merge's random half-datasets replace the manual split); the README cites the chapter, written for mdx2 0.3.1.

xarray. Gridded objects convert to labelled xarray arrays for analysis and plotting:

- `to_xarray()` on `GridData`, `MillerIndex` (Dataset of h, k, l on phi, iy, ix), `Corrections` (one variable per correction on iy, ix), `HKLGrid` (one variable per column on fractional h, k, l) and `ImageSeries` (counts as float32 with masked pixels NaN, `exposure_time` along phi; take a slice first, e.g. `image_series[:10, :, :].to_xarray()`, since it reads every frame it covers). xarray is imported only when these are called, so the command-line tools don't load it.
- Fixed: `plot()` on any scaling model raised an error (it referred to `to_xarray` without calling it); `AbsorptionModel.to_xarray` and `DetectorModel.to_xarray` labelled the `iy` axis with the `ix` coordinates; `DetectorModel.from_xarray` returned an `AbsorptionModel` (and failed).

Command line (#93). Scripts written for 1.x need the changes marked *removed*.

- `--nproc N` means the same in every command: use at most N CPU cores. `-1` (the default everywhere; previously 1 for most commands) uses all the CPUs available to the process, respecting the affinity mask and container CPU quotas. Other negative values are rejected (previously -N meant all but N - 1). The count is advisory: a command uses fewer if it has fewer tasks (e.g. one process per detector module) or fewer CPUs are available. Commands that run in one process accept it and ignore it.
- `mdx2.import_data`: `--nproc` is the total number of cores, `--nthreads` the threads per process (default 4), so `--nproc 32` runs 8 processes of 4 threads (previously `--nproc 8`).
- `mdx2.correct`: threads come from `--nproc`; *removed*: `--nthreads`.
- `mdx2.scale` refines all four models (scaling, offset, absorption, detector) by default, what `--mca2020` did; turn one off with e.g. `--detector.enable False`. `--mca2020` is deprecated: accepted with a warning in 2.0, removed in 2.1. On small datasets the default models can overfit (reduced χ² well below 1); enable fewer.
- `mdx2.merge` rejects outliers at 5 σ by default (`--outlier 0`: none; previously none by default) and splits the data into random half-datasets by default (`--split randomHalf`, for CC1/2; `--split none`: no split).
- *Removed*: `mdx2.map`. For slices and isotropic averages, use the `mdx2.report.visualization` helpers (`extract_central_slice`, `calc_isoavg`).
- *Removed*: `--engine` (find_peaks, integrate, correct, scale, reintegrate) and `--outlier_method` (scale, merge). The mdx2 <= 1.0.5 implementations are now test oracles in `tests/reference/`.

File format and table layout (#91). Analysis code that reads `merged.nxs` or `reintegrated.nxs` needs the renamed columns below.

- Every object in an mdx2 file records `format_version` (1), and tables record their `kind`: `integrated`, `corrected` or `merged`. Each kind has a fixed set of columns and dtypes, checked when the file is written (`mdx2.schema`; readers can call `mdx2.schema.validate(table, kind)` or `mdx2.io.object_kind(file, name)`). Files without a kind (from earlier versions, or tables saved by user code) are read as before.
- Files with a table also hold the `crystal` and `symmetry` objects, so they can be interpreted on their own (e.g. by `mdx2.report`). integrate, correct and reintegrate copy them from the geometry file. merge takes them from `--geometry` if given, else from the first input that has them; inputs are not checked against each other, so a multi-crystal merge records the first crystal's orientation. Tools still take the geometry file on the command line and do not require these objects in their inputs. Scripts that appended them to `merged.nxs` themselves should drop that step: saving an object that is already in the file is an error.
- `mdx2.merge` and `mdx2.reintegrate` write the same `merged` table: `intensity` and `intensity_error`, and, from merge with Poisson statistics and always from reintegrate, the sums `counts`, `background_counts`, `exposure` (Σ scale × exposure) and `coverage`, with intensity = (counts - background_counts) / exposure and intensity_error = √max(counts, background_counts) / exposure. Merge also writes its per-group statistics (`n_observations`, `n_transits`, `n_high`, `n_low`, `n_slivers`, `intensity_all`, `intensity_error_all`, `chi2_all`, `chi2`) and the split columns.
- Renamed columns: in `merged.nxs`, `count` → `n_observations` (and `group_<j>_count` → `group_<j>_n_observations`); in `reintegrated.nxs`, `scale` → `exposure` and `multiplicity` → `coverage`.
- `mdx2.correct --p1` (average Friedel mates only, ignoring the Laue group) is removed: every table is in the space group's asymmetric unit, as its `symmetry` object says.
- `mdx2.reintegrate` always writes both the counts and the intensity; `--output` is removed. Its intensity error uses the merge's formula: previously √counts / scale, which was 0 for voxels without counts.
- Dtypes: integers are int32 and other columns float32, except summed counts in merged tables (float32). Changes: `n` in `integrated.nxs` (float64 → int32), `counts` in `corrected.nxs` (float32 → int32), h, k, l in `merged.nxs` (float64 → float32), `ndiv` (int64 → int32).
- `mdx2.report.map_statistics.prepare_table` reads both the new and the old column names; its data frame has `n_observations` and `coverage` columns instead of `multiplicity`.

Poisson statistics in `mdx2.scale` and `mdx2.merge` (#88; the new default; `--statistics gaussian` gives the previous behaviour). They need `mdx2.import_geometry` and `mdx2.correct` from this version; files from earlier versions give an error that says so.

- `mdx2.import_geometry` stores the signed map ζ = m2 · (ŝ1 × ŝ0) instead of the inverse Lorentz map (DIALS convention: a reflection enters the Ewald sphere where ζ < 0). `|ζ|` is still available as `Corrections.inverse_lorentz`, and `d3s` is unchanged. Geometry files from earlier versions still work for every step except `mdx2.correct`.
- `mdx2.correct` keeps the counts: new columns `counts`, `background_counts` and `exposure` (intensity = (counts - background_counts) / exposure), and `zeta`.
- Merging sums counts. Per group of symmetry-equivalent observations, I = Σ(counts - background - E·offset) / ΣE with E = scale × exposure, and σ = √max(Σcounts, Σ(background + E·offset)) / ΣE: a group with no counts gets the Poisson error of its background. Previous versions took an inverse-variance mean with the observed errors, which is biased low at low counts (observations with zero counts had σ = 0 and were dropped). On one Mac1 crystal (see #88), merged intensities are 1.6% higher throughout, and a few dozen low-index Bragg-centred groups, whose long transits were split into many observations and partly rejected as outliers, were 20-50% low; they now equal the count-wise sum.
- Observations are first summed per voxel transit: symmetry operator, input file, and direction through the Ewald sphere (sign of ζ). The two crossings of a voxel in a 360° rotation are separate transits. Outlier rejection (two-sided leave-one-out, as before) compares whole transits in count space.
- `--coverage_min` (default 0.2): transits whose observations together sample less than this fraction of a voxel's reciprocal-space volume are left out. These are slivers clipped by a module gap or the detector edge, or grazed near the rotation axis. Mac1: 3.4% of transits; 0.8% of groups are left with none (the detector corners beyond the inscribed circle), and the rms error in the outer shells was 4-6x larger with them.
- `mdx2.scale` weights observations by their predicted counts, recomputed before every fit (iteratively reweighted least squares, i.e. Poisson maximum likelihood). `--partiality_cutoff` (default 0.8; both statistics): Bragg-centred observations that sample less than this fraction of a voxel are left out of the fits but still merged.
- New `mdx2.merge` columns: `n_transits` (transits merged), `n_high` and `n_low` (outlier transits above and below the others), `intensity_all` and `intensity_error_all` (before outlier rejection), `chi2_all` and `chi2` (reduced χ² of the transits about the merged value; NaN with fewer than two), `n_slivers` and `coverage` (summed coverage of the merged observations, in voxel volumes).
- Errors are calibrated: on Mac1, the difference between random half-datasets has rms 1.02 σ beyond 2.5 Å (1.04-1.10 σ at lower resolution, as before).
- Known limitation: for very sparse data (a few counts per group) with a background comparable to the signal, the scale-model fit is slightly biased (an incidental-parameter effect, of order 1/(counts per group)). Merged intensities inherit this as a smooth error over φ and detector position, which CC1/2 does not detect. Without background, or at typical diffuse-scattering count levels, it is negligible.

Faster `mdx2.scale`: the same alternating-least-squares algorithm, with compiled multi-threaded passes over the data.

- `mdx2.scale` is 20-30x faster on large datasets and needs about half the memory. Two Eiger 16M sweeps (112M observations, `--mca2020`): 30 min, 40 GB -> 1 min, 17 GB on a 64-core node. Results match the previous version (chi2 at every refinement step; a few borderline outliers can differ).
- Threads: see `--nproc` above.
- `--profile` logs wall time and memory per step; `--profile_file` writes them as JSON lines.
- Removed: pre-scaling (`--prescale.*`).
- `mdx2.merge` uses the same compiled multi-threaded passes (applying scales, merging, outliers, splits); about 2x faster on the insulin example, where most of the remaining time is loading and saving. It also has `--profile` and `--profile_file`.
- `mdx2.merge --split weightedRandomHalf`: weights are now accumulated in double precision. Previous versions summed float32 weights over the whole dataset, which put ~4% of observations in the wrong half (insulin example); half-dataset maps (and CC1/2) will differ slightly from earlier versions. Merged intensities agree to float32 precision.
- Outlier rejection (`mdx2.scale`, `mdx2.merge --outlier`) is now two-sided: in each group of symmetry-equivalent observations, the one with the largest leave-one-out residual (against the weighted mean of the others) is masked if beyond the cutoff, repeated after each scaling stage (scale) or until none remain (merge; at most 100 rounds, typically under 15); both observations of a disagreeing pair are masked. Previous versions masked only observations below the merged value, so high outliers stayed in, and good observations next to a high outlier could be masked. On the insulin example this masks ~3x as many observations (1573 vs 545; 0.02% of the data).
- `mdx2.mask_peaks` writes a *dynamic* mask by default: the peak model, the reflection conditions and the count-threshold peak pixels the model does not cover (insulin example: 15k of 294k pixels). `mdx2.integrate` and `mdx2.reintegrate` rebuild the mask chunk by chunk from the Miller indices they compute anyway, so the full boolean array is never formed: on the insulin example `mask_peaks` takes 1.8 s instead of 79 s and 0.6 GB instead of 6.6 GB (8.9 MB -> 0.1 MB file); integration is ~15-20% slower (the per-pixel peak test). The masks are identical pixel for pixel. `--static` writes the previous full-array mask; masks from earlier versions still work.
- `mdx2.import_data` uses much less memory and is several times faster: each batch of frames is assembled as uint16 (values above 65533 kept exactly in a side list) and written chunk by chunk, so memory per process is ~1/4 of before; Eiger (NXmx) and miniCBF (Pilatus) frames are read without dxtbx (the first frame is checked against dxtbx; other formats, or any difference, use dxtbx); frames are decoded and datastore chunks compressed in `--nthreads` threads per process (default 4). Eiger 16M sweep (7200 frames) on 32 cores: 210 s -> 40 s with 8 processes of 4 threads (`--nproc 32` in 2.0; 19 GB); Pilatus 6M (2800 frames): 31 s -> 7 s (9 GB). New dependencies: `bitshuffle`, `numcodecs`.
- `mdx2.import_data` compresses the datastore with Blosc (LZ4, bitshuffle) instead of gzip: reading ~3x faster (Eiger 16M chunk, one thread, Xeon: 283 -> 92 ms; per-chunk reads were a third of integration time on Eiger data), writing ~4x faster, and slightly smaller. Blosc datastores have no HDF5 byte-shuffle filter (datastores written by earlier development versions have one, which nexusformat adds by default, and read at about half that speed). `--compression blosc-zstd` is ~20% smaller, `--compression gzip` gives the previous format. Reading Blosc data needs the `hdf5plugin` filters (a dependency of mdx2, dxtbx and nexusformat; other HDF5 tools need it too). Existing datastores keep working.
- Faster `mdx2.integrate` and `mdx2.reintegrate`: each chunk is binned in one compiled pass (h, k, l, the peak mask and the sums per voxel, without full-size intermediate arrays; identical to the previous per-chunk result), and each task handles one column of chunks along phi, which is one detector module with the default chunking. Insulin example, 8 processes: integrate 102 s -> 16 s, reintegrate 116 s -> 17 s; Eiger 16M chunks ~8x faster per chunk with ~12x less working memory. `--profile` logs time per step. At most one process per chunk column is used.
- `mdx2.integrate` (#87): an observation of a voxel starts at the first frame the voxel appears in and spans at most `--max_spread` degrees (default 2; previously 1), or ends earlier if the voxel leaves the diffraction condition; its next appearance starts a new observation. Observations never combine pixels from different detector modules, and no longer depend on how the datastore is chunked: previously, per-chunk partial sums (50 frames by default) were grouped, so an observation could span a whole chunk whatever `--max_spread` was, and changing `--chunks` in `mdx2.import_data` changed the observations. Mac1 (see #87): 11% more observations, merged map essentially unchanged (r = 0.9998).
- `mdx2.reintegrate` output is reproducible: chunk results are added to the grid in a fixed order, so serial and parallel runs give bit-identical sums (previously float32 rounding depended on which chunk finished first; differences ~1e-7 relative).
- Faster `mdx2.find_peaks` with less memory: one task per detector module with a compiled threshold, and the Miller-index grid loaded only after the search; `MillerIndex.interpolate` no longer copies the grid three times (this also helps `mdx2.mask_peaks`: Eiger 16M 27 s -> 19 s, 13.4 GB -> 4.2 GB). Eiger 16M sweep on 32 cores: 79 s -> 40 s, main process 13.3 GB -> 5.2 GB; identical peaks and peak model. `--profile` logs time per step.
- Large arrays in mdx2 files (hkl tables, peaks, Miller-index grids, correction maps, masks) are compressed with Blosc LZ4 + byte shuffle instead of nexusformat's default gzip + shuffle: writing ~20x and reading ~3-5x faster, files ~10% larger. Eiger 16M sweep: `mdx2.correct` saves in 2 s instead of 33 s; the Miller-index grid writes in 3 s instead of 63 s and loads in 3.7 s instead of 10 s (`mdx2.find_peaks`, `mask_peaks`, `integrate`). Existing files read as before.
- Faster `mdx2.correct` with less memory: row blocks in threads (`--nproc`), results written straight into the output columns (no copy of the table), and a faster `Symmetry.to_asu` (also used by scale, merge, reintegrate). Eiger 16M sweep (53.7 M rows): 55 s -> 18 s, 11.6 GB -> 5.8 GB; identical output. `--profile` logs time per step.
- Datastores (`data.nxs`) written with HDF5 2.x are readable by HDF5 1.10+: the virtual dataset is created with library-version bounds (1.10, latest) instead of (latest, latest), which under HDF5 2.x selected a VDS encoding that HDF5 1.x cannot read.
- Faster grouping of symmetry-equivalent observations (`HKLTable.unique`), used by `mdx2.scale` and `mdx2.merge`.
- Scale files are unchanged, so downstream steps (`mdx2.merge`, `mdx2.reintegrate`, reports) work as before.
- New dependencies: `numba`, `threadpoolctl`, `psutil`.

## 1.0.5

A minor update to prepare the CLI for pipeline integration. Previous versions had to be invoked from the working directory. This version allows arbitrary directories to be set for all input and output files.

- Feature: CLI tools have a `--logfile` option to explicitly set the path for logging (retaining the current default: `mdx2.<command>.log`)
- Bugfix: `mdx2.import_data` creates valid virtual dataset paths when `data.nxs` was written outside the current working directory

## 1.0.4

- Added `mdx2.report` to automatically generate and execute ipython notebook reports from the command-line. Available templates: `visualization`, `scaling_model`, and `map_statistics`. For example outputs, see: [examples/insulin-multi-crystal/reports](examples/insulin-multi-crystal/reports) and [examples/insulin-tutorial/reports](examples/insulin-tutorial/reports).

## 1.0.3

- Performance boost for `mdx2.import_data` using parallel read and write. The `data.nxs` file contains a virtual dataset linking to neXus files in a subdirectory (`datastore/` by default).
- `mdx2.reintegrate` -- New command-line tool to create fine maps after scaling (single-sweep only: multi-crystal datasets not yet implemented)
- Optional pre-scaling in `mdx2.scale` to correct anisotropic background
- Improved handling of command-line arguments via `dataclass` attributes and `simple-parsing` package
- Updated examples

## 1.0.2

- Rudimentary Bragg peak integration, in development
- Support for non-reference space group settings
- Bug fixes, including:
  - Symmetry operators now rotate in the correct direction
  - Gracefully skip missing or masked data chunks
