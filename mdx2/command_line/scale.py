"""
Fit scaling model to unmerged corrected intensities
"""

import os
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from loguru import logger
from simple_parsing import field

from mdx2 import profiling
from mdx2.command_line import make_argument_parser, with_logging, with_parsing
from mdx2.data import HKLTable
from mdx2.io import loadobj, saveobj
from mdx2.scaling_io import bragg_partials, log_slivers, poisson_columns


@dataclass
class ScalingModelParameters:
    """Options to control refinement of the scaling model"""

    enable: bool = True  # include smooth scale factor vs. phi
    alpha: float = 1.0  # amount to rescale the default smoothness (regularization parameter)
    dphi: float = 1.0  # spacing of phi control points in degrees
    niter: int = 10  # maximum iterations in refinement
    x2tol: float = 1.0e-4  # maximum change in x2 to stop refinement early
    outlier: float = 10.0  # standard error cutoff for outlier rejection after refinement


@dataclass
class OffsetModelParameters:
    """Options to control refinement of the offset model"""

    enable: bool = False  # include smooth offset vs. resolution and phi
    alpha_x: float = 1.0  # smoothness vs. s (resolution), multiplies the regularization parameter
    alpha_y: float = 1.0  # smoothness vs. phi, multiplies the regularization parameter
    alpha_min: float = 0.001  # deviation from offset.min, multiplies the regularization parameter
    min: float = 0.0  # minimum value of offset
    dphi: float = 2.5  # spacing of phi control points in degrees
    ns: int = 31  # number of s (resolution) control points
    niter: int = 5  # maximum iterations in refinement
    x2tol: float = 1.0e-3  # maximum change in x2 to stop refinement early
    outlier: float = 5.0  # standard error cutoff for outlier rejection after refinement


@dataclass
class DetectorModelParameters:
    """Options to control refinement of the detector model"""

    enable: bool = False  # include smooth scale vs. detector xy position
    alpha: float = 1.0  # smoothness vs. xy position: multiplies the regularization parameter
    nx: int = 200  # number of grid control points in the x direction
    ny: int = 200  # number of grid control points in the y direction
    niter: int = 5  # maximum iterations in refinement
    x2tol: float = 1.0e-3  # maximum change in x2 to stop refinement early
    outlier: float = 5.0  # standard error cutoff for outlier rejection after refinement


@dataclass
class AbsorptionModelParameters:
    """Options to control refinement of the absorption model"""

    enable: bool = False  # include smooth scale vs. detector xy position and phi
    alpha_xy: float = 10.0  # smoothness vs. xy position: multiplies the regularization parameter
    alpha_z: float = 1.0  # smoothness vs. phi: multiplies the regularization parameter
    nx: int = 20  # number of grid control points in the x direction
    ny: int = 20  # number of grid control points in the y direction
    dphi: float = 5.0  # spacing of phi control points in degrees
    niter: int = 5  # maximum iterations in refinement
    x2tol: float = 1.0e-4  # maximum change in x2 to stop refinement early
    outlier: float = 5.0  # standard error cutoff for outlier rejection after refinement


@dataclass
class Parameters:
    """Options for refining a scaling model to unmerged corrected intensities"""

    hkl: List[str] = field(positional=True, nargs="+")  # NeXus file(s) containing hkl_table
    scaling: ScalingModelParameters = field(default_factory=ScalingModelParameters)
    absorption: AbsorptionModelParameters = field(default_factory=AbsorptionModelParameters)
    detector: DetectorModelParameters = field(default_factory=DetectorModelParameters)
    offset: OffsetModelParameters = field(default_factory=OffsetModelParameters)
    outfile: Optional[List[str]] = field(default=None, nargs="*")
    """name of the output NeXus file(s). If omitted, will attempt a sensible name such as scales.nxs"""
    logfile: str = "mdx2.scale.log"  # name of the log file
    nproc: int = -1
    """threads: -1 = all available CPUs (respecting the affinity mask and container CPU quota), N = N threads,
    -N = all available CPUs but N-1 (the reference engine is single-threaded)"""
    engine: str = "fast"
    """scaling engine: "fast" (default; compiled multi-threaded mdx2.scaling) or "reference" (the slower
    implementation of mdx2 <= 1.0.5, mdx2.scaling_reference; same algorithm, kept for one release)"""
    outlier_method: str = "two_sided"
    """outlier rejection after each stage: "two_sided" (default; per symmetry-equivalent group, the observation with
    the largest leave-one-out residual if beyond the cutoff, both observations of a disagreeing pair) or "legacy"
    (mdx2 <= 1.0.5: observations below the merged value only; always used by the reference engine)"""
    profile: bool = False  # log a summary of wall time and memory per step (load, apply, merge, fit, ...)
    profile_file: Optional[str] = None  # write wall time and memory per step to this file (JSON lines)
    mca2020: bool = False
    """shortcut for --scaling.enable True --offset.enable True --detector.enable True --absorption.enable True"""
    statistics: str = "poisson"
    """"poisson" (default; needs the counts written by mdx2.correct >= 2.0: merging sums counts, fits weight
    observations by their predicted counts, and two-sided outlier rejection compares whole transits, each transit's
    observations summed) or "gaussian" (mdx2 <= 1.0.5: inverse-variance weights from the observed errors; always used
    by the reference engine)"""
    partiality_cutoff: float = 0.8
    """leave Bragg-centred observations (integer h, k, l) out of the fits if the reciprocal-space volume they sample
    (rs_volume) is less than this fraction of a voxel's volume: partial observations of a Bragg peak's halo, mainly
    near the rotation axis, where a transit is split into several observations. They are still merged. 0: keep all"""
    coverage_min: float = 0.2
    """Poisson only: mask transits (a voxel's observations with the same op, batch and direction through the Ewald
    sphere) that together sample less than this fraction of a voxel's reciprocal-space volume: slivers clipped by a
    module gap or the detector edge, or grazed near the rotation axis. 0: keep all"""

    def __post_init__(self):
        """Validate and process parameters after initialization"""
        # Apply mca2020 shortcut to enable all models
        if self.mca2020:
            self.scaling.enable = True
            self.detector.enable = True
            self.absorption.enable = True
            self.offset.enable = True

        # Check for duplicate input files
        # Note: Same filename in different directories is valid (e.g., /path1/data.nxs, /path2/data.nxs)
        # But truly duplicate paths are not allowed (e.g., data.nxs, data.nxs)
        if self.engine not in ("fast", "reference"):
            raise ValueError(f"Unknown engine {self.engine!r} (use 'fast' or 'reference')")
        if self.outlier_method not in ("two_sided", "legacy"):
            raise ValueError(f"Unknown outlier_method {self.outlier_method!r} (use 'two_sided' or 'legacy')")
        if self.statistics not in ("poisson", "gaussian"):
            raise ValueError(f"Unknown statistics {self.statistics!r} (use 'poisson' or 'gaussian')")
        if self.statistics == "poisson" and self.outlier_method == "legacy" and self.engine == "fast":
            raise ValueError("outlier_method 'legacy' needs --statistics gaussian")
        if self.coverage_min < 0:
            raise ValueError(f"coverage_min must be >= 0, got {self.coverage_min}")
        if self.partiality_cutoff < 0:
            raise ValueError(f"partiality_cutoff must be >= 0, got {self.partiality_cutoff}")
        if len(self.hkl) != len(set(self.hkl)):
            raise ValueError("Duplicate input files are not allowed")

        # Auto-generate output file names if not provided
        # This handles various patterns:
        # - Different directories → scales.nxs in each directory
        # - Same directory with underscore pattern → scales_<postfix>.nxs
        # - Other cases return None and trigger error below
        if self.outfile is None:
            self.outfile = generate_default_outfiles(self.hkl)
            if self.outfile is None:
                raise ValueError("unable to auto-generate output file names from input name pattern")

        # Validate that the number of output files matches the number of input files
        if len(self.outfile) != len(self.hkl):
            raise ValueError(
                f"Number of output files ({len(self.outfile)}) must match number of input files ({len(self.hkl)})"
            )

        # Ensure at least one model is enabled
        if not (self.scaling.enable or self.absorption.enable or self.detector.enable or self.offset.enable):
            raise ValueError("At least one model must be enabled: scaling, absorption, detector, or offset.")


def generate_default_outfiles(infiles):
    """Generate default output file names based on input file names.

    - If the input files are in different directories, returns a list of scales.nxs in each directory.
    - If the input files are in the same directory and all have an underscore in the root name,
      and the postfixes (the part after the last underscore) are unique, returns a list of
      scales_<postfix>.nxs in the same directory.
    - Otherwise, returns None.
    """
    dirs = [os.path.dirname(fn) for fn in infiles]
    if len(set(dirs)) == len(dirs):  # dirs are unique
        return [os.path.join(d, "scales.nxs") for d in dirs]
    if len(set(dirs)) == 1:  # dirs are identical
        roots = [os.path.splitext(os.path.split(fn)[-1])[0] for fn in infiles]
        if all("_" in root for root in roots):
            postfix = [root.split("_")[-1] for root in roots]
            if len(set(postfix)) == len(postfix):  # postfixes are unique
                return [os.path.join(dirs[0], f"scales_{pf}.nxs") for pf in postfix]
    return None


def mask_outliers(MR, outlier, method="legacy"):
    """Mask outliers"""
    logger.info("    Applying scale factors...")
    MR.apply()
    if method == "legacy":
        logger.info("    Merging...")
        Im, _sigmam, _counts = MR.data.merge()
        nout = MR.data.mask_outliers(Im, outlier, method="legacy")
        logger.info("    Removed {} outliers (>{} sigma)", nout, outlier)
    else:
        nout = MR.data.mask_outliers(None, outlier, method=method)
        o = MR.data.last_outliers
        if o.get("unit") == "voxels":
            logger.info(
                "    Removed {} observations in {} outlier transits (|leave-one-out residual| >{} sigma; {} high, "
                "{} low)",
                nout, o["high"] + o["low"], outlier, o["high"], o["low"],
            )  # fmt: skip
        else:
            logger.info(
                "    Removed {} outliers (|leave-one-out residual| >{} sigma; {} high, {} low)",
                nout,
                outlier,
                o["high"],
                o["low"],
            )


def refine_offset_model(MR, offset_params):
    """Refine the offset model"""
    old_x2 = 1e6  # initialize to some large number
    for j in range(offset_params.niter):
        logger.info("  Iteration {}/{}", j + 1, offset_params.niter)
        logger.info("    Applying scale factors...")
        MR.apply()
        logger.info("    Merging...")
        Im, _sigmam, _counts = MR.data.merge()

        logger.info("    Fitting the model...")
        x2 = MR.cfit(
            Im,
            offset_params.alpha_x,
            offset_params.alpha_y,
            offset_params.alpha_min,
            offset_params.min,
        )  # 1,1,.1,min_c=0
        logger.info("    χ²: {:.6f}", x2)
        if old_x2 - x2 < offset_params.x2tol:
            logger.info("    Converged (Δχ² < {})", offset_params.x2tol)
            break
        old_x2 = x2


def refine_scaling_model(MR, scaling_params):
    """Refine the scaling model"""
    old_x2 = 1e6  # initialize to some large number
    for j in range(scaling_params.niter):
        logger.info("  Iteration {}/{}", j + 1, scaling_params.niter)
        logger.info("    Applying scale factors...")
        MR.apply()
        logger.info("    Merging...")
        Im, _sigmam, _counts = MR.data.merge()
        logger.info("    Fitting the model...")
        x2 = MR.bfit(Im, scaling_params.alpha)
        logger.info("    χ²: {:.6f}", x2)
        if old_x2 - x2 < scaling_params.x2tol:
            logger.info("    Converged (Δχ² < {})", scaling_params.x2tol)
            break
        old_x2 = x2


def refine_scaling_and_offset_model(MR, scaling_params, offset_params):
    """Refine the scaling and offset model"""
    old_x2 = 1e6  # initialize to some large number
    for j in range(offset_params.niter):
        logger.info("  Iteration {}/{}", j + 1, offset_params.niter)
        logger.info("    Applying scale factors...")
        MR.apply()
        logger.info("    Merging...")
        Im, _sigmam, _counts = MR.data.merge()
        logger.info("    Fitting the model...")
        MR.cfit(
            Im,
            offset_params.alpha_x,
            offset_params.alpha_y,
            offset_params.alpha_min,
            offset_params.min,
        )  # 1,1,.1,min_c=0
        x2 = MR.bfit(Im, scaling_params.alpha)
        logger.info("    χ²: {:.6f}", x2)
        if old_x2 - x2 < offset_params.x2tol:
            logger.info("    Converged (Δχ² < {})", offset_params.x2tol)
            break
        old_x2 = x2


def refine_detector_model(MR, detector_params):
    """Refine the detector model"""
    old_x2 = 1e6  # initialize to some large number
    for j in range(detector_params.niter):
        logger.info("  Iteration {}/{}", j + 1, detector_params.niter)
        logger.info("    Applying scale factors...")
        MR.apply()
        logger.info("    Merging...")
        Im, _sigmam, _counts = MR.data.merge()
        logger.info("    Fitting the model...")
        x2 = MR.dfit(Im, detector_params.alpha)
        logger.info("    χ²: {:.6f}", x2)
        if old_x2 - x2 < detector_params.x2tol:
            logger.info("    Converged (Δχ² < {})", detector_params.x2tol)
            break
        old_x2 = x2


def refine_absorption_model(MR, absorption_params):
    """Refine the absorption model"""
    old_x2 = 1e6  # initialize to some large number
    for j in range(absorption_params.niter):
        logger.info("  Iteration {}/{}", j + 1, absorption_params.niter)
        logger.info("    Applying scale factors...")
        MR.apply()
        logger.info("    Merging...")
        Im, _sigmam, _counts = MR.data.merge()
        logger.info("    Fitting the model...")
        x2 = MR.afit(Im, absorption_params.alpha_xy, absorption_params.alpha_z)
        logger.info("    χ²: {:.6f}", x2)
        if old_x2 - x2 < absorption_params.x2tol:
            logger.info("    Converged (Δχ² < {})", absorption_params.x2tol)
            break
        old_x2 = x2


def load_data_for_scaling(*hkl_files, engine="fast", statistics="gaussian", partiality_cutoff=0.0, coverage_min=0.0):
    """Load hkl tables (one batch per file), group symmetry-equivalent observations, mask singletons."""
    P = profiling.PROFILER
    tabs = []
    for n, fn in enumerate(hkl_files):
        with P.step("load", file=fn):
            tmp = loadobj(fn, "hkl_table")
        tmp.batch = n * np.ones_like(tmp.op)
        tabs.append(tmp)

    with P.step("concatenate"):
        hkl = HKLTable.concatenate(tabs)

    logger.info("Loaded {} reflections from {} file(s)", len(hkl), len(hkl_files))

    logger.info("Grouping redundant observations...")
    with P.step("group"):
        _, index_map, _ = hkl.unique()

    if engine == "reference":
        from mdx2.scaling_reference import ScaledData  # noqa: PLC0415 (only for the reference engine)
    else:
        from mdx2.scaling import ScaledData  # noqa: PLC0415 (imports numba)
    extra = {}
    if engine != "reference":
        if statistics == "poisson":
            extra.update(poisson_columns(hkl, coverage_min))
        partial = bragg_partials(hkl, partiality_cutoff)
        if partial.any():
            extra["fit_exclude"] = partial
            logger.info(
                "Leaving {} partial Bragg-centred observations out of the fits (rs_volume < {} x voxel volume)",
                int(partial.sum()), partiality_cutoff,
            )  # fmt: skip
    with P.step("init_data"):
        S = ScaledData(
            hkl.intensity,
            hkl.intensity_error,
            index_map,
            phi=hkl.phi,
            s=hkl.s,
            ix=hkl.ix,
            iy=hkl.iy,
            batch=hkl.batch,
            **extra,
        )
    if engine != "reference" and statistics == "poisson":
        logger.info("Poisson statistics: {} transits", S.nvoxels)
        log_slivers(logger, S, coverage_min)

    with P.step("mask_singletons"):
        nsingletons = S.mask_singletons()
    if nsingletons > 0:
        logger.info("Masked {} singletons (reflections with only one observation)", nsingletons)

    return S


def run_scale(params):
    """Run the scale algorithm"""

    profiling.PROFILER = P = profiling.Profiler(params.profile, params.profile_file)

    S = load_data_for_scaling(
        *params.hkl,
        engine=params.engine,
        statistics=params.statistics,
        partiality_cutoff=params.partiality_cutoff,
        coverage_min=params.coverage_min,
    )

    if params.engine == "reference":
        from mdx2.scaling_reference import BatchModelRefiner  # noqa: PLC0415

        logger.info("Reference engine (single-threaded, Gaussian statistics, legacy outlier rejection, no partiality "
                    "cutoff)")  # fmt: skip
    else:
        from mdx2.parallel import set_threads  # noqa: PLC0415
        from mdx2.scaling import BatchModelRefiner  # noqa: PLC0415

        set_threads(params.nproc)  # threads start after loading and grouping (plain numpy), before the first kernel
    MR = BatchModelRefiner(S)
    _instrument(MR, P)
    outlier_method = "legacy" if params.engine == "reference" else params.outlier_method

    if params.scaling.enable:
        MR.add_scaling_models(
            dphi=params.scaling.dphi,
        )
    if params.offset.enable:
        MR.add_offset_models(
            dphi=params.offset.dphi,
            ns=params.offset.ns,
        )
    if params.absorption.enable:
        MR.add_absorption_models(
            dphi=params.absorption.dphi,
            nix=params.absorption.nx,
            niy=params.absorption.ny,
        )
    if params.detector.enable:
        MR.add_detector_model(
            nix=params.detector.nx,
            niy=params.detector.ny,
        )

    logger.info("Starting main scaling refinement...")

    if params.scaling.enable:
        logger.info("Optimizing scale vs. phi (b)...")
        P.stage = "b"
        refine_scaling_model(MR, params.scaling)
        mask_outliers(MR, params.scaling.outlier, outlier_method)

    if params.scaling.enable and params.offset.enable:
        logger.info("Optimizing scaling and offset models together (b,c)...")
        P.stage = "b,c"
        refine_scaling_and_offset_model(MR, params.scaling, params.offset)
        mask_outliers(MR, params.offset.outlier, outlier_method)

    if params.offset.enable:
        logger.info("Optimizing offset vs. phi and resolution (c)...")
        P.stage = "c"
        refine_offset_model(MR, params.offset)
        mask_outliers(MR, params.offset.outlier, outlier_method)

    if params.detector.enable:
        logger.info("Optimizing scale vs. detector position (d)...")
        P.stage = "d"
        refine_detector_model(MR, params.detector)
        mask_outliers(MR, params.detector.outlier, outlier_method)

    if params.absorption.enable:
        logger.info("Optimizing scale vs. detector position and phi (a)...")
        P.stage = "a"
        refine_absorption_model(MR, params.absorption)
        mask_outliers(MR, params.absorption.outlier, outlier_method)

    logger.info("Refinement completed")

    logger.info("Saving scaling models...")
    P.stage = None
    with P.step("save"):
        _save_models(MR, params.outfile)
    P.summary()

    logger.info("Scaling completed successfully")


def _instrument(MR, P):
    """Time the refiner's operations (no-op unless profiling is enabled)."""
    for m, model in (
        ("add_scaling_models", "b"),
        ("add_offset_models", "c"),
        ("add_absorption_models", "a"),
        ("add_detector_model", "d"),
    ):
        P.wrap(MR, m, name="add_models", model=model)
    for m in ("apply", "bfit", "afit", "cfit", "dfit"):
        P.wrap(MR, m, name="fit_" + m[0] if m.endswith("fit") else m)
    P.wrap(MR.data, "merge")
    P.wrap(MR.data, "mask_outliers")


def _save_models(MR, outfiles):
    for model_refiner, fn in zip(MR.batch_refiners, outfiles):
        models = dict(
            scaling_model=model_refiner.scaling.model,
            detector_model=model_refiner.detector.model,
            absorption_model=model_refiner.absorption.model,
            offset_model=model_refiner.offset.model,
        )

        file_created = False
        for name, model in models.items():
            if model is not None:
                saveobj(model, fn, name=name, append=file_created)
                file_created = True


# NOTE: parse_arguments is imported by the testing framework
parse_arguments = make_argument_parser(Parameters, __doc__)

# NOTE: run is the main entry point for the command line script
run = with_parsing(parse_arguments)(with_logging()(run_scale))


if __name__ == "__main__":
    run()
