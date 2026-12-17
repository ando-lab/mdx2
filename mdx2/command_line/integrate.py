"""
Integrate counts in an image stack on a Miller index grid
"""

import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from joblib import Parallel, delayed
from loguru import logger
from simple_parsing import field

from mdx2 import profiling
from mdx2.command_line import log_parallel_backend, make_argument_parser, with_logging, with_parsing
from mdx2.data import HKLTable
from mdx2.geometry import load_mask
from mdx2.integration import MillerIndexRegion, chunk_columns, log_timers, observe_column
from mdx2.io import (
    copy_objects,
    loadobj,
    saveobj,
)
from mdx2.parallel import available_cpus


@dataclass
class Parameters:
    """Options for integrating counts on a Miller index grid"""

    geom: str = field(positional=True)  # NeXus data file containing miller_index
    data: str = field(positional=True)  # NeXus data file containing image_series
    mask: Optional[str] = None  # NeXus data file containing mask
    subdivide: Tuple[int, int, int] = (1, 1, 1)  # subdivisions of the Miller index grid
    max_spread: Optional[float] = None
    """largest angular width (degrees) of one observation; default 2. A voxel's observation starts at the first frame
    the voxel appears in and ends after round(max_spread / oscillation) frames (at least 1), or earlier if the voxel
    is absent from a frame; its next appearance starts a new observation. Independent of the chunking. With
    --engine reference: the mdx2 <= 1.0.5 grouping of per-chunk partials instead (default 1)"""
    nproc: int = 1  # number of parallel processes (or 1 for sequential, -1 for all CPUs, -N for all but N+1)
    outfile: str = "integrated.nxs"  # name of the output NeXus file
    logfile: str = "mdx2.integrate.log"  # name of the log file
    engine: str = "fast"
    """"fast" (default): one task per column of chunks along phi (a detector module with the default chunking),
    compiled binning, observations (max_spread) within the module, so they never combine pixels from different
    modules; "reference": mdx2 <= 1.0.5 (one task per chunk, partials grouped over the whole detector; kept for one
    release)"""
    profile: bool = False  # log time per step, summed over the workers (fast engine)

    def __post_init__(self):
        """Validate subdivide and max_spread parameters"""
        for i, div in enumerate(self.subdivide):
            if div <= 0:
                raise ValueError(f"subdivide[{i}] must be > 0, got {div}")
        if self.max_spread is not None and self.max_spread <= 0:
            raise ValueError(f"max_spread must be > 0, got {self.max_spread}")
        if self.engine not in ("fast", "reference"):
            raise ValueError(f"Unknown engine {self.engine!r} (use 'fast' or 'reference')")


def group_partials(tabs, max_degrees):
    """Group per-chunk partial sums into observations: partials of a voxel whose mean phi lies within the same
    max_degrees interval, counted from the voxel's earliest partial, are summed; mean positions. DataFrame indexed by
    (h, k, l, n)."""
    df = HKLTable.concatenate(tabs).to_frame()
    df["tmp"] = df["phi"] / df["pixels"]
    delta_phi = df.tmp - df.groupby(["h", "k", "l"])["tmp"].transform("min")
    df["n"] = np.floor(delta_phi / max_degrees)
    df = df.drop(columns=["tmp"])
    df = df.groupby(["h", "k", "l", "n"]).sum()
    df["phi"] = df["phi"] / df["pixels"]
    df["iy"] = df["iy"] / df["pixels"]
    df["ix"] = df["ix"] / df["pixels"]
    return df


def to_output_table(df, ndiv):
    """integrated.nxs table from group_partials' DataFrame: columns h, k, l, n, pixels, phi, iy, ix, counts, seconds
    in their output dtypes."""
    hkl_table = HKLTable.from_frame(df)
    hkl_table.ndiv = ndiv  # lost in conversion to/from dataframe
    for c in ("h", "k", "l", "phi", "ix", "iy", "seconds"):
        setattr(hkl_table, c, getattr(hkl_table, c).astype(np.float32))
    hkl_table.counts = hkl_table.counts.astype(np.int32)
    hkl_table.pixels = hkl_table.pixels.astype(np.int32)
    hkl_table.n = hkl_table.n.astype(np.int32)
    return hkl_table


def integrate_column(image_series, slices, miller_index, mask, ndiv, max_frames):
    """Fast-engine task: the observations of one column of chunks (one detector module), see observe_column.
    Returns (output table or None, seconds per step). n numbers a voxel's observations in the column (0, 1, ...)."""
    timer = {}
    df = observe_column(image_series, slices, miller_index, mask, ndiv, max_frames, timer=timer)
    if df is None:
        return None, timer
    t0 = time.perf_counter()
    nd = np.asarray(ndiv, dtype=float)
    df["n"] = df.groupby(["H", "K", "L"], sort=False).cumcount().astype(np.int32)
    for c, x, d in zip("hkl", "HKL", nd):
        df[c] = df[x] / d
    for c in ("phi", "iy", "ix"):
        df[c] = df[c] / df["pixels"]
    df = df.drop(columns=["H", "K", "L", "start"]).set_index(["h", "k", "l", "n"])
    out = to_output_table(df[["pixels", "phi", "iy", "ix", "counts", "seconds"]], ndiv)
    timer["group"] = time.perf_counter() - t0
    return out, timer


def run_integrate(params):
    """Run the integrate script"""
    geom = params.geom
    data = params.data
    outfile = params.outfile
    nproc = params.nproc
    ndiv = params.subdivide
    maskfile = params.mask

    P = profiling.PROFILER = profiling.Profiler(params.profile)
    clock = time.perf_counter
    t0 = clock()
    logger.info("Loading geometry and image data...")
    MI = loadobj(geom, "miller_index")
    IS = loadobj(data, "image_series")
    P.add("load", clock() - t0)

    if maskfile is not None:
        logger.info("Loading mask...")
        mask = load_mask(maskfile)  # static (read per chunk) or dynamic (rebuilt per chunk)
        mask.check_axes(IS.phi, IS.iy, IS.ix)
        logger.info("Mask type: {}", type(mask).__name__)
    else:
        mask = None

    if params.engine == "reference":

        def intchunk(sl):
            ims = IS[sl]
            tab = ims.index(MI, mask=None if mask is None else mask.for_chunk(sl))
            tab.ndiv = ndiv
            return tab.bin(count_name="pixels")

        slices = list(IS.chunk_slice_iterator())
        logger.info("Integrating {} image chunks (requested n_jobs: {})...", len(slices), nproc)
        t0 = clock()
        with Parallel(n_jobs=nproc, verbose=10) as parallel:
            log_parallel_backend(parallel)
            T = parallel(delayed(intchunk)(sl) for sl in slices)
        P.add("tasks", clock() - t0)
        logger.info("Integration completed")
        logger.info("Summing partial observations over {} chunks...", len(T))
        if not T:
            raise ValueError(
                "No integration results produced. The image series may be empty, or no valid data was found to "
                "integrate."
            )
        t0 = clock()
        df = group_partials(T, 1.0 if params.max_spread is None else params.max_spread)
        voxels_before = np.sum([len(t) for t in T])
        P.add("group (parent)", clock() - t0)
    else:
        columns = chunk_columns(IS)
        logger.info(
            "Integrating {} chunk columns (detector modules) of {} chunks each (requested n_jobs: {})...",
            len(columns), len(columns[0]), nproc,
        )  # fmt: skip
        if nproc > len(columns) or (nproc < 0 and available_cpus() > len(columns)):
            logger.info("At most {} processes are used (one per chunk column)", len(columns))
        spread = 2.0 if params.max_spread is None else params.max_spread
        osc = float(np.median(np.abs(np.diff(np.asarray(IS.phi, dtype=float))))) if len(IS.phi) > 1 else spread
        max_frames = max(1, int(round(spread / osc)))
        logger.info("Observations at most {} frames ({:g} degrees; max_spread {:g})", max_frames, max_frames * osc,
                    spread)  # fmt: skip
        t0 = time.perf_counter()

        def intcolumn(slices, region):
            return integrate_column(IS, slices, region, mask, ndiv, max_frames)

        with Parallel(n_jobs=nproc, verbose=10) as parallel:
            log_parallel_backend(parallel)
            # each task carries only its part of the Miller-index grid
            results = parallel(delayed(intcolumn)(c, MillerIndexRegion.for_column(MI, c)) for c in columns)
        wall = time.perf_counter() - t0
        logger.info("Integration completed")
        frames = [r[0] for r in results if r[0] is not None]
        if not frames:
            raise ValueError(
                "No integration results produced. The image series may be empty, or no valid data was found to "
                "integrate."
            )
        P.add("tasks", wall)
        log_timers([r[1] for r in results], wall, params.profile)
        t0 = clock()
        hkl_table = HKLTable.concatenate(frames)  # tables already in output form
        P.add("concatenate", clock() - t0)
        logger.info("{} observations", len(hkl_table))

    if params.engine == "reference":
        t0 = clock()
        hkl_table = to_output_table(df, ndiv)
        P.add("to table", clock() - t0)
        logger.info("Binned from {} to {} voxels", voxels_before, len(hkl_table))

    t0 = clock()
    logger.info("Saving integrated data to {}...", outfile)
    saveobj(hkl_table, outfile, name="hkl_table", append=False, kind="integrated")
    copy_objects(outfile, [params.geom])  # crystal and symmetry, so the file can be read on its own
    P.add("save", clock() - t0)
    P.summary()
    logger.info("Integration completed successfully")


# NOTE: parse_arguments is imported by the testing framework
parse_arguments = make_argument_parser(Parameters, __doc__)

# NOTE: run is the main entry point for the command line script
run = with_parsing(parse_arguments)(with_logging()(run_integrate))


if __name__ == "__main__":
    run()
