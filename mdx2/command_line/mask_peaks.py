"""
Create a peak mask for an image stack
"""

from dataclasses import dataclass

import numpy as np
from joblib import Parallel, delayed
from loguru import logger
from simple_parsing import field  # pip install simple-parsing

from mdx2.command_line import log_parallel_backend, make_argument_parser, with_logging, with_parsing
from mdx2.geometry import GridData, PeakMask, peak_model_mask
from mdx2.io import loadobj, saveobj
from mdx2.parallel import resolve_nproc


@dataclass
class Parameters:
    """Options for creating a peak mask"""

    geom: str = field(positional=True)  # NeXus data file containing miller_index
    data: str = field(positional=True)  # NeXus data file containing image_series
    peaks: str = field(positional=True)  # NeXus data file containing peak_model and peaks
    sigma_cutoff: float = 3.0  # contour level for drawing the peak mask
    outfile: str = "mask.nxs"  # name of the output NeXus file
    logfile: str = "mdx2.mask_peaks.log"  # name of the log file
    nproc: int = -1  # use at most N CPU cores (-1: all available); one process per image chunk
    bragg: bool = False  # create a Bragg peak mask instead
    static: bool = False
    """write the full boolean mask array (the format of mdx2 <= 1.0.5; slow and memory-intensive) instead of the
    peak model and the peak pixels it does not cover, from which integrate / reintegrate rebuild the mask"""

    def __post_init__(self):
        """Validate sigma_cutoff parameter"""
        if self.sigma_cutoff <= 0:
            raise ValueError(f"sigma_cutoff must be > 0, got {self.sigma_cutoff}")


def run_mask_peaks(params):
    """Run the mask peaks script"""
    geom = params.geom
    data = params.data
    peaks = params.peaks
    outfile = params.outfile
    sigma_cutoff = params.sigma_cutoff
    nproc = params.nproc
    bragg = params.bragg

    logger.info("Loading geometry, image data, and peak model...")
    MI = loadobj(geom, "miller_index")
    Symm = loadobj(geom, "symmetry")
    IS = loadobj(data, "image_series")
    GP = loadobj(peaks, "peak_model")
    P = loadobj(peaks, "peaks")

    if not params.static:
        logger.info("Building a dynamic mask (peak model + peak pixels it does not cover)...")
        if bragg:
            pixels = None  # Bragg mask: model only, as in the static version
        else:
            # count-threshold peak pixels at their nearest grid indices (as Peaks.to_mask)
            ind = np.stack(
                [
                    np.round(np.interp(v, ax, np.arange(ax.size))).astype(np.int64)
                    for v, ax in ((P.phi, IS.phi), (P.iy, IS.iy), (P.ix, IS.ix))
                ],
                axis=1,
            )
            ind = np.unique(ind, axis=0)
            # drop the pixels the model mask covers; keep a margin at the contour, because the indices are
            # interpolated at points here and on the chunk grid in integrate (both trilinear; differences ~1e-12)
            h, k, l = MI.interpolate(IS.phi[ind[:, 0]], IS.iy[ind[:, 1]], IS.ix[ind[:, 2]])
            covered = peak_model_mask(h, k, l, Symm, GP, sigma_cutoff * (1 - 1e-6))
            pixels = ind[~covered]
            logger.info(
                "Peak pixels: {}, covered by the peak model: {}, stored: {}", len(ind), int(covered.sum()), len(pixels)
            )
        mask = PeakMask.from_peak_model(Symm, GP, sigma_cutoff, IS.shape, pixels=pixels, bragg=bragg)
        logger.info("Saving mask to {}...", outfile)
        saveobj(mask, outfile, name="mask", append=False)
        logger.info("Mask creation completed successfully")
        return

    # static mask: the full boolean array
    mask = np.zeros(IS.shape, dtype="bool")

    def maskchunk(sl):
        MIdense = MI.regrid(IS.phi[sl[0]], IS.iy[sl[1]], IS.ix[sl[2]])
        return peak_model_mask(MIdense.h, MIdense.k, MIdense.l, Symm, GP, sigma_cutoff)

    slices = list(IS.chunk_slice_iterator())
    logger.info("Computing peak mask for {} image chunks...", len(slices))
    with Parallel(n_jobs=resolve_nproc(nproc, limit=len(slices)), verbose=10) as parallel:
        log_parallel_backend(parallel)
        masklist = parallel(delayed(maskchunk)(sl) for sl in slices)
    logger.info("Mask computation completed")
    for msk, sl in zip(masklist, slices):
        mask[sl] = msk  # <-- note, this copy step could be avoided with shared mem

    if bragg:
        logger.info("Inverting mask to retain Bragg peaks")
        mask = np.logical_not(mask)
    else:
        logger.info("Adding count threshold peaks to mask")
        P.to_mask(IS.phi, IS.iy, IS.ix, mask_in=mask)

    masked_fraction = np.sum(mask) / mask.size
    logger.info("Masked pixels: {:.2%}", masked_fraction)

    logger.info("Saving mask to {}...", outfile)
    maskobj = GridData((IS.phi, IS.iy, IS.ix), mask)
    saveobj(maskobj, outfile, name="mask", append=False)
    logger.info("Mask creation completed successfully")


# NOTE: parse_arguments is imported by the testing framework
parse_arguments = make_argument_parser(Parameters, __doc__)

# NOTE: run is the main entry point for the command line script
run = with_parsing(parse_arguments)(with_logging()(run_mask_peaks))


if __name__ == "__main__":
    run()
