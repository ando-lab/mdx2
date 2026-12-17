"""mdx2.find_peaks as in mdx2 <= 1.0.5: one task per chunk, the whole Miller-index grid loaded up front."""

import numpy as np
from joblib import Parallel, delayed

from mdx2.data import Peaks
from mdx2.geometry import GaussianPeak
from mdx2.io import loadobj, saveobj


def run_find_peaks(params):
    MI = loadobj(params.geom, "miller_index")
    IS = loadobj(params.data, "image_series")

    def peaksearch(sl):
        ims = IS[sl]
        peaks = Peaks.where(ims.data_masked > params.count_threshold, ims.phi, ims.iy, ims.ix)
        if peaks.size:
            return peaks

    with Parallel(n_jobs=params.nproc) as parallel:
        peaklist = parallel(delayed(peaksearch)(sl) for sl in IS.chunk_slice_iterator())
    peaks = [p for p in peaklist if p is not None]
    if not peaks:
        raise ValueError(f"No peaks found above threshold {params.count_threshold}.")
    P = Peaks.stack(peaks)
    h, k, l = MI.interpolate(P.phi, P.iy, P.ix)  # noqa: E741
    GP, is_outlier = GaussianPeak.fit_to_points(
        h - np.round(h), k - np.round(k), l - np.round(l), sigma_cutoff=params.sigma_cutoff
    )
    saveobj(GP, params.outfile, name="peak_model", append=False)
    saveobj(P, params.outfile, name="peaks", append=True)
    saveobj(Peaks(P.phi[is_outlier], P.iy[is_outlier], P.ix[is_outlier]), params.outfile, name="outliers", append=True)
