"""mdx2.reintegrate as in mdx2 <= 1.0.5: one task per chunk (read, index, bin, corrections), the output grid sized
from the whole Miller-index grid mapped to the asymmetric unit, chunk results accumulated in submission order."""

import numpy as np
from joblib import Parallel, delayed

from mdx2.command_line.reintegrate import calc_corrections, grid_to_table, load_inputs, make_grid
from mdx2.data import HKLTable
from mdx2.io import copy_objects, saveobj

MODELS = ("scaling_model", "absorption_model", "detector_model", "offset_model", "background")


def reintegrate_chunk(image_series, sl, miller_index, mask, ndiv, crystal, corrections, symmetry, *models):
    """One image chunk: HKLTable on the subdivided grid (asymmetric unit) with counts, coverage, exposure and
    background_counts, or None if no pixel was integrated."""
    tab = image_series[sl].index(miller_index, mask=None if mask is None else mask.for_chunk(sl))
    if len(tab) == 0:
        return None
    tab.ndiv = ndiv
    tab = tab.bin(count_name="pixels")
    tab.phi /= tab.pixels
    tab.iy /= tab.pixels
    tab.ix /= tab.pixels
    tab = calc_corrections(tab, crystal, corrections, symmetry, *models)
    tab.h = tab.h.astype(np.float32)
    tab.k = tab.k.astype(np.float32)
    tab.l = tab.l.astype(np.float32)
    return tab


def run_reintegrate(params):
    inp = load_inputs(params)
    mi, ims, sym = inp["miller_index"], inp["image_series"], inp["symmetry"]
    models = [inp[k] for k in MODELS]
    hkl = HKLTable(mi.h.ravel(), mi.k.ravel(), mi.l.ravel(), ndiv=params.subdivide).to_asu(sym)
    grid = make_grid(
        (min(hkl.H.min(), 0), hkl.H.max(), min(hkl.K.min(), 0), hkl.K.max(), min(hkl.L.min(), 0), hkl.L.max()),
        params.subdivide,
    )
    del hkl

    def intchunk(sl):
        return reintegrate_chunk(
            ims, sl, mi, inp["mask"], params.subdivide, inp["crystal"], inp["corrections"], sym, *models
        )

    with Parallel(n_jobs=params.nproc, return_as="generator") as parallel:
        for tab in parallel(delayed(intchunk)(sl) for sl in ims.chunk_slice_iterator()):
            if tab is not None:
                grid.accumulate_from_table(tab, resize=False)
    saveobj(grid_to_table(grid), params.outfile, name="hkl_table", append=False, kind="merged")
    copy_objects(params.outfile, [params.geom])
