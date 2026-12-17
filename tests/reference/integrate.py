"""mdx2.integrate as in mdx2 <= 1.0.5: one task per chunk, per-chunk partial sums grouped into observations over the
whole detector (a voxel's partials whose mean phi lies within the same max_spread interval, default 1 degree)."""

import numpy as np
from joblib import Parallel, delayed

from mdx2.command_line.integrate import to_output_table
from mdx2.data import HKLTable
from mdx2.geometry import load_mask
from mdx2.io import copy_objects, loadobj, saveobj


def group_partials(tabs, max_degrees):
    """Sum per-chunk partials into observations; mean positions. DataFrame indexed by (h, k, l, n)."""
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


def run_integrate(params):
    MI = loadobj(params.geom, "miller_index")
    IS = loadobj(params.data, "image_series")
    ndiv = params.subdivide
    mask = load_mask(params.mask) if params.mask is not None else None

    def intchunk(sl):
        tab = IS[sl].index(MI, mask=None if mask is None else mask.for_chunk(sl))
        tab.ndiv = ndiv
        return tab.bin(count_name="pixels")

    with Parallel(n_jobs=params.nproc) as parallel:
        T = parallel(delayed(intchunk)(sl) for sl in IS.chunk_slice_iterator())
    df = group_partials(T, 1.0 if params.max_spread is None else params.max_spread)
    hkl_table = to_output_table(df, ndiv)
    saveobj(hkl_table, params.outfile, name="hkl_table", append=False, kind="integrated")
    copy_objects(params.outfile, [params.geom])
