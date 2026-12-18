"""Integration (mdx2.integration.bin_chunk, chunk-column tasks) vs the mdx2 <= 1.0.5 code paths (tests/reference)."""

import numpy as np
import pandas as pd
import pytest

from mdx2.command_line.integrate import Parameters as IntParams
from mdx2.command_line.integrate import run_integrate
from mdx2.command_line.reintegrate import Parameters as ReintParams
from mdx2.command_line.reintegrate import run_reintegrate
from mdx2.geometry import load_mask
from mdx2.integration import MillerIndexRegion, bin_chunk, chunk_columns
from mdx2.io import has_object, loadobj, object_kind
from mdx2.schema import validate

from .reference import integrate as reference_integrate
from .reference import reintegrate as reference
from .test_peak_mask import make_masks, write_sweep


@pytest.fixture
def sweep(tmp_path):
    return write_sweep(tmp_path)


def masks(sweep):
    tmp_path, geom, dat, pk = sweep
    fs, fd = make_masks(tmp_path, geom, dat, pk)
    _, fb = make_masks(tmp_path, geom, dat, pk, bragg=True)
    return {"none": None, "static": load_mask(fs), "dynamic": load_mask(fd), "bragg": load_mask(fb)}


def test_bin_chunk_matches_index_bin(sweep):
    tmp_path, geom, dat, pk = sweep
    mi, ims = loadobj(geom, "miller_index"), loadobj(dat, "image_series")
    assert len(chunk_columns(ims)) > 1
    for name, mask in masks(sweep).items():
        for ndiv in ((1, 1, 1), (2, 3, 2)):
            for sl in ims.chunk_slice_iterator():
                ref = ims[sl].index(mi, mask=None if mask is None else mask.for_chunk(sl))
                ref.ndiv = ndiv
                ref = ref.bin(count_name="pixels")
                new = bin_chunk(ims, sl, mi, mask, ndiv)
                if len(ref) == 0:
                    assert new is None
                    continue
                assert list(new._data_keys) == list(ref._data_keys)
                for c in ["h", "k", "l"] + list(ref._data_keys):
                    a, b = getattr(ref, c), getattr(new, c)
                    assert a.dtype == b.dtype, (name, c)
                    np.testing.assert_array_equal(a, b, err_msg=f"{name} {ndiv} {c}")


def test_reintegrate_engines(sweep):
    tmp_path, geom, dat, pk = sweep
    _, fd = make_masks(tmp_path, geom, dat, pk)
    tabs = {}
    for engine in ("reference", "fast"):
        out = str(tmp_path / f"reint_{engine}.nxs")
        run = reference.run_reintegrate if engine == "reference" else run_reintegrate
        run(ReintParams(geom=geom, data=dat, mask=fd, subdivide=(2, 2, 2), outfile=out))
        tabs[engine] = loadobj(out, "hkl_table")
        assert object_kind(out, "hkl_table") == "merged"
        assert has_object(out, "crystal") and has_object(out, "symmetry")
    a, b = tabs["reference"], tabs["fast"]
    # the merged-table layout of mdx2.merge (2.0): intensity and its error from the count sums
    validate(b, "merged")
    ok = b.exposure > 0
    c, bk, e = (getattr(b, n)[ok].astype(np.float64) for n in ("counts", "background_counts", "exposure"))
    np.testing.assert_allclose(b.intensity[ok], (c - bk) / e, rtol=1e-5)
    var = np.maximum(c, bk)  # no counts and no background: no error estimate (NaN), as in mdx2.merge
    np.testing.assert_allclose(b.intensity_error[ok], np.where(var > 0, np.sqrt(var) / e, np.nan), rtol=1e-5)
    assert np.isfinite(b.intensity_error[ok & (b.counts == 0) & (b.background_counts > 0)]).all()
    assert len(a) == len(b) > 0
    for c in ["h", "k", "l"] + sorted(a._data_keys):
        x, y = getattr(a, c), getattr(b, c)
        if c in ("h", "k", "l", "counts"):
            np.testing.assert_array_equal(x, y, err_msg=c)
        else:  # float32 sums accumulated in a different order
            np.testing.assert_allclose(x, y, rtol=2e-6, equal_nan=True, err_msg=c)


@pytest.mark.parametrize("engine", ["reference", "fast"])
def test_reintegrate_reproducible(sweep, engine):
    """Task results are accumulated in submission order: serial and parallel runs give bit-identical sums."""
    tmp_path, geom, dat, pk = sweep
    _, fd = make_masks(tmp_path, geom, dat, pk)
    tabs = []
    for nproc in (1, 3):
        out = str(tmp_path / f"reint_{engine}_{nproc}.nxs")
        run = reference.run_reintegrate if engine == "reference" else run_reintegrate
        run(ReintParams(geom=geom, data=dat, mask=fd, subdivide=(2, 2, 2), outfile=out, nproc=nproc))
        tabs.append(loadobj(out, "hkl_table"))
    a, b = tabs
    assert len(a) == len(b) > 0
    for c in ["h", "k", "l"] + sorted(a._data_keys):
        np.testing.assert_array_equal(getattr(a, c), getattr(b, c), err_msg=c)


def integrate(sweep, engine, name, max_spread=1.0):
    tmp_path, geom, dat, pk = sweep
    _, fd = make_masks(tmp_path, geom, dat, pk)
    out = str(tmp_path / f"int_{engine}_{name}.nxs")
    run = reference_integrate.run_integrate if engine == "reference" else run_integrate
    run(IntParams(geom=geom, data=dat, mask=fd, subdivide=(2, 2, 2), max_spread=max_spread, outfile=out))
    t = loadobj(out, "hkl_table")
    df = pd.DataFrame({c: getattr(t, c) for c in ["h", "k", "l"] + list(t._data_keys)})
    return df.sort_values(["h", "k", "l", "n", "iy", "ix"], ignore_index=True)


@pytest.mark.parametrize("chunks", [(4, 60, 70), None])
def test_integrate_engines_same_totals(tmp_path, chunks):
    """The engines group pixels into observations differently (fast: per module, max_spread frames from the voxel's
    first frame; reference: per-chunk partials, as mdx2 <= 1.0.5), but every voxel gets the same counts and pixels."""
    sweep = write_sweep(tmp_path, chunks=chunks)
    a, b = integrate(sweep, "reference", "ref"), integrate(sweep, "fast", "fast")
    assert list(a.columns) == list(b.columns) and len(a) > 0 and len(b) > 0
    for c in ("counts", "pixels"):
        pd.testing.assert_series_equal(a.groupby(["h", "k", "l"])[c].sum(), b.groupby(["h", "k", "l"])[c].sum())
    np.testing.assert_allclose(a.seconds.sum(), b.seconds.sum(), rtol=1e-6)


def observations_frame_by_frame(sweep, max_frames):
    """The observation rule applied directly: bin each frame of each chunk column separately, then per voxel and
    column start an observation at its first frame, and a new one after max_frames frames or a frame without it."""
    tmp_path, geom, dat, pk = sweep
    mi, ims = loadobj(geom, "miller_index"), loadobj(dat, "image_series")
    mask = masks(sweep)["dynamic"]
    rows = []
    for col, slices in enumerate(chunk_columns(ims)):
        for f in range(ims.data.shape[0]):
            tab = bin_chunk(ims, (slice(f, f + 1), slices[0][1], slices[0][2]), mi, mask, (2, 2, 2))
            if tab is not None:
                d = tab.to_frame().reset_index()
                rows.append(d.assign(col=col, frame=f))
    df = pd.concat(rows, ignore_index=True).sort_values(["col", "h", "k", "l", "frame"], ignore_index=True)
    obs, prev_key, start, prev_f = [], None, None, None
    for key, f in zip(zip(df.col, df.h, df.k, df.l), df.frame):
        if key != prev_key or f != prev_f + 1 or f - start >= max_frames:
            obs.append(len(obs))
            start = f
        else:
            obs.append(obs[-1])
        prev_key, prev_f = key, f
    df["obs"] = obs
    g = df.groupby("obs").agg(col=("col", "first"), h=("h", "first"), k=("k", "first"), l=("l", "first"),
                              start=("frame", "first"), pixels=("pixels", "sum"), phi=("phi", "sum"),
                              iy=("iy", "sum"), ix=("ix", "sum"), counts=("counts", "sum"),
                              seconds=("seconds", "sum"), frames=("frame", "size"))  # fmt: skip
    for c in ("phi", "iy", "ix"):
        g[c] = g[c] / g["pixels"]
    g["n"] = g.groupby(["col", "h", "k", "l"]).cumcount().astype(float)
    return g.sort_values(["h", "k", "l", "n", "iy", "ix"], ignore_index=True)


@pytest.mark.parametrize("max_spread", [0.5, 2.0, 100.0])  # 1, 4 and all frames (0.5 degree frames)
def test_observations_match_frame_by_frame(tmp_path, max_spread):
    """The fast engine's observations equal the rule applied frame by frame, with several chunk columns."""
    sweep = write_sweep(tmp_path, chunks=(3, 30, 35))
    fast = integrate(sweep, "fast", "obs", max_spread=max_spread)
    ref = observations_frame_by_frame(sweep, max_frames=round(max_spread / 0.5))
    assert len(fast) == len(ref) > 0
    for c in ("h", "k", "l", "n", "pixels", "counts"):
        np.testing.assert_array_equal(fast[c], ref[c].astype(fast[c].dtype), err_msg=c)
    for c in ("phi", "iy", "ix", "seconds"):
        np.testing.assert_allclose(fast[c], ref[c], rtol=1e-6, err_msg=c)
    assert ref.frames.max() <= round(max_spread / 0.5)
    if max_spread == 2.0:  # both cases occur: transits kept whole, and transits split at max_spread
        assert (ref.frames < 4).any() and (ref.frames == 4).any()
        assert ref.duplicated(["h", "k", "l"]).any()


def test_observations_independent_of_chunk_depth(tmp_path):
    """Observations continue across chunk boundaries: the output does not depend on the chunk depth along phi."""
    outs = []
    for i, chunks in enumerate([(16, 30, 35), (4, 30, 35), (3, 30, 35), (1, 30, 35)]):
        (tmp_path / str(i)).mkdir()
        outs.append(integrate(write_sweep(tmp_path / str(i), chunks=chunks), "fast", f"depth{i}", max_spread=2.0))
    for o in outs[1:]:
        pd.testing.assert_frame_equal(o, outs[0], check_exact=True)


def test_bin_chunk_with_region(sweep):
    """A task's part of the Miller-index grid gives the same result as the whole grid."""
    tmp_path, geom, dat, pk = sweep
    mi, ims = loadobj(geom, "miller_index"), loadobj(dat, "image_series")
    mask = masks(sweep)["dynamic"]
    for col in chunk_columns(ims):
        region = MillerIndexRegion.for_column(mi, col)
        assert region.h.size < mi.h.size or len(chunk_columns(ims)) == 1
        for sl in col:
            a, b = bin_chunk(ims, sl, mi, mask, (2, 2, 2)), bin_chunk(ims, sl, region, mask, (2, 2, 2))
            if a is None:
                assert b is None
                continue
            for c in ["h", "k", "l"] + list(a._data_keys):
                np.testing.assert_array_equal(getattr(a, c), getattr(b, c), err_msg=c)
