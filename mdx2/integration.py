"""Per-chunk binning of an image series on the (subdivided) Miller-index grid, shared by integrate and reintegrate.

bin_chunk(image_series, sl, miller_index, mask, ndiv) gives the same table as
    image_series[sl].index(miller_index, mask=mask.for_chunk(sl)).bin(count_name="pixels")
(bit for bit), from one compiled pass over the chunk instead of full-size intermediate arrays.

chunk_columns(image_series) groups the chunk slices by detector region (chunk row and column): mdx2's chunking is
module-aligned by default, so a column of chunks along phi covers one module.
"""

import math
import time
from collections import defaultdict

import numexpr as ne
import numpy as np
import pandas as pd

from mdx2._integration_kernels import bin_chunk_kernel, observe_chunk_kernel
from mdx2.data import HKLTable
from mdx2.geometry import GaussianPeak, PeakMask, StaticMask, peak_expression
from mdx2.utils import _base_fraction


def chunk_columns(image_series):
    """Chunk slices grouped by (iy, ix) chunk position, each group ordered along phi."""
    cols = defaultdict(list)
    for sl in image_series.chunk_slice_iterator():
        cols[(sl[1].start, sl[2].start)].append(sl)
    return [sorted(v, key=lambda s: s[0].start) for _, v in sorted(cols.items())]


class MillerIndexRegion:
    """The part of a MillerIndex lookup grid that a set of chunks needs: full axes (phi, iy, ix) for the
    interpolation weights, h, k, l only for the grid nodes covering an iy / ix range (offset = index of the first
    node along each axis). Lets a task carry ~1/N of the grid for 1/N of the detector."""

    def __init__(self, miller_index, iy_range, ix_range):
        mi = miller_index
        self.phi, self.iy, self.ix = mi.phi, mi.iy, mi.ix
        lo, hi = [], []
        for ax, (a, b) in ((mi.iy, iy_range), (mi.ix, ix_range)):
            i0 = max(int(np.searchsorted(ax, a, side="right")) - 2, 0)
            i1 = min(int(np.searchsorted(ax, b, side="left")) + 2, ax.size)
            lo.append(i0)
            hi.append(i1)
        self.offset = (0, lo[0], lo[1])
        sub = (slice(None), slice(lo[0], hi[0]), slice(lo[1], hi[1]))
        self.h, self.k, self.l = (np.ascontiguousarray(a[sub]) for a in (mi.h, mi.k, mi.l))

    @staticmethod
    def for_column(miller_index, slices):
        iy = [v for sl in slices for v in (sl[1].start, sl[1].stop - 1)]
        ix = [v for sl in slices for v in (sl[2].start, sl[2].stop - 1)]
        return MillerIndexRegion(miller_index, (min(iy), max(iy)), (min(ix), max(ix)))


def _peak_parameters(mask):
    """Numbers for the kernel's ellipsoid test, verified to reproduce the mask's stored peak_expression."""
    cached = getattr(mask, "_kernel_parameters", None)
    if cached is not None:
        return cached
    if mask.peak_r0 is None or mask.peak_sigma is None or mask.sigma_cutoff is None:
        raise ValueError("PeakMask without peak_r0 / peak_sigma / sigma_cutoff: cannot be evaluated by the kernel")
    rebuilt = peak_expression(GaussianPeak(mask.peak_r0, mask.peak_sigma), mask.sigma_cutoff)
    if rebuilt != mask.peak_expression:
        raise ValueError("PeakMask: peak_expression does not match peak_r0 / peak_sigma / sigma_cutoff")
    params = (np.linalg.inv(np.asarray(mask.peak_sigma, dtype=float)), np.asarray(mask.peak_r0, dtype=float),
              float(mask.sigma_cutoff) ** 2)  # fmt: skip
    mask._kernel_parameters = params
    return params


def bin_chunk(image_series, sl, miller_index, mask=None, ndiv=(1, 1, 1), timer=None):
    """Per-voxel sums for one chunk: HKLTable (h, k, l; pixels, phi, iy, ix, counts, seconds) or None if empty.

    mask: None, PeakMask (rebuilt here) or StaticMask. timer: optional dict, accumulates seconds per step.
    """
    t = time.perf_counter
    t0 = t()
    ims = image_series[sl]
    data = np.ascontiguousarray(ims.data)
    t1 = t()
    args, box_lo, box_shape = _kernel_arguments(ims, data, sl, miller_index, mask, ndiv)
    t2 = t()
    pixels, s_phi, s_iy, s_ix, s_counts, s_sec = bin_chunk_kernel(*args)
    t3 = t()
    nd = np.asarray(ndiv, dtype=np.int64)
    nz = np.flatnonzero(pixels)
    tab = None
    if nz.size:
        Hb, Kb, Lb = np.unravel_index(nz, tuple(box_shape))
        tab = HKLTable(
            (Hb + box_lo[0]) / nd[0], (Kb + box_lo[1]) / nd[1], (Lb + box_lo[2]) / nd[2], ndiv=tuple(ndiv),
            pixels=pixels[nz], phi=s_phi[nz], iy=s_iy[nz], ix=s_ix[nz], counts=s_counts[nz], seconds=s_sec[nz],
        )  # fmt: skip
    if timer is not None:
        for k, v in (("read", t1 - t0), ("prepare", t2 - t1), ("kernel", t3 - t2), ("table", t() - t3)):
            timer[k] = timer.get(k, 0.0) + v
    return tab


_SUMS = ("pixels", "phi", "iy", "ix", "counts", "seconds")


def observe_column(image_series, slices, miller_index, mask=None, ndiv=(1, 1, 1), max_frames=1, timer=None):
    """Observations of one column of chunks (slices ordered along phi; one detector module). A voxel's observation
    starts at the first frame the voxel appears in and ends after max_frames frames, or earlier if the voxel is absent
    from a frame (no valid, unmasked pixel in the column); its next appearance starts a new observation. Observations
    continue across chunk boundaries, so they do not depend on the chunk depth.

    Returns a DataFrame, or None if empty: H, K, L (subdivided indices, h * ndiv, as integers), start (first frame of
    the observation in the scan), sums pixels, phi, iy, ix, counts, seconds; sorted by (H, K, L, start).
    """
    t = time.perf_counter
    nframes = image_series.data.shape[0]
    names = ("voxel", "start") + _SUMS
    done = []  # finished observations: dicts of arrays with global keys H, K, L
    carry = None  # observations that may continue into the next chunk (with their voxel's last frame)
    for sl in slices:
        t0 = t()
        ims = image_series[sl]
        data = np.ascontiguousarray(ims.data)
        t1 = t()
        p0, p1 = sl[0].indices(nframes)[:2]
        args, box_lo, box_shape = _kernel_arguments(ims, data, sl, miller_index, mask, ndiv)
        nbox = int(np.prod(box_shape))
        cur = np.full(nbox, -1, np.int64)  # per voxel of the box: current observation, its first frame, last frame
        start = np.zeros(nbox, np.int64)
        last = np.full(nbox, -2, np.int64)
        m = 0
        if carry is not None:
            local = [carry[c] - lo for c, lo in zip("HKL", box_lo)]
            inside = np.logical_and.reduce([(x >= 0) & (x < n) for x, n in zip(local, box_shape)])
            keep = inside & (carry["last"] == p0 - 1) & (p0 - carry["start"] < max_frames)
            done.append({c: a[~keep] for c, a in carry.items()})
            m = int(keep.sum())
        frame = int(np.prod(data.shape[1:]))
        cap = m + 2 * frame
        o = [np.zeros(cap, np.int64), np.zeros(cap, np.int64), np.zeros(cap, np.int64)]
        o += [np.zeros(cap) for _ in _SUMS[1:]]
        if m:
            v = np.ravel_multi_index([x[keep] for x in local], tuple(box_shape))
            cur[v] = np.arange(m)
            start[v] = carry["start"][keep]
            last[v] = carry["last"][keep]
            o[0][:m] = v
            for a, c in zip(o[1:], names[1:]):
                a[:m] = carry[c][keep]
        t2 = t()
        n, i = m, 0
        while True:
            n, i = observe_chunk_kernel(*args, p0, max_frames, cur, start, last, *o, n, i)
            if i == data.shape[0]:
                break
            cap = max(2 * cap, n + 2 * frame)  # room for at least two more frames
            o = [np.concatenate([a, np.zeros(cap - a.size, a.dtype)]) for a in o]
        t3 = t()
        o = {c: a[:n] for c, a in zip(names, o)}
        v = o.pop("voxel")
        for c, x, lo in zip("HKL", np.unravel_index(v, tuple(box_shape)), box_lo):
            o[c] = x + lo
        o["last"] = last[v]
        # may continue: still its voxel's current observation, the voxel is in the chunk's last frame, not full
        open_ = (cur[v] == np.arange(n)) & (o["last"] == p1 - 1) & (p1 - o["start"] < max_frames)
        done.append({c: a[~open_] for c, a in o.items()})
        carry = {c: a[open_] for c, a in o.items()}
        if timer is not None:
            for k, x in (("read", t1 - t0), ("prepare", t2 - t1), ("kernel", t3 - t2), ("table", t() - t3)):
                timer[k] = timer.get(k, 0.0) + x
    if carry is not None:
        done.append(carry)
    cols = ("H", "K", "L", "start") + _SUMS
    df = pd.DataFrame({c: np.concatenate([d[c] for d in done]) for c in cols}) if done else None
    if df is None or not len(df):
        return None
    return df.sort_values(["H", "K", "L", "start"], ignore_index=True)


def _kernel_arguments(ims, data, sl, miller_index, mask, ndiv):
    """Arguments of the binning kernels for one chunk (ims = image_series[sl], data = its counts, C-contiguous), and
    the box of subdivided indices the voxels are numbered in: (arguments, box_lo, box_shape)."""
    mi = miller_index
    bs = _base_fraction(ims.phi, axis=mi.phi), _base_fraction(ims.iy, axis=mi.iy), _base_fraction(ims.ix, axis=mi.ix)
    order = np.argsort([b.size for b, _ in bs]).astype(np.int64)  # as mdx2.utils._quick_trilinear_g2g
    # grid nodes the chunk touches; trilinear values are convex combinations of them, which bounds h, k, l
    off = getattr(mi, "offset", (0, 0, 0))  # MillerIndexRegion: h, k, l cover part of the grid
    sub = tuple(slice(int(b.min()) - o, int(b.max()) + 2 - o) for (b, _), o in zip(bs, off))
    if any(s.start < 0 or s.stop > n for s, n in zip(sub, mi.h.shape)):
        raise ValueError("chunk outside the Miller-index region")
    hs, ks, ls = mi.h[sub], mi.k[sub], mi.l[sub]
    Hg, Kg, Lg = (np.ascontiguousarray(np.transpose(a, order)) for a in (hs, ks, ls))
    bsort = [np.ascontiguousarray(bs[o][0] - bs[o][0].min(), dtype=np.int64) for o in order]
    fsort = [np.ascontiguousarray(bs[o][1], dtype=np.float64) for o in order]
    nd = np.asarray(ndiv, dtype=np.int64)
    box_lo = np.array([math.floor(a.min() * n) - 1 for a, n in zip((hs, ks, ls), nd)], dtype=np.int64)
    box_hi = np.array([math.ceil(a.max() * n) + 1 for a, n in zip((hs, ks, ls), nd)], dtype=np.int64)
    box_shape = box_hi - box_lo + 1

    use_peak = use_static = bragg = False
    W, r0, cut2 = np.eye(3), np.zeros(3), 0.0
    allowed, a_lo = np.ones((1, 1, 1), dtype=np.bool_), np.zeros(3, np.int64)
    static = np.zeros((1, 1, 1), dtype=np.bool_)
    if isinstance(mask, PeakMask):
        use_peak, bragg = True, mask.bragg
        W, r0, cut2 = _peak_parameters(mask)
        a_lo = np.array([math.floor(a.min()) - 1 for a in (hs, ks, ls)], dtype=np.int64)
        a_hi = np.array([math.ceil(a.max()) + 1 for a in (hs, ks, ls)], dtype=np.int64)
        Hh, Kk, Ll = np.meshgrid(*(np.arange(lo, hi + 1) for lo, hi in zip(a_lo, a_hi)), indexing="ij")
        allowed = ne.evaluate(mask.reflection_conditions, local_dict={"h": Hh, "k": Kk, "l": Ll})
        allowed = np.ascontiguousarray(np.broadcast_to(allowed, Hh.shape))  # constant conditions are scalars
        extra = mask.chunk_pixels(tuple(slice(*s.indices(n)) for s, n in zip(sl, mask.shape)))
        if extra[0].size:
            if not data.flags.writeable or data is ims.data:
                data = data.copy()
            data[extra] = ims._maskval
    elif isinstance(mask, StaticMask):
        static = np.ascontiguousarray(mask.for_chunk(sl), dtype=np.bool_)
        use_static = True
    elif mask is not None:
        raise TypeError(f"unsupported mask type {type(mask).__name__}")

    args = (
        data, ims._maskval, static, use_static, use_peak, bragg,
        bsort[0], fsort[0], bsort[1], fsort[1], bsort[2], fsort[2], order,
        Hg, Kg, Lg,
        np.asarray(ims.phi, dtype=float), np.asarray(ims.iy, dtype=float), np.asarray(ims.ix, dtype=float),
        np.asarray(ims.exposure_times, dtype=float),
        W, r0, cut2, allowed, a_lo, nd, box_lo, box_shape, bool(order[2] == 2),
    )  # fmt: skip
    return args, box_lo, box_shape


def log_timers(timers, wall, verbose=False):
    """Log seconds per step summed over the tasks (and their share of all task time), against the wall time."""
    from loguru import logger  # noqa: PLC0415

    total = defaultdict(float)
    for t in timers:
        for k, v in t.items():
            total[k] += v
    busy = sum(total.values())
    log = logger.info if verbose else logger.debug
    log("Task time {:.1f} s over {:.1f} s wall ({:.1f} tasks busy on average)", busy, wall, busy / max(wall, 1e-9))
    for k, v in sorted(total.items(), key=lambda kv: -kv[1]):
        log("  {:12s} {:9.1f} s  ({:5.1f}%)", k, v, 100 * v / max(busy, 1e-9))
