"""Columns of hkl tables for scaling and merging (no numba: shared by mdx2.scale and mdx2.merge, both engines)."""

import numpy as np


def bragg_partials(hkl, cutoff):
    """Bragg-centred observations (integer h, k, l) whose rs_volume is less than cutoff times the voxel volume."""
    if cutoff <= 0:
        return np.zeros(len(hkl), dtype=bool)
    bragg = (hkl.h == np.round(hkl.h)) & (hkl.k == np.round(hkl.k)) & (hkl.l == np.round(hkl.l))
    return bragg & (np.asarray(hkl.rs_volume, dtype=np.float64) * np.prod(hkl.ndiv) < cutoff)


def poisson_columns(hkl, coverage_min=0.0):
    """Counts, background counts, exposure and a transit label for Poisson statistics (ScaledData's `voxel`
    argument): a transit is a voxel's observations with the same op, batch, and direction through the Ewald sphere
    (sign of zeta), so the two crossings of a voxel in a rotation are separate transits. Coverage of each
    observation (rs_volume x prod(ndiv), in voxel volumes) for the sliver cut (transits with summed coverage below
    coverage_min are masked; 0: none)."""
    missing = [c for c in ("counts", "background_counts", "exposure", "zeta", "rs_volume") if c not in hkl.__dict__]
    if missing:
        raise ValueError(
            f"the hkl table has no {', '.join(missing)}: rerun mdx2.import_geometry and mdx2.correct (>= 2.0), or use "
            "--statistics gaussian"
        )
    nb = int(np.max(hkl.batch)) + 1
    entering = np.asarray(hkl.zeta) < 0
    voxel = (np.asarray(hkl.op, dtype=np.int64) * nb + np.asarray(hkl.batch, dtype=np.int64)) * 2 + entering
    coverage = np.asarray(hkl.rs_volume, dtype=np.float64) * np.prod(hkl.ndiv)
    return dict(
        counts=hkl.counts, background_counts=hkl.background_counts, exposure=hkl.exposure, voxel=voxel,
        coverage=coverage, coverage_min=coverage_min,
    )  # fmt: skip


def log_slivers(logger, S, coverage_min):
    """Log the sliver cut of a Poisson ScaledData."""
    if coverage_min > 0 and S.poisson:
        logger.info(
            f"Masked {S.sliver_voxels} sliver transits ({S.sliver_observations} observations; coverage < "
            f"{coverage_min} voxel volumes)"
        )
