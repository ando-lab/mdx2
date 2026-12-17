"""mdx2.correct as in mdx2 <= 1.0.5: whole-table operations, single-threaded."""

import numpy as np

from mdx2.command_line.correct import require_zeta
from mdx2.io import copy_objects, loadobj, saveobj


def run_correct(params):
    hkl = params.hkl
    geom = params.geom
    background = params.background
    outfile = params.outfile
    attenuation = params.attenuation
    efficiency = params.efficiency
    polarization = params.polarization
    lorentz = params.lorentz

    T = loadobj(hkl, "hkl_table")

    # hack to work with older versions
    if "_ndiv" in T.__dict__:
        T.ndiv = T._ndiv
        del T._ndiv

    Corrections = loadobj(geom, "corrections")
    require_zeta(Corrections)
    Crystal = loadobj(geom, "crystal")

    Symmetry = loadobj(geom, "symmetry")

    UB = Crystal.ub_matrix

    s = UB @ np.stack((T.h, T.k, T.l))
    T.s = np.sqrt(np.sum(s * s, axis=0))

    T = T.to_asu(Symmetry)

    # apply corrections to intensities
    Cinterp = Corrections.interpolate(T.iy, T.ix)

    count_rate = T.counts / T.seconds
    count_rate_error = np.sqrt(T.counts) / T.seconds

    bkg_count_rate = 0.0
    if background is not None:
        Bkg = loadobj(background, "binned_image_series")
        bkg_count_rate = Bkg.interpolate(T.phi, T.iy, T.ix)
        count_rate = count_rate - bkg_count_rate

    solid_angle = Cinterp["solid_angle"].copy()

    if attenuation:
        solid_angle *= Cinterp["attenuation"]
    if efficiency:
        solid_angle *= Cinterp["efficiency"]
    if polarization:
        solid_angle *= Cinterp["polarization"]

    T.rs_volume = T.pixels * Cinterp["d3s"] / np.linalg.det(UB)

    T.intensity = count_rate / solid_angle
    T.intensity_error = count_rate_error / solid_angle

    if lorentz:
        T.intensity *= T.rs_volume
        T.intensity_error *= T.rs_volume

    # counts kept for Poisson statistics: intensity = (counts - background_counts) / exposure
    exposure = T.seconds * solid_angle
    if lorentz:
        exposure = exposure / T.rs_volume
    background_counts = T.seconds * bkg_count_rate * np.ones_like(T.seconds)
    counts = T.counts

    # remove some unnecessary columns
    del T.counts
    del T.seconds
    del T.pixels

    # save some disk space
    T.h = T.h.astype(np.float32)
    T.k = T.k.astype(np.float32)
    T.l = T.l.astype(np.float32)
    T.s = T.s.astype(np.float32)
    T.intensity = T.intensity.astype(np.float32)
    T.intensity_error = T.intensity_error.astype(np.float32)
    T.ix = T.ix.astype(np.float32)
    T.iy = T.iy.astype(np.float32)
    T.phi = T.phi.astype(np.float32)
    T.rs_volume = T.rs_volume.astype(np.float32)
    T.n = T.n.astype(np.int32)
    T.op = T.op.astype(np.int32)
    T.counts = counts.astype(np.int32)
    T.background_counts = background_counts.astype(np.float32)
    T.exposure = exposure.astype(np.float32)
    T.zeta = Cinterp["zeta"].astype(np.float32)

    saveobj(T, outfile, name="hkl_table", append=False, kind="corrected")
    copy_objects(outfile, [geom])  # crystal and symmetry, so the file can be read on its own
