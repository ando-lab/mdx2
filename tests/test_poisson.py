"""Poisson statistics in mdx2.scaling (count-sum merge, IRLS fit weights, outlier rejection of whole voxels) and the
scale / merge command options that use them. Oracles are plain numpy / Python."""

from types import SimpleNamespace

import numba
import numpy as np
import pytest

from mdx2.command_line.merge import Parameters as MergeParams
from mdx2.command_line.merge import run_merge
from mdx2.command_line.scale import (
    AbsorptionModelParameters,
    DetectorModelParameters,
    OffsetModelParameters,
    run_scale,
)
from mdx2.command_line.scale import Parameters as ScaleParams
from mdx2.data import HKLTable
from mdx2.dxtbx_machinery import calc_zeta
from mdx2.geometry import Corrections
from mdx2.io import loadobj, object_kind, saveobj
from mdx2.scaling import BatchModelRefiner, ScaledData
from mdx2.scaling_io import bragg_partials, poisson_columns
from mdx2.schema import validate


def synthetic(n_groups=600, mean_I=50.0, seed=0, max_voxels=6, max_pieces=4, offset=0.0):
    """Groups of voxels (label 0..nv-1) of pieces; counts C ~ Poisson(E (I0 + offset) + bkg), E = scale * exposure.
    Returns a dict of row arrays (and the true I0 per group), rows in group order."""
    rng = np.random.default_rng(seed)
    rows = []
    I0 = rng.exponential(mean_I, n_groups)
    for g in range(n_groups):
        for v in range(rng.integers(1, max_voxels + 1)):
            for _ in range(rng.integers(1, max_pieces + 1)):
                rows.append((g, v))
    ih, vox = (np.array(c, dtype=np.int64) for c in zip(*rows))
    n = ih.size
    phi = rng.uniform(0, 40, n)
    expo = rng.uniform(0.5, 2.0, n)
    scale = 1 + 0.3 * np.sin(phi / 7.0)
    off = np.full(n, offset)
    bkg = rng.uniform(0, 5, n)
    C = rng.poisson(scale * expo * (I0[ih] + off) + bkg).astype(np.float64)
    I = (C - bkg) / expo
    sigma = np.sqrt(C) / expo
    return dict(
        ih=ih, voxel=vox, phi=phi, ix=rng.uniform(0, 1000, n), iy=rng.uniform(0, 800, n), s=rng.uniform(0.05, 0.8, n),
        C=C, bkg=bkg, expo=expo, scale=scale, offset=off, I=I, sigma=sigma, I0=I0,
    )  # fmt: skip


def data(D, poisson=True, **kw):
    extra = dict(counts=D["C"], background_counts=D["bkg"], exposure=D["expo"], voxel=D["voxel"]) if poisson else {}
    return ScaledData(
        D["I"], D["sigma"], D["ih"], phi=D["phi"], ix=D["ix"], iy=D["iy"], s=D["s"],
        scale=D["scale"].copy(), offset=D["offset"].copy(), **extra, **kw,
    )  # fmt: skip


def test_merge_is_count_sum():
    D = synthetic(offset=3.0)
    S = data(D)
    S.mask[::7] = True
    Im, sig, n = S.merge()
    k = ~S.mask
    E = D["scale"] * D["expo"]
    G = D["ih"].max() + 1
    num = np.bincount(D["ih"][k], (D["C"] - D["bkg"] - E * D["offset"])[k], minlength=G)
    den = np.bincount(D["ih"][k], E[k], minlength=G)
    sc = np.bincount(D["ih"][k], D["C"][k], minlength=G)
    kk = np.bincount(D["ih"][k], (D["bkg"] + E * D["offset"])[k], minlength=G)
    den = np.where(den > 0, den, np.nan)  # empty groups: NaN
    np.testing.assert_allclose(Im, num / den, rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(sig, np.sqrt(np.maximum(sc, kk)) / den, rtol=1e-12, equal_nan=True)
    np.testing.assert_array_equal(n, np.bincount(D["ih"][k], minlength=G))
    # the same as the exposure-weighted mean of the scaled observations
    x = D["I"] / D["scale"] - D["offset"]
    np.testing.assert_allclose(Im, np.bincount(D["ih"][k], (E * x)[k], minlength=G) / den, rtol=1e-9, equal_nan=True)


def test_zero_counts_are_kept():
    D = synthetic(mean_I=0.5, seed=1)
    assert (D["C"] == 0).any()
    assert not data(D).mask[D["C"] == 0].any()
    assert data(D, poisson=False).mask[D["C"] == 0].all()  # Gaussian: sigma = 0


def test_count_sum_unbiased_at_low_counts():
    """True scale and offset: the count sum is unbiased; inverse-variance weights (observed errors) are biased low."""
    D = synthetic(n_groups=4000, mean_I=2.0, seed=2, max_voxels=4, max_pieces=4)
    tot = D["I0"].sum()
    Ip = data(D).merge()[0]
    Ig = data(D, poisson=False).merge()[0]
    ok = np.isfinite(Ig)
    assert abs(Ip.sum() / tot - 1) < 0.01
    assert Ig[ok].sum() / D["I0"][ok].sum() < 0.9


def test_fit_sigma_from_predicted_counts():
    D = synthetic(offset=2.0)
    S = data(D, fit_exclude=np.arange(len(D["I"])) % 5 == 0)
    Im = S.merge()[0]
    sg = S.fit_sigma(Im)
    K = D["scale"] * D["expo"] * D["offset"] + D["bkg"]
    mu = D["scale"] * D["expo"] * Im[D["ih"]] + K
    want = np.sqrt(np.maximum(mu, K)) / D["expo"]
    k = ~S.fit_mask
    np.testing.assert_allclose(sg[k], want[k], rtol=1e-12)
    assert S.fit_mask.sum() > S.mask.sum()
    np.testing.assert_array_equal(data(D, poisson=False).fit_sigma(Im), D["sigma"])


def test_zero_counts_get_background_error():
    """No counts: sigma is the Poisson error of the expected background, sqrt(sum(bkg + E offset)) / sum(E); with no
    background and no offset either, there is no variance: merged sigma NaN, fit weight 0."""
    n = 6
    D = dict(
        ih=np.repeat([0, 1, 2], 2), voxel=np.zeros(n, np.int64), phi=np.arange(n, dtype=float), ix=np.zeros(n),
        iy=np.zeros(n), s=np.full(n, 0.3), expo=np.full(n, 0.5), scale=np.full(n, 2.0), offset=np.zeros(n),
        bkg=np.array([0.1, 0.3, 0.0, 0.0, 4.0, 5.0]), C=np.array([0.0, 0.0, 0.0, 0.0, 12.0, 6.0]),
    )  # fmt: skip
    D["I"] = (D["C"] - D["bkg"]) / D["expo"]
    D["sigma"] = np.sqrt(np.maximum(D["C"], 1.0)) / D["expo"]
    S = data(D)
    Im, sig, n_ = S.merge()
    np.testing.assert_allclose(Im, [-0.2, 0.0, 4.5])
    np.testing.assert_allclose(sig[[0, 2]], [np.sqrt(0.4) / 2.0, np.sqrt(18.0) / 2.0])
    assert np.isnan(sig[1]) and n_[1] == 2
    sg = S.fit_sigma(Im)
    np.testing.assert_allclose(sg[:2], np.sqrt([0.1, 0.3]) / 0.5)  # predicted counts below background: floored
    assert np.isinf(sg[2:4]).all()


def test_sliver_cut():
    """Voxels whose summed coverage is below coverage_min are masked whole; n_slivers per group; coverage_sum over the
    observations kept; coverage_min 0 masks nothing."""
    D = synthetic(n_groups=300, seed=11)
    rng = np.random.default_rng(12)
    cov = rng.uniform(0.01, 0.3, len(D["ih"]))  # per observation: voxel sums from 0.01 to 1.2
    S = data(D, coverage=cov, coverage_min=0.2)
    key = D["ih"] * 100 + D["voxel"]
    vsum = {k: cov[key == k].sum() for k in np.unique(key)}
    sliver = np.array([vsum[k] < 0.2 for k in key])
    assert sliver.any() and not sliver.all()
    np.testing.assert_array_equal(S.mask, sliver)
    G = D["ih"].max() + 1
    want_n = np.zeros(G, np.int64)
    for k, v in vsum.items():
        want_n[k // 100] += v < 0.2
    np.testing.assert_array_equal(S.n_slivers, want_n)
    assert (S.sliver_voxels, S.sliver_observations) == (want_n.sum(), sliver.sum())
    np.testing.assert_allclose(S.coverage_sum(), np.bincount(D["ih"][~sliver], cov[~sliver], minlength=G))
    k = ~sliver
    E = D["scale"] * D["expo"]
    num = np.bincount(D["ih"][k], (D["C"] - D["bkg"])[k], minlength=G)
    den = np.bincount(D["ih"][k], E[k], minlength=G)
    Im = S.merge()[0]
    want = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    np.testing.assert_allclose(Im, want, rtol=1e-12, equal_nan=True)
    S0 = data(D, coverage=cov, coverage_min=0.0)
    assert not S0.mask.any() and not S0.n_slivers.any()


def voxel_outliers_oracle(D, mask, nsigma, max_rounds=100):
    """Plain-Python k_outliers_voxel: returns the new mask and (high, low) voxel counts."""
    mask = mask.copy()
    E = D["scale"] * D["expo"]
    K = D["bkg"] + E * D["offset"]
    high = low = 0
    for g in np.unique(D["ih"]):
        rows = np.flatnonzero(D["ih"] == g)
        vox = {}
        for v in np.unique(D["voxel"][rows]):
            r = rows[D["voxel"][rows] == v]
            r = r[~mask[r]]
            if len(r):
                vox[v] = (r, D["C"][r].sum(), K[r].sum(), E[r].sum())
        alive = set(vox)
        for _ in range(max_rounds):
            if len(alive) < 2:
                break
            Ct = sum(vox[v][1] for v in alive)
            Kt = sum(vox[v][2] for v in alive)
            Et = sum(vox[v][3] for v in alive)
            best, rbest = None, 0.0
            for v in sorted(alive):
                _, c, kk, e = vox[v]
                Co, Ko, Eo = Ct - c, Kt - kk, Et - e
                mu = e * (Co - Ko) / Eo + kk
                var = max(mu, kk) + e * e * max(Co, Ko) / Eo**2
                if not var > 0:
                    continue
                r = (c - mu) / np.sqrt(var)
                if abs(r) > abs(rbest):
                    best, rbest = v, r
            if best is None or abs(rbest) <= nsigma:
                break
            if len(alive) == 2:
                for v in alive:
                    mask[vox[v][0]] = True
                high += 1
                low += 1
                break
            alive.discard(best)
            mask[vox[best][0]] = True
            high, low = (high + 1, low) if rbest > 0 else (high, low + 1)
    return mask, high, low


@pytest.mark.parametrize("nthreads", [1, None])
def test_voxel_outliers_match_oracle(nthreads):
    numba.set_num_threads(nthreads or numba.config.NUMBA_NUM_THREADS)
    D = synthetic(n_groups=400, seed=3, offset=1.0)
    rng = np.random.default_rng(4)
    # corrupt some voxels: every piece of a voxel multiplied (high) or most counts dropped (low)
    for g in rng.choice(400, 60, replace=False):
        r = np.flatnonzero((D["ih"] == g) & (D["voxel"] == 0))
        D["C"][r] = np.round(D["C"][r] * (3.0 if g % 2 else 0.2))
    D["I"] = (D["C"] - D["bkg"]) / D["expo"]
    S = data(D)
    S.mask[::11] = True
    want, high, low = voxel_outliers_oracle(D, S.mask, 4.0)
    n = S.mask_outliers(4.0, max_rounds=100)
    np.testing.assert_array_equal(S.mask, want)
    o = S.last_outliers
    assert (o["high"], o["low"]) == (high, low)
    assert o["unit"] == "voxels" and n > 0 and high > 0 and low > 0


def test_voxel_outliers_mask_whole_voxels_only():
    """A spike in one piece of a long transit is diluted; a voxel that disagrees as a whole is masked entirely."""
    # one group: 5 voxels of 6 pieces, flat truth
    nv, npc = 5, 6
    n = nv * npc
    D = dict(
        ih=np.zeros(n, np.int64), voxel=np.repeat(np.arange(nv), npc), phi=np.arange(n, dtype=float),
        ix=np.zeros(n), iy=np.zeros(n), s=np.full(n, 0.3), expo=np.ones(n), scale=np.ones(n), offset=np.zeros(n),
        bkg=np.zeros(n), C=np.full(n, 400.0),
    )  # fmt: skip
    D["C"][7] = 600.0  # one piece of voxel 1: +10 sigma by itself, +3.5 sigma in its voxel's sum (after voxel 4)
    D["C"][24:30] = 600.0  # voxel 4: every piece 50% high
    D["I"], D["sigma"] = D["C"].copy(), np.sqrt(D["C"])
    S = data(D)
    S.mask_outliers(5.0, max_rounds=100)
    np.testing.assert_array_equal(np.flatnonzero(S.mask), np.arange(24, 30))
    assert (S.last_outliers["high"], S.last_outliers["low"]) == (1, 0)


def test_voxel_stats():
    D = synthetic(seed=6, offset=1.5)
    S = data(D)
    Im = S.merge()[0]
    nvox, chi2 = S.voxel_stats(Im)
    E = D["scale"] * D["expo"]
    K = D["bkg"] + E * D["offset"]
    for g in range(0, D["ih"].max() + 1, 37):
        rows = np.flatnonzero(D["ih"] == g)
        labels = np.unique(D["voxel"][rows])
        assert nvox[g] == labels.size
        if labels.size < 2:
            assert np.isnan(chi2[g])
            continue
        x2 = 0.0
        for v in labels:
            r = rows[D["voxel"][rows] == v]
            mu = E[r].sum() * Im[g] + K[r].sum()
            x2 += (D["C"][r].sum() - mu) ** 2 / max(mu, K[r].sum())
        assert chi2[g] == pytest.approx(x2 / (labels.size - 1), rel=1e-10)


def test_irls_scale_fit_unbiased_at_low_counts_without_background():
    """b(phi) refined from scratch on sparse counts without background (mean ~1 count): with Poisson weights and count
    sums the fitted b has the true shape (slope of log(fit/true) against log(true) ~ 0); Gaussian weights (observed
    errors) distort it. (With a background comparable to the signal the Poisson fit is also biased at such low counts:
    the groups' merged values are estimated from a few observations each; not tested here.)"""
    D = synthetic(n_groups=3000, mean_I=1.0, seed=7, max_voxels=4, max_pieces=4)
    rng = np.random.default_rng(11)
    D["bkg"][:] = 0.0
    D["C"] = rng.poisson(D["scale"] * D["expo"] * D["I0"][D["ih"]]).astype(np.float64)
    D["I"], D["sigma"] = D["C"] / D["expo"], np.sqrt(D["C"]) / D["expo"]
    slopes = {}
    for poisson in (True, False):
        S = data(D, poisson=poisson)
        S.scale[:] = 1.0
        S.mask_singletons()
        MR = BatchModelRefiner(S)
        MR.add_scaling_models(dphi=4.0)
        for _ in range(8):
            MR.apply()
            MR.bfit(S.merge()[0], 0.01)
        MR.apply()
        k = ~S.mask
        slopes[poisson] = np.polyfit(np.log(D["scale"][k]), np.log(S.scale[k] / D["scale"][k]), 1)[0]
    assert abs(slopes[True]) < 0.05
    assert abs(slopes[False]) > 0.1


def test_bragg_partials():
    h = np.array([1.0, 1.0, 1.5, 2.0, 2.0])
    t = HKLTable(h, np.zeros(5), np.zeros(5), ndiv=(2, 2, 2), rs_volume=np.array([0.05, 0.12, 0.05, 0.1, 0.13]) / 1.0)
    # voxel volume 1/8: partiality 0.4, 0.96, (not Bragg), 0.8, 1.04
    np.testing.assert_array_equal(bragg_partials(t, 0.8), [True, False, False, False, False])
    np.testing.assert_array_equal(bragg_partials(t, 0.9), [True, False, False, True, False])
    assert not bragg_partials(t, 0.0).any()


def test_zeta_sign_is_dials_entering():
    """zeta = m2 . (s1 x s0): beam along -z, axis +x; a ray going up (+y) belongs to a point moving into the sphere
    (d|r + s0|^2/dphi = 2 s1 . (m2 x r) < 0): entering, zeta < 0, as DIALS' entering = s1 . (s0 x m2) < 0."""
    beam = SimpleNamespace(get_unit_s0=lambda: (0.0, 0.0, -1.0))
    gonio = SimpleNamespace(get_rotation_axis=lambda: (1.0, 0.0, 0.0))
    xyz = np.array([[[0.0, 1.0, -1.0], [0.0, -1.0, -1.0], [1.0, 0.0, -1.0]]])
    d = np.linalg.norm(xyz, axis=2)
    z = calc_zeta(beam, gonio, xyz, d)
    s0 = np.array([0.0, 0.0, -1.0])
    s1 = xyz[0] / d[0][:, None]
    r = s1 - s0
    moving_in = np.einsum("ij,ij->i", s1, np.cross([1.0, 0.0, 0.0], r)) < 0
    np.testing.assert_array_equal(z[0][:2] < 0, moving_in[:2])
    assert z[0][0] < 0 < z[0][1] and z[0][2] == 0  # on the plane of beam and axis: zeta = 0
    old = np.abs(np.dot(np.cross(beam.get_unit_s0(), xyz), gonio.get_rotation_axis()) / d)  # mdx2 < 2.0 inverse_lorentz
    np.testing.assert_array_equal(np.abs(z), old)
    np.testing.assert_array_equal(Corrections(np.arange(1.0), np.arange(3.0), zeta=z).inverse_lorentz, old)


def test_voxel_label_separates_ewald_crossings():
    """op, batch and the sign of zeta (entering < 0) label a voxel: the two crossings of a rotation are two voxels."""
    t = HKLTable(
        np.zeros(6), np.zeros(6), np.zeros(6), ndiv=(1, 1, 1), op=np.array([0, 0, 0, 1, 0, 0]),
        batch=np.array([0, 0, 0, 0, 1, 1]), zeta=np.array([0.3, 0.2, -0.4, 0.3, 0.3, -0.1]), counts=np.ones(6),
        background_counts=np.zeros(6), exposure=np.ones(6), rs_volume=np.ones(6),
    )  # fmt: skip
    v = poisson_columns(t)["voxel"]
    assert v[0] == v[1] and len(set(v[[0, 2, 3, 4, 5]])) == 5


def write_tables(tmp_path, D, ndiv=(2, 2, 2)):
    G = D["ih"].max() + 1
    rng = np.random.default_rng(0)
    hkl = np.stack(np.unravel_index(rng.permutation(16**3)[:G], (16,) * 3)) / 2.0 - 4.0
    rs = np.where(np.arange(len(D["ih"])) % 3 == 0, 0.05, 0.125)  # every third row: partiality 0.4
    tab = HKLTable(
        *(c[D["ih"]] for c in hkl), ndiv=ndiv, op=D["voxel"], intensity=D["I"], intensity_error=D["sigma"],
        phi=D["phi"], s=D["s"], ix=D["ix"], iy=D["iy"], rs_volume=rs, counts=D["C"], background_counts=D["bkg"],
        exposure=D["expo"], zeta=np.full(len(D["ih"]), 0.5, np.float32),
    )  # fmt: skip
    fn = str(tmp_path / "corrected.nxs")
    saveobj(tab, fn, name="hkl_table", append=False)
    return fn, hkl


def test_scale_and_merge_commands(tmp_path):
    D = synthetic(n_groups=1500, mean_I=20.0, seed=8)
    hkl_file, hkl = write_tables(tmp_path, D)
    scales = str(tmp_path / "scales.nxs")
    off = dict(enable=False)  # scaling model only: the other three (on by default) overfit this small synthetic set
    run_scale(
        ScaleParams(
            hkl=[hkl_file],
            outfile=[scales],
            nproc=2,
            offset=OffsetModelParameters(**off),
            absorption=AbsorptionModelParameters(**off),
            detector=DetectorModelParameters(**off),
        )
    )
    merged = str(tmp_path / "merged.nxs")
    run_merge(MergeParams(hkl=[hkl_file], scale=[scales], outfile=merged, outlier=5.0, nproc=2))
    out = loadobj(merged, "hkl_table")
    for c in ("n_transits", "n_high", "n_low", "intensity_all", "intensity_error_all", "chi2_all", "chi2", "n_slivers",
              "coverage", "counts", "background_counts", "exposure", "n_observations"):  # fmt: skip
        assert c in out._data_keys, c
    assert object_kind(merged, "hkl_table") == "merged"
    validate(out, "merged")
    # the count sums reproduce the merged intensity and its error
    ok = np.isfinite(out.intensity)
    c, b, e = (getattr(out, n)[ok].astype(np.float64) for n in ("counts", "background_counts", "exposure"))
    np.testing.assert_allclose((c - b) / e, out.intensity[ok], rtol=1e-4, atol=1e-6 * np.abs(out.intensity).max())
    np.testing.assert_allclose(np.sqrt(np.maximum(c, b)) / e, out.intensity_error[ok], rtol=1e-4)
    assert np.all(out.n_observations >= out.n_transits)
    assert not out.n_slivers.any()  # every voxel has coverage >= 0.4 (write_tables), above the default 0.2
    one = out.n_transits == 1
    assert one.any() and np.isnan(out.chi2[one]).all()
    clean = (out.n_high + out.n_low) == 0
    np.testing.assert_array_equal(out.intensity[clean], out.intensity_all[clean])
    assert np.nanmedian(out.chi2) == pytest.approx(1.0, abs=0.3)
    # without counts columns: a clear error, and --statistics gaussian still works
    t = loadobj(hkl_file, "hkl_table")
    del t.counts, t.background_counts, t.exposure
    old = str(tmp_path / "old.nxs")
    saveobj(t, old, name="hkl_table", append=False)
    with pytest.raises(ValueError, match="rerun mdx2.import_geometry and mdx2.correct"):
        run_merge(MergeParams(hkl=[old], scale=[scales], outfile=str(tmp_path / "m2.nxs")))
    run_merge(MergeParams(hkl=[old], scale=[scales], outfile=str(tmp_path / "m3.nxs"), statistics="gaussian"))
    # coverage_min 0.5: voxels made of a single partial row (coverage 0.4) are slivers
    run_merge(MergeParams(hkl=[hkl_file], scale=[scales], outfile=str(tmp_path / "m4.nxs"), coverage_min=0.5))
    out4 = loadobj(str(tmp_path / "m4.nxs"), "hkl_table")
    rs = np.where(np.arange(len(D["ih"])) % 3 == 0, 0.4, 1.0)
    key = D["ih"] * 100 + D["voxel"]
    uk, inv = np.unique(key, return_inverse=True)
    vs = np.bincount(inv, rs)
    assert out4.n_slivers.sum() == np.sum(vs < 0.5) > 0
