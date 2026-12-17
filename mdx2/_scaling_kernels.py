"""numba kernels for mdx2.scaling (passes over the observations; see mdx2.scaling for the algorithm).

The interpolation stencil of every observation is computed on the fly (same cell search, edge handling, corner order
and Fortran-order indexing as InterpLin1/2/3), so no interpolation matrices are stored. Kernels split the observations
into one chunk per thread and use per-thread accumulators (no atomics); scalars are kept in thread-local variables and
per-thread scratch rows are padded so threads never share a cache line.
"""

import math

import numba as nb
import numpy as np

PAD = 16  # per-thread scratch rows padded to >= 128 bytes so threads never share a cache line


@nb.njit(inline="always")
def _axis(x, lo, hi, w0, dw, N):
    """Cell and fraction along one axis (mdx2 InterpLin semantics); b = -1 if outside the grid."""
    if not (x >= lo and x <= hi):
        return -1, 0.0
    f = (x - w0) / dw
    b = int(math.floor(f))
    if b > N - 2:
        b = N - 2
    if b < 0:
        b = 0
    return b, f - b


@nb.njit(inline="always")
def _stencil(i, nd, x0, x1, x2, lo, hi, w0, dw, N, idx, wts, c):
    """Fill idx[c, :K], wts[c, :K] with observation i's interpolation stencil (corner order and Fortran-order
    indexing of mdx2's InterpLin1/2/3). Returns False if the observation is outside the grid."""
    b0, f0 = _axis(np.float64(x0[i]), lo[0], hi[0], w0[0], dw[0], N[0])
    if b0 < 0:
        return False
    b1, f1, b2, f2 = 0, 0.0, 0, 0.0
    if nd > 1:
        b1, f1 = _axis(np.float64(x1[i]), lo[1], hi[1], w0[1], dw[1], N[1])
        if b1 < 0:
            return False
    if nd > 2:
        b2, f2 = _axis(np.float64(x2[i]), lo[2], hi[2], w0[2], dw[2], N[2])
        if b2 < 0:
            return False
    for k in range(1 << nd):
        e0 = k & 1
        e1 = (k >> 1) & 1
        e2 = (k >> 2) & 1
        w = f0 if e0 else 1.0 - f0
        j = b0 + e0
        if nd > 1:
            w *= f1 if e1 else 1.0 - f1
            j += (b1 + e1) * N[0]
        if nd > 2:
            w *= f2 if e2 else 1.0 - f2
            j += (b2 + e2) * N[0] * N[1]
        idx[c, k] = j
        wts[c, k] = w
    return True


@nb.njit(parallel=True, cache=True, error_model="numpy")
def k_values(nd, x0, x1, x2, lo, hi, w0, dw, N, u, r0, r1, out, nchunk):
    """out[i] = interpolated u at observation i (0 outside the grid, as mdx2), rows r0..r1."""
    K = 1 << nd
    n = r1 - r0
    idx = np.zeros((nchunk, PAD), np.int64)
    wts = np.zeros((nchunk, PAD))
    for c in nb.prange(nchunk):
        for i in range(r0 + n * c // nchunk, r0 + n * (c + 1) // nchunk):
            if not _stencil(i, nd, x0, x1, x2, lo, hi, w0, dw, N, idx, wts, c):
                out[i] = 0.0
                continue
            acc = 0.0
            for k in range(K):
                acc += wts[c, k] * u[idx[c, k]]
            out[i] = acc


@nb.njit(parallel=True, cache=True, error_model="numpy")
def k_normal(kind, nd, x0, x1, x2, lo, hi, w0, dw, N, tab, r0, r1, mask, I, sigma, ih, Im, va, vb, vc, vd, nchunk):
    """One pass: A'A (neighbour slots), A'y, y'y and the count, for model `kind` with mdx2's weights:
    b: sigma' = sigma/(a d), y = (I/(a d) - c)/sigma', p = Im/sigma'
    a: p = d (b Im + c)/sigma,  y = I/sigma
    c: sigma' = sigma/(a d), p = 1/sigma', y = (I/(a d) - b Im)/sigma'
    d: p = a (b Im + c)/sigma,  y = I/sigma
    (A = diag(p) A0). Per-thread accumulators; scalars kept in locals and written once per thread."""
    K = 1 << nd
    nslot = 3**nd
    P = 1
    for d in range(nd):
        P *= N[d]
    n = r1 - r0
    S = np.zeros((nchunk, P, nslot))
    Ay = np.zeros((nchunk, P))
    yy = np.zeros((nchunk, PAD))
    cnt = np.zeros((nchunk, PAD), np.int64)
    idx = np.zeros((nchunk, PAD), np.int64)
    wts = np.zeros((nchunk, PAD))
    for c in nb.prange(nchunk):
        yy_c = 0.0
        cnt_c = 0
        for i in range(r0 + n * c // nchunk, r0 + n * (c + 1) // nchunk):
            if mask[i]:
                continue
            Ii = np.float64(I[i])
            si = np.float64(sigma[i])
            im = Im[ih[i]]
            if kind == 0:
                ad = va[i] * vd[i]
                sp = si / ad
                p = im / sp
                y = (Ii / ad - vc[i]) / sp
            elif kind == 1:
                p = vd[i] * (vb[i] * im + vc[i]) / si
                y = Ii / si
            elif kind == 2:
                ad = va[i] * vd[i]
                sp = si / ad
                p = 1.0 / sp
                y = (Ii / ad - vb[i] * im) / sp
            else:
                p = va[i] * (vb[i] * im + vc[i]) / si
                y = Ii / si
            cnt_c += 1
            yy_c += y * y
            if not _stencil(i, nd, x0, x1, x2, lo, hi, w0, dw, N, idx, wts, c):
                continue  # outside the grid: no model column (as mdx2: no entries in A0)
            p2 = p * p
            py = p * y
            for s in range(K):
                ws = wts[c, s]
                if ws == 0.0:
                    continue
                a = idx[c, s]
                Ay[c, a] += ws * py
                wsp = ws * p2
                for r in range(K):
                    S[c, a, tab[s, r]] += wsp * wts[c, r]
        yy[c, 0] = yy_c
        cnt[c, 0] = cnt_c
    out = np.zeros((P, nslot))
    aty = np.zeros(P)
    for a in nb.prange(P):
        for c in range(nchunk):
            aty[a] += Ay[c, a]
            for s in range(nslot):
                out[a, s] += S[c, a, s]
    return out, aty, yy[:, 0].sum(), cnt[:, 0].sum()


@nb.njit(cache=True)
def k_group_order(ih, G):
    """Observations ordered by group (stable counting sort, linear time) and each group's start in that order.
    Serial: runs before mdx2.scale starts numba's threads."""
    gstart = np.zeros(G + 1, np.int64)
    for i in range(ih.size):
        gstart[ih[i] + 1] += 1
    for h in range(G):
        gstart[h + 1] += gstart[h]
    pos = gstart[:-1].copy()
    order = np.empty(ih.size, np.int64)
    for i in range(ih.size):
        g = ih[i]
        order[pos[g]] = i
        pos[g] += 1
    return order, gstart


@nb.njit(parallel=True, cache=True, error_model="numpy")
def k_apply(va, vb, vc, vd, scale, offset, nchunk):
    """mdx2 apply: scale = a b d, offset = c / b (numpy semantics for b = 0)."""
    n = scale.size
    for c in nb.prange(nchunk):
        for i in range(n * c // nchunk, n * (c + 1) // nchunk):
            scale[i] = va[i] * vb[i] * vd[i]
            offset[i] = vc[i] / vb[i]


@nb.njit(parallel=True, cache=True, error_model="numpy")
def k_merge(gstart, order, mask, I, sigma, scale, offset, Im, sigm, counts):
    """mdx2 ScaledData.merge: I' = I/scale - offset, sigma' = sigma/scale, inverse-variance mean per group."""
    G = gstart.size - 1
    for h in nb.prange(G):
        num = 0.0
        den = 0.0
        m = 0
        for t in range(gstart[h], gstart[h + 1]):
            i = order[t]
            if not mask[i]:
                sc = scale[i]
                sp = np.float64(sigma[i]) / sc
                wi = 1.0 / (sp * sp)
                num += wi * (np.float64(I[i]) / sc - offset[i])
                den += wi
                m += 1
        counts[h] = m
        if m > 0:
            Im[h] = num / den
            sigm[h] = 1.0 / math.sqrt(den)
        else:
            Im[h] = np.nan
            sigm[h] = np.nan


@nb.njit(parallel=True, cache=True, error_model="numpy")
def k_outliers(mask, I, sigma, ih, Im, scale, offset, nsigma, nchunk):
    """mdx2: resid = (scale (Im + offset) - I)/sigma > nsigma (one-sided); masks them, returns the count."""
    n = mask.size
    cnt = np.zeros((nchunk, PAD), np.int64)
    for c in nb.prange(nchunk):
        cnt_c = 0
        for i in range(n * c // nchunk, n * (c + 1) // nchunk):
            if mask[i]:
                continue
            r = (scale[i] * (Im[ih[i]] + offset[i]) - np.float64(I[i])) / np.float64(sigma[i])
            if r > nsigma:
                mask[i] = True
                cnt_c += 1
        cnt[c, 0] = cnt_c
    return cnt[:, 0].sum()


@nb.njit(parallel=True, cache=True)
def k_split_half(gstart, order, jitter, w, flips, out):
    """mdx2.merge weighted random half split, per group: members ordered by jitter; with cumulative weight
    c_t = w[1] + ... + w[t] (excluding the first member), member t goes to half 1 if c_t > c_last / 2, xor flips[g]."""
    G = gstart.size - 1
    for h in nb.prange(G):
        a = gstart[h]
        m = gstart[h + 1] - a
        if m == 0:
            continue
        idx = order[a : a + m]
        srt = idx[np.argsort(jitter[idx])]
        tot = 0.0
        for t in range(1, m):
            tot += w[srt[t]]
        f = flips[h] != 0
        acc = 0.0
        for t in range(m):
            if t > 0:
                acc += w[srt[t]]
            out[srt[t]] = (acc > 0.5 * tot) != f


@nb.njit(parallel=True, cache=True, error_model="numpy")
def k_outliers_loo(gstart, order, mask, I, sigma, scale, offset, nsigma, max_rounds, nhigh, nlow, nrounds, capped):
    """Two-sided leave-one-out outlier rejection, repeated within each group: up to max_rounds rounds per group.

    One round, per group (unmasked observations, x = I/scale - offset, w = (scale/sigma)^2, W = sum w): the residual of
    observation i against the weighted mean of the others, r_i = (x_i - Im_{-i}) / sqrt(1/w_i + 1/(W - w_i)), which is
    the inclusive residual (x_i - Im) sqrt(w_i) divided by sqrt(1 - w_i/W). The observation with the largest |r_i|
    is masked if |r_i| > nsigma; in a group of two (equal |r|), both are masked. Groups of one are left alone.

    A group's residuals depend only on its own observations, so rounds are repeated within the group (sums recomputed
    from scratch, as by repeated calls with max_rounds = 1) until it has no outlier or after max_rounds rounds: the
    same result as max_rounds calls over all groups, with groups that are already clean tested once. Per group:
    masked observations above (nhigh) and below (nlow) the others' mean, rounds that masked something (nrounds), and
    capped = 1 if an outlier remains after max_rounds rounds.
    """
    G = gstart.size - 1
    for h in nb.prange(G):
        a, b = gstart[h], gstart[h + 1]
        nhigh[h] = 0
        nlow[h] = 0
        nrounds[h] = 0
        capped[h] = 0
        for rnd in range(max_rounds + 1):
            W = 0.0
            S = 0.0
            m = 0
            for t in range(a, b):
                i = order[t]
                if not mask[i]:
                    sc = scale[i]
                    sp = np.float64(sigma[i]) / sc
                    wi = 1.0 / (sp * sp)
                    W += wi
                    S += wi * (np.float64(I[i]) / sc - offset[i])
                    m += 1
            if m < 2:
                break
            worst = -1
            rmax = 0.0
            rsign = 0.0
            for t in range(a, b):
                i = order[t]
                if mask[i]:
                    continue
                sc = scale[i]
                sp = np.float64(sigma[i]) / sc
                wi = 1.0 / (sp * sp)
                xi = np.float64(I[i]) / sc - offset[i]
                Wr = W - wi
                if not (Wr > 0.0):
                    continue
                r = (xi - (S - wi * xi) / Wr) / math.sqrt(sp * sp + 1.0 / Wr)
                if abs(r) > rmax:
                    rmax = abs(r)
                    rsign = r
                    worst = i
            if worst < 0 or not (rmax > nsigma):
                break
            if rnd == max_rounds:  # an outlier remains: stop here
                capped[h] = 1
                break
            nrounds[h] += 1
            if m == 2:  # the two residuals are equal and opposite: no way to tell which is wrong
                for t in range(a, b):
                    i = order[t]
                    if not mask[i]:
                        mask[i] = True
                nhigh[h] += 1
                nlow[h] += 1
                break
            mask[worst] = True
            if rsign > 0:
                nhigh[h] += 1
            else:
                nlow[h] += 1


# ---- Poisson statistics (observations with counts) -----------------------------------------------------------------
# Observation i: counts C_i ~ Poisson(mu_i), mu_i = E_i (Im + offset_i) + bkg_i with E_i = scale_i * exposure_i (counts
# per unit merged intensity) and bkg_i = background_counts_i; its scaled value x_i = (C_i - bkg_i)/E_i - offset_i is the
# same as I_i/scale_i - offset_i. Count sums: Im = sum(C - bkg - E offset) / sum(E). Where counts serve as Poisson
# variances they are floored at the counts expected without signal, K = bkg + E offset (the background's variance): a
# group or observation with no counts gets the error of its background, not zero. With K = 0 as well there is no
# variance: merged sigma NaN, fit weight 0, the voxel left out of the test and of chi2.


@nb.njit(parallel=True, cache=True, error_model="numpy")
def k_merge_counts(gstart, order, mask, C, bkg, expo, scale, offset, Im, sigm, counts):
    """Count-sum merge per group: Im = sum(C - bkg - E offset) / sum(E), sigma = sqrt(max(sum C, K)) / sum(E) with
    K = sum(bkg + E offset) (sum C is the sum of the predicted counts at Im; K, at no signal), counts = observations
    used. NaN for empty groups; sigma NaN if sum C and K are both 0."""
    G = gstart.size - 1
    for h in nb.prange(G):
        num = 0.0
        den = 0.0
        sc_ = 0.0
        k_ = 0.0
        m = 0
        for t in range(gstart[h], gstart[h + 1]):
            i = order[t]
            if not mask[i]:
                E = scale[i] * np.float64(expo[i])
                ci = np.float64(C[i])
                ki = np.float64(bkg[i]) + E * offset[i]
                num += ci - ki
                den += E
                sc_ += ci
                k_ += ki
                m += 1
        counts[h] = m
        if m > 0 and den > 0.0:
            Im[h] = num / den
            v = max(sc_, k_)
            sigm[h] = math.sqrt(v) / den if v > 0.0 else np.nan
        else:
            Im[h] = np.nan
            sigm[h] = np.nan


@nb.njit(parallel=True, cache=True, error_model="numpy")
def k_sigma_pred(mask, ih, Im, bkg, expo, scale, offset, out, nchunk):
    """Standard error of each observation's intensity I = (C - bkg)/exposure from its predicted counts (IRLS weights
    of a Poisson fit): sigma = sqrt(max(mu, K)) / exposure, mu = E (Im + offset) + bkg, K = E offset + bkg (no signal);
    inf (weight 0) if both are 0 or Im is NaN. Masked: 1 (unused)."""
    n = out.size
    for c in nb.prange(nchunk):
        for i in range(n * c // nchunk, n * (c + 1) // nchunk):
            if mask[i]:
                out[i] = 1.0
                continue
            ex = np.float64(expo[i])
            E = scale[i] * ex
            k = E * offset[i] + np.float64(bkg[i])
            mu = E * Im[ih[i]] + k
            if not (mu > k):  # also NaN
                mu = k
            out[i] = math.sqrt(mu) / ex if mu > 0.0 else np.inf


@nb.njit(inline="always")
def _voxel_sums(v, vstart, vorder, mask, C, bkg, expo, scale, offset):
    """Sums over voxel v's unmasked observations: counts, known counts (bkg + E offset), E, and how many."""
    c_ = 0.0
    k_ = 0.0
    e_ = 0.0
    m = 0
    for t in range(vstart[v], vstart[v + 1]):
        i = vorder[t]
        if not mask[i]:
            E = scale[i] * np.float64(expo[i])
            c_ += np.float64(C[i])
            k_ += np.float64(bkg[i]) + E * offset[i]
            e_ += E
            m += 1
    return c_, k_, e_, m


@nb.njit(parallel=True, cache=True, error_model="numpy")
def k_outliers_voxel(
    gvstart, vstart, vorder, mask, C, bkg, expo, scale, offset, nsigma, max_rounds, nhigh, nlow, nrounds, capped
):
    """Two-sided leave-one-out outlier rejection across the voxels of each group, in count space.

    Each voxel's unmasked observations are summed (counts Cv, known counts Kv = sum(bkg + E offset), Ev = sum E). Per
    group and round, voxel v against the count sum of the others: Im_-v = (C_-v - K_-v)/E_-v, predicted counts
    mu_v = Ev Im_-v + Kv, residual r_v = (Cv - mu_v) / sqrt(max(mu_v, Kv) + Ev^2 max(C_-v, K_-v) / E_-v^2). The
    voxel with the largest |r_v| has all its observations masked if |r_v| > nsigma; in a group of two voxels both are
    masked. Repeated within the group until none (at most max_rounds rounds), as k_outliers_loo. Per group: voxels
    masked above (nhigh) / below (nlow) the others, rounds that masked something, capped = 1 if an outlier remains.
    """
    G = gvstart.size - 1
    for h in nb.prange(G):
        v0, v1 = gvstart[h], gvstart[h + 1]
        nhigh[h] = 0
        nlow[h] = 0
        nrounds[h] = 0
        capped[h] = 0
        nv = v1 - v0
        if nv < 2:
            continue
        cv = np.empty(nv)
        kv = np.empty(nv)
        ev = np.empty(nv)
        alive = np.empty(nv, np.bool_)
        for j in range(nv):
            c_, k_, e_, m = _voxel_sums(v0 + j, vstart, vorder, mask, C, bkg, expo, scale, offset)
            cv[j] = c_
            kv[j] = k_
            ev[j] = e_
            alive[j] = m > 0 and e_ > 0.0
        for rnd in range(max_rounds + 1):
            Ct = 0.0
            Kt = 0.0
            Et = 0.0
            m = 0
            for j in range(nv):
                if alive[j]:
                    Ct += cv[j]
                    Kt += kv[j]
                    Et += ev[j]
                    m += 1
            if m < 2:
                break
            worst = -1
            rmax = 0.0
            rsign = 0.0
            for j in range(nv):
                if not alive[j]:
                    continue
                Eo = Et - ev[j]
                if not (Eo > 0.0):
                    continue
                Co = Ct - cv[j]
                Ko = Kt - kv[j]
                mu = ev[j] * (Co - Ko) / Eo + kv[j]
                var = max(mu, kv[j]) + ev[j] * ev[j] * max(Co, Ko) / (Eo * Eo)
                if not (var > 0.0):
                    continue
                r = (cv[j] - mu) / math.sqrt(var)
                if abs(r) > rmax:
                    rmax = abs(r)
                    rsign = r
                    worst = j
            if worst < 0 or not (rmax > nsigma):
                break
            if rnd == max_rounds:
                capped[h] = 1
                break
            nrounds[h] += 1
            if m == 2:  # equal and opposite: both
                for j in range(nv):
                    if alive[j]:
                        alive[j] = False
                        for t in range(vstart[v0 + j], vstart[v0 + j + 1]):
                            mask[vorder[t]] = True
                nhigh[h] += 1
                nlow[h] += 1
                break
            alive[worst] = False
            for t in range(vstart[v0 + worst], vstart[v0 + worst + 1]):
                mask[vorder[t]] = True
            if rsign > 0:
                nhigh[h] += 1
            else:
                nlow[h] += 1


@nb.njit(parallel=True, cache=True, error_model="numpy")
def k_voxel_stats(gvstart, vstart, vorder, mask, C, bkg, expo, scale, offset, Im, nvox, chi2):
    """Per group: voxels with unmasked observations (nvox) and the reduced Pearson chi-squared of their counts about
    the group's merged value Im, sum_v (Cv - mu_v)^2 / max(mu_v, Kv) / (n - 1), mu_v = Ev Im + Kv, over the n voxels
    with a positive variance (NaN if n < 2 or Im is NaN)."""
    G = gvstart.size - 1
    for h in nb.prange(G):
        n = 0
        nx = 0
        x2 = 0.0
        im = Im[h]
        for v in range(gvstart[h], gvstart[h + 1]):
            c_, k_, e_, m = _voxel_sums(v, vstart, vorder, mask, C, bkg, expo, scale, offset)
            if m == 0:
                continue
            n += 1
            mu = e_ * im + k_
            var = max(mu, k_)
            if var > 0.0:
                x2 += (c_ - mu) ** 2 / var
                nx += 1
        nvox[h] = n
        chi2[h] = x2 / (nx - 1) if nx > 1 and not math.isnan(im) else np.nan
