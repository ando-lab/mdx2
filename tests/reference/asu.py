"""Symmetry.to_asu as in mdx2 <= 1.0.5."""

import numpy as np


def to_asu(symmetry, h, k, l):  # noqa: E741
    """Symmetry.to_asu as in mdx2 <= 1.0.5 (whole-array temporaries; tensordot and masked assignment per operator)."""
    if not isinstance(h, np.ndarray):
        h = np.array(h)
        k = np.array(k)
        l = np.array(l)

    opindex = np.empty_like(h, dtype=int)
    ops = symmetry.laue_group_operators

    hkl_in = np.stack((h, k, l))
    hkl_out = np.empty_like(hkl_in)

    for n in reversed(range(ops.shape[0])):
        op = ops[n, :]
        hkl_n = np.tensordot(op.T, hkl_in, axes=1)
        is_asu = symmetry.is_asu(hkl_n[0, ...], hkl_n[1, ...], hkl_n[2, ...])
        opindex[is_asu] = n
        hkl_out[:, is_asu] = hkl_n[:, is_asu]

    return hkl_out[0, ...], hkl_out[1, ...], hkl_out[2, ...], opindex
