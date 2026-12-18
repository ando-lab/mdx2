"""Kinds of mdx2 objects: the fields an object of a given kind must (or may) have, with their dtypes.

A writer passes the kind to mdx2.io.saveobj, which checks the object against it (validate) and records it in the
file as the object group's `kind` attribute, next to `format_version`. Readers can check a loaded object with
validate(obj, kind), or the recorded kind with mdx2.io.object_kind. Files from mdx2 < 2.0 record no kind and are not
checked.

Tables (HKLTable) of the three kinds written by mdx2:

- integrated (mdx2.integrate): one row per observation, the raw counts.
- corrected (mdx2.correct): the observations with the corrections applied; counts kept for Poisson statistics.
- merged (mdx2.merge, mdx2.reintegrate): one row per voxel of the asymmetric unit. When counts, background_counts and
  exposure are present (merge with Poisson statistics, reintegrate), intensity = (counts - background_counts) /
  exposure and intensity_error = sqrt(max(counts, background_counts)) / exposure, with counts and background_counts
  summed over the merged observations and exposure the summed scale x exposure.

Dtypes: int32 by default for integers (int64 only for exact indices that could exceed 2^31), float for measured
values that could overflow an int32 (summed counts), float32 for everything else.
"""

import re

import numpy as np

F4, I4 = np.dtype(np.float32), np.dtype(np.int32)

KINDS = {
    "integrated": {
        "required": {
            "h": F4,
            "k": F4,
            "l": F4,
            "n": I4,
            "phi": F4,
            "iy": F4,
            "ix": F4,
            "counts": I4,
            "pixels": I4,
            "seconds": F4,
        },
        "optional": {},
        "patterns": {},
    },
    "corrected": {
        "required": {
            "h": F4,
            "k": F4,
            "l": F4,
            "n": I4,
            "op": I4,
            "phi": F4,
            "iy": F4,
            "ix": F4,
            "s": F4,
            "rs_volume": F4,
            "intensity": F4,
            "intensity_error": F4,
            "counts": I4,
            "background_counts": F4,
            "exposure": F4,
            "zeta": F4,
        },
        "optional": {},
        "patterns": {},
    },
    "merged": {
        "required": {"h": F4, "k": F4, "l": F4, "intensity": F4, "intensity_error": F4},
        "optional": {
            "counts": F4,
            "background_counts": F4,
            "exposure": F4,
            "coverage": F4,
            "n_observations": I4,
            "n_transits": I4,
            "n_high": I4,
            "n_low": I4,
            "n_slivers": I4,
            "intensity_all": F4,
            "intensity_error_all": F4,
            "chi2_all": F4,
            "chi2": F4,
        },
        "patterns": {
            r"group_\d+_intensity": F4,
            r"group_\d+_intensity_error": F4,
            r"group_\d+_n_observations": I4,
        },
    },
}
FORMAT_VERSION = 1  # of the kinds above; recorded with each object
COUNT_COLUMNS = ("counts", "background_counts", "exposure")  # merged: present together or not at all


def _columns(obj):
    return {"h": obj.h, "k": obj.k, "l": obj.l, **{key: getattr(obj, key) for key in obj._data_keys}}


def _expected(spec, name):
    if name in spec["required"]:
        return spec["required"][name]
    if name in spec["optional"]:
        return spec["optional"][name]
    for pattern, dtype in spec["patterns"].items():
        if re.fullmatch(pattern, name):
            return dtype
    return None


def problems(obj, kind):
    """What makes obj not an object of this kind (empty list if it is one)."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r} (known: {', '.join(KINDS)})")
    spec = KINDS[kind]
    cols = _columns(obj)
    out = [f"missing column {name!r}" for name in spec["required"] if name not in cols]
    n = len(np.asarray(obj.h))
    for name, column in cols.items():
        dtype = _expected(spec, name)
        if dtype is None:
            out.append(f"unexpected column {name!r}")
            continue
        value = np.asarray(column)
        if value.dtype != dtype:
            out.append(f"column {name!r} is {value.dtype}, not {dtype}")
        if value.shape != (n,):
            out.append(f"column {name!r} has shape {value.shape}, not ({n},)")
    if kind == "merged":
        present = [c for c in COUNT_COLUMNS if c in cols]
        if present and len(present) != len(COUNT_COLUMNS):
            out.append(f"columns {', '.join(COUNT_COLUMNS)} go together; only {', '.join(present)} present")
    ndiv = np.asarray(obj.ndiv)
    if ndiv.shape != (3,) or ndiv.dtype.kind not in "iu" or np.any(ndiv < 1):
        out.append(f"ndiv must be three positive integers, got {obj.ndiv!r}")
    return out


def validate(obj, kind):
    """Raise ValueError if obj is not an object of this kind."""
    found = problems(obj, kind)
    if found:
        raise ValueError(f"not a valid {kind} table: " + "; ".join(found))


def conform(obj, kind):
    """Cast obj's columns to the dtypes of this kind, in place (columns of other dtypes are converted, others left
    alone; validate still reports missing or unexpected columns). Returns obj."""
    spec = KINDS[kind]
    for name in ("h", "k", "l", *obj._data_keys):
        dtype = _expected(spec, name)
        value = getattr(obj, name)
        if dtype is not None and np.asarray(value).dtype != dtype:
            setattr(obj, name, np.asarray(value).astype(dtype))
    return obj
