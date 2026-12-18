"""Object kinds (mdx2.schema): validation, and the kind and format version recorded by mdx2.io.saveobj."""

import h5py
import numpy as np
import pytest

from mdx2.data import HKLTable
from mdx2.io import loadobj, object_kind, saveobj
from mdx2.schema import conform, problems, validate

F4, I4 = np.float32, np.int32


def merged(n=5, counts=True):
    cols = dict(intensity=np.arange(n, dtype=F4), intensity_error=np.ones(n, F4), n_observations=np.ones(n, I4))
    if counts:
        cols.update(counts=np.ones(n, F4), background_counts=np.zeros(n, F4), exposure=np.ones(n, F4))
    hkl = np.arange(n, dtype=F4)
    return HKLTable(hkl, hkl, hkl, ndiv=(2, 2, 2), **cols, group_0_intensity=np.ones(n, F4))


def test_valid_merged():
    validate(merged(), "merged")
    validate(merged(counts=False), "merged")  # gaussian merge: no count sums


@pytest.mark.parametrize(
    "change,message",
    [
        (lambda t: delattr(t, "intensity_error"), "missing column 'intensity_error'"),
        (lambda t: setattr(t, "count", np.ones(5, I4)), "unexpected column 'count'"),
        (lambda t: setattr(t, "intensity", t.intensity.astype(np.float64)), "'intensity' is float64"),
        (lambda t: setattr(t, "h", t.h.astype(np.float64)), "'h' is float64"),
        (lambda t: delattr(t, "exposure"), "go together"),
        (lambda t: setattr(t, "n_observations", np.ones(4, I4)), "shape (4,)"),
        (lambda t: setattr(t, "ndiv", (2, 2)), "ndiv"),
    ],
)
def test_invalid_merged(change, message):
    t = merged()
    change(t)
    assert any(message in p for p in problems(t, "merged")), problems(t, "merged")
    with pytest.raises(ValueError, match="not a valid merged table"):
        validate(t, "merged")


def test_unknown_kind():
    with pytest.raises(ValueError, match="unknown kind"):
        validate(merged(), "unmerged")


def test_conform_casts_declared_columns():
    t = merged()
    t.h, t.intensity, t.n_observations = t.h.astype(float), t.intensity.astype(float), t.n_observations.astype(float)
    validate(conform(t, "merged"), "merged")


def test_saveobj_records_kind_and_format_version(tmp_path):
    fn = str(tmp_path / "m.nxs")
    saveobj(merged(), fn, name="hkl_table", kind="merged")
    assert object_kind(fn, "hkl_table") == "merged"
    with h5py.File(fn, "r") as f:
        g = f["/entry/hkl_table"]
        assert g.attrs["format_version"] == 1
        assert g["ndiv"].dtype == np.int32
        assert "mdx2_version" in f.attrs
    t = loadobj(fn, "hkl_table")
    validate(t, "merged")  # round trip keeps the kind's dtypes


def test_saveobj_checks_kind(tmp_path):
    t = merged()
    t.count = np.ones(5, I4)  # the mdx2 < 2.0 name
    with pytest.raises(ValueError, match="unexpected column 'count'"):
        saveobj(t, str(tmp_path / "m.nxs"), name="hkl_table", kind="merged")


def test_no_kind(tmp_path):
    """Without a kind (e.g. a table split by the user, or files from mdx2 < 2.0): no check, no kind recorded."""
    t = merged()
    t.anything = np.zeros(5)
    fn = str(tmp_path / "t.nxs")
    saveobj(t, fn, name="hkl_table")
    assert object_kind(fn, "hkl_table") is None
    with h5py.File(fn, "a") as f:  # as written by mdx2 < 2.0
        del f["/entry/hkl_table"].attrs["format_version"]
    assert object_kind(fn, "hkl_table") is None
    assert loadobj(fn, "hkl_table").anything.shape == (5,)
