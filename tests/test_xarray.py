"""to_xarray (and from_xarray) for the gridded objects and scaling models."""

import matplotlib
import numpy as np
import pytest
import xarray as xr

from mdx2.data import HKLGrid, ImageSeries
from mdx2.geometry import Corrections, GridData, MillerIndex
from mdx2.scaling import AbsorptionModel, DetectorModel, OffsetModel, ScalingModel

matplotlib.use("Agg")

rng = np.random.default_rng(0)


def test_grid_data_one_column():
    axes = (np.arange(3.0), np.arange(4.0), np.arange(5.0))
    data = rng.random((3, 4, 5))
    da = GridData(axes, data, axes_names=["a", "b", "c"]).to_xarray()
    assert isinstance(da, xr.DataArray)
    assert da.dims == ("a", "b", "c")
    np.testing.assert_array_equal(da.values, data)
    np.testing.assert_array_equal(da.coords["b"].values, axes[1])


def test_grid_data_columns():
    axes = (np.arange(3.0), np.arange(4.0))
    data = rng.random((3, 4, 2))
    ds = GridData(axes, data, axes_names=["y", "x"]).to_xarray(names=["p", "q"])
    assert isinstance(ds, xr.Dataset)
    np.testing.assert_array_equal(ds["q"].values, data[..., 1])
    assert list(GridData(axes, data).to_xarray().data_vars) == ["signal0", "signal1"]


def test_miller_index():
    phi, iy, ix = np.arange(2.0), np.arange(3.0), np.arange(4.0)
    h, k, l = (rng.random((2, 3, 4)) for _ in range(3))
    ds = MillerIndex(phi, iy, ix, h, k, l).to_xarray()
    assert ds["k"].dims == ("phi", "iy", "ix")
    np.testing.assert_array_equal(ds["l"].values, l)


def test_corrections():
    iy, ix = np.arange(3.0), np.arange(4.0)
    maps = {k: rng.random((3, 4)) for k in ("solid_angle", "efficiency", "attenuation", "polarization", "d3s", "zeta")}
    ds = Corrections(iy, ix, **maps).to_xarray()
    assert set(ds.data_vars) == set(maps)
    np.testing.assert_array_equal(ds["zeta"].values, maps["zeta"])
    del maps["zeta"]  # files from mdx2 < 2.0
    assert "zeta" not in Corrections(iy, ix, **maps).to_xarray()


def test_hkl_grid():
    data = {"intensity": rng.random((4, 3, 2)), "count": rng.random((4, 3, 2))}
    ds = HKLGrid(data, ndiv=(2, 1, 1), ori=(-1.0, 0.0, 2.0)).to_xarray()
    np.testing.assert_allclose(ds["h"].values, [-1, -0.5, 0, 0.5])
    np.testing.assert_allclose(ds["l"].values, [2, 3])
    np.testing.assert_array_equal(ds["count"].values, data["count"])


def test_image_series_slice():
    data = rng.integers(0, 100, size=(3, 4, 5)).astype(np.int32)
    data[1, 2, 3] = -1  # masked pixel
    ims = ImageSeries(np.arange(3.0), np.arange(4.0), np.arange(5.0), data, np.full(3, 0.1))
    da = ims[1:3, :, :].to_xarray()
    assert da.dims == ("phi", "iy", "ix") and da.dtype == np.float32
    assert np.isnan(da.values[0, 2, 3])
    assert np.nansum(da.values) == data[1:3][data[1:3] >= 0].sum()
    np.testing.assert_array_equal(da.coords["exposure_time"].values, [0.1, 0.1])


@pytest.mark.parametrize(
    "model",
    [
        ScalingModel(np.arange(5.0), rng.random(5)),
        AbsorptionModel(np.arange(3.0), np.arange(4.0) + 10, np.arange(2.0) + 100, rng.random((3, 4, 2))),
        OffsetModel(np.arange(3.0), np.arange(4.0), rng.random((3, 4))),
        DetectorModel(np.arange(3.0), np.arange(4.0) + 10, rng.random((3, 4))),
    ],
    ids=lambda m: type(m).__name__,
)
def test_scaling_models_round_trip_and_plot(model):
    da = model.to_xarray()
    back = type(model).from_xarray(da)
    assert type(back) is type(model)
    np.testing.assert_array_equal(back.u, model.u)
    for name in ("x", "y", "z"):
        if hasattr(model, name):
            np.testing.assert_array_equal(getattr(back, name), getattr(model, name))
    if da.ndim <= 2:
        model.plot()  # was broken (to_xarray without parentheses)
