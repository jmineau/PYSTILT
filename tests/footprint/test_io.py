"""Tests for footprint files: NetCDF and the geometry a footprint records."""

import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from runtraj.releases import PointRelease
from runtraj.transforms import AveragingKernel

from stilt.footprint import read_footprint
from stilt.footprint.config import FootprintConfig
from stilt.footprint.grid import Grid

from ..fixtures.footprints import as_footprint, geometry_footprint, make_footprint


def test_netcdf_roundtrip_preserves_name(tmp_path):
    foot = make_footprint(n_times=1)
    sim_dir = tmp_path / "202301011200_-111.85_40.77_5"
    sim_dir.mkdir()
    path = sim_dir / "202301011200_-111.85_40.77_5_slv_foot.nc"
    foot.stilt.to_netcdf(path)

    loaded = read_footprint(path)
    assert loaded.stilt.name == "slv"
    assert loaded.stilt.grid.xres == pytest.approx(0.1)


def test_from_netcdf_with_chunks_reads_lazily(tmp_path):
    foot = make_footprint(n_times=1)
    path = tmp_path / "chunked_foot.nc"
    foot.stilt.to_netcdf(path)

    loaded = read_footprint(path, chunks={"time": 1})

    assert loaded.stilt.name == "slv"
    assert loaded.chunks is not None


def test_netcdf_writes_cf_grid_mapping_and_coordinates(tmp_path):
    foot = make_footprint(n_times=1)
    path = tmp_path / "cf_foot.nc"

    foot.stilt.to_netcdf(path)

    ds = xr.open_dataset(path)
    try:
        assert ds.attrs["Conventions"] == "CF-1.8"
        assert "crs" in ds
        assert ds["crs"].attrs["grid_mapping_name"] == "latitude_longitude"
        assert ds["foot"].attrs["grid_mapping"] == "crs"
        assert ds["lon"].attrs["standard_name"] == "longitude"
        assert ds["lon"].attrs["units"] == "degrees_east"
        assert ds["lat"].attrs["standard_name"] == "latitude"
        assert ds["lat"].attrs["units"] == "degrees_north"
        assert ds["time"].attrs["standard_name"] == "time"
        assert "stilt_release" in ds["foot"].attrs
        assert "stilt_footprint" in ds["foot"].attrs
        assert ds["release"].item() == "202301011200_-111.85_40.77_5"
        assert "release_time" not in ds.coords
        assert "release_longitude" not in ds.coords
        assert "release_latitude" not in ds.coords
        assert "release_altitude" not in ds.coords
    finally:
        ds.close()


def test_netcdf_roundtrip_prefers_stored_name_attr(tmp_path):
    foot = make_footprint(n_times=1)
    sim_dir = tmp_path / "202301011200_-111.85_40.77_5"
    sim_dir.mkdir()
    original = sim_dir / "202301011200_-111.85_40.77_5_slv_foot.nc"
    renamed = sim_dir / "202301011200_-111.85_40.77_5_wrong_foot.nc"
    foot.stilt.to_netcdf(original)

    ds = xr.open_dataset(original)
    ds.load()
    ds.close()
    ds["foot"].attrs["stilt_name"] = "stored"
    ds.to_netcdf(renamed)

    loaded = read_footprint(renamed)
    assert loaded.stilt.name == "stored"


def test_netcdf_roundtrip_preserves_transforms(tmp_path):
    foot = make_footprint(n_times=1)
    kernel = AveragingKernel(
        levels=[0.0, 1000.0], values=[0.1, 0.9], coordinate="release_height"
    )
    config = FootprintConfig(grid=foot.stilt.grid, transforms=[kernel])
    foot = as_footprint(foot, foot.stilt.release, config, "slv")
    sim_dir = tmp_path / "202301011200_-111.85_40.77_5"
    sim_dir.mkdir()
    path = sim_dir / "202301011200_-111.85_40.77_5_slv_foot.nc"
    foot.stilt.to_netcdf(path)

    loaded = read_footprint(path)

    assert len(loaded.stilt.config.transforms) == 1
    transform = loaded.stilt.config.transforms[0]
    assert isinstance(transform, AveragingKernel)
    assert transform == kernel


def test_netcdf_with_unimportable_transform_still_loads(tmp_path):
    # A footprint written where a user transform class was importable must
    # still open on a machine without that package; the transform is kept as
    # its settings mapping.
    foot = make_footprint(n_times=1)
    config = FootprintConfig(
        grid=foot.stilt.grid,
        transforms=[AveragingKernel(levels=[0.0, 1000.0], values=[0.1, 0.9])],
    )
    foot = as_footprint(foot, foot.stilt.release, config, "slv")
    sim_dir = tmp_path / "202301011200_-111.85_40.77_5"
    sim_dir.mkdir()
    original = sim_dir / "202301011200_-111.85_40.77_5_slv_foot.nc"
    patched = sim_dir / "202301011200_-111.85_40.77_5_user_foot.nc"
    foot.stilt.to_netcdf(original)

    missing_kind = "no_such_pkg_for_stilt_tests.transforms.MyKernel"
    ds = xr.open_dataset(original)
    ds.load()
    ds.close()
    settings = json.loads(ds["foot"].attrs["stilt_footprint"])
    settings["transforms"] = [
        {"class": missing_kind, "levels": [0.0, 1000.0], "values": [0.1, 0.9]}
    ]
    ds["foot"].attrs["stilt_footprint"] = json.dumps(settings)
    ds.to_netcdf(patched)

    recorded = {"class": missing_kind, "levels": [0.0, 1000.0], "values": [0.1, 0.9]}
    loaded = read_footprint(patched)
    with pytest.warns(UserWarning, match="is not installed here"):
        assert loaded.stilt.config.transforms == [recorded]

    # The mapping survives another write/read unchanged. The accessor read the
    # settings once above, so writing does not warn again.
    rewritten = sim_dir / "202301011200_-111.85_40.77_5_again_foot.nc"
    loaded.stilt.to_netcdf(rewritten)
    again = read_footprint(rewritten)
    with pytest.warns(UserWarning):
        assert again.stilt.config.transforms == [recorded]


def test_netcdf_roundtrip_no_name(tmp_path):
    """Footprint with no name (unnamed) roundtrips as empty string."""
    foot = make_footprint(n_times=1)
    foot.attrs["stilt_name"] = ""
    sim_dir = tmp_path / "202301011200_-111.85_40.77_5"
    sim_dir.mkdir()
    path = sim_dir / "202301011200_-111.85_40.77_5_foot.nc"
    foot.stilt.to_netcdf(path)
    loaded = read_footprint(path)
    assert loaded.stilt.name == ""


def test_netcdf_roundtrip_with_timezone_aware_time(tmp_path):
    release_time = pd.Timestamp("2023-01-01 12:00:00+00:00")
    release = PointRelease(
        time=release_time,
        longitude=-111.85,
        latitude=40.77,
        altitude=5.0,
    )
    config = FootprintConfig(
        grid=Grid(xmin=-114.0, xmax=-113.8, ymin=39.0, ymax=39.2, xres=0.1, yres=0.1)
    )
    data = xr.DataArray(
        np.ones((1, 2, 2)),
        dims=["time", "lat", "lon"],
        coords={
            "time": [release_time],
            "lat": np.array([39.05, 39.15]),
            "lon": np.array([-113.95, -113.85]),
        },
        attrs={"units": "ppm (umol-1 m2 s)"},
    )
    foot = as_footprint(data, release, config, "slv")

    path = tmp_path / "timezone_aware_foot.nc"
    foot.stilt.to_netcdf(path)

    loaded = read_footprint(path)
    assert tuple(loaded.dims) == ("time", "lat", "lon")
    assert loaded.shape == (1, 2, 2)
    assert float(loaded.sum()) == pytest.approx(4.0)
    # Time coord and release.time must come back as naive UTC.
    assert loaded.stilt.release.time.tzinfo is None
    loaded_time = pd.Timestamp(loaded.time.values[0])
    assert loaded_time.tzinfo is None
    assert loaded_time == pd.Timestamp("2023-01-01 12:00:00")


# ---------------------------------------------------------------------------
# Geometry hash: recorded with geometry-derived footprints

# ---------------------------------------------------------------------------


def test_a_footprint_records_its_geometry_and_hash():
    foot, fc, mesh = geometry_footprint()
    assert foot.stilt.config == fc
    assert foot.stilt.geometry_hash == mesh.hash
    assert make_footprint().stilt.geometry_hash is None


def test_netcdf_roundtrip_keeps_geometry_and_hash(tmp_path):
    foot, fc, mesh = geometry_footprint()
    path = foot.stilt.to_netcdf(tmp_path / "geo_foot.nc")
    loaded = read_footprint(path)
    assert loaded.stilt.config.geometry == fc.geometry
    assert loaded.stilt.geometry_hash == mesh.hash
    # a grid-only footprint carries no geometry attrs at all
    plain = make_footprint().stilt.to_netcdf(tmp_path / "plain_foot.nc")
    with xr.open_dataset(plain) as ds:
        settings = json.loads(ds["foot"].attrs["stilt_footprint"])
    assert settings["geometry"] is None and settings["geometry_hash"] is None
    assert read_footprint(plain).stilt.geometry_hash is None


# ---------------------------------------------------------------------------
# Threads
# ---------------------------------------------------------------------------


def test_threads_default_to_the_cpus_this_process_may_use_at_most_eight(monkeypatch):
    """In a Slurm job the process may use fewer CPUs than the node has (#190)."""
    import os

    from stilt.footprint import io

    monkeypatch.setattr(os, "cpu_count", lambda: 112)
    monkeypatch.setattr(
        os, "sched_getaffinity", lambda pid: set(range(4)), raising=False
    )
    assert io._threads(None) == 4
    monkeypatch.setattr(
        os, "sched_getaffinity", lambda pid: set(range(16)), raising=False
    )
    assert io._threads(None) == io.MAX_THREADS == 8
    assert io._threads(32) == 32  # an explicit count is kept


def test_threads_read_minus_one_as_the_default_and_refuse_zero(monkeypatch):
    """As lair and uataq read workers: -1 is every usable CPU, 0 is an error (#665)."""
    import os

    from stilt.footprint import io

    monkeypatch.setattr(
        os, "sched_getaffinity", lambda pid: set(range(4)), raising=False
    )
    assert io._threads(-1) == io._threads(None) == 4
    for bad in (0, -2):
        with pytest.raises(ValueError, match="workers must be >= 1 or -1"):
            io._threads(bad)


def test_threads_count_the_machine_where_affinity_is_unknown(monkeypatch):
    import os

    from stilt.footprint import io

    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 2)
    assert io._threads(None) == 2


def test_write_footprint_refuses_a_grid_wider_than_int16(tmp_path):
    """A stored footprint keeps x and y as int16, so a wider grid is refused (#295)."""
    from stilt.footprint import calc_footprint, write_footprint

    release = PointRelease(
        time="2023-07-01 12:00", longitude=-110.25, latitude=40.0005, altitude=5
    )
    particles = pd.DataFrame(
        {
            "particle": [1.0],
            "age": [-60.0],
            "lon": [-110.25],
            "lat": [40.0005],
            "zagl": 5.0,
            "flux_sensitivity": [1.0],
        }
    )
    grid = Grid(xmin=-114, xmax=-110, ymin=40.0, ymax=40.002, xres=0.0001, yres=0.001)
    foot = calc_footprint(particles, release, grid, smooth_factor=0)

    with pytest.raises(ValueError, match="at most 32767"):
        write_footprint(tmp_path / "f.parquet", foot)
    assert not (tmp_path / "f.parquet").exists()


def _two_particle_rows(age: float) -> pd.DataFrame:
    """One particle on the grid at the release's first minute and at *age* minutes."""
    return pd.DataFrame(
        {
            "particle": [1.0, 1.0],
            "age": [-60.0, 60 * age],
            "lon": [-111.85, -111.85],
            "lat": [40.77, 40.77],
            "zagl": 5.0,
            "flux_sensitivity": [1.0, 1.0],
        }
    )


def test_a_stored_footprint_reads_back_with_its_layer_times(tmp_path):
    from stilt.footprint import calc_footprint, write_footprint

    release = PointRelease(
        time="2023-07-01 12:30", longitude=-111.85, latitude=40.77, altitude=5
    )
    grid = Grid(xmin=-112, xmax=-111.5, ymin=40.5, ymax=41, xres=0.1, yres=0.1)
    foot = calc_footprint(
        _two_particle_rows(-50.0), release, grid, smooth_factor=0, tres="15min"
    )
    # Layers -1 (12:15) and -4 (11:30): the ages -1 and -50.
    assert list(foot.time.values) == list(
        pd.DatetimeIndex(["2023-07-01 11:30", "2023-07-01 12:15"]).values
    )

    back = read_footprint(write_footprint(tmp_path / "f.parquet", foot))
    np.testing.assert_array_equal(back.time.values, foot.time.values)
    np.testing.assert_allclose(back.values, foot.values, rtol=1e-6)
    assert back.stilt.config.tres == "15min"


def test_write_footprint_refuses_more_layers_than_int16(tmp_path):
    """The stored layer is an int16, so one more than 32767 layers back is refused."""
    from stilt.footprint import calc_footprint, write_footprint

    release = PointRelease(
        time="2023-07-01 12:00", longitude=-111.85, latitude=40.77, altitude=5
    )
    grid = Grid(xmin=-112, xmax=-111.5, ymin=40.5, ymax=41, xres=0.1, yres=0.1)
    foot = calc_footprint(
        _two_particle_rows(-40000.0), release, grid, smooth_factor=0, tres="1min"
    )

    with pytest.raises(ValueError, match="Use longer layers"):
        write_footprint(tmp_path / "f.parquet", foot)
    assert not (tmp_path / "f.parquet").exists()


def test_write_footprint_refuses_layers_not_whole_layers_from_the_release(tmp_path):
    """A 15-minute footprint stamped 5 minutes off its layers is refused, not rounded."""
    from stilt.footprint import calc_footprint, write_footprint

    release = PointRelease(
        time="2023-07-01 12:00", longitude=-111.85, latitude=40.77, altitude=5
    )
    grid = Grid(xmin=-112, xmax=-111.5, ymin=40.5, ymax=41, xres=0.1, yres=0.1)
    foot = calc_footprint(
        _two_particle_rows(-50.0), release, grid, smooth_factor=0, tres="15min"
    )
    shifted = foot.assign_coords(time=foot.time + np.timedelta64(5, "m"))

    with pytest.raises(ValueError, match="not whole layers of 15min"):
        write_footprint(tmp_path / "f.parquet", shifted)
    assert not (tmp_path / "f.parquet").exists()


def test_layer_rows_finds_each_cell_among_layers_in_any_order():
    from stilt.footprint.io import _layer_rows

    rows = _layer_rows(np.array([-1, -4, -1]), [-1, -4], "f.parquet")
    np.testing.assert_array_equal(rows, [0, 1, 0])
    with pytest.raises(ValueError, match="outside the layers"):
        _layer_rows(np.array([-2]), [-1, -4], "f.parquet")
    with pytest.raises(ValueError, match="outside the layers"):
        _layer_rows(np.array([1]), [], "f.parquet")
