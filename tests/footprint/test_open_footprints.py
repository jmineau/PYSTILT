"""Tests for stilt.footprint.open_footprints: stored footprints as one dataset."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from runtraj.config import ProjectConfig
from runtraj.output import Output

from stilt import Project
from stilt.footprint import calc_footprint, jacobian, open_footprints, read_footprint
from stilt.footprint.config import FootprintConfig
from stilt.footprint.grid import Grid
from stilt.footprint.io import store_empty_footprint, store_footprint

from ..fixtures.factories import blocks, make_met_config
from ..fixtures.output import (
    FEET,
    GRID,
    QUARTERS,
    as_written_with_hours,
    fake_footprint,
    fake_particles,
    output_variant,
    release_at,
    six_hour_bins,
)


def test_open_footprints_stacks_releases_on_the_hour(tmp_path):
    out = Output(tmp_path / "output")
    early, late, empty = release_at(hour=6), release_at(hour=18), release_at(hour=23)
    hours = {early.id: [-3, -1], late.id: [-2, -1, 0]}
    feet = {
        r.id: fake_footprint(r, hours=hours[r.id], seed=k)
        for k, r in enumerate((early, late))
    }
    for foot in feet.values():
        store_footprint(out, FEET, foot)
    store_empty_footprint(out, FEET, empty)
    paths = [out.path("footprint", FEET, r.id) for r in (late, empty, early)]

    ds = open_footprints(paths)

    assert list(ds.release.values) == [late.id, early.id]
    assert ds.attrs["empty"] == [empty.id]
    assert ds.attrs["stilt_name"] == "hrrr"
    assert ds.foot.dims == ("release", "hour", "lat", "lon")
    assert list(ds.hour.values) == [-3, -2, -1, 0]
    assert ds.foot.dtype == np.float32
    assert ds.foot.chunks is not None
    for rid, foot in feet.items():
        one = ds.sel(release=rid, hour=hours[rid])
        np.testing.assert_array_equal(one.time.values, foot.time.values)
        np.testing.assert_allclose(one.foot.values, foot.values, rtol=1e-6)
    # Hours a release has no layer for are zero, and still have a time.
    assert float(ds.foot.sel(release=early.id, hour=-2).sum()) == 0
    assert ds.time.sel(release=early.id, hour=0).values == np.datetime64(early.time)


def test_a_footprint_stored_with_hours_reads_as_layers(tmp_path):
    """Files from before the rename (``hour``, ``stilt:hours``) read like new ones."""
    import pyarrow.parquet as pq

    out = Output(tmp_path / "output")
    release = release_at()
    foot = fake_footprint(release, hours=(-3, -1))
    store_footprint(out, FEET, foot)
    path = out.path("footprint", FEET, release.id)
    new = pq.read_table(path)
    assert "layer" in new.column_names and b"stilt:layers" in new.schema.metadata
    assert "hour" not in new.column_names and b"stilt:hours" not in new.schema.metadata
    now = read_footprint(path)
    opened = open_footprints([path])
    bins = six_hour_bins()
    expected = jacobian(
        out.read("footprint", FEET, release.id),
        FEET.stages["footprint"],
        GRID,
        bins,
        [release.id],
    )

    as_written_with_hours(path)
    old = pq.read_table(path)
    assert "hour" in old.column_names and b"stilt:hours" in old.schema.metadata

    xr.testing.assert_identical(read_footprint(path), now)
    xr.testing.assert_identical(open_footprints([path]), opened)
    H = jacobian(
        out.read("footprint", FEET, release.id),
        FEET.stages["footprint"],
        GRID,
        bins,
        [release.id],
    )
    np.testing.assert_array_equal(H.data.toarray(), expected.data.toarray())


def test_open_footprints_times_fifteen_minute_layers(tmp_path):
    out = Output(tmp_path / "output")
    release = release_at(hour=12)
    foot = fake_footprint(release, hours=(-3, -1), tres="15min")
    store_footprint(out, QUARTERS, foot)

    ds = open_footprints([out.path("footprint", QUARTERS, release.id)])

    assert ds.foot.dims == ("release", "minute", "lat", "lon")
    assert list(ds.minute.values) == [-45, -30, -15]
    np.testing.assert_array_equal(
        ds.time.sel(release=release.id).values,
        pd.DatetimeIndex(["2024-07-15 11:15", "2024-07-15 11:30", "2024-07-15 11:45"]),
    )
    one = ds.sel(release=release.id, minute=[-45, -15])
    np.testing.assert_allclose(one.foot.values, foot.values, rtol=1e-6)


#: FEET with 1-day and 6-hour footprint layers.
DAYS = output_variant(footprint=FootprintConfig(grid=GRID, tres="1D"))
SIX_HOURS = output_variant(footprint=FootprintConfig(grid=GRID, tres="6h"))


@pytest.mark.parametrize(
    ("variant", "tres", "dim", "values", "first"),
    [
        (DAYS, "1D", "day", [-2, -1], "2024-07-13 12:00"),
        (SIX_HOURS, "6h", "hour", [-12, -6], "2024-07-15 00:00"),
    ],
)
def test_open_footprints_counts_layers_in_the_unit_of_tres(
    tmp_path, variant, tres, dim, values, first
):
    out = Output(tmp_path / "output")
    release = release_at(hour=12)
    store_footprint(out, variant, fake_footprint(release, hours=(-2, -1), tres=tres))

    ds = open_footprints([out.path("footprint", variant, release.id)])

    assert ds.foot.dims == ("release", dim, "lat", "lon")
    assert list(ds[dim].values) == values
    assert ds.time.sel(release=release.id).values[0] == np.datetime64(first)


def test_open_footprints_reads_in_blocks_by_date_folder(tmp_path):
    out = Output(tmp_path / "output")
    releases = [
        release_at(6, day=15),
        release_at(12, day=15),
        release_at(6, day=16),
    ]
    for k, r in enumerate(releases):
        store_footprint(out, FEET, fake_footprint(r, seed=k))
    ds = open_footprints(out.path("footprint", FEET, r.id) for r in releases)
    assert ds.foot.chunks[0] == (2, 1)
    assert float(ds.foot.sum()) > 0


def test_open_footprints_refuses_mixed_settings(tmp_path):
    out = Output(tmp_path / "output")
    other = output_variant("fine", FootprintConfig(grid=GRID, smooth_factor=0.5))
    r = release_at()
    store_footprint(out, FEET, fake_footprint(r))
    store_footprint(out, other, fake_footprint(r, name="fine"))
    paths = [out.path("footprint", v, r.id) for v in (FEET, other)]
    with pytest.raises(ValueError, match="different settings"):
        open_footprints(paths)
    with pytest.raises(ValueError, match="No footprint files"):
        open_footprints([])


def test_a_footprint_on_a_projected_grid_reads_back_as_stored(tmp_path):
    """A UTM footprint keeps its values, its x and y axes and its crs through the file and the three readers."""
    from pyproj import CRS

    grid = Grid(
        xmin=426_000,
        xmax=430_000,
        ymin=4_512_000,
        ymax=4_516_000,
        xres=500,
        yres=500,
        crs="EPSG:32612",
    )
    release = release_at()
    config = ProjectConfig(
        **blocks(
            mets={"hrrr": make_met_config(tmp_path / "met")},
            variants={"hrrr": {}},
            grid=grid,
        )
    )
    project = Project.init(tmp_path / "project", config=config, releases=[release])
    sim = project.simulation(release.id, "hrrr")
    particles = fake_particles(release)
    # fake_particles spreads 0.1 degrees; the grid covers the middle 0.04
    particles["lon"] = -111.85 + (particles["lon"] + 111.85) / 20
    particles["lat"] = 40.77 + (particles["lat"] - 40.77) / 20
    foot = calc_footprint(particles, release, grid)
    assert foot.dims == ("time", "y", "x") and float(foot.sum()) > 0
    store_footprint(sim.output, sim.variant, foot)
    path = sim.path("footprint")

    x, y = grid.axes
    read = read_footprint(path)
    opened = open_footprints([path])
    from_project = project.footprints(project.simulations)
    assert read.dims == ("time", "y", "x")
    np.testing.assert_allclose(read.values, foot.values, rtol=1e-6)
    for ds in (opened, from_project):
        assert ds.foot.dims == ("release", "hour", "y", "x")
        np.testing.assert_allclose(ds.foot.values[0], foot.values, rtol=1e-6)
    for found in (read, opened, from_project):
        np.testing.assert_array_equal(found["x"].values, x)
        np.testing.assert_array_equal(found["y"].values, y)
    for ds in (opened, from_project):
        assert CRS.from_wkt(ds["crs"].attrs["crs_wkt"]) == CRS.from_user_input(grid.crs)
        assert ds["x"].attrs["units"] == ds["y"].attrs["units"] == "m"
