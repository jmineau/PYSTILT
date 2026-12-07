"""Visualization tests, all rendered against the non-interactive Agg backend."""

from __future__ import annotations

import datetime as dt

import matplotlib
import matplotlib.legend
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from matplotlib.collections import PathCollection, QuadMesh

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # must come after use("Agg")
from runtraj.releases import MultiPointRelease, PointRelease

from stilt.footprint.config import FootprintConfig
from stilt.footprint.grid import Grid
from stilt.visualization import SimulationPlotAccessor, _log10_safe

from .fixtures.footprints import as_footprint

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def close_figures():
    """Close all matplotlib figures after each test to avoid resource leaks."""
    yield
    plt.close("all")


@pytest.fixture
def release():
    return PointRelease(
        time=dt.datetime(2023, 1, 1, 12),
        longitude=-111.85,
        latitude=40.77,
        altitude=5.0,
    )


@pytest.fixture
def multi_release():
    return MultiPointRelease(
        time=dt.datetime(2023, 1, 1, 12),
        longitudes=[-111.85, -111.86, -111.84],
        latitudes=[40.77, 40.78, 40.76],
        altitudes=[5.0, 5.0, 5.0],
    )


@pytest.fixture
def grid():
    return Grid(xmin=-114.0, xmax=-111.0, ymin=39.0, ymax=42.0, xres=1.0, yres=1.0)


@pytest.fixture
def minimal_trajectories(release):
    data = pd.DataFrame(
        {
            "age": [-60.0, -30.0, 0.0],
            "lon": [-111.85, -111.90, -111.95],
            "lat": [40.77, 40.75, 40.73],
            "zagl": [100.0, 200.0, 300.0],
            "flux_sensitivity": [0.1, 0.2, 0.3],
        }
    )
    return data


@pytest.fixture
def minimal_footprint(release, grid):
    times = [dt.datetime(2023, 1, 1, 11), dt.datetime(2023, 1, 1, 12)]
    lons = np.array([-113.5, -112.5, -111.5])
    lats = np.array([39.5, 40.5, 41.5])
    data = xr.DataArray(
        np.random.default_rng(0).random((2, len(lats), len(lons))),
        dims=("time", "lat", "lon"),
        coords={"time": times, "lat": lats, "lon": lons},
    )
    config = FootprintConfig(grid=grid)
    return as_footprint(data, release, config, "")


def _release_marks(ax):
    """Return the artists the release's map draws: its star, or a multipoint release's scatter."""
    return [c for c in ax.collections if c.get_label() in ("Release", "Releases")]


def _legend_labels(ax):
    """Return the labels in *ax*'s legend, in order (empty when it has none)."""
    legend = ax.get_legend()
    return [] if legend is None else [t.get_text() for t in legend.get_texts()]


def _mesh_values(ax):
    """Return the values the footprint's mesh on *ax* shows, flat, with NaN where a cell is blank."""
    [mesh] = [c for c in ax.collections if isinstance(c, QuadMesh)]
    return np.ma.filled(np.ma.asarray(mesh.get_array(), dtype=float), np.nan).ravel()


def _colorbar_labels(ax):
    """Return the labels of the colorbars beside the map *ax*."""
    return [other.get_ylabel() for other in ax.figure.axes if other is not ax]


def _simulation(release, footprint=None, particles=None):
    """Return a stand-in for a simulation with the given release, footprint and particles."""
    from unittest.mock import MagicMock

    sim = MagicMock()
    sim.release = release
    sim.footprint = footprint
    sim.particles = particles
    sim.id = "202301011200_test/hrrr"
    return sim


# ---------------------------------------------------------------------------
# _log10_safe
# ---------------------------------------------------------------------------


def test_log10_safe_positive():
    result = _log10_safe(np.array([1.0, 10.0, 100.0]))
    np.testing.assert_allclose(result, [0.0, 1.0, 2.0])


def test_log10_safe_zero_and_negative_become_nan():
    result = _log10_safe(np.array([0.0, -1.0, 5.0]))
    assert np.isnan(result[0])
    assert np.isnan(result[1])
    assert not np.isnan(result[2])


# ---------------------------------------------------------------------------
# ParticlesPlotAccessor
# ---------------------------------------------------------------------------


def test_trajectories_map_color_by_foot_without_foot_says_how_to_get_one(
    minimal_trajectories,
):
    particles = minimal_trajectories.drop(columns="flux_sensitivity")
    with pytest.raises(ValueError, match="no numeric column 'flux_sensitivity'"):
        particles.stilt.plot.map(color_by="flux_sensitivity")


# ---------------------------------------------------------------------------
# FootprintPlotAccessor
# ---------------------------------------------------------------------------


def test_footprint_map_default(minimal_footprint):
    """By default the map shows log10 of the footprint summed over its layers."""
    ax = minimal_footprint.stilt.plot.map()
    summed = minimal_footprint.sum("time").values.ravel()
    np.testing.assert_allclose(_mesh_values(ax), np.log10(summed))
    assert _colorbar_labels(ax) == ["log₁₀(footprint)"]
    assert ax.get_title() == "Footprint"


def test_footprint_map_no_log(minimal_footprint):
    ax = minimal_footprint.stilt.plot.map(log=False)
    summed = minimal_footprint.sum("time").values.ravel()
    np.testing.assert_allclose(_mesh_values(ax), summed)
    assert _colorbar_labels(ax) == ["footprint"]


def test_footprint_map_specific_time(minimal_footprint):
    at = dt.datetime(2023, 1, 1, 12)
    ax = minimal_footprint.stilt.plot.map(time=at)
    layer = minimal_footprint.sel(time=at).values.ravel()
    np.testing.assert_allclose(_mesh_values(ax), np.log10(layer))
    assert ax.get_title() == "Footprint — 2023-01-01 12:00:00"


def test_footprint_map_show_grid(minimal_footprint):
    ax = minimal_footprint.stilt.plot.map(show_grid=True)
    assert _legend_labels(ax) == ["Domain", "Release"]


def test_footprint_map_met_bounds(minimal_footprint, grid):
    ax = minimal_footprint.stilt.plot.map(met_bounds=grid)
    assert _legend_labels(ax) == ["Met domain", "Release"]


def test_footprint_map_marks_the_release_once(minimal_footprint):
    ax = minimal_footprint.stilt.plot.map()
    assert len(_release_marks(ax)) == 1
    assert _legend_labels(ax) == ["Release"]


def test_footprint_map_show_release_false(minimal_footprint):
    ax = minimal_footprint.stilt.plot.map(show_release=False)
    assert _release_marks(ax) == []
    assert _legend_labels(ax) == []


def test_footprint_map_show_release_false_keeps_the_legend_of_the_outlines(
    minimal_footprint, grid
):
    ax = minimal_footprint.stilt.plot.map(
        show_release=False, show_grid=True, met_bounds=grid
    )
    assert _release_marks(ax) == []
    assert _legend_labels(ax) == ["Domain", "Met domain"]


def test_footprint_facet_returns_fig_axes(minimal_footprint):
    """One panel for each layer, on one figure, with a colorbar of log10."""
    fig, axes = minimal_footprint.stilt.plot.facet()
    assert all(ax.figure is fig for ax in axes.flat)
    panels = [ax for ax in axes.flat if ax.get_visible()]
    assert [ax.get_title() for ax in panels] == ["2023-01-01 11:00", "2023-01-01 12:00"]
    assert _colorbar_axes(fig, axes).get_ylabel() == "log₁₀(footprint)"


def test_footprint_facet_no_log(minimal_footprint):
    fig, axes = minimal_footprint.stilt.plot.facet(log=False)
    assert _colorbar_axes(fig, axes).get_ylabel() == "footprint"


def test_footprint_facet_single_time(release, grid):
    """Facet with one time step — nrows=1, unused panels hidden."""
    times = [dt.datetime(2023, 1, 1, 12)]
    lons = np.array([-113.5, -112.5])
    lats = np.array([39.5, 40.5])
    data = xr.DataArray(
        np.random.default_rng(0).random((1, len(lats), len(lons))),
        dims=("time", "lat", "lon"),
        coords={"time": times, "lat": lats, "lon": lons},
    )
    config = FootprintConfig(grid=grid)
    foot = as_footprint(data, release, config, "")
    fig, axes = foot.stilt.plot.facet(ncols=3)
    assert axes.shape[0] == 1
    assert [ax.get_visible() for ax in axes.flat].count(True) == 1


@pytest.fixture
def projected_footprint(release):
    """A two-step footprint on a 10 km UTM grid (x and y, not lon and lat)."""
    grid = Grid(
        xmin=390000.0,
        xmax=470000.0,
        ymin=4470000.0,
        ymax=4550000.0,
        xres=10000.0,
        yres=10000.0,
        crs="EPSG:32612",
    )
    x, y = grid.axes
    data = xr.DataArray(
        np.random.default_rng(0).random((2, len(y), len(x))),
        dims=("time", "y", "x"),
        coords={
            "time": [dt.datetime(2023, 1, 1, 11), dt.datetime(2023, 1, 1, 12)],
            "y": y,
            "x": x,
        },
    )
    return as_footprint(data, release, FootprintConfig(grid=grid), "")


def test_footprint_map_on_a_projected_grid(projected_footprint):
    ax = projected_footprint.stilt.plot.map(show_grid=True)
    # The domain is drawn in degrees, around Salt Lake City, not at x and y.
    lon, lat = ax.lines[-1].get_data()
    assert -113 < np.min(lon) < np.max(lon) < -111
    assert 40 < np.min(lat) < np.max(lat) < 41.2
    plt.close("all")


def test_footprint_facet_on_a_projected_grid(projected_footprint):
    """The panels are drawn in the grid's own x and y, in meters."""
    fig, axes = projected_footprint.stilt.plot.facet()
    west, east = axes.flat[0].get_xlim()
    south, north = axes.flat[0].get_ylim()
    assert west == pytest.approx(390000.0) and east == pytest.approx(470000.0)
    assert south == pytest.approx(4470000.0) and north == pytest.approx(4550000.0)
    plt.close("all")


@pytest.fixture
def hourly_footprint(release, grid):
    """Thirteen hourly steps from 19:00 to 07:00, so the panels cross midnight."""
    times = pd.date_range("2023-01-01 19:00", periods=13, freq="h")
    lons = np.array([-113.5, -112.5, -111.5])
    lats = np.array([39.5, 40.5, 41.5])
    data = xr.DataArray(
        np.random.default_rng(0).random((len(times), len(lats), len(lons))),
        dims=("time", "lat", "lon"),
        coords={"time": times, "lat": lats, "lon": lons},
    )
    return as_footprint(data, release, FootprintConfig(grid=grid), "")


def _colorbar_axes(fig, axes):
    [cbar_ax] = [ax for ax in fig.axes if ax not in axes.flat]
    return cbar_ax


def test_footprint_facet_titles_each_panel_with_its_clock_time(hourly_footprint):
    fig, axes = hourly_footprint.stilt.plot.facet()
    titles = [ax.get_title() for ax in axes.flat][:13]
    assert titles[0] == "2023-01-01 19:00"
    assert titles[5] == "2023-01-02 00:00"  # xarray titles midnight with no hour
    assert titles[-1] == "2023-01-02 07:00"


def test_footprint_facet_has_no_title_over_the_panels(hourly_footprint):
    fig, _ = hourly_footprint.stilt.plot.facet()
    assert [text.get_text() for text in fig.texts] == []


def test_footprint_facet_is_sized_by_its_panels(hourly_footprint):
    """Each row of panels is 2.2 inches high, whatever the number of panels."""
    fig, _ = hourly_footprint.stilt.plot.facet(ncols=4)  # 13 panels: 4 rows
    assert fig.get_figheight() == pytest.approx(4 * 2.2)


def test_footprint_facet_figsize_wins(hourly_footprint):
    fig, _ = hourly_footprint.stilt.plot.facet(figsize=(6, 5))
    assert tuple(fig.get_size_inches()) == (6, 5)


def test_footprint_facet_colorbar_is_slim(hourly_footprint):
    """The colorbar was as tall as the figure and 0.7 inch wide for thirteen panels."""
    fig, axes = hourly_footprint.stilt.plot.facet()
    fig.canvas.draw()  # the colorbar's aspect is applied when it is drawn
    box = _colorbar_axes(fig, axes).get_position()
    assert box.width * fig.get_figwidth() < 0.4
    assert box.height < 0.7


def test_footprint_facet_merges_cbar_kwargs(hourly_footprint):
    fig, axes = hourly_footprint.stilt.plot.facet(cbar_kwargs={"label": "ppm"})
    assert _colorbar_axes(fig, axes).get_ylabel() == "ppm"


# ---------------------------------------------------------------------------
# SimulationPlotAccessor
# ---------------------------------------------------------------------------


def test_simulation_map_no_data(release):
    """Simulation with no footprint, no trajectories — falls back to release extent."""
    ax = SimulationPlotAccessor(_simulation(release)).map()
    west, east = ax.get_xlim()
    south, north = ax.get_ylim()
    assert west < release.longitude < east and south < release.latitude < north
    assert _colorbar_labels(ax) == []
    assert len(_release_marks(ax)) == 1


def test_simulation_map_with_trajectories(release, minimal_trajectories):
    sim = _simulation(release, particles=minimal_trajectories)
    ax = SimulationPlotAccessor(sim).map()
    [points] = [
        c
        for c in ax.collections
        if isinstance(c, PathCollection) and c not in _release_marks(ax)
    ]
    assert len(points.get_offsets()) == len(minimal_trajectories)
    assert len(_colorbar_labels(ax)) == 1


def test_simulation_map_with_footprint(release, minimal_footprint):
    ax = SimulationPlotAccessor(_simulation(release, minimal_footprint)).map()
    summed = minimal_footprint.sum("time").values.ravel()
    np.testing.assert_allclose(_mesh_values(ax), np.log10(summed))
    assert _colorbar_labels(ax) == ["log₁₀(footprint)"]


def test_simulation_map_draws_the_tiler_under_a_new_map(release):
    pytest.importorskip("cartopy")

    class Tiler:
        def image_for_domain(self, domain, zoom):
            raise AssertionError("the map is not drawn in this test")

    tiler = Tiler()

    ax = SimulationPlotAccessor(_simulation(release)).map(tiler=tiler, tiler_zoom=5)

    assert ax.img_factories == [[tiler, (5,), {}]]  # cartopy draws it with the map


def test_simulation_map_met_bounds(release, grid):
    ax = SimulationPlotAccessor(_simulation(release)).map(met_bounds=grid)
    assert _legend_labels(ax) == ["Release", "Met domain"]


def test_simulation_map_show_traj_false(release, minimal_trajectories):
    sim = _simulation(release, particles=minimal_trajectories)
    ax = SimulationPlotAccessor(sim).map(show_particles=False)
    scatters = [c for c in ax.collections if isinstance(c, PathCollection)]
    assert scatters == _release_marks(ax)
    assert _colorbar_labels(ax) == []


def test_simulation_map_colorbar_labels_do_not_overlap(
    release, minimal_footprint, minimal_trajectories
):
    """The particles' colorbar label was drawn over the footprint's colorbar."""
    pytest.importorskip("cartopy")
    from cartopy.mpl.feature_artist import FeatureArtist

    sim = _simulation(release, minimal_footprint, minimal_trajectories)
    ax = SimulationPlotAccessor(sim).map()

    fig = ax.figure
    for artist in ax.get_children():  # drawing the coastlines would download them
        if isinstance(artist, FeatureArtist):
            artist.set_visible(False)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bars = [other for other in fig.axes if other is not ax]
    assert len(bars) == 2
    for bar, other in (bars, bars[::-1]):
        label = bar.yaxis.label.get_window_extent(renderer)
        assert not label.overlaps(other.get_window_extent(renderer))


def test_simulation_map_show_release_false(release):
    ax = SimulationPlotAccessor(_simulation(release)).map(show_release=False)
    assert _release_marks(ax) == []


def test_simulation_map_marks_the_release_once(
    release, minimal_footprint, minimal_trajectories
):
    """The footprint's map and the simulation's both mark the release; only one may."""
    sim = _simulation(release, minimal_footprint, minimal_trajectories)
    ax = SimulationPlotAccessor(sim).map()
    assert len(_release_marks(ax)) == 1
    assert _legend_labels(ax) == ["Domain", "Release"]


def test_simulation_map_show_release_false_leaves_the_release_off(
    release, minimal_footprint, minimal_trajectories
):
    sim = _simulation(release, minimal_footprint, minimal_trajectories)
    ax = SimulationPlotAccessor(sim).map(show_release=False)
    assert _release_marks(ax) == []
    assert _legend_labels(ax) == ["Domain"]


def test_simulation_map_without_a_footprint_marks_the_release_once(
    release, minimal_trajectories
):
    sim = _simulation(release, particles=minimal_trajectories)
    ax = SimulationPlotAccessor(sim).map()
    assert len(_release_marks(ax)) == 1
    assert _legend_labels(ax) == ["Release"]


def test_simulation_map_multipoint_release_has_one_height_colorbar(multi_release, grid):
    times = [dt.datetime(2023, 1, 1, 12)]
    data = xr.DataArray(
        np.ones((1, 2, 2)),
        dims=("time", "lat", "lon"),
        coords={"time": times, "lat": [39.5, 40.5], "lon": [-113.5, -112.5]},
    )
    foot = as_footprint(data, multi_release, FootprintConfig(grid=grid), "")
    ax = SimulationPlotAccessor(_simulation(multi_release, foot)).map()
    label = f"Height {multi_release.altitude_ref.upper()} (m)"
    assert [a.get_ylabel() for a in ax.figure.axes].count(label) == 1
    assert len(_release_marks(ax)) == 1


# ---------------------------------------------------------------------------
# Maps across 180 degrees
# ---------------------------------------------------------------------------


@pytest.fixture
def dateline_footprint():
    """A footprint on a grid from 170 to 190 degrees east, written with the grid's own longitudes."""
    release = PointRelease(
        time=dt.datetime(2023, 1, 1, 12), longitude=-179.5, latitude=45.0, altitude=5.0
    )
    grid = Grid(xmin=170.0, xmax=190.0, ymin=40.0, ymax=50.0, xres=1.0, yres=1.0)
    lons = np.arange(170.5, 190.0, 1.0)
    lats = np.arange(40.5, 50.0, 1.0)
    data = xr.DataArray(
        np.random.default_rng(0).random((1, len(lats), len(lons))),
        dims=("time", "lat", "lon"),
        coords={"time": [dt.datetime(2023, 1, 1, 12)], "lat": lats, "lon": lons},
    )
    return as_footprint(data, release, FootprintConfig(grid=grid), "")


def _width_of_map(ax):
    """Return the width in degrees of the longitudes a map shows, in its own coordinates (cartopy widens it to fill the axes)."""
    west, east = ax.get_xlim()
    return east - west


def test_footprint_map_across_180_shows_only_the_grid(dateline_footprint):
    pytest.importorskip("cartopy")
    import cartopy.crs as ccrs

    ax = dateline_footprint.stilt.plot.map(show_grid=True)

    assert isinstance(ax.projection, ccrs.PlateCarree)
    assert ax.projection.proj4_params["pm"] == pytest.approx(180.0)
    assert 19.0 <= _width_of_map(ax) < 25.0  # the grid, not the globe's 360


def test_footprint_map_across_180_without_cartopy_shows_only_the_grid(
    dateline_footprint, monkeypatch
):
    monkeypatch.setitem(__import__("sys").modules, "cartopy", None)
    monkeypatch.setitem(__import__("sys").modules, "cartopy.crs", None)

    ax = dateline_footprint.stilt.plot.map()

    assert ax.get_xlim() == pytest.approx((170.45, 189.55))


def test_footprint_map_keeps_the_prime_meridian_center_elsewhere(minimal_footprint):
    pytest.importorskip("cartopy")

    ax = minimal_footprint.stilt.plot.map()

    assert ax.projection.proj4_params["pm"] == 0
    assert _width_of_map(ax) < 10.0


def test_release_map_across_180_fits_the_domain(dateline_footprint):
    pytest.importorskip("cartopy")
    release = dateline_footprint.stilt.release

    ax = release.plot.map(domain=dateline_footprint.stilt.grid)

    assert ax.projection.proj4_params["pm"] == pytest.approx(180.0)
    assert 20.0 <= _width_of_map(ax) < 25.0
    # the release at -179.5 is drawn 0.5 degrees past 180: inside the map
    (star,) = [c for c in ax.collections if c.get_label() == "Release"]
    assert star.get_transform() is not ax.transData


def test_simulation_map_across_180_fits_the_footprint(dateline_footprint):
    pytest.importorskip("cartopy")
    particles = pd.DataFrame(
        {
            "age": [-60.0, -30.0, 0.0],
            "lon": [-179.9, 179.9, 175.0],
            "lat": [45.0, 45.1, 45.2],
            "zagl": [10.0, 20.0, 30.0],
            "flux_sensitivity": [0.1, 0.2, 0.3],
        }
    )
    sim = _simulation(dateline_footprint.stilt.release, dateline_footprint, particles)

    ax = SimulationPlotAccessor(sim).map()

    assert ax.projection.proj4_params["pm"] == pytest.approx(180.0)
    assert 20.0 <= _width_of_map(ax) < 25.0
