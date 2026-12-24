"""Tests for stilt.observations: slant geometry, overpass grouping, selection, jitter."""

import math

import numpy as np
import pandas as pd
import pytest
from arlmet.vertical import R_D, G
from runtraj.releases import ColumnRelease, MultiPointRelease, Release
from shapely.geometry import Point, Polygon

from stilt.observations import (
    group_by_overpass,
    jitter_points,
    pressure_altitudes,
    select_observations_spatial,
    slant_points,
)

METRES_PER_DEG_LAT = math.radians(1.0) * 6_371_000.0


# -- slant_points ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("azimuth", "d_east", "d_north"),
    [(0.0, 0.0, 1.0), (90.0, 1.0, 0.0), (180.0, 0.0, -1.0), (270.0, -1.0, 0.0)],
)
def test_slant_points_azimuth_is_clockwise_from_north(azimuth, d_east, d_north):
    """Higher points lie in the azimuth direction: the ground-to-sun/satellite bearing."""
    zenith = 60.0
    dz = 1000.0

    points = slant_points(
        -111.9, 40.7, [1300.0, 1300.0 + dz], zenith=zenith, azimuth=azimuth
    )

    horizontal = dz * math.tan(math.radians(zenith))  # 1732 m
    metres_per_deg_lon = METRES_PER_DEG_LAT * math.cos(math.radians(40.7))
    (lon0, lat0, alt0), (lon1, lat1, alt1) = points
    assert (lon0, lat0, alt0) == (-111.9, 40.7, 1300.0)
    assert alt1 == 1300.0 + dz
    assert lat1 - lat0 == pytest.approx(
        d_north * horizontal / METRES_PER_DEG_LAT, abs=1e-9
    )
    assert lon1 - lon0 == pytest.approx(
        d_east * horizontal / metres_per_deg_lon, abs=1e-9
    )


def test_slant_points_zenith_zero_is_vertical():
    points = slant_points(
        -111.9, 40.7, np.linspace(0, 3000, 4), zenith=0.0, azimuth=135.0
    )

    assert [(lon, lat) for lon, lat, _ in points] == [(-111.9, 40.7)] * 4
    assert [alt for _, _, alt in points] == [0.0, 1000.0, 2000.0, 3000.0]


def test_slant_points_anchor_below_and_above():
    """Points below the anchor are displaced away from the azimuth, points above toward it."""
    points = slant_points(
        -111.9, 40.7, [500.0, 1000.0, 1500.0], zenith=45.0, azimuth=0.0, anchor=1000.0
    )

    (_, lat_lo, _), (lon_mid, lat_mid, _), (_, lat_hi, _) = points
    assert (lon_mid, lat_mid) == (-111.9, 40.7)
    assert lat_lo - lat_mid == pytest.approx(-500.0 / METRES_PER_DEG_LAT)
    assert lat_hi - lat_mid == pytest.approx(500.0 / METRES_PER_DEG_LAT)


def test_slant_points_accepts_numpy_and_returns_floats():
    points = slant_points(
        -111.9, 40.7, np.array([0.0, 100.0]), zenith=10.0, azimuth=45.0
    )

    assert len(points) == 2
    assert all(isinstance(v, float) for point in points for v in point)


def test_slant_points_rejects_empty_and_bad_zenith():
    with pytest.raises(ValueError, match="at least one altitude"):
        slant_points(-111.9, 40.7, [], zenith=10.0, azimuth=0.0)
    with pytest.raises(ValueError, match="zenith"):
        slant_points(-111.9, 40.7, [0.0, 1.0], zenith=90.0, azimuth=0.0)


def test_slant_points_make_a_multipoint_release():
    """The documented two-liner: slant_points + Release.from_points."""
    points = slant_points(
        -111.9, 40.7, np.linspace(1300.0, 4300.0, 5), zenith=30.0, azimuth=90.0
    )
    release = Release.from_points("2023-07-15 18:00", points, height_ref="msl")

    assert isinstance(release, MultiPointRelease)
    assert len(release.coords()) == 5
    assert release.height_ref == "msl"
    assert release.longitudes[-1] > release.longitudes[0]  # azimuth 90: leans east

    vertical = slant_points(-111.9, 40.7, [1300.0, 4300.0], zenith=0.0, azimuth=0.0)
    column = Release.from_points("2023-07-15 18:00", vertical, height_ref="msl")
    assert isinstance(column, ColumnRelease)
    assert (column.bottom, column.top) == (1300.0, 4300.0)


# -- group_by_overpass ------------------------------------------------------------


def test_group_by_overpass_splits_on_gap_and_labels_by_first_time():
    times = pd.Series(
        ["2023-01-01 12:20:00", "2023-01-01 12:00:00", "2023-01-01 12:04:00"],
        index=[7, 8, 9],
    )

    labels = group_by_overpass(times, max_gap="10min")

    assert labels.index.tolist() == [7, 8, 9]
    assert labels.tolist() == ["202301011220", "202301011200", "202301011200"]


def test_group_by_overpass_default_gap_and_groupby():
    df = pd.DataFrame(
        {
            "time": pd.to_datetime(
                ["2023-01-01 12:00", "2023-01-01 12:25", "2023-01-01 14:00"]
            ),
            "value": [1.0, 2.0, 3.0],
        }
    )

    df["overpass"] = group_by_overpass(df["time"])
    groups = {k: g["value"].tolist() for k, g in df.groupby("overpass")}

    assert groups == {"202301011200": [1.0, 2.0], "202301011400": [3.0]}


def test_group_by_overpass_accepts_plain_sequences_and_empty():
    labels = group_by_overpass(["2023-01-01 12:00", "2023-01-02 12:00"])
    assert labels.tolist() == ["202301011200", "202301021200"]
    assert group_by_overpass([]).empty


def test_group_by_overpass_rejects_nat():
    with pytest.raises(ValueError, match="NaT"):
        group_by_overpass(["2023-01-01 12:00", None])


# -- select_observations_spatial ---------------------------------------------------

# A regular 5 x 5 grid of soundings over a domain centred on SLC.
_LONS = np.repeat([-112.5, -112.0, -111.5, -111.0, -110.5], 5)
_LATS = np.tile([40.0, 40.5, 41.0, 41.5, 42.0], 5)
_SITE = dict(site_longitude=-111.85, site_latitude=40.77)
_DOMAIN = dict(domain_lon_range=(-112.5, -110.5), domain_lat_range=(40.0, 42.0))


def _select(lons=_LONS, lats=_LATS, **overrides):
    kwargs = dict(
        near_field_dlon=0.5,
        near_field_dlat=0.5,
        near_field_cols=3,
        near_field_rows=3,
        background_cols=2,
        background_rows=2,
        **_SITE,
        **_DOMAIN,
    )
    kwargs.update(overrides)
    return select_observations_spatial(lons, lats, **kwargs)


def test_select_returns_unique_indices_sorted_by_latitude():
    selected = _select()

    assert selected.dtype.kind == "i"
    assert len(selected) == len(set(selected.tolist())) > 0
    assert all(0 <= i < len(_LONS) for i in selected)
    assert _LATS[selected].tolist() == sorted(_LATS[selected].tolist())


def test_select_background_grid_reaches_domain_corners():
    selected = set(_select(near_field_cols=0, near_field_rows=0).tolist())

    corners = {0, 4, 20, 24}  # (lon, lat) grid corners in _LONS/_LATS order
    assert corners <= selected


def test_select_near_field_favours_site_adjacent_soundings():
    selected = _select(
        near_field_dlon=0.2,
        near_field_dlat=0.2,
        background_cols=0,
        background_rows=0,
    )

    assert np.all(np.abs(_LONS[selected] - _SITE["site_longitude"]) < 1.0)
    assert np.all(np.abs(_LATS[selected] - _SITE["site_latitude"]) < 1.0)


def test_select_empty_and_single():
    assert _select(lons=[], lats=[]).tolist() == []
    assert _select(lons=[-111.85], lats=[40.77]).tolist() == [0]


def test_select_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        _select(lons=[0.0, 1.0], lats=[0.0])


# -- jitter_points ---------------------------------------------------------------

_PIXEL = [(-111.9, 40.7), (-111.8, 40.7), (-111.8, 40.8), (-111.9, 40.8)]


def test_jitter_points_regular_grid_inside_polygon():
    points = jitter_points(_PIXEL, 4)

    assert len(points) == 4
    outline = Polygon(_PIXEL)
    assert all(outline.covers(Point(p)) for p in points)
    assert points == [
        (-111.875, 40.725),
        (-111.825, 40.725),
        (-111.875, 40.775),
        (-111.825, 40.775),
    ]


@pytest.mark.parametrize("n", range(1, 13))
@pytest.mark.parametrize(
    "corners",
    [
        [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
        [(0.0, 0.0), (1.0, 0.2), (1.3, 1.1), (0.2, 0.9)],  # a tilted pixel
    ],
    ids=["square", "tilted"],
)
def test_jitter_points_cover_the_whole_pixel_for_any_n(corners, n):
    outline = Polygon(corners)
    points = jitter_points(corners, n)

    assert len(points) == n
    assert len(set(points)) == n
    assert all(outline.covers(Point(p)) for p in points)
    minx, miny, maxx, maxy = outline.bounds
    mean = np.mean(points, axis=0)
    # The points average to about the pixel's center, so none of its sides is left out.
    assert abs(mean[0] - outline.centroid.x) < 0.12 * (maxx - minx)
    assert abs(mean[1] - outline.centroid.y) < 0.12 * (maxy - miny)
    if n > 1:  # and they reach both the north and the south, not only the south
        ys = [p[1] for p in points]
        assert max(ys) > miny + 0.6 * (maxy - miny)
        assert min(ys) < miny + 0.4 * (maxy - miny)


def test_jitter_points_random_is_seeded_and_accepts_shapely():
    outline = Polygon(_PIXEL)

    a = jitter_points(outline, 3, method="random", seed=7)
    b = jitter_points(outline, 3, method="random", seed=7)

    assert a == b
    assert len(a) == 3
    assert all(outline.covers(Point(p)) for p in a)


def test_jitter_points_rejects_bad_inputs():
    with pytest.raises(ValueError, match="n must be"):
        jitter_points(_PIXEL, 0)
    with pytest.raises(ValueError, match="Unknown jitter method"):
        jitter_points(_PIXEL, 2, method="hexagonal")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="zero-area"):
        jitter_points([(0.0, 0.0), (1.0, 1.0), (2.0, 2.0)], 2)


# -- pressure_altitudes ----------------------------------------------------------


def test_pressure_altitudes_reproduce_the_standard_atmosphere():
    """U.S. Standard Atmosphere geopotential heights of the mandatory levels."""
    z = pressure_altitudes(
        [850.0, 700.0, 500.0, 300.0], surface_pressure=1013.25, surface_altitude=0.0
    )
    np.testing.assert_allclose(z, [1457.0, 3012.0, 5574.0, 9164.0], atol=1.0)


def test_pressure_altitudes_start_at_the_surface_and_sort_upward():
    """Product order (OCO-2 lists top to bottom) does not matter; surface first."""
    z = pressure_altitudes(
        [500.0, 700.0, 870.0], surface_pressure=870.0, surface_altitude=1300.0
    )
    assert z[0] == pytest.approx(1300.0)
    assert np.all(np.diff(z) > 0)


def test_pressure_altitudes_constant_profile_uses_the_scale_height():
    levels = np.array([950.0, 800.0, 600.0, 400.0])
    scale_height = R_D * 260.0 / G
    z = pressure_altitudes(
        levels,
        surface_pressure=1000.0,
        surface_altitude=100.0,
        temperature=[260.0] * 4,
    )
    np.testing.assert_allclose(z, 100.0 + scale_height * np.log(1000.0 / levels))


def test_pressure_altitudes_profile_integrates_layer_means():
    """Two layers with different temperatures: hypsometric sum of the two."""
    levels = np.array([800.0, 600.0])
    temps = np.array([280.0, 260.0])
    z = pressure_altitudes(
        levels, surface_pressure=1000.0, surface_altitude=0.0, temperature=temps
    )
    k = R_D / G
    dz1 = k * 280.0 * np.log(1000.0 / 800.0)  # surface layer takes T of level 1
    dz2 = k * 270.0 * np.log(800.0 / 600.0)
    np.testing.assert_allclose(z, [dz1, dz1 + dz2])


def test_pressure_altitudes_drop_underground_levels_and_cap_at_top():
    z = pressure_altitudes(
        [1000.0, 900.0, 700.0, 500.0, 300.0],
        surface_pressure=900.0,
        surface_altitude=1000.0,
        top=6000.0,
    )
    assert z[0] == pytest.approx(1000.0)
    assert len(z) == 3  # 900, 700, 500; 1000 hPa is underground, 300 hPa is above top
    assert z.max() <= 6000.0


def test_pressure_altitudes_reject_bad_inputs():
    with pytest.raises(ValueError, match="at least one"):
        pressure_altitudes([], surface_pressure=1000.0, surface_altitude=0.0)
    with pytest.raises(ValueError, match="positive"):
        pressure_altitudes([0.0, 500.0], surface_pressure=1000.0, surface_altitude=0.0)
    with pytest.raises(ValueError, match="one value per"):
        pressure_altitudes(
            [900.0, 500.0],
            surface_pressure=1000.0,
            surface_altitude=0.0,
            temperature=250.0,
        )
    with pytest.raises(ValueError, match="at or above the surface"):
        pressure_altitudes([1050.0], surface_pressure=1000.0, surface_altitude=0.0)
    with pytest.raises(ValueError, match="below top"):
        pressure_altitudes(
            [500.0], surface_pressure=1000.0, surface_altitude=0.0, top=100.0
        )


def test_pressure_altitudes_feed_slant_points():
    """The documented recipe: retrieval levels -> altitudes -> slant points."""
    alts = pressure_altitudes(
        [870.0, 800.0, 700.0, 600.0], surface_pressure=870.0, surface_altitude=1300.0
    )
    points = slant_points(-111.9, 40.7, alts, zenith=30.0, azimuth=90.0)
    assert points[0][2] == pytest.approx(1300.0)
    assert points[0][0] == pytest.approx(-111.9)  # anchored at the surface point
    assert points[-1][0] > -111.9  # higher points lean east
