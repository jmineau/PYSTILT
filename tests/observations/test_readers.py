"""Tests for stilt.observations.readers against sample product files."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from netCDF4 import Dataset
from runtraj.transforms import averaging_kernel_table

import stilt
from stilt.observations import (
    check_soundings,
    pressure_altitudes,
    read_coccon,
    read_ggg_netcdf,
    read_ggg_oof,
    read_oco2,
    read_proffast,
    read_tccon,
    read_tropomi_ch4,
    releases_from_soundings,
    slant_points,
)

DATA = Path(__file__).parent / "data" / "products"
TROPOMI = (
    DATA
    / "S5P_OFFL_L2__CH4____20231019T192749_20231019T210918_31176_03_020500_20231021T113213.nc"
)
BLENDED = (
    DATA
    / "S5P_BLND_L2__CH4____20180430T001950_20180430T020120_02818_03_020400_20230613T235247.nc"
)
TCCON = DATA / "if20120823_20121201.public.qc.nc"
OCO2 = DATA / "oco2_LtCO2_260208_B11300Ar_260529230202s.nc4"
OCO3 = DATA / "oco3_LtCO2_260208_B11077Ar_260327001412s.nc4"
OOF = DATA / "zz20230715.vav.ada.aia.oof"
GGG_PRIVATE = DATA / "zz20230715_20230715.private.nc"
PROFFAST_RUN = DATA / "ZZsynthetic_SN000_230715-230716"
PROFFAST = PROFFAST_RUN / "comb_invparms_ZZsynthetic_SN000_230715-230716.csv"
COCCON = (
    DATA
    / "groundbased_ftir.coccon_zz000_synthetic_20230715t160000z_20230715t161200z_001.h5"
)

REQUIRED = [
    "sounding_id",
    "time",
    "longitude",
    "latitude",
    "surface_altitude",
    "surface_pressure",
    "value",
    "uncertainty",
    "species",
    "units",
    "good",
    "ak_pressure",
    "ak",
    "pressure_levels",
]


def _check_common(df: pd.DataFrame) -> None:
    check_soundings(df)
    for col in REQUIRED:
        assert col in df.columns, col
    assert df["sounding_id"].is_unique
    assert pd.api.types.is_datetime64_dtype(df["time"])
    assert df["time"].dt.tz is None
    assert df["good"].dtype == bool
    row = df.iloc[0]
    assert len(row.ak_pressure) == len(row.ak)
    # surface first: pressures fall with index
    assert np.all(np.diff(row.pressure_levels) <= 0)
    assert np.all(np.diff(row.ak_pressure) <= 0)
    if "azimuth" in df.columns:
        assert ((df.azimuth >= 0) & (df.azimuth < 360)).all()


# -- TROPOMI operational -------------------------------------------------------


@pytest.fixture(scope="module")
def tropomi():
    return read_tropomi_ch4(TROPOMI)


def test_tropomi_columns_and_orientation(tropomi):
    _check_common(tropomi)
    assert (tropomi.species == "xch4").all() and (tropomi.units == "ppb").all()
    assert len(tropomi) > 50  # 10 x 10 pixels minus masked ones
    assert tropomi.time.dt.strftime("%Y-%m-%d").eq("2023-10-19").all()
    good = tropomi[tropomi.good].iloc[0]
    assert 600 < good.surface_pressure < 1000  # hPa, not Pa
    assert len(good.pressure_levels) == 13 and len(good.ak) == 12
    assert good.pressure_levels[0] == pytest.approx(good.surface_pressure)
    assert good.pressure_levels[-1] == pytest.approx(0.0, abs=0.5)  # psfc - 12 dp
    assert good.ak_pressure[0] == pytest.approx(
        good.surface_pressure
        - 0.5 * (good.pressure_levels[0] - good.pressure_levels[1])
    )
    # TROPOMI's kernel is low in the top layer and near one in the troposphere
    assert good.ak[-1] < 0.85 < good.ak[0]
    assert good.altitude_levels[0] == pytest.approx(good.surface_altitude, abs=1.0)
    assert np.all(np.diff(good.altitude_levels) > 0)
    assert 1700 < np.nanmean(good.apriori) < 2100  # ppb
    assert 1700 < good.value < 2100
    assert (tropomi.good == (tropomi.qa_value >= 0.5)).all()
    assert tropomi.sounding_id.str.startswith("31176_").all()


def test_tropomi_box_filter(tropomi):
    lon0, lat0 = tropomi.longitude.median(), tropomi.latitude.median()
    sub = read_tropomi_ch4(
        TROPOMI,
        bbox=(lon0 - 0.05, lat0 - 0.05, lon0 + 0.05, lat0 + 0.05),
    )
    assert 0 < len(sub) < len(tropomi)
    assert sub.longitude.between(lon0 - 0.05, lon0 + 0.05).all()
    empty = read_tropomi_ch4(TROPOMI, bbox=(0.0, -90.0, 1.0, 90.0))
    assert len(empty) == 0 and "value" in empty.columns


@pytest.mark.parametrize("read, path", [(read_tropomi_ch4, TROPOMI), (read_oco2, OCO2)])
def test_readers_refuse_the_old_ranges_and_a_bad_bbox(read, path):
    with pytest.raises(TypeError):
        read(path, lon_range=(0.0, 1.0))
    with pytest.raises(TypeError):
        read(path, lat_range=(0.0, 1.0))
    for bad in [
        (0.0, 1.0, 2.0),  # not four numbers
        ("a", 0.0, 1.0, 1.0),
        (1.0, 0.0, 0.0, 1.0),  # west > east
        (0.0, 1.0, 1.0, 0.0),  # south > north
        (0.0, -91.0, 1.0, 0.0),
        (0.0, 0.0, 1.0, 91.0),
    ]:
        with pytest.raises(ValueError, match="bbox"):
            read(path, bbox=bad)


def test_tropomi_recipe_to_releases_and_kernels(tropomi):
    df = tropomi[tropomi.good].head(3)
    releases = [
        stilt.Release.from_points(
            r.time,
            slant_points(
                r.longitude,
                r.latitude,
                r.altitude_levels[r.altitude_levels < r.surface_altitude + 3000],
                zenith=r.zenith,
                azimuth=r.azimuth,
            ),
            altitude_ref="msl",
        )
        for r in df.itertuples()
    ]
    assert all(
        rc.altitudes[0] == pytest.approx(a, abs=1.0)
        for rc, a in zip(releases, df.surface_altitude, strict=True)
    )
    table = averaging_kernel_table(releases, levels=df.ak_pressure, values=df.ak)
    assert set(table.columns) >= {"release", "level", "value"}
    assert len(table) == 3 * 12

    # releases_from_soundings is that recipe.
    made, kernels = releases_from_soundings(df, "slant", top=3000)
    assert [r.altitudes for r in made] == [r.altitudes for r in releases]
    assert [r.attrs["sounding_id"] for r in made] == list(df.sounding_id)
    pd.testing.assert_frame_equal(
        kernels.drop(columns="release"), table.drop(columns="release")
    )
    assert list(dict.fromkeys(kernels.release)) == [str(r.id) for r in made]


def test_column_releases_from_soundings(tropomi):
    df = tropomi[tropomi.good].head(2)
    releases, kernels = releases_from_soundings(df, "column", top=2500)
    assert [type(r).__name__ for r in releases] == ["ColumnRelease"] * 2
    assert [(r.bottom, r.top) for r in releases] == [(0.0, 2500.0)] * 2
    assert kernels is not None and kernels.release.nunique() == 2
    with pytest.raises(ValueError, match="'column' or 'slant'"):
        releases_from_soundings(df, "nadir", top=2500)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="zenith"):
        releases_from_soundings(df.drop(columns="zenith"), "slant", top=2500)


def test_releases_from_soundings_without_kernels():
    df = read_ggg_oof(OOF, "xch4").head(2)
    releases, kernels = releases_from_soundings(df, "column", top=1000)
    assert len(releases) == 2 and kernels is None


# -- TROPOMI blended -----------------------------------------------------------


def test_tropomi_blended_flat_layout():
    df = read_tropomi_ch4(BLENDED)
    _check_common(df)
    assert len(df) == 40
    assert "zenith" not in df.columns  # the blended files carry no viewing angles
    assert df.sounding_id.str.startswith("02818_").all()
    good = df[df.good].iloc[0]
    assert good.value == pytest.approx(good.value)  # the blended value is finite
    assert good.value != good.xch4_bias_corrected or good.value != good.xch4_uncorrected
    assert len(good.pressure_levels) == 13


# -- TCCON ---------------------------------------------------------------------


def test_tccon_xco2_and_xch4():
    df = read_tccon(TCCON, "xco2")
    _check_common(df)
    assert len(df) == 24
    assert (df.species == "xco2").all() and (df.units == "ppm").all()
    assert df.good.all()  # a qc file holds only good data
    row = df.iloc[0]
    assert row.surface_altitude == pytest.approx(270.0)  # zobs km -> m
    assert 950 < row.surface_pressure < 1050
    assert len(row.ak) == 51 and row.ak_pressure[0] > 1000
    assert row.pressure_levels[0] > 1000  # atm -> hPa
    assert row.altitude_levels[0] == 0.0 and row.altitude_levels[-1] == 70_000.0
    assert 380 < row.value < 420 and 0 < row.uncertainty < 5
    assert row.zenith == row.solar_zenith and 0 <= row.azimuth < 360
    assert row.sounding_id.startswith("indianapolis01_2012")
    ch4 = read_tccon(TCCON, "xch4")
    assert (ch4.units == "ppm").all() and 1.6 < ch4.value.iloc[0] < 2.0
    assert len(ch4.iloc[0].apriori) == 51


def test_tccon_time_range_and_errors():
    df = read_tccon(TCCON, "xco2")
    t0, t1 = df.time.iloc[5], df.time.iloc[10]
    sub = read_tccon(TCCON, "xco2", time_range=(t0, t1))
    assert len(sub) == 6
    with pytest.raises(ValueError, match="column variable"):
        read_tccon(TCCON, "co2")
    with pytest.raises(ValueError, match="no 'xhf'"):
        read_tccon(TCCON, "xhf")


def test_tccon_slant_recipe():
    df = read_tccon(TCCON, "xco2").head(2)
    for r in df.itertuples():
        alts = pressure_altitudes(
            r.pressure_levels,
            surface_pressure=r.surface_pressure,
            surface_altitude=r.surface_altitude,
            top=r.surface_altitude + 5000.0,
        )
        # the prior grid's lowest level (1.008 atm) is below ground and dropped,
        # so the station itself is the anchor to prepend
        assert alts[0] > r.surface_altitude
        alts = np.concatenate(([r.surface_altitude], alts))
        points = slant_points(
            r.longitude, r.latitude, alts, zenith=r.zenith, azimuth=r.azimuth
        )
        assert len(points) == len(alts) and points[0][2] == r.surface_altitude


def test_tccon_slant_releases_start_at_the_station():
    # the prior grid starts at sea level, under the 270 m station
    df = read_tccon(TCCON, "xco2").head(1)
    r = df.iloc[0]
    assert r.altitude_levels[0] < r.surface_altitude
    (release,), _ = releases_from_soundings(df, "slant", top=3000)
    alts = np.asarray(release.altitudes)
    assert alts[0] == r.surface_altitude and np.all(alts[1:] > r.surface_altitude)
    assert (release.longitudes[0], release.latitudes[0]) == (r.longitude, r.latitude)
    # each point is (altitude - station) * tan(zenith) from the station
    expected = (alts - r.surface_altitude) * np.tan(np.radians(r.zenith))
    north = np.radians(np.asarray(release.latitudes) - r.latitude) * 6_371_000.0
    east = (
        np.radians(np.asarray(release.longitudes) - r.longitude)
        * 6_371_000.0
        * np.cos(np.radians(r.latitude))
    )
    assert np.hypot(east, north) == pytest.approx(expected)

    no_ground = df.assign(surface_altitude=np.nan)
    with pytest.raises(ValueError, match="surface_altitude"):
        releases_from_soundings(no_ground, "slant", top=3000)


# -- OCO-2 and OCO-3 Lite (slices of real granules) ----------------------------


def test_oco2_lite_layout():
    df = read_oco2(OCO2)
    _check_common(df)
    assert len(df) == 12
    assert (df.species == "xco2").all() and (df.units == "ppm").all()
    assert df.good.sum() == 8 and (df.good == (df.quality_flag == 0)).all()
    assert (df.operation_mode == 0).all()  # nadir, near Houston
    row = df.iloc[0]
    assert row.sounding_id == "2026020819373733"
    assert row.time.floor("s") == pd.Timestamp("2026-02-08T19:37:37")
    assert len(row.pressure_levels) == 20
    # level 20 is the surface; the reader puts it first
    assert row.pressure_levels[0] == pytest.approx(row.surface_pressure)
    assert np.all(np.diff(row.pressure_levels) < 0)
    assert row.ak[0] > 0.9 and row.ak[-1] < 0.5  # most sensitive near the surface
    assert len(row.pressure_weight) == 20
    assert np.sum(row.pressure_weight) == pytest.approx(1.0, abs=1e-3)
    assert 400 < row.value < 450 and 400 < row.apriori_column < 450
    assert len(row.longitude_bounds) == 4 and len(row.latitude_bounds) == 4
    sub = read_oco2(OCO2, bbox=(-180.0, 29.25, 180.0, 29.35))
    assert len(sub) == 2


def test_oco3_lite_target_mode():
    """OCO-3 Lite files share the OCO-2 layout; this slice is a target over Lamont."""
    df = read_oco2(OCO3)
    _check_common(df)
    assert len(df) == 12 and df.good.all()
    assert (df.operation_mode == 2).all()  # target mode
    assert df.longitude.between(-97.6, -97.4).all()
    assert df.latitude.between(36.6, 36.65).all()
    row = df.iloc[0]
    assert row.sounding_id == "2026020821083103"
    assert row.surface_altitude == pytest.approx(310.8, abs=0.1)
    assert row.pressure_levels[0] == pytest.approx(row.surface_pressure)
    assert 0 <= row.azimuth < 360 and 0 <= row.solar_azimuth < 360


def test_oco2_recipe_with_pressure_altitudes():
    df = read_oco2(OCO2)
    r = df[df.good].iloc[0]
    alts = pressure_altitudes(
        r.pressure_levels,
        surface_pressure=r.surface_pressure,
        surface_altitude=r.surface_altitude,
        top=r.surface_altitude + 3000.0,
    )
    assert alts[0] == pytest.approx(r.surface_altitude)
    release = stilt.Release.from_points(
        r.time,
        slant_points(r.longitude, r.latitude, alts, zenith=r.zenith, azimuth=r.azimuth),
        altitude_ref="msl",
    )
    assert release.altitudes[0] == pytest.approx(r.surface_altitude)


# -- GGG2020: EM27/SUN .oof and private netCDF ---------------------------------


def test_ggg_oof_columns_units_and_time():
    df = read_ggg_oof(OOF, "xch4")
    check_soundings(df, kernel=False)
    with pytest.raises(ValueError, match="ak_pressure"):
        check_soundings(df)
    assert len(df) == 12
    assert (
        df.sounding_id.is_unique and df.sounding_id.iloc[0] == "zz20230715s0e00a.0001"
    )
    assert pd.api.types.is_datetime64_dtype(df.time) and df.time.dt.tz is None
    # year 2023, day 196, 16.000 UT hours -> 2023-07-15 16:00:00
    assert df.time.iloc[0] == pd.Timestamp("2023-07-15 16:00:00")
    assert (df.species == "xch4").all() and (df.units == "ppm").all()
    assert df.good.dtype == bool and (df.good == (df.flag == 0)).all()
    row = df.iloc[0]
    assert row.latitude == pytest.approx(40.77) and row.longitude == pytest.approx(
        -111.85
    )
    assert row.surface_altitude == pytest.approx(1450.0)  # zobs km -> m
    assert row.surface_pressure == pytest.approx(853.3)
    assert row.zenith == pytest.approx(40.0) and row.azimuth == pytest.approx(110.0)
    assert row.solar_zenith == row.zenith and 0 <= row.azimuth < 360
    assert row.value == pytest.approx(1.8698) and row.uncertainty == pytest.approx(
        0.0020
    )
    assert not df.good.all() and df.good.sum() == 11  # one flagged spectrum
    # no kernel or prior in a .oof: the columns are absent, not faked
    for col in ("ak", "ak_pressure", "pressure_levels", "altitude_levels"):
        assert col not in df.columns
    # the other column variables ride along under their own names
    assert 400 < df.xco2.iloc[0] < 440 and df.xco2_error.iloc[0] > 0
    assert 1.0 < df.zmin.iloc[0] < 2.0
    co = read_ggg_oof(OOF, "xco")
    assert (co.units == "ppb").all() and 50 < co.value.iloc[0] < 200
    luft = read_ggg_oof(OOF, "xluft")
    assert (luft.units == "").all() and 0.99 < luft.value.iloc[0] < 1.01


def test_ggg_oof_errors():
    with pytest.raises(ValueError, match="column variable"):
        read_ggg_oof(OOF, "ch4")
    with pytest.raises(ValueError, match="no 'xhf' column"):
        read_ggg_oof(OOF, "xhf")


def test_ggg_oof_slant_recipe_windows():
    """The EM27 recipe: one release per averaging window from the solar angles."""
    df = read_ggg_oof(OOF, "xch4")
    windows = (
        df[df.good]
        .set_index("time")[
            ["longitude", "latitude", "surface_altitude", "zenith", "azimuth"]
        ]
        .resample("10min")
        .mean()
        .dropna()
    )
    assert len(windows) >= 1
    w = windows.iloc[0]
    alts = np.linspace(w.surface_altitude, w.surface_altitude + 3000.0, 20)
    points = slant_points(
        w.longitude, w.latitude, alts, zenith=w.zenith, azimuth=w.azimuth
    )
    release = stilt.Release.from_points(windows.index[0], points, altitude_ref="msl")
    assert len(release.coords()) == 20
    # morning at ~15 UT in Salt Lake City: the sun is east, so the path leans east
    assert release.longitudes[-1] > release.longitudes[0]


def test_ggg_private_netcdf_expands_kernels_and_shares_priors():
    df = read_ggg_netcdf(GGG_PRIVATE, "xch4")
    _check_common(df)
    assert len(df) == 4
    assert df.sounding_id.iloc[0] == "zz20230715s0e00a.0001"  # private files keep names
    assert (df.species == "xch4").all() and (df.units == "ppm").all()
    assert (df.good == (df.flag == 0)).all() if "flag" in df.columns else True
    row = df.iloc[0]
    assert row.surface_altitude == pytest.approx(240.0, abs=20)  # zobs km -> m
    assert 900 < row.surface_pressure < 1050
    assert 79 < row.zenith < 81
    # kernel: 51 levels on the site's median-pressure grid, surface first
    assert (
        len(row.ak) == 51 and len(row.ak_pressure) == 51 and row.ak_pressure[0] > 1000
    )
    with Dataset(GGG_PRIVATE) as ds:
        table = np.asarray(ds["ak_xch4"][:], dtype=float)
        bins = np.asarray(ds["ak_slant_xch4_bin"][:], dtype=float)
        am = float(ds["o2_7885_am_o2"][0])
    slant = row.value * am
    assert bins[0] < slant < bins[-1] and not row.ak_extrapolated
    # each level is the linear interpolation of that level's table row at the slant xgas
    expected = np.array([np.interp(slant, bins, table[k]) for k in range(51)])
    assert row.ak == pytest.approx(expected)
    assert (table.min(axis=1) <= row.ak + 1e-9).all() and (
        row.ak - 1e-9 <= table.max(axis=1)
    ).all()
    # priors: the four spectra share one prior_index, so one prior row
    assert all(
        np.array_equal(r.pressure_levels, row.pressure_levels) for r in df.itertuples()
    )
    assert row.pressure_levels[0] > 900 and np.all(
        np.diff(row.pressure_levels) < 0
    )  # atm -> hPa
    assert row.altitude_levels[0] == 0.0 and row.altitude_levels[-1] == 70_000.0
    assert len(row.apriori) == 51 and 1.5 < row.apriori[0] < 2.1  # 'parts' -> ppm
    co2 = read_ggg_netcdf(GGG_PRIVATE, "xco2")
    assert (co2.units == "ppm").all() and 380 < co2.value.iloc[0] < 420
    assert 380 < co2.iloc[0].apriori[0] < 420


def test_read_tccon_is_the_public_ggg_layout():
    a = read_tccon(TCCON, "xch4")
    b = read_ggg_netcdf(TCCON, "xch4")
    pd.testing.assert_frame_equal(a, b)
    assert not a.ak_extrapolated.any()  # public kernels are stored per spectrum
    row = a.iloc[0]
    # the public prior_ch4 is in ppb; apriori is in the species' ppm
    assert 1.5 < row.apriori[0] < 2.1


# -- COCCON GEOMS (PROFFAST; synthetic layout) ---------------------------------


def test_coccon_geoms_columns_units_and_time():
    df = read_coccon(COCCON, "xch4")
    _check_common(df)
    assert len(df) == 5 and df.good.all()  # the file holds only filtered data
    assert (df.species == "xch4").all() and (df.units == "ppm").all()
    # MJD2K days to five decimals, rounded to the second
    assert df.time.tolist() == list(
        pd.date_range("2023-07-15 16:00:00", periods=5, freq="3min")
    )
    assert df.sounding_id.iloc[0] == "synthetic_20230715T160000"
    assert np.isnan(df.value.iloc[2])  # the GEOMS fill value
    row = df.iloc[0]
    assert row.value == pytest.approx(1.8698) and row.uncertainty > 0
    assert row.latitude == pytest.approx(40.77) and row.longitude == pytest.approx(
        -111.85
    )
    assert row.surface_altitude == pytest.approx(1450.0)  # km -> m
    assert row.surface_pressure == pytest.approx(853.3)
    assert row.zenith == pytest.approx(40.0) and row.azimuth == pytest.approx(110.0)
    assert row.solar_zenith == row.zenith and row.solar_azimuth == row.azimuth
    # levels from the surface up, the kernel on them
    assert row.pressure_levels[0] == pytest.approx(853.3)
    assert np.all(np.diff(row.pressure_levels) < 0)
    assert np.array_equal(row.ak_pressure, row.pressure_levels)
    assert row.altitude_levels[0] == pytest.approx(1450.0)
    assert len(row.ak) == len(row.pressure_levels) == 10
    # the CH4 prior is in ppbv in the file, the column in ppmv
    assert row.apriori[0] == pytest.approx(1.990)


def test_coccon_geoms_other_species_and_errors():
    co = read_coccon(COCCON, "XCO")
    assert (co.units == "ppb").all() and co.value.iloc[0] == pytest.approx(87.8)
    assert co.iloc[0].apriori[0] == pytest.approx(110.0)
    co2 = read_coccon(COCCON, "xco2")
    assert (co2.units == "ppm").all() and co2.iloc[0].apriori[0] == pytest.approx(421.0)
    with pytest.raises(ValueError, match="column variable"):
        read_coccon(COCCON, "ch4")
    with pytest.raises(ValueError, match="N2O"):
        read_coccon(COCCON, "xn2o")


def test_coccon_geoms_to_slant_releases():
    df = read_coccon(COCCON, "xch4")
    df = df[np.isfinite(df.value)]
    # the synthetic levels are 3 km apart, so go high enough for a line
    releases, kernels = releases_from_soundings(df, "slant", top=8000)
    assert len(releases) == 4 and kernels is not None
    assert all(len(r.altitudes) > 1 for r in releases)
    assert all(r.altitudes[0] == pytest.approx(1450.0) for r in releases)
    assert kernels.release.nunique() == 4


# -- PROFFASTpylot results (synthetic layout) ----------------------------------


def test_proffast_columns_units_and_screen():
    df = read_proffast(PROFFAST, "xch4")
    _check_common(df)
    assert len(df) == 6  # every spectrum, screened or not
    assert (df.species == "xch4").all() and (df.units == "ppm").all()
    # COCCON's screen: SZA at most 75 and XAIR within 0.98 to 1.02
    assert df.good.tolist() == [True, False, True, False, True, True]
    assert df.uncertainty.isna().all()  # PROFFAST gives no per-spectrum error
    row = df.iloc[0]
    assert row.sounding_id == "230715_160000SN.BIN"
    assert row.time == pd.Timestamp("2023-07-15 16:00:00")
    assert row.value == pytest.approx(1.8698)
    assert row.surface_altitude == pytest.approx(1450.0)
    assert row.surface_pressure == pytest.approx(853.3)
    assert row.zenith == pytest.approx(40.0)
    assert row.azimuth == pytest.approx(110.0)  # -70 from south is 110 from north
    # the day's prior grid, from the surface up, in hPa and m
    assert row.pressure_levels[0] == pytest.approx(853.3)
    assert np.all(np.diff(row.pressure_levels) < 0)
    assert np.array_equal(row.ak_pressure, row.pressure_levels)
    assert row.altitude_levels[0] == pytest.approx(1450.0)
    assert len(row.ak) == 10 and row.apriori[0] == pytest.approx(1.99)


def test_proffast_kernel_is_interpolated_in_solar_zenith_angle():
    df = read_proffast(PROFFAST, "xch4")
    # the synthetic CH4 table at the surface is 1.05 * (1 + 0.2 * angle) + 0.04
    surface = [1.05 * (1.0 + 0.2 * np.radians(z)) + 0.04 for z in df.zenith]
    assert [r[0] for r in df.ak[:3]] == pytest.approx(surface[:3], abs=2e-3)
    # 86 degrees is past the table's last angle (1.484 rad): its last column
    assert df.ak_extrapolated.tolist() == [False, False, False, True, False, False]
    assert df.ak[3][0] == pytest.approx(1.05 * (1.0 + 0.2 * 1.484) + 0.04, abs=1e-3)


def test_proffast_species_units_and_errors():
    co = read_proffast(PROFFAST, "xco")
    assert (co.units == "ppb").all() and co.value.iloc[0] == pytest.approx(87.8)
    assert co.iloc[0].apriori[0] == pytest.approx(110.0)  # ppm prior -> ppb
    s5p = read_proffast(PROFFAST, "XCH4_S5P")
    assert s5p.value.iloc[0] == pytest.approx(1.871)
    assert s5p.iloc[0].apriori[0] == pytest.approx(1.99)  # the CH4 prior
    with pytest.raises(ValueError, match="xch4"):
        read_proffast(PROFFAST, "ch4")
    with pytest.raises(FileNotFoundError, match="colsens"):
        read_proffast(PROFFAST, "xch4", raw_dir=PROFFAST_RUN)


def test_proffast_to_slant_releases():
    df = read_proffast(PROFFAST, "xco2")
    df = df[df.good]
    releases, kernels = releases_from_soundings(df, "slant", top=8000)
    assert len(releases) == 4 and kernels is not None
    assert all(r.altitudes[0] == pytest.approx(1450.0) for r in releases)
