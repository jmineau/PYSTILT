"""Tests for stilt.footprint.foot: which foot a footprint uses, foot for a model that writes none, and the near-field correction."""

import re

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from arlmet.vertical import G
from runtraj.models import MetConfig
from runtraj.releases import ColumnRelease, PointRelease

from stilt.footprint import FootprintConfig
from stilt.footprint import foot as foot_module
from stilt.footprint.foot import add_foot, correct_near_field
from stilt.footprint.grid import Grid

from ..fixtures.factories import make_variant
from ..fixtures.particles import NO_POINT, particles_basic, point_at


def test_correct_near_field_requires_columns():
    p = pd.DataFrame({"age": [-60], "particle": [1], "flux_sensitivity": [1e-5]})
    with pytest.raises(ValueError, match="needs the particle columns"):
        correct_near_field(p, point_at(5.0), 0.5)


def test_correct_near_field_adds_reference_column():
    out = correct_near_field(
        particles_basic().drop(columns=["zagl"]).assign(release_height=[5.0, 5.0]),
        NO_POINT,
        0.5,
    )
    assert "foot_no_hnf_dilution" in out.columns
    assert out["foot_no_hnf_dilution"].iloc[0] == pytest.approx(1e-5)


def test_correct_near_field_reads_footprint_depth_above_one_as_meters():
    """A footprint_depth above 1 is meters above ground, as HYSPLIT reads it (#167)."""
    p = particles_basic().drop(columns=["zagl"]).assign(release_height=[5.0, 5.0])
    # The plume is about 32 m deep after one hour and 70 m after two.
    as_fraction = correct_near_field(p, NO_POINT, 0.5)  # below 250 m
    as_meters = correct_near_field(p, NO_POINT, 50.0)  # below 50 m

    assert as_meters["flux_sensitivity"].iloc[0] == pytest.approx(
        as_fraction["flux_sensitivity"].iloc[0]
    )
    assert as_fraction["flux_sensitivity"].iloc[1] != pytest.approx(
        p["flux_sensitivity"].iloc[1]
    )
    assert as_meters["flux_sensitivity"].iloc[1] == pytest.approx(
        p["flux_sensitivity"].iloc[1]
    )


def test_correct_near_field_grows_outward_from_release_when_forward():
    """A forward run accumulates sigma from the release point, not the far end."""
    backward = (
        particles_basic().drop(columns=["zagl"]).assign(release_height=[5.0, 5.0])
    )
    forward = backward.assign(age=-backward["age"])

    back_out = correct_near_field(backward, NO_POINT, 0.5)
    fwd_out = correct_near_field(forward, NO_POINT, 0.5)

    # sigma depends on |time| only, so mirroring the track must not change foot
    assert fwd_out["flux_sensitivity"].to_numpy() == pytest.approx(
        back_out["flux_sensitivity"].to_numpy()
    )
    # foot scales as 1 / plume, so it shrinks as the plume grows away from release
    assert fwd_out["flux_sensitivity"].iloc[0] > fwd_out["flux_sensitivity"].iloc[1]


def test_correct_near_field_starts_an_msl_release_at_the_ground():
    """An MSL release's plume starts at its height above ground, not above sea level (#287)."""
    p = particles_basic().drop(columns=["zagl"]).assign(terrain_height=1300.0)
    agl = PointRelease(
        time="2023-01-01 12:00", longitude=-111.85, latitude=40.77, altitude=5.0
    )
    msl = PointRelease(
        time="2023-01-01 12:00",
        longitude=-111.85,
        latitude=40.77,
        altitude=1305.0,
        altitude_ref="msl",
    )

    from_agl = correct_near_field(p, agl, 0.5)
    from_msl = correct_near_field(p, msl, 0.5)

    assert from_agl["flux_sensitivity"].iloc[0] != pytest.approx(
        p["flux_sensitivity"].iloc[0]
    )
    assert from_msl["flux_sensitivity"].to_numpy() == pytest.approx(
        from_agl["flux_sensitivity"].to_numpy()
    )


def test_correct_near_field_puts_an_msl_release_below_the_terrain_at_the_ground():
    p = particles_basic().drop(columns=["zagl"]).assign(terrain_height=1300.0)
    below = PointRelease(
        time="2023-01-01 12:00",
        longitude=-111.85,
        latitude=40.77,
        altitude=1290.0,
        altitude_ref="msl",
    )
    foot = correct_near_field(p, below, 0.5)["flux_sensitivity"]
    assert np.isfinite(foot).all() and (foot > 0).all()


def test_correct_near_field_needs_zsfc_for_an_msl_release():
    p = particles_basic().drop(columns=["zagl"]).assign(release_height=1305.0)
    msl = ColumnRelease(
        time="2023-01-01 12:00",
        longitude=-111.85,
        latitude=40.77,
        bottom=1300,
        top=2300,
        altitude_ref="msl",
    )
    with pytest.raises(ValueError, match="terrain_height"):
        correct_near_field(p, msl, 0.5)


def test_correct_near_field_raises_without_a_release_height():
    """A release other than a point, and no release_height column, raises ValueError."""
    p = particles_basic()

    with pytest.raises(ValueError, match="release height"):
        correct_near_field(p, NO_POINT, 0.5)


def test_correct_near_field_gives_the_hand_computed_foot():
    """
    Each row adds samt / 60 * sqrt(2) * sigw * sqrt(tlgr t + tlgr^2 exp(-t / tlgr) - tlgr^2) to the plume.

    With samt = 60 s, sigw = 0.5 and tlgr = 1 s, the row at t = 60 s adds
    sqrt(118) / 2 and the row at t = 120 s adds sqrt(238) / 2, so the plume is
    10.4314 m and then 18.1450 m deep, below the 500 m mixing depth, and
    foot = 0.02897 / (plume * 1.2) * 60.
    """
    p = pd.DataFrame(
        {
            "age": [-60.0, -120.0],
            "particle": [1, 1],
            "flux_sensitivity": [1e-5, 1e-5],
            "density": [1.2, 1.2],
            "surface_layer_time": [60.0, 60.0],
            "vertical_wind_std": [0.5, 0.5],
            # tlgr = 1 s, so tlgr^2 and the 1 STILT-R subtracts under the root agree.
            "lagrangian_timescale": [1.0, 1.0],
            "mixed_layer_height": [1000.0, 1000.0],
            "release_height": [5.0, 5.0],
        }
    )

    foot = correct_near_field(p, NO_POINT, 0.5)["flux_sensitivity"]

    np.testing.assert_allclose(foot, [0.138859727, 0.0798290900], rtol=1e-8)


def test_hnf_correction_invariants():
    """
    Mathematical invariants of the HNF near-field plume-dilution correction.

    The HNF correction replaces the HYSPLIT-raw foot with a Gaussian near-field
    value (0.02897 / (plume * dens) * samt, samt in seconds) when the plume has not yet
    grown to fill the mixing layer.  This can be larger or smaller than the raw
    value.  The invariants that must always hold:

    1. Corrected foot is always positive.
    2. When plume >= pbl_mixing, foot is left unchanged (identity path).
    3. The raw values are preserved in `foot_no_hnf_dilution`.
    """
    rng = np.random.default_rng(77)
    n = 50
    raw_foot = rng.uniform(1e-5, 1e-3, n)
    # Force some particles to have large plume (sigma >> mlht) so the identity
    # path is exercised.  Large sigw + long time → large plume.
    sigw = np.concatenate(
        [
            rng.uniform(0.01, 0.5, n // 2),  # small sigma → near-field path
            rng.uniform(5.0, 20.0, n // 2),  # large sigma → identity path
        ]
    )
    particles = pd.DataFrame(
        {
            "age": np.concatenate(
                [
                    rng.uniform(-30.0, -6.0, n // 2),  # short time → small plume
                    rng.uniform(-360.0, -300.0, n // 2),  # long time → large plume
                ]
            ),
            "particle": [float(i + 1) for i in range(n)],
            "lon": [-112.0] * n,
            "lat": [40.5] * n,
            "zagl": [5.0] * n,
            "flux_sensitivity": raw_foot,
            "mixed_layer_height": [500.0] * n,  # pbl_mixing = 0.5 * 500 = 250 m
            "density": [1.2] * n,
            "surface_layer_time": [3600.0] * n,
            "vertical_wind_std": sigw,
            "lagrangian_timescale": [100.0] * n,
        }
    )

    result = correct_near_field(particles.copy(), point_at(5.0), 0.5)

    # Invariant 1: corrected foot is always positive.
    assert np.all(result["flux_sensitivity"].values > 0), (
        "HNF-corrected foot values must be positive"
    )

    # Invariant 2: identity path — particles where plume >= pbl_mixing
    # are unchanged.  Reconstruct plume = r_zagl + sigma to find them.
    abs_time_s = np.abs(particles["age"])
    tlgr = particles["lagrangian_timescale"]
    sigma = (
        particles["surface_layer_time"]
        / 60  # STILT-R's plume growth takes samt in minutes
        * np.sqrt(2)
        * particles["vertical_wind_std"]
        * np.sqrt(tlgr * abs_time_s + tlgr**2 * np.exp(-abs_time_s / tlgr) - 1)
    )
    plume = 5.0 + sigma  # r_zagl=5 + sigma (single timestep, cumsum is sigma itself)
    pbl_mixing = 0.5 * particles["mixed_layer_height"]
    identity_mask = (plume >= pbl_mixing).to_numpy()

    np.testing.assert_allclose(
        result.loc[identity_mask, "flux_sensitivity"].values,
        raw_foot[identity_mask],
        rtol=1e-12,
        err_msg="Particles with plume >= pbl_mixing must have foot unchanged",
    )

    # Invariant 3: raw values preserved in foot_no_hnf_dilution.
    np.testing.assert_array_equal(
        result["foot_no_hnf_dilution"].values,
        raw_foot,
        err_msg="foot_no_hnf_dilution must equal the original foot values",
    )


_ONE_MINUTE_IN_500_M = 0.02897 * 60 / 500


def _positions(**columns) -> pd.DataFrame:
    """A table of positions, two particles of two rows each, with *columns* added."""
    base = pd.DataFrame(
        {
            "particle": [1, 1, 2, 2],
            "age": [-60, -120, -60, -120],
            "lon": -112.0,
            "lat": 40.5,
            "zagl": [50.0, 80.0, 50.0, 900.0],
            "time": pd.Timestamp("2023-01-01 12:00"),
            "mixed_layer_height": 1000.0,
        }
    )
    return base.assign(**columns)


@pytest.fixture
def met(monkeypatch):
    """
    Stand in for the met files: air of density ``met["density"]`` kg/m3 and a 1000 m PBLH.

    The pressure falls ρ g / 100 hPa per meter, so the air below a depth is
    ρ times the depth. A row at longitude 0 is off the grid.
    """
    met = {"density": 1.0, "calls": []}

    def sample_met(particles, files, columns, *, z_top):
        met["calls"].append((list(columns), z_top, files))
        off = particles["lon"] == 0
        if columns == ["mixed_layer_height"]:
            return particles.assign(mixed_layer_height=np.where(off, np.nan, 1000.0))
        pres = 1000.0 - met["density"] * G / 100 * particles["zagl"]
        return particles.assign(pressure=np.where(off, np.nan, pres))

    monkeypatch.setattr(foot_module, "sample_met", sample_met)
    return met


def test_add_foot_hands_a_dataset_to_the_met_as_it_is(met):
    dataset = xr.Dataset({"PRES": ("level", [1000.0])})
    add_foot(_positions(), dataset, footprint_depth=0.5)

    assert met["calls"]
    assert all(call[2] is dataset for call in met["calls"])


def test_add_foot_counts_a_whole_step_below_the_mixing_depth_and_none_above(met):
    foot = add_foot(_positions(), ["met"], footprint_depth=0.5)["flux_sensitivity"]

    np.testing.assert_allclose(foot, [_ONE_MINUTE_IN_500_M] * 3 + [0.0])
    # The pressure at the ground and at the depth, on the met's own levels.
    assert met["calls"] == [(["pressure"], None, ["met"])]


def test_add_foot_reads_footprint_depth_above_1_as_meters(met):
    foot = add_foot(_positions(), ["met"], footprint_depth=800.0)["flux_sensitivity"]

    np.testing.assert_allclose(foot, [0.02897 * 60 / 800] * 3 + [0.0])


def test_add_foot_divides_by_the_air_below_the_depth(met):
    met["density"] = 2.0
    foot = add_foot(
        _positions(mixed_layer_height=[1000.0, 2000.0, 500.0, 1e4]),
        ["met"],
        footprint_depth=0.5,
    )["flux_sensitivity"]

    np.testing.assert_allclose(
        foot,
        np.array([1.0, 1 / 2, 2.0, 1 / 10]) * _ONE_MINUTE_IN_500_M / 2,
    )


def test_add_foot_samples_the_mets_mlht_when_the_table_has_none(met):
    out = add_foot(
        _positions().drop(columns="mixed_layer_height"), ["met"], footprint_depth=0.5
    )

    assert out["mixed_layer_height"].tolist() == [1000.0] * 4
    np.testing.assert_allclose(
        out["flux_sensitivity"], [_ONE_MINUTE_IN_500_M] * 3 + [0.0]
    )
    assert [call[0] for call in met["calls"]] == [["mixed_layer_height"], ["pressure"]]


def test_add_foot_takes_each_step_from_the_particle_s_own_rows(met):
    """Steps follow each particle in time, whatever the row order, and a release row gets none."""
    particles = pd.DataFrame(
        {
            "particle": [2, 1, 1, 2, 1, 2],
            "age": [600, 300, 0, 0, 900, 1800],
            "lon": -112.0,
            "lat": 40.5,
            "zagl": 10.0,
            "time": pd.Timestamp("2023-01-01 12:00"),
            "mixed_layer_height": 1000.0,
        }
    )

    foot = (
        add_foot(particles, ["met"], footprint_depth=0.5)["flux_sensitivity"]
        / _ONE_MINUTE_IN_500_M
    )

    np.testing.assert_allclose(foot, [10.0, 5.0, 0.0, 0.0, 10.0, 20.0])


def test_add_foot_uses_the_time_below_the_layer_a_model_writes(met):
    foot = add_foot(
        _positions(surface_layer_time=[30.0, 60.0, 0.0, 15.0]),
        ["met"],
        footprint_depth=0.5,
    )["flux_sensitivity"]

    np.testing.assert_allclose(
        foot, np.array([0.5, 1.0, 0.0, 0.25]) * _ONE_MINUTE_IN_500_M
    )


def test_add_foot_gives_nan_off_the_mets_grid(met):
    foot = add_foot(_positions(lon=[0.0, -112.0, -112.0, -112.0]), ["met"], 0.5)[
        "flux_sensitivity"
    ]

    assert np.isnan(foot[0])
    assert np.isfinite(foot[1:]).all()


def test_add_foot_refuses_a_table_that_has_foot(met):
    with pytest.raises(ValueError, match="flux_sensitivity column already"):
        add_foot(_positions(flux_sensitivity=1.0), ["met"], footprint_depth=0.5)


def test_add_foot_with_a_fixed_pbl_height_replaces_mlht_and_ignores_samt(met):
    particles = _positions(surface_layer_time=[30.0, 60.0, 0.0, 15.0])
    out = add_foot(particles, ["met"], footprint_depth=1.0, pbl_height=500.0)

    assert out["mixed_layer_height"].tolist() == [500.0] * 4
    # samt counts the time below the model's own layer, so it is not used.
    np.testing.assert_allclose(
        out["flux_sensitivity"], [_ONE_MINUTE_IN_500_M] * 3 + [0.0]
    )
    assert [call[0] for call in met["calls"]] == [["pressure"]]


def test_add_foot_with_pbl_height_met_samples_pblh_over_the_models_mlht(met):
    out = add_foot(
        _positions(mixed_layer_height=300.0),
        ["met"],
        footprint_depth=0.5,
        pbl_height="met",
    )

    assert out["mixed_layer_height"].tolist() == [1000.0] * 4
    assert [call[0] for call in met["calls"]] == [["mixed_layer_height"], ["pressure"]]


def test_add_foot_keeps_a_height_it_finds_at_least_pbl_height_min(met):
    out = add_foot(
        _positions().drop(columns="mixed_layer_height"),
        ["met"],
        footprint_depth=0.5,
        pbl_height_min=1200.0,
    )

    assert out["mixed_layer_height"].tolist() == [1200.0] * 4


def test_add_foot_applies_no_minimum_to_the_models_own_mlht(met):
    out = add_foot(
        _positions(mixed_layer_height=300.0),
        ["met"],
        footprint_depth=0.5,
        pbl_height_min=1200.0,
    )

    assert out["mixed_layer_height"].tolist() == [300.0] * 4


def test_add_foot_with_pbl_height_richardson_finds_it_from_the_profile(
    met, monkeypatch
):

    seen = {}

    def calc_pbl_height(particles, files, **top):
        seen.update(columns=list(particles.columns), files=files, **top)
        return np.full(len(particles), 400.0)

    monkeypatch.setattr(foot_module, "calc_pbl_height", calc_pbl_height)
    out = add_foot(_positions(), ["met"], footprint_depth=0.5, pbl_height="richardson")

    assert "mixed_layer_height" not in seen["columns"]
    assert seen["files"] == ["met"]
    assert seen["method"] == "hysplit"  # kmixd: 3, whatever model the particles record
    assert "z_top" not in seen  # calc_pbl_height's default, HYSPLIT's 25 km
    assert out["mixed_layer_height"].tolist() == [400.0] * 4

    add_foot(
        _positions(), ["met"], footprint_depth=0.5, pbl_height="richardson", z_top=1e4
    )
    assert seen["z_top"] == 1e4


# -- which foot a footprint uses ----------------------------------------------


def _particles(**columns) -> pd.DataFrame:
    """Two rows of one particle, with *columns* added."""
    return pd.DataFrame(
        {
            "particle": [1.0, 1.0],
            "age": [-60.0, -120.0],
            "lon": [-111.9, -112.0],
            "lat": [40.7, 40.6],
            "zagl": [5.0, 900.0],
            **columns,
        }
    )


@pytest.fixture
def fake_add_foot(monkeypatch):
    """Stand in for add_foot, recording what it was given."""
    from stilt.footprint import foot as foot_module

    seen: dict = {}

    def fake(particles, met_files, footprint_depth, **mixed_layer):
        seen.update(
            columns=list(particles.columns),
            met_files=met_files,
            footprint_depth=footprint_depth,
            **mixed_layer,
        )
        return particles.assign(flux_sensitivity=5.0, mixed_layer_height=300.0)

    monkeypatch.setattr(foot_module, "add_foot", fake)
    return seen


def test_the_models_own_foot_is_used_as_it_is(fake_add_foot):
    from stilt.footprint import footprint_particles

    particles = _particles(flux_sensitivity=[1e-3, 2e-3])
    out = footprint_particles(particles, FootprintConfig(), [])
    assert out is particles
    assert fake_add_foot == {}


def test_a_positions_only_run_gets_a_foot_from_its_met_files(
    fake_add_foot, tmp_path, caplog
):
    from stilt.footprint import footprint_particles

    met = tmp_path / "met"
    met.touch()
    particles = _particles(time=pd.Timestamp("2023-01-01 11:59"))
    config = FootprintConfig(footprint_depth=0.3)
    with caplog.at_level("INFO", logger="stilt.footprint.foot"):
        out = footprint_particles(particles, config, [met], z_top=10000.0)

    assert out["flux_sensitivity"].tolist() == [5.0, 5.0]
    assert (
        "flux_sensitivity" not in particles.columns
    )  # stored nowhere, the input untouched
    assert fake_add_foot["met_files"] == [met]
    assert fake_add_foot["footprint_depth"] == 0.3
    assert (fake_add_foot["pbl_height"], fake_add_foot["pbl_height_min"]) == (None, 0.0)
    assert fake_add_foot["z_top"] == 10000.0
    assert "flux_sensitivity computed by PYSTILT from the met's PBLH" in caplog.text


def test_the_variants_model_opens_the_met_around_the_particles(
    fake_add_foot, tmp_path, monkeypatch
):
    from runtraj import Bounds

    from stilt.footprint import footprint_particles

    met = tmp_path / "met"
    met.touch()
    variant = make_variant()
    opened = xr.Dataset()
    calls = []

    def open_files(self, files, bounds=None):
        calls.append((self, list(files), bounds))
        return opened

    monkeypatch.setattr(type(variant.met_config), "open", open_files)
    particles = _particles(time=pd.Timestamp("2023-01-01 11:59"))
    footprint_particles(particles, FootprintConfig(), [met], variant=variant)

    assert calls == [
        (
            variant.met_config,
            [met],
            Bounds(xmin=-112.0, xmax=-111.9, ymin=40.6, ymax=40.7),
        )
    ]
    assert fake_add_foot["met_files"] is opened


def test_hysplits_met_files_reach_foot_as_the_paths_they_are(fake_add_foot, tmp_path):
    from stilt.footprint import footprint_particles

    met = tmp_path / "met"
    met.touch()
    particles = _particles(time=pd.Timestamp("2023-01-01 11:59"))
    footprint_particles(particles, FootprintConfig(), [met], variant=make_variant())

    assert fake_add_foot["met_files"] == [met]


@pytest.mark.parametrize(
    ("lons", "lats", "box"),
    [
        ([-111.9, -112.0], [40.7, 40.6], (-112.0, -111.9, 40.6, 40.7)),
        ([179.5, -179.5, 179.9], [10.0, 11.0, 10.5], (179.5, -179.5, 10.0, 11.0)),
        ([-112.0, -112.0], [40.6, 40.6], (-112.01, -111.99, 40.59, 40.61)),
        ([-112.0, float("nan")], [40.6, 41.0], (-112.01, -111.99, 40.59, 40.61)),
    ],
    ids=["a box", "across 180", "one point", "nan rows left out"],
)
def test_the_met_is_opened_in_the_smallest_box_around_the_particles(lons, lats, box):
    from stilt.footprint.foot import _particle_bounds

    bounds = _particle_bounds(pd.DataFrame({"lon": lons, "lat": lats}))

    assert (bounds.xmin, bounds.xmax, bounds.ymin, bounds.ymax) == pytest.approx(box)


def test_particles_with_no_position_open_the_whole_met():
    from stilt.footprint.foot import _particle_bounds

    nowhere = pd.DataFrame({"lon": [float("nan")], "lat": [40.0]})
    assert _particle_bounds(nowhere) is None


def test_stored_particles_of_a_model_with_its_own_met_need_the_variant(
    fake_add_foot, tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from stilt.footprint import foot as foot_module

    met = tmp_path / "met"
    met.touch()
    meta = SimpleNamespace(met_files=[met], settings={"model": {"name": "gribmodel"}})
    monkeypatch.setattr(foot_module, "particles_metadata", lambda path: meta)

    class GribMet(MetConfig):
        def settings(self):
            return {}

        def open(self, files, bounds=None):
            return None

    monkeypatch.setattr(
        foot_module, "get_model", lambda name: SimpleNamespace(met_config_class=GribMet)
    )
    particles = _particles(time=pd.Timestamp("2023-01-01 11:59"))

    with pytest.raises(ValueError, match="gribmodel.*variant=sim.variant"):
        foot_module.stored_particles(
            particles, FootprintConfig(), tmp_path / "p.parquet"
        )
    assert "met_files" not in fake_add_foot


def test_pbl_height_replaces_the_models_foot(fake_add_foot, tmp_path, caplog):
    from stilt.footprint import footprint_particles

    met = tmp_path / "met"
    met.touch()
    particles = _particles(
        time=pd.Timestamp("2023-01-01"), flux_sensitivity=1e-3, mixed_layer_height=800.0
    )
    config = FootprintConfig(pbl_height="richardson", pbl_height_min=150)
    with caplog.at_level("INFO", logger="stilt.footprint.foot"):
        out = footprint_particles(particles, config, [met])

    assert "flux_sensitivity" not in fake_add_foot["columns"]
    assert (fake_add_foot["pbl_height"], fake_add_foot["pbl_height_min"]) == (
        "richardson",
        150,
    )
    assert out["flux_sensitivity"].tolist() == [5.0, 5.0]
    assert particles["flux_sensitivity"].tolist() == [1e-3, 1e-3]
    assert (
        "the mixed layer found from the met's profile (HYSPLIT's kmixd 3), at "
        "least 150 m,"
    ) in caplog.text
    assert "in place of the model's flux_sensitivity" in caplog.text


def test_a_foot_to_compute_needs_the_met_files_where_the_run_read_them(
    fake_add_foot, tmp_path
):
    from stilt.footprint import footprint_particles

    with pytest.raises(FileNotFoundError, match="the run named none"):
        footprint_particles(_particles(), FootprintConfig(), [])
    gone = tmp_path / "hrrr_20230101"
    with pytest.raises(
        FileNotFoundError,
        match=rf"{re.escape(str(gone))} is not there any more \(nor 1 more\). Put the met files back",
    ):
        footprint_particles(_particles(), FootprintConfig(), [gone, tmp_path / "b"])
    assert fake_add_foot == {}


def test_a_stored_runs_met_files_are_read_only_to_compute_foot(
    fake_add_foot, tmp_path, monkeypatch
):
    from runtraj.particles import write_particles
    from runtraj.releases import PointRelease

    from stilt.footprint import foot as foot_module

    met = tmp_path / "met"
    met.touch()
    release = PointRelease(
        time="2023-01-01 12:00", longitude=-111.9, latitude=40.7, altitude=5.0
    )
    path = write_particles(
        tmp_path / "p.parquet", _particles(flux_sensitivity=1e-3), release, {}, [met]
    )
    particles = _particles(flux_sensitivity=1e-3)  # in memory, without time

    # HYSPLIT's foot: the file's metadata is not read.
    monkeypatch.setattr(
        foot_module, "particles_metadata", lambda p: pytest.fail("read the metadata")
    )
    assert foot_module.stored_particles(particles, FootprintConfig(), path) is particles
    monkeypatch.undo()
    monkeypatch.setattr(foot_module, "add_foot", _record_time(fake_add_foot))

    out = foot_module.stored_particles(
        particles, FootprintConfig(pbl_height=500.0), path, start=release.time
    )
    assert fake_add_foot["met_files"] == [met]
    assert fake_add_foot["time"] == [
        pd.Timestamp("2023-01-01 11:59"),
        pd.Timestamp("2023-01-01 11:58"),
    ]
    assert "time" not in out.columns  # given for add_foot, then taken off


def _record_time(seen: dict):
    """An add_foot that records the time and met files it was given."""

    def fake(particles, met_files, footprint_depth, **mixed_layer):
        seen.update(met_files=met_files, time=particles["time"].tolist())
        return particles.drop(columns="flux_sensitivity", errors="ignore").assign(
            flux_sensitivity=5.0
        )

    return fake


def test_a_variant_without_a_footprint_corrects_with_its_runs_veght():
    from stilt.footprint.foot import variant_footprint

    plain = make_variant(veght=0.3)
    assert variant_footprint(plain).footprint_depth == 0.3
    own = make_variant(
        footprint=FootprintConfig(
            grid=Grid(
                xmin=-113.0, xmax=-110.5, ymin=40.0, ymax=42.0, xres=0.01, yres=0.01
            ),
            footprint_depth=0.7,
        )
    )
    assert variant_footprint(own).footprint_depth == 0.7
