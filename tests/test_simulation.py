"""Tests for runtraj.simulation: the Simulation value object."""

import pandas as pd
import pytest
import xarray as xr
from arlmet.vertical import G
from runtraj.models.hysplit import HysplitMetConfig
from runtraj.output import Output
from runtraj.particles import particles_metadata
from runtraj.transforms import FirstOrderLifetime, transform_kind, weigh
from runtraj.variant import Variant

from stilt import Simulation
from stilt.footprint.config import FootprintConfig
from stilt.footprint.grid import Grid

from .fixtures.factories import make_met_config, make_variant
from .fixtures.footprints import run_footprint
from .fixtures.particles import finished

GRID = Grid(xmin=-114.0, xmax=-111.0, ymin=39.0, ymax=42.0, xres=0.1, yres=0.1)
FOOT = FootprintConfig(grid=GRID, smooth_factor=0.0)


def _met_config(tmp_path, **kwargs) -> HysplitMetConfig:
    return make_met_config(tmp_path / "met", **kwargs)


def _variant(
    tmp_path, name="hrrr", footprint: FootprintConfig | None = None, **overrides
) -> Variant:
    """A resolved variant with the test transport defaults and an optional footprint."""
    return make_variant(
        name,
        met_config=_met_config(tmp_path),
        footprint=footprint,
        **{"numpar": 10, **overrides},
    )


def _sim(
    tmp_path, release, *, footprint=None, variant="hrrr", directory=None, **overrides
) -> Simulation:
    """A simulation whose results live in ``tmp_path/output``."""
    return Simulation(
        release,
        _variant(tmp_path, variant, footprint=footprint, **overrides),
        Output(tmp_path / "output"),
        directory,
    )


def _trajectories(release, params, foot: float = 1e-5) -> pd.DataFrame:
    particles = pd.DataFrame(
        {
            "age": [-60],
            "particle": [1],
            "lon": [-111.9],
            "lat": [40.7],
            "zagl": [10.0],
            "flux_sensitivity": [foot],
        }
    )
    return finished(particles, release)


def _write_particles(sim: Simulation) -> pd.DataFrame:
    """Put particles for *sim* in the output directory and return them."""
    particles = _trajectories(sim.release, sim.variant.transport)
    sim.output.write_result(sim.variant, sim.release, particles, [])
    return particles


# ---------------------------------------------------------------------------
# A value
# ---------------------------------------------------------------------------


def test_simulation_is_a_frozen_value(point_release, tmp_path):
    a = _sim(tmp_path, point_release, footprint=FOOT)
    b = _sim(tmp_path, point_release, footprint=FOOT)
    assert a == b and hash(a) == hash(b)
    assert a != _sim(tmp_path, point_release, footprint=FOOT, variant="other")
    with pytest.raises(AttributeError):
        a.release = point_release  # type: ignore[misc]
    assert a.id == (point_release.id, "hrrr", None)
    assert str(a) == f"{point_release.id}/hrrr"
    assert a.variant.transport.numpar == 10
    assert a.variant.stages.get("footprint") == FOOT
    assert not (tmp_path / "output").exists()  # building one creates nothing


def test_paths_are_none_until_the_run_exists(point_release, tmp_path):
    sim = _sim(tmp_path, point_release, footprint=FOOT)
    assert sim.path("particles") is None
    assert sim.footprint_path is None
    assert sim.log_path is None
    assert not sim.has("particles") and not sim.has_footprint
    assert not sim.is_complete
    assert sim.failure is None
    with pytest.raises(FileNotFoundError):
        _ = sim.particles
    with pytest.raises(FileNotFoundError):
        _ = sim.footprint

    rid = str(point_release.id)
    sim.output.write_log(sim.variant, rid, "")  # makes the particles folder
    assert sim.path("particles") == sim.output.path("particles", sim.variant, rid)
    assert sim.path("particles") is not None and not sim.path("particles").exists()
    assert sim.log_path == sim.output.log_path(sim.variant, rid)
    assert sim.footprint_path is None  # no footprint folder yet
    sim.output.record_failure("footprint", sim.variant, rid, {})
    assert sim.footprint_path == sim.output.path("footprint", sim.variant, rid)


def test_log_property_raises_when_missing(point_release, tmp_path):
    with pytest.raises(FileNotFoundError):
        _ = _sim(tmp_path, point_release).log


# ---------------------------------------------------------------------------
# Reading results
# ---------------------------------------------------------------------------


def test_reads_particles_written_under_the_same_settings(point_release, tmp_path):
    sim = _sim(tmp_path, point_release)
    written = _write_particles(sim)

    again = _sim(tmp_path, point_release)  # a fresh value
    assert again.has("particles") and again.is_complete
    assert len(again.particles) == len(written)
    meta = particles_metadata(again.path("particles"))
    assert meta.release == point_release
    assert meta.settings["numpar"] == 10
    assert meta.met_files == []
    assert "time" in again.particles.columns
    assert again.particles is again.particles  # kept once read


def test_results_read_before_the_run_are_read_again_after_it(point_release, tmp_path):
    """A read that finds nothing keeps nothing, so the same object sees the run land."""
    sim = _sim(tmp_path, point_release, footprint=FOOT)
    with pytest.raises(FileNotFoundError):
        _ = sim.particles
    with pytest.raises(FileNotFoundError):
        _ = sim.footprint

    traj = _write_particles(sim)
    assert sim.particles is not None
    with pytest.raises(FileNotFoundError):
        _ = sim.footprint

    run_footprint(sim, traj)
    assert sim.footprint is not None
    assert sim.footprint is sim.footprint  # kept once read


def test_particles_only_variant_has_no_footprint(point_release, tmp_path):
    sim = _sim(tmp_path, point_release)
    _write_particles(sim)
    assert sim.footprint is None  # final: the variant makes none


def test_variants_with_equal_transport_share_particles(point_release, tmp_path):
    fine = _sim(tmp_path, point_release, footprint=FOOT)
    coarse = _sim(
        tmp_path,
        point_release,
        variant="coarse",
        footprint=FOOT.model_copy(
            update={"grid": GRID.model_copy(update={"xres": 0.5, "yres": 0.5})}
        ),
    )
    _write_particles(fine)
    assert coarse.path("particles") == fine.path("particles")
    assert coarse.has("particles")  # written under fine's variant
    assert fine.footprint_path is None and coarse.footprint_path is None


def test_completion_needs_particles_and_the_footprint_when_configured(
    point_release, tmp_path
):
    sim = _sim(tmp_path, point_release, footprint=FOOT)
    traj = _write_particles(sim)
    assert sim.has("particles") and not sim.is_complete
    run_footprint(sim, traj)
    assert sim.is_complete
    assert sim.footprint_path is not None
    assert sim.footprint_path.parent.parent.name.startswith("settings=hrrr-")


def test_particles_only_variant_is_complete_with_particles(point_release, tmp_path):
    sim = _sim(tmp_path, point_release)
    assert sim.variant.stages.get("footprint") is None
    _write_particles(sim)
    assert sim.is_complete


def test_written_footprint_reads_back(point_release, tmp_path):
    sim = _sim(tmp_path, point_release, footprint=FOOT)
    traj = _write_particles(sim)
    foot = run_footprint(sim, traj)
    assert foot is not None and foot.stilt.name == "hrrr"

    again = _sim(tmp_path, point_release, footprint=FOOT)
    back = again.footprint
    assert isinstance(back, xr.DataArray)
    assert back.stilt.release == point_release and back.stilt.grid == GRID
    xr.testing.assert_allclose(back, foot.astype("float32").astype("float64"))
    assert again.is_complete and again.failure is None


def test_empty_footprint_is_recorded_with_its_reason(point_release, tmp_path):
    far = FOOT.model_copy(
        update={"grid": Grid(xmin=0, xmax=1, ymin=0, ymax=1, xres=0.1, yres=0.1)}
    )
    sim = _sim(tmp_path, point_release, footprint=far)
    traj = _write_particles(sim)

    assert run_footprint(sim, traj) is None

    assert sim.footprint is None
    assert sim.has_footprint and sim.is_complete
    assert sim.is_complete and sim.failure is None


def test_failure_reads_the_record_for_the_missing_step(point_release, tmp_path):
    grid = Grid(xmin=-112.0, xmax=-111.5, ymin=40.5, ymax=41.0, xres=0.1, yres=0.1)
    sim = _sim(tmp_path, point_release, footprint=FootprintConfig(grid=grid))
    particles = {"stage": "particles", "reason": "MET_COVERAGE"}
    footprint = {"stage": "footprint", "reason": "ValueError"}
    sim.output.record_failure("particles", sim.variant, sim.release.id, particles)
    sim.output.record_failure("footprint", sim.variant, sim.release.id, footprint)
    # The particles are missing, so the particles step is why.
    assert sim.failure == particles
    # Once they exist, a stale particles record does not count; the footprint's does.
    _write_particles(sim)
    assert sim.failure == footprint


def test_a_log_alone_is_not_a_failure(point_release, tmp_path):
    """A simulation that shares a log with one that ran is not failed for it."""
    sim = _sim(tmp_path, point_release)
    sim.output.write_log(sim.variant, sim.release.id, "hycs_std ran\n")
    assert sim.failure is None
    assert sim.log.startswith("hycs_std")


# ---------------------------------------------------------------------------
# Calculating a footprint without writing it
# ---------------------------------------------------------------------------


def test_calc_footprint_uses_the_variant_settings_and_writes_nothing(
    point_release, tmp_path
):
    sim = _sim(tmp_path, point_release, footprint=FOOT)
    _write_particles(sim)
    foot = sim.calc_footprint()
    assert foot is not None and foot.stilt.config == FOOT and foot.stilt.name == "hrrr"
    assert not sim.has_footprint
    with pytest.raises(FileNotFoundError):
        _ = sim.footprint


def test_calc_footprint_records_the_variants_foot_settings(
    point_release, tmp_path, monkeypatch
):
    config = FOOT.model_copy(
        update={"footprint_depth": 0.3, "pbl_height": 500.0, "pbl_height_min": 50.0}
    )
    sim = _sim(tmp_path, point_release, footprint=config)
    _write_particles(sim)
    # The foot computed from the met files is the stage tests'; keep the written one.
    monkeypatch.setattr(
        "stilt.simulation._simulation_particles", lambda sim, config: sim.particles
    )
    foot = sim.calc_footprint()
    assert foot is not None and foot.stilt.config == config


def test_calc_footprint_computes_the_foot_again_for_other_mixed_layer_settings(
    point_release, tmp_path, monkeypatch
):
    """The mixed-layer settings change the particles' flux_sensitivity, so they are made for them (#659)."""
    sim = _sim(tmp_path, point_release, footprint=FOOT)
    _write_particles(sim)
    made = []

    def particles(sim, config):
        made.append((config.pbl_height, config.pbl_height_min, config.footprint_depth))
        return sim.particles

    monkeypatch.setattr("stilt.simulation._simulation_particles", particles)
    own = sim.calc_footprint(smooth_factor=0.0)
    assert own is not None
    assert made == [(None, 0.0, FOOT.footprint_depth)]  # the variant's, once

    met = sim.calc_footprint(pbl_height="met", pbl_height_min=150.0)
    assert met is not None
    assert (met.stilt.config.pbl_height, met.stilt.config.pbl_height_min) == (
        "met",
        150.0,
    )
    assert made[1:] == [("met", 150.0, FOOT.footprint_depth)]
    sim.calc_footprint(pbl_height="met", footprint_depth=300.0)
    assert made[2:] == [("met", 0.0, 300.0)]

    with pytest.raises(ValueError, match="smoothing"):
        sim.calc_footprint(smoothing=2.0)


def test_calc_footprint_refuses_a_depth_the_models_flux_sensitivity_was_not_made_with(
    point_release, tmp_path
):
    """HYSPLIT's own ``flux_sensitivity`` is not computed again, so another depth is refused, as the stage refuses it (#659)."""
    sim = _sim(tmp_path, point_release, footprint=FOOT, veght=0.3)
    _write_particles(sim)
    assert sim.calc_footprint(footprint_depth=0.3) is not None
    with pytest.raises(ValueError, match=r"footprint_depth is 300.*veght 0\.3"):
        sim.calc_footprint(footprint_depth=300.0)


def test_calc_footprint_records_the_variants_geometry_unless_given_a_grid(
    point_release, tmp_path
):
    config = FootprintConfig(
        grid=GRID,
        smooth_factor=0.0,
        geometry={
            "kind": "windows",
            "coords": [(-111.9, 40.7)],
            "size": 0.3,
            "ids": ["a"],
        },
        geometry_hash="abc",
        cells_per_target=2.0,
    )
    sim = _sim(tmp_path, point_release, footprint=config)
    _write_particles(sim)
    foot = sim.calc_footprint()
    assert foot is not None and foot.stilt.config == config
    other = sim.calc_footprint(grid=GRID.model_copy(update={"xres": 0.5, "yres": 0.5}))
    assert other is not None
    assert other.stilt.config.geometry is None
    assert other.stilt.config.geometry_hash is None


def test_calc_footprint_requires_a_grid_and_particles(point_release, tmp_path):
    sim = _sim(tmp_path, point_release)
    with pytest.raises(FileNotFoundError, match="no particles"):
        sim.calc_footprint(grid=GRID)
    _write_particles(sim)
    with pytest.raises(ValueError, match="no footprint settings"):
        sim.calc_footprint()


def test_calc_footprint_replaces_the_settings_given(point_release, tmp_path):
    sim = _sim(tmp_path, point_release, footprint=FOOT)
    _write_particles(sim)

    class Halve:
        """A transform that writes only the weight, as runtraj's do."""

        def apply(self, particles, release=None, directory=None):
            return weigh(particles, 0.5)

    base = sim.calc_footprint()
    halved = sim.calc_footprint(transforms=[Halve()])
    assert float(halved.sum()) == pytest.approx(0.5 * float(base.sum()))
    coarse = sim.calc_footprint(grid=GRID.model_copy(update={"xres": 0.5, "yres": 0.5}))
    assert coarse.stilt.grid.xres == 0.5
    assert coarse.stilt.config.smooth_factor == FOOT.smooth_factor
    smooth = sim.calc_footprint(smooth_factor=0.0)
    assert smooth.stilt.config.smooth_factor == 0.0
    assert smooth.stilt.grid == GRID
    quarters = sim.calc_footprint(tres="15min")
    assert quarters.stilt.config.tres == "15min"
    assert float(quarters.sum()) == pytest.approx(float(base.sum()))
    decay = sim.calc_footprint(transforms=[FirstOrderLifetime(lifetime_hours=1.0)])
    assert [transform_kind(t) for t in decay.stilt.config.transforms] == [
        "first_order_lifetime"
    ]


def test_calc_footprint_returns_none_when_nothing_reaches_the_grid(
    point_release, tmp_path
):
    far = FOOT.model_copy(
        update={"grid": Grid(xmin=0, xmax=1, ymin=0, ymax=1, xres=0.1, yres=0.1)}
    )
    sim = _sim(tmp_path, point_release, footprint=far)
    _write_particles(sim)
    assert sim.calc_footprint() is None


def test_calc_footprint_uses_the_release_kernel_from_a_project_table(
    point_release, tmp_path
):
    from runtraj.transforms import AveragingKernel

    rid = str(point_release.id)
    table = pd.DataFrame(
        {"release": [rid, rid], "level": [0.0, 3000.0], "value": [0.5, 0.5]}
    )
    table.to_parquet(tmp_path / "kernels.parquet")
    config = FOOT.model_copy(
        update={"transforms": [AveragingKernel(table="kernels.parquet")]}
    )
    sim = _sim(tmp_path, point_release, footprint=config, directory=tmp_path)
    with_height = _trajectories(point_release, sim.variant.transport)
    with_height["release_height"] = (
        10.0  # the kernel weights particles by release height
    )
    sim.output.write_result(sim.variant, point_release, with_height, [])
    plain = _sim(tmp_path, point_release, footprint=FOOT, variant="plain")

    weighted = sim.calc_footprint()  # the table is found in sim.directory
    base = plain.calc_footprint()
    assert float(weighted.sum()) == pytest.approx(0.5 * float(base.sum()))


# ---------------------------------------------------------------------------
# What the particles give beyond the footprint
# ---------------------------------------------------------------------------


def test_background_and_transport_error_weight_the_particles_like_the_footprint(
    point_release, tmp_path
):
    import numpy as np

    from stilt import background, transport_error

    lifetime = [FirstOrderLifetime(lifetime_hours=1.0)]
    footprint = FOOT.model_copy(update={"transforms": lifetime})
    sim = _sim(tmp_path, point_release, footprint=footprint)
    # A second run of the release stands in for a wind-error variant.
    err = _sim(tmp_path, point_release, footprint=footprint, variant="err", ziscale=0.8)
    _write_particles(sim)
    _write_particles(err)
    particles = sim.particles  # as read back from the file

    field = pd.Series([400.0], index=pd.Index([1], name="particle"))
    got = sim.background(field)
    direct = background(particles, field, transforms=lifetime, release=point_release)
    assert got.value == direct.value
    pd.testing.assert_series_equal(got.weights, direct.weights)
    assert got.value < 400.0  # the lifetime decay weights the endpoint

    flux = xr.DataArray(
        np.ones((3, 3)),
        dims=("lat", "lon"),
        coords={"lat": [40.6, 40.7, 40.8], "lon": [-112.0, -111.9, -111.8]},
    )
    one = sim.transport_error(err, flux)
    many = sim.transport_error([err, err], flux)
    error = transport_error(
        particles,
        [err.particles],
        flux,
        transforms=lifetime,
        release=point_release,
    )
    np.testing.assert_equal(
        (one.variance, one.enhancement), (error.variance, error.enhancement)
    )
    assert many.realizations == 2


def test_enhancement_uses_the_foot_the_footprint_uses(
    point_release, tmp_path, monkeypatch
):
    # With pbl_height set the footprint computes its own foot (#531): here over
    # 100 m of a 200 m mixed layer, where HYSPLIT's spread it over 500 m.
    import numpy as np

    import stilt.footprint.foot as foot_module

    def sample_met(particles, met, columns, *, z_top):  # air of 1 kg m-3
        return particles.assign(pressure=1000.0 - G / 100 * particles["zagl"])

    monkeypatch.setattr(foot_module, "sample_met", sample_met)
    config = FOOT.model_copy(
        update={"pbl_height": 200.0, "footprint_depth": 0.5, "hnf_plume": False}
    )
    sim = _sim(tmp_path, point_release, footprint=config)
    particles = pd.DataFrame(
        {
            "particle": [1, 1, 1, 2, 2, 2],
            "age": [-60, -120, -180] * 2,
            "lon": -111.9,
            "lat": 40.7,
            "zagl": 50.0,
            "mixed_layer_height": 1000.0,
            "flux_sensitivity": 0.02897 * 60 / 500,
        }
    )
    met_file = tmp_path / "met.arl"
    met_file.touch()
    sim.output.write_result(
        sim.variant, sim.release, finished(particles, sim.release), [met_file]
    )
    lons, lats = GRID.axes
    flux = xr.DataArray(
        np.ones((lats.size, lons.size)),
        dims=("lat", "lon"),
        coords={"lat": lats, "lon": lons},
    )

    got = sim.enhancement(flux)
    foot = sim.calc_footprint()
    assert foot is not None
    np.testing.assert_allclose(got.mean(), 0.02897 * 60 / 100 * 3)
    np.testing.assert_allclose(got.mean(), float(foot.stilt.enhancement(flux).sum()))
    # The table's own foot is HYSPLIT's, a fifth of it.
    np.testing.assert_allclose(
        sim.particles.stilt.enhancement(flux).mean(), got.mean() / 5
    )
    # sim._footprint_particles is the table the footprint grids: its foot and
    # its mlht (pbl_height's 200 m, which the near-field correction reads).
    used = sim._footprint_particles
    assert (used["mixed_layer_height"] == 200.0).all()
    assert (sim.particles["mixed_layer_height"] == 1000.0).all()
    np.testing.assert_allclose(used.stilt.enhancement(flux).mean(), got.mean())
