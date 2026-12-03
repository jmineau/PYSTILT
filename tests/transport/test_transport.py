"""Tests for the transport model boundary."""

from __future__ import annotations

import pytest
from runtraj.meteorology import run_window
from runtraj.models import MODELS, TransportConfig, get_model
from runtraj.models.hysplit import HysplitConfig


def test_stilt_r_is_no_built_in_model():
    # PYSTILT's model of imported runs is named by its import path.
    assert "stilt-r" not in MODELS
    with pytest.raises(
        ValueError,
        match=r"Unknown transport model 'stilt-r'",
    ):
        get_model("stilt-r")


def test_stilt_r_is_a_model_named_by_import_path_that_cannot_run(point_release):
    from runtraj.exceptions import SimulationError

    from stilt.migration import STILT_R_MODEL, StiltRMetConfig, StiltRModel

    model = get_model(STILT_R_MODEL)
    assert isinstance(model, StiltRModel)
    met = StiltRMetConfig(met_path="/data/hrrr")
    assert met.settings() == {"met_path": "/data/hrrr"}
    window = run_window(point_release.time, -24)
    with pytest.raises(SimulationError) as caught:
        model.run(point_release, None, met, window)
    assert caught.value.reason == "NOT_RUNNABLE"


def test_stilt_r_settings_have_no_defaults():
    from stilt.migration import STILT_R_MODEL, StiltRConfig

    settings = HysplitConfig(n_hours=-24).settings()
    with pytest.raises(ValueError, match="missing: numpar"):
        StiltRConfig.model_validate(
            {k: v for k, v in settings.items() if k != "numpar"}
        )
    config = StiltRConfig.model_validate({**settings, "version": "1d936c1"})
    with pytest.raises(ValueError, match="valid dictionary"):
        StiltRConfig.model_validate(["not", "settings"])
    # The version is a setting: it tells imports of two STILT-R versions apart.
    assert config.settings() == {**settings, "version": "1d936c1"}
    assert get_model(STILT_R_MODEL).version(config) == "1d936c1"
    assert get_model(STILT_R_MODEL).sha256(config) is None
    with pytest.raises(ValueError, match="missing: version"):
        StiltRConfig.model_validate(settings)


def test_stilt_r_settings_are_particle_mode_only():
    """STILT-R ran HYSPLIT's particle mode only, so a stilt-r block refuses the others."""
    from stilt.migration import StiltRConfig

    settings = {**HysplitConfig(n_hours=-24).settings(), "version": "1d936c1"}
    StiltRConfig.model_validate({**settings, "mode": "particle"})
    for mode in ("concentration", "trajectory"):
        with pytest.raises(ValueError, match=f"mode: {mode} is not read by a stilt-r"):
            StiltRConfig.model_validate({**settings, "mode": mode})
    # ichem is HYSPLIT's own check: a particle run takes 8 or none.
    StiltRConfig.model_validate({**settings, "ichem": 8})
    with pytest.raises(ValueError, match="ichem=2 is not a setting of mode: particle"):
        StiltRConfig.model_validate({**settings, "ichem": 2})


@pytest.mark.parametrize("setting", ["footprint_depth", "pbl_height", "pbl_height_min"])
def test_a_transport_config_has_none_of_the_footprints_foot_settings(setting):
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match=setting):
        TransportConfig(n_hours=-24, **{setting: 100.0})
