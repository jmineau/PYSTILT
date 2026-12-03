"""A project whose output directory is on an object store, against a local S3 server (moto)."""

from __future__ import annotations

import pytest

from ..conftest import integration


@integration
def test_a_project_runs_with_its_output_on_an_object_store(
    tmp_path, store, wbb_config, wbb_release
):
    """A run writes to S3, and status, the footprints, and the Jacobian read it back."""
    import pandas as pd

    from stilt import Project

    config = wbb_config.model_copy(update={"output": f"{store}/output"})
    project = Project.init(
        tmp_path / "s3_project", config=config, releases=[wbb_release]
    )

    status = project.run()

    assert list(status["state"]) == ["complete"]
    assert set(project.status()["state"]) == {"complete"}
    sim = project.simulation(str(wbb_release.id), "hrrr")
    assert sim.log  # the run's log, read back from the store
    ds = project.footprints()
    assert ds.sizes["release"] == 1
    grid = project.variants["hrrr"].stages.get("footprint").grid
    bins = pd.IntervalIndex.from_breaks(
        pd.date_range(
            wbb_release.time - pd.Timedelta("1D"),
            wbb_release.time + pd.Timedelta("1h"),
            freq="1D",
        ),
        closed="left",
    )
    H = project.jacobian(project.simulations, grid, bins)
    assert H.data.sum() == pytest.approx(float(ds.foot.sum()), rel=1e-4)
