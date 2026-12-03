"""Tests for Project.fetch: the met files the unfinished simulations need, got once."""

import datetime as dt
from pathlib import Path

import arlmet.archives
import pandas as pd
import pytest
from arlmet.archives import HRRRArchive
from runtraj.project import Project

from tests.fixtures.factories import blocks

from .fixtures.factories import (
    make_release,
)

BOUNDS = {"xmin": -113.0, "xmax": -110.0, "ymin": 39.0, "ymax": 42.0}


class FakeHRRR(HRRRArchive):
    """
    HRRR's file names and 6 h blocks, with no network.

    ``_download`` and ``_fetch_and_crop`` write a few bytes and note the
    file, so a test can say what was downloaded, in how many requests, and
    that a second ask downloads nothing. A file whose URL holds a string in
    ``missing`` is not on the server. When ``error`` is set, every download
    raises it.
    """

    def __init__(self) -> None:
        super().__init__()
        self.downloaded: list[str] = []
        self.requests: list[tuple[pd.Timestamp, pd.Timestamp]] = []
        self.missing: set[str] = set()
        self.error: Exception | None = None

    def fetch(self, start, end, **kwargs):
        self.requests.append((pd.Timestamp(start), pd.Timestamp(end)))
        return super().fetch(start, end, **kwargs)

    def _download(self, url, dest, opts, **kwargs):
        if self.error is not None:
            raise self.error
        if any(text in url for text in self.missing):
            raise FileNotFoundError(f"{url} is not in the archive")
        self.downloaded.append(dest.name)
        dest.write_bytes(b"arl")

    def _fetch_and_crop(self, url, dest, opts, *, bbox, levels):
        self._download(url, dest, opts)


@pytest.fixture
def archive(monkeypatch) -> FakeHRRR:
    """The archive every met that downloads ``hrrr`` gets."""
    fake = FakeHRRR()
    monkeypatch.setattr(arlmet.archives, "get_archive", lambda name, **options: fake)
    return fake


def _release(day: int, hour: int):
    return make_release(dt.datetime(2024, 7, day, hour), -111.85, 40.77)


def _project(tmp_path: Path, releases, *, n_hours: int = -3, **met) -> Project:
    """A project that downloads HRRR into ``tmp_path / "met"``, cropped, and makes particles only."""
    fields = {
        "directory": tmp_path / "met",
        "download": "hrrr",
        "subgrid_enable": True,
        "subgrid_bounds": BOUNDS,
        "subgrid_levels": 4,
        **met,
    }
    return Project.init(
        tmp_path / "proj",
        releases=releases,
        **blocks(mets={"hrrr": fields}, n_hours=n_hours, variants={"hrrr": {}}),
    )


# ---------------------------------------------------------------------------
# The files a run would ask for
# ---------------------------------------------------------------------------

#: Hours that reach across a block, fill one block, and are a week apart.
RELEASES = [
    _release(2, 3),
    _release(2, 7),
    _release(2, 8),
    _release(2, 20),
    _release(9, 1),
]


# ---------------------------------------------------------------------------
# What is left to run
# ---------------------------------------------------------------------------


def _finish(project: Project, release) -> None:
    """Write particles for *release*, which completes a variant that makes no footprint."""
    sim = project.simulation(release.id, "hrrr")
    particles = pd.DataFrame(
        {
            "age": [-60.0],
            "particle": [1.0],
            "lon": [-111.0],
            "lat": [40.0],
            "zagl": [10.0],
        }
    )
    sim.output.write_particles(sim.variant, release, particles, [])


def test_a_finished_simulation_needs_no_met(tmp_path, archive):
    project = _project(tmp_path, RELEASES, n_hours=-6)
    _finish(project, RELEASES[-1])  # the only release of 9 July

    files = project.fetch()

    assert len(files) == 5
    assert not any("20240709" in name for name in archive.downloaded)


def test_a_project_with_nothing_left_to_run_fetches_nothing(tmp_path, archive):
    project = _project(tmp_path, RELEASES[:1])
    _finish(project, RELEASES[0])

    files = project.fetch()

    assert files.empty
    assert list(files.columns) == ["met", "file", "message"]
    assert archive.requests == []
