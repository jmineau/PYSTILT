"""
Two toy stages, for the tests of the stage interface.

They import nothing from the footprint, as the code that runs stages does
not. ``count`` reads the particles and ``double`` reads ``count``'s file, so
the two are the shortest chain there is. A config names them by import path:
``class: tests.fixtures.stages.CountStage``.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict
from runtraj.stages import Stage

COUNT = "tests.fixtures.stages.CountStage"
DOUBLE = "tests.fixtures.stages.DoubleStage"


#: Each call of a toy stage's ``run``, as (stage, release id, variant), in order.
RUNS: list[tuple[str, str, str]] = []

#: The name of the path each call of a toy stage's ``run`` was handed.
PATHS: list[str] = []


class CountConfig(BaseModel):
    """Settings of :class:`CountStage`."""

    model_config = ConfigDict(extra="forbid")

    scale: int = 1


class CountStage(Stage[CountConfig]):
    """Writes the number of particle rows of a simulation, times ``scale``, as text."""

    name = "count"
    config_class = CountConfig
    suffix = ".txt"

    def resolve(
        self,
        config: CountConfig,
        model: str,
        model_settings: Mapping[str, Any],
        directory: Path | None,
    ) -> CountConfig:
        """Refuse a transport model that releases 13 particles."""
        if model_settings.get("numpar") == 13:
            raise ValueError(
                f"it cannot count the particles of {model} with numpar 13."
            )
        return config

    def settings(self, config: CountConfig) -> dict[str, Any]:
        """Return the record of a count's settings."""
        return config.model_dump(mode="json")

    def check(
        self, config: CountConfig, releases: pd.DataFrame, directory: Path | None
    ) -> list[tuple[str, str | None, str]]:
        """List the releases south of the equator, which this stage pretends it cannot count."""
        south = releases[releases["latitude"] < 0].drop_duplicates("release")
        return [
            ("count", str(rid), "is south of the equator") for rid in south["release"]
        ]

    def run(self, config: CountConfig, sim: Any, path: Any) -> None:
        """Write the count of *sim*'s particle rows to *path*."""
        RUNS.append((self.name, sim.release.id, sim.variant.name))
        PATHS.append(path.name)
        path.write_text(str(len(sim.particles) * config.scale))


class DoubleConfig(BaseModel):
    """Settings of :class:`DoubleStage`."""

    model_config = ConfigDict(extra="forbid")

    add: int = 0


class DoubleStage(Stage[DoubleConfig]):
    """Writes twice the count of the ``count`` stage, plus ``add``, as text."""

    name = "double"
    config_class = DoubleConfig
    suffix = ".txt"
    reads = ("count",)

    def resolve(
        self,
        config: DoubleConfig,
        model: str,
        model_settings: Mapping[str, Any],
        directory: Path | None,
    ) -> DoubleConfig:
        """Return the settings as given."""
        return config

    def settings(self, config: DoubleConfig) -> dict[str, Any]:
        """Return the record of a double's settings."""
        return config.model_dump(mode="json")

    def check(
        self, config: DoubleConfig, releases: pd.DataFrame, directory: Path | None
    ) -> list[tuple[str, str | None, str]]:
        """Find nothing."""
        return []

    def run(self, config: DoubleConfig, sim: Any, path: Any) -> None:
        """Write twice what the ``count`` stage wrote for *sim*, plus ``add``, to *path*."""
        RUNS.append((self.name, sim.release.id, sim.variant.name))
        path.write_text(str(2 * int(sim.path("count").read_text()) + config.add))


def chain(**count: Any) -> dict[str, dict[str, Any]]:
    """Return a ``stages`` block with both toy stages, ``double`` written first."""
    return {"double": {"class": DOUBLE}, "count": {"class": COUNT, **count}}
