"""
The footprint stage: what a ``stages`` block of ``config.yaml`` names.

A stage is what is made from each simulation's results after the transport
model runs (:class:`runtraj.stages.Stage`). A project lists its stages by name
under ``stages:``, each block giving the stage's import path as ``class``
and then the stage's settings. :class:`FootprintStage` is the one stage
PYSTILT has.
"""

from __future__ import annotations

import functools
import logging
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
from pydantic import TypeAdapter
from runtraj.models.hysplit.config import PARTICLE_COLUMNS
from runtraj.stages import Stage
from runtraj.transforms import transform_kind

from stilt._paths import absolute
from stilt.exceptions import EmptyFootprint
from stilt.footprint.foot import (
    HNF_PLUME_COLUMNS,
    _model_foot_depth,
    _simulation_particles,
)
from stilt.footprint.grid import Grid

from .config import (
    FileGeometrySpec,
    FootprintConfig,
    GeometrySpec,
    footprint_settings,
)
from .gridding import _calc_footprint
from .io import _write
from .targets import Mesh

if TYPE_CHECKING:
    from runtraj.simulation import Simulation
    from upath import UPath

logger = logging.getLogger(__name__)

#: The import path of the footprint stage, the ``class`` of its ``stages:`` block.
FOOTPRINT_STAGE = "stilt.footprint.FootprintStage"

#: One thing :meth:`FootprintStage.check` found: the check, the release it is about (or ``None``), and what is wrong.
_Finding = tuple[str, str | None, str]

_GEOMETRY_SPEC: TypeAdapter[GeometrySpec] = TypeAdapter(GeometrySpec)


class FootprintStage(Stage[FootprintConfig]):
    """
    The stage that grids each simulation's particles into its footprint.

    Name it as the ``class`` of a block under ``stages:`` in
    ``config.yaml``. The block's other keys are the footprint settings
    (:class:`FootprintConfig`), the defaults of every variant; a variant
    changes some under its own ``stages`` key, or sets the stage to null to
    make particles only.

    .. code-block:: yaml

       stages:
         footprint:
           class: stilt.footprint.FootprintStage
           grid: {xmin: -113.0, xmax: -110.5, ymin: 40.0, ymax: 42.0, xres: 0.01, yres: 0.01}

       variants:
         hrrr: {}
         hrrr-coarse: {stages: {footprint: {grid: {xres: 0.05, yres: 0.05}}}}
         hrrr-particles: {stages: {footprint: null}}

    Attributes
    ----------
    name : str
        ``footprint``, what its results are called.
    config_class : type
        :class:`FootprintConfig`, which checks the block's settings.
    suffix : str
        ``.parquet``, the extension of a stored footprint.

    It reads no other stage's files, only the particles, and sets no
    ``version``, so its settings folders are named as before.
    """

    name = "footprint"
    config_class = FootprintConfig
    suffix = ".parquet"

    def resolve(
        self,
        config: FootprintConfig,
        model: str,
        model_settings: Mapping[str, Any],
        directory: Path | None,
    ) -> FootprintConfig:
        """
        Return the footprint settings a variant's simulations run with.

        The geometry is read, once however many variants name it, and its
        hash recorded (``geometry_hash``); the grid of a footprint given
        only by a geometry is derived from it (:meth:`stilt.Mesh.to_grid`).
        A relative geometry file starts from *directory*.

        When the footprint is made from the transport model's own ``flux_sensitivity``
        (``pbl_height`` unset, and a model that records the depth it made
        ``flux_sensitivity`` with, HYSPLIT's ``veght``), ``footprint_depth`` becomes
        that depth: the near-field correction reads it, and the footprint
        records it.

        Raises
        ------
        ValueError
            If the settings have neither a grid nor a geometry, the
            near-field correction is on and the transport model is not asked
            for a particle column it reads (HYSPLIT's ``varsiwant``), or a
            ``footprint_depth`` is written for a footprint made from the
            model's ``flux_sensitivity`` and differs from the model's depth.
        """
        if config.grid is None and config.geometry is None:
            raise ValueError(
                "the footprint has no grid. Give it a grid or a geometry, or "
                "set the stage to null under the variant's stages: to make "
                "particles only."
            )
        codes = model_settings.get("varsiwant")
        if config.hnf_plume and codes is not None:
            columns = {PARTICLE_COLUMNS.get(code, code) for code in codes}
            missing = sorted(
                code
                for code, name in PARTICLE_COLUMNS.items()
                if name in set(HNF_PLUME_COLUMNS) - columns
            )
            if missing:
                raise ValueError(
                    "the near-field correction (hnf_plume) reads the particle "
                    f"columns {missing}. Add them to varsiwant, or set "
                    "hnf_plume: false."
                )
        update: dict[str, Any] = {"geometry_hash": None}
        depth = _model_foot_depth(config, model_settings)
        if depth is not None:
            written = "footprint_depth" in config.model_fields_set
            if written and config.footprint_depth != depth:
                raise ValueError(
                    f"footprint_depth is {config.footprint_depth:g}, and the "
                    f"footprint is made from the {model} model's own flux_sensitivity, "
                    f"which it made with veght {depth:g}. Set veght: "
                    f"{config.footprint_depth:g} in the model's settings for "
                    "that depth, or set pbl_height so that PYSTILT computes "
                    "flux_sensitivity with footprint_depth."
                )
            update["footprint_depth"] = depth
        if config.geometry is not None:
            mesh = _mesh(config.geometry, directory)
            update["geometry_hash"] = mesh.hash
            if config.grid is None:
                update["grid"] = mesh.to_grid(cells_per_target=config.cells_per_target)
        return config.model_copy(update=update)

    def settings(self, config: FootprintConfig) -> dict[str, Any]:
        """Return the settings that identify a footprint, besides its particles (:func:`~stilt.footprint.config.footprint_settings`)."""
        return footprint_settings(config)

    def check(
        self,
        config: FootprintConfig,
        releases: pd.DataFrame,
        directory: Path | None,
        columns: tuple[str, ...],
    ) -> list[_Finding]:
        """
        Return what would stop the footprints of *releases*, found without a run.

        The releases with a release point outside the footprint grid
        (``grid``), what each transform finds wrong with its own inputs,
        such as an averaging kernel's table, and what goes wrong for
        releases above sea level when the transport model writes no
        ``terrain_height`` (one of *columns*, the particle columns it writes).
        """
        found: list[_Finding] = []
        if (grid := config.grid) is not None:
            found += _outside(releases, grid)
        for transform in config.transforms:
            check = getattr(transform, "check", None)
            if check is None:
                continue
            found += _transform_findings(check, releases, directory)
        found += _terrain_height(config, releases, columns)
        return found

    def run(self, config: FootprintConfig, sim: Simulation, path: Path | UPath) -> None:
        """
        Calculate a simulation's footprint from its particles and write it at *path*.

        The particles get the ``flux_sensitivity`` the settings ask for
        (:func:`footprint_particles`): the transport model's own, or one
        computed from the met files the run read, which is used and not
        stored. The near-field correction reads ``footprint_depth``. A
        relative file name in a transform's settings starts from the
        project directory (``sim.directory``). When no particle reaches the
        grid, the file written has no rows and is marked ``stilt:empty``: a
        finished result, which ``sim.footprint`` reads as ``None``.
        :meth:`stilt.Simulation.calc_footprint` makes footprints with other
        settings, without writing them.

        Parameters
        ----------
        config : FootprintConfig
            The variant's footprint settings, as :meth:`resolve` returned them.
        sim : runtraj.simulation.Simulation
            The simulation, as the worker gives it: the particle part, which
            reads the particles.
        path : Path or UPath
            Where to write the footprint file.
        """
        if config.grid is None:  # resolve gives every footprint its grid
            raise ValueError(f"The footprint of {sim} has no grid.")
        try:
            foot = _calc_footprint(
                _simulation_particles(sim, config),
                sim.release,
                config,
                sim.variant.name,
                sim.directory,
            )
        except EmptyFootprint:
            foot = None
        _write(path, config, sim.variant, sim.release, foot, sim.realization, self.name)


def _terrain_height(
    config: FootprintConfig, releases: pd.DataFrame, columns: tuple[str, ...]
) -> list[_Finding]:
    """
    Say what goes wrong for the releases above sea level when the particles will have no ``terrain_height``.

    The near-field correction is skipped for such a release, and a
    transform that reads the terrain height (``reads_zsfc``) fails. No
    *columns* means the variant makes no particles, and so no footprint.
    """
    if not columns or "terrain_height" in columns:
        return []
    n_msl = releases.loc[releases["altitude_ref"] == "msl", "release"].nunique()
    reasons = []
    if config.hnf_plume:
        reasons.append("the near-field correction (hnf_plume) is skipped for them")
    kinds = list(
        dict.fromkeys(
            transform_kind(t)
            for t in config.transforms
            if getattr(t, "reads_zsfc", False)
        )
    )
    if kinds:
        noun = "transform fails" if len(kinds) == 1 else "transforms fail"
        reasons.append(f"the {' and '.join(kinds)} {noun} their footprints")
    if not n_msl or not reasons:
        return []
    are = f"{n_msl} release is" if n_msl == 1 else f"{n_msl} releases are"
    return [
        (
            "terrain_height",
            None,
            f"The transport model is not asked for terrain_height, and {are} "
            f"above sea level: {'; '.join(reasons)}. Ask the transport model "
            "for it in config.yaml (HYSPLIT: add zsfc to varsiwant). That "
            "changes the settings folder, so the particles are made again",
        )
    ]


def _transform_findings(
    check: Callable[..., Any], releases: pd.DataFrame, directory: Path | None
) -> list[_Finding]:
    """Return what a transform's own check finds for the releases, as plain tuples."""
    ids = list(dict.fromkeys(str(r) for r in releases["release"]))
    return [
        (str(name), None if release is None else str(release), str(message))
        for name, release, message in check(ids, directory)
    ]


def _mesh(spec: GeometrySpec, directory: Path | None) -> Mesh:
    """
    Return the mesh a geometry spec describes, reading each spec once.

    A relative file starts from *directory*. A file is read again when it
    has changed. The spec in the settings keeps the path as written, and a
    mesh's hash is of its polygons, so moving the project changes no hash.
    """
    modified = None
    if isinstance(spec, FileGeometrySpec):
        if directory is not None:
            spec = spec.model_copy(update={"path": str(absolute(spec.path, directory))})
        try:
            modified = os.stat(spec.path).st_mtime_ns
        except OSError:
            modified = None  # reading it says what is wrong
    return _read_mesh(spec.model_dump_json(), modified)


@functools.lru_cache(maxsize=16)
def _read_mesh(spec: str, modified: int | None) -> Mesh:
    """Return the mesh of a geometry spec given as JSON; *modified* is its file's time, so a changed file is read again."""
    return Mesh.from_spec(_GEOMETRY_SPEC.validate_json(spec))


def _outside(rows: pd.DataFrame, grid: Grid) -> list[_Finding]:
    """List the releases with a release point outside *grid*'s bounds."""
    outside = rows[~grid.contains(rows["longitude"], rows["latitude"])]
    box = (
        f"{grid.xmin:g} to {grid.xmax:g} longitude, "
        f"{grid.ymin:g} to {grid.ymax:g} latitude"
        if grid.is_longlat
        else f"x {grid.xmin:.10g} to {grid.xmax:.10g}, y {grid.ymin:.10g} to {grid.ymax:.10g} "
        f"in {grid.crs}"
    )
    return [
        (
            "grid",
            str(row.release),
            f"longitude {row.longitude:g} and latitude {row.latitude:g} are "
            f"outside the footprint grid ({box})",
        )
        for row in outside.drop_duplicates("release").itertuples()
    ]


__all__ = ["FootprintStage"]
