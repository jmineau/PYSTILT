"""
Reading what STILT-R and X-STILT wrote.

STILT-R writes each simulation to its own folder of ``out/by-id``, named by
the simulation id. X-STILT runs STILT-R's code and writes the same layout::

    my_project/
      out/by-id/
        201507050000_-111.85_40.77_5/
          201507050000_-111.85_40.77_5_traj.rds   release time, particles
          201507050000_-111.85_40.77_5_foot.nc    footprint
          CONTROL                                 the release points, run length, met files
          SETUP.CFG                               HYSPLIT's other settings
          stilt.log                               HYSPLIT's log, and STILT-R's notes
      _rslurm_my_project/
        params.RDS                                every run's settings (Slurm runs only)

:func:`read_stilt_r` reads these folders as PYSTILT's releases, particle
tables, and footprints. :func:`import_stilt_r` writes them into an output
directory, in folders named by the settings the files record, so a project
reads them as its own (:class:`stilt.migration.StiltRModel`). The
``.rds`` files are read with the `rdata <https://github.com/vnmabus/rdata>`_
package, which needs no R (``pip install "pystilt[stilt-r]"``).
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd
import xarray as xr
from pydantic import ConfigDict, Field, field_validator, model_validator
from runtraj.config import VARIANT_NAME_RE
from runtraj.exceptions import SimulationError
from runtraj.models import MetConfig, ModelRun, TransportModel
from runtraj.models.hysplit import read_namelist
from runtraj.models.hysplit.config import (
    CONCENTRATION_ONLY_SETTINGS,
    FIXED_SETUP,
    PARTICLE_COLUMNS,
    TRAJECTORY_ONLY_SETTINGS,
    WIND_ERROR_SETTINGS,
    ZI_ERROR_SETTINGS,
    HysplitConfig,
)
from runtraj.output import Output
from runtraj.particles import check_particles
from runtraj.releases import Release
from runtraj.variant import Variant

from stilt._optional import import_optional
from stilt.footprint import FOOTPRINT_STAGE
from stilt.footprint.config import FootprintConfig, footprint_settings
from stilt.footprint.grid import Grid
from stilt.footprint.io import _footprint_array, store_empty_footprint, store_footprint

if TYPE_CHECKING:
    import os

    from runtraj import Bounds
    from runtraj.models.hysplit import ControlFile

#: PYSTILT's names for STILT-R's particle columns: HYSPLIT's codes, renamed
#: as runtraj renames them, and ``xhgt``, the release height STILT-R adds for
#: a column release.
_COLUMNS = {**PARTICLE_COLUMNS, "xhgt": "release_height"}

_TRAJ = "_traj.rds"
_FOOT = "_foot.nc"
_CONTROL = "CONTROL"
_SETUP = "SETUP.CFG"
_LOG = "stilt.log"

#: What STILT-R's simulation_step writes to stilt.log when no particle reached
#: the footprint grid, and it writes no footprint.
_EMPTY_FOOTPRINT = "No non-zero footprint values found within the footprint domain."

#: The entries of STILT-R's SETUP.CFG that are no setting of their own: the
#: number of VARSIWANT columns, the flags for the WINDERR and ZICONTROL
#: files, and KMSL, which the import requires to be 0 (heights above
#: ground).
_SETUP_ONLY = ("ivmax", "winderrtf", "zicontroltf", "kmsl")

#: The transport-error settings, as HYSPLIT, STILT-R and PYSTILT name them.
_ERROR_SETTINGS = WIND_ERROR_SETTINGS + ZI_ERROR_SETTINGS

#: The columns of rslurm's ``params.RDS`` that are read: the footprint's
#: smoothing, and two settings that must match the run's own files.
_PARAMS_COLUMNS = ("smooth_factor", "n_hours", "numpar")


#: The import path of :class:`StiltRModel`, the ``class`` of the ``models:``
#: block of imported STILT-R runs, as their run settings record it.
STILT_R_MODEL = "stilt.migration.StiltRModel"


class StiltRConfig(HysplitConfig):
    """
    The settings of imported STILT-R runs: HYSPLIT's, as STILT-R ran it, and the STILT-R version.

    The settings are :class:`~runtraj.models.hysplit.HysplitConfig`'s,
    under the same names, as STILT-R's files record them (``SETUP.CFG``,
    ``CONTROL``, and the ``.rds`` file; see
    :func:`stilt.migration.import_stilt_r`). Every one must be given:
    none has a default, because an imported run's settings name its folder,
    and a default would stand in for a value no file gave. The
    ``config.yaml`` variant the import returns gives them all, except the
    settings of HYSPLIT's concentration and trajectory modes, which a
    particle-mode run does not record. ``mode`` may be left out or be
    ``particle``: STILT-R ran no other, so any other is refused.
    """

    #: Fields left out of a run's recorded settings. ``version`` is recorded:
    #: it is what tells imported runs of two STILT-R versions apart.
    UNRECORDED: ClassVar[frozenset[str]] = frozenset({"directory"})

    #: Settings of HYSPLIT's other modes. STILT-R ran the particle mode, whose
    #: record has none of them (:meth:`HysplitConfig.settings`), so no file gives them.
    OTHER_MODES: ClassVar[frozenset[str]] = frozenset(
        {"mode", "ichem", *CONCENTRATION_ONLY_SETTINGS, *TRAJECTORY_ONLY_SETTINGS}
    )

    version: str | None = Field(
        None,
        description=(
            "The STILT-R version that made the runs, such as a commit of "
            "uataq/stilt. No STILT-R file records it, so the import is given "
            "it. Recorded with the runs' settings."
        ),
    )

    @field_validator("mode")
    @classmethod
    def _particles_only(cls, mode: str) -> str:
        """Refuse a mode STILT-R never ran: imported runs are all particle runs."""
        if mode != "particle":
            raise ValueError(
                f"mode: {mode} is not read by a stilt-r block, which reads "
                "STILT-R's particle runs only (mode: particle, the default). "
                "Put a variant that runs HYSPLIT in this mode on the hysplit "
                "model."
            )
        return mode

    @model_validator(mode="before")
    @classmethod
    def _every_setting_given(cls, data: Any) -> Any:
        """Require every recorded setting: an imported run has no defaults."""
        if isinstance(data, dict):
            given = cls.UNRECORDED | cls.OTHER_MODES | set(data)
            missing = sorted(set(cls.model_fields) - given)
            if missing:
                raise ValueError(
                    f"An imported STILT-R run gives every setting, and these are "
                    f"missing: {', '.join(missing)}. Copy the variant "
                    "stilt.migration.import_stilt_r returned."
                )
        return data

    @model_validator(mode="after")
    def _refuse_unread_settings(self, info: Any) -> StiltRConfig:
        """Accept STILT-R's ``delt``, ``kagl`` and ``mhrs``: they are what its runs recorded, and nothing is run from them."""
        return self


class StiltRMetConfig(MetConfig):
    """
    The met of imported STILT-R runs, as written under ``mets:`` in ``config.yaml``.

    It is the directory the runs' ``CONTROL`` files name, as they name it.
    The met files need not exist any more; each run's own files are
    recorded in its particle file (``runtraj:met_files``).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    met_path: str = Field(
        ...,
        description=(
            "Directory of the met files the runs read, as their CONTROL files "
            "name it: the met_path of STILT-R's run_stilt.r, or a folder in it."
        ),
    )

    def settings(self) -> dict[str, Any]:
        """Return what an imported run records of its met: the directory, as written."""
        return {"met_path": self.met_path}

    def open(
        self,
        files: Iterable[str | os.PathLike[str]],
        bounds: Bounds | None = None,
    ) -> list[Path]:
        """Return *files*, the ARL met files a run read, as paths; *bounds* is not used."""
        return [Path(f) for f in files]


class StiltRModel(TransportModel[StiltRConfig]):
    """
    The ``stilt-r`` transport model of imported runs, named by its import path (:data:`STILT_R_MODEL`).

    It holds the settings of imported STILT-R runs and runs nothing.
    :meth:`run` fails, so a ``stilt run`` of a release STILT-R did not run
    records a failure for it. It has no executable and no data files of
    its own (``sha256`` and ``data_files`` are ``None``, the base class's
    defaults): STILT-R's version in the settings fixes both.
    """

    name = "stilt-r"
    config_class = StiltRConfig
    met_config_class = StiltRMetConfig
    #: Nothing runs, so no files are written.
    needs_workdir = False

    def version(self, config: StiltRConfig) -> str | None:
        """Return the STILT-R version of *config*, which its settings record too."""
        return config.version

    def columns(self, config: StiltRConfig) -> tuple[str, ...]:
        """Return the particle columns of the imported runs: their ``varsiwant``, by the particle table's names."""
        return tuple(_COLUMNS.get(code, code) for code in config.varsiwant)

    def run(
        self,
        release: Release,
        config: StiltRConfig,
        met: StiltRMetConfig,
        workdir: Path | None = None,
        timeout: int | None = None,
    ) -> ModelRun:
        """
        Fail: STILT-R runs are imported, not run.

        Raises
        ------
        SimulationError
            Always, with ``reason`` ``NOT_RUNNABLE``.
        """
        raise SimulationError(
            f"{release.id}: PYSTILT cannot run STILT-R. A stilt-r variant reads "
            "the runs stilt.migration.import_stilt_r wrote; run the release "
            "with a hysplit variant instead.",
            reason="NOT_RUNNABLE",
        )


def read_stilt_r(
    by_id_dir: str | Path,
    smooth_factor: float | None = None,
    error: bool = False,
) -> Iterator[tuple[Release, pd.DataFrame, xr.DataArray | None]]:
    """
    Read STILT-R or X-STILT ``by-id`` output, one simulation at a time.

    Each folder of *by_id_dir* that holds ``<id>_traj.rds`` is a
    simulation. Its release, particles, and footprint come back as
    PYSTILT's: a :class:`~stilt.Release`, a particle table
    (:doc:`/reference/particles`), and a footprint array, as
    :func:`stilt.read_particles` and :func:`stilt.read_footprint` return
    them. The folders are read in name order, which is time order, and each
    one only when the loop reaches it.

    The release's release points are the ones in the folder's ``CONTROL``
    file, the numbers HYSPLIT read, so a point release's id is the folder's
    name. Its time is the ``.rds`` file's, floored to the minute: a release
    time is to the minute, and ``CONTROL``, the time HYSPLIT ran from,
    gives only the minute as well. A release with one release point is a
    :class:`~stilt.PointRelease`, two heights at one place are a
    :class:`~stilt.ColumnRelease`, and release points at different places,
    such as X-STILT's slant columns, are a :class:`~stilt.MultiPointRelease`.

    The particle columns get runtraj's names: ``indx``, ``time``, ``long``,
    ``lati``, and ``xhgt`` become ``particle``, ``age`` (seconds since
    release, from STILT-R's minutes), ``lon``, ``lat``, and ``release_height``,
    and HYSPLIT's other codes the names runtraj gives them (``foot`` is
    ``flux_sensitivity``, ``samt`` is ``surface_layer_time``, in seconds).
    ``time`` is then the UTC time of each row, the release time plus ``age``.
    ``foot_no_hnf_dilution`` keeps its STILT-R name: the near-field
    correction STILT-R applied stays as it is.

    The footprint is ``<id>_foot.nc``, on the grid its file gives, with
    layers stamped at the release time plus whole hours, as STILT-R stamps
    them (floored to the minute with the release time). Its settings hold
    that grid, ``tres``, and ``smooth_factor``.
    ``tres`` is ``1h``, except for a backward run whose footprint STILT-R
    summed over time (``time_integrate = T``, one layer at the release
    time): that is one layer as long as the run, ``tres`` the run's
    ``n_hours``, stamped at the start of the run. The footprint file does not record ``smooth_factor``.
    It comes from ``params.RDS``, which STILT-R's Slurm runs (rslurm) leave
    in ``_rslurm_<project>/`` beside ``out/``, or else from the
    *smooth_factor* argument. ``params.RDS`` is used only when its
    ``n_hours`` and ``numpar`` are the run's (``CONTROL``, and the HYSPLIT
    settings the ``.rds`` saved). Other ``_foot.nc`` files in the folder,
    such as X-STILT's footprints at other resolutions, are not read.

    Parameters
    ----------
    by_id_dir : str or Path
        The ``by-id`` folder, such as ``my_project/out/by-id``.
    smooth_factor : float, optional
        The ``smooth_factor`` STILT-R made the footprints with, for a project
        without ``params.RDS`` (one run without Slurm). Not needed to read
        folders without a footprint.
    error : bool, default False
        Read the second set of particles a run with transport error saved
        (``particle_error``), the run with perturbed winds, in place of the
        first. STILT-R makes no footprint of it, so the footprint is
        ``None``.

    Yields
    ------
    release : Release
        Where and when the particles were released.
    particles : pandas.DataFrame
        One row per particle per output step, as STILT-R saved them.
    footprint : xarray.DataArray or None
        The footprint, or ``None`` when the folder has no ``<id>_foot.nc``:
        STILT-R made particles only, or no particle reached the grid.

    Raises
    ------
    ImportError
        If the rdata package is not installed.
    FileNotFoundError
        If *by_id_dir* does not exist, no folder in it holds a ``_traj.rds``
        file, or a folder that does has no ``CONTROL`` file.
    ValueError
        When a simulation is read, if its files are not as STILT-R writes
        them: a ``_traj.rds`` without the particle columns or the release
        time, a ``CONTROL`` file that cannot be read, or a footprint on a
        projected grid (only longitude/latitude grids are read) or with
        layers that are not whole hours from the release time. When a
        footprint is read, if its ``smooth_factor`` is not known (no
        ``params.RDS`` and no *smooth_factor*), if ``params.RDS`` disagrees
        with the run's ``n_hours`` or ``numpar``, or if it records a
        ``smooth_factor`` other than *smooth_factor* or more than one. With
        *error*, if a ``.rds`` holds no ``particle_error``.

    Warns
    -----
    UserWarning
        When folders hold a ``_foot.nc`` but no ``_traj.rds``. They are
        skipped: the particles are read from the ``.rds``.

    Notes
    -----
    A run with transport error stores a second set of particles in the same
    ``.rds`` (``particle_error``), which *error* reads. The HYSPLIT
    settings in the ``.rds`` (``params``) are not returned;
    :func:`import_stilt_r` records the settings of each run. X-STILT weights
    ``foot`` by the averaging kernel and pressure weighting after it saves
    the ``.rds``, so its particles are unweighted and its footprint is
    weighted.

    Examples
    --------
    >>> for release, particles, foot in stilt.migration.read_stilt_r(
    ...     "out/by-id"
    ... ):  # doctest: +SKIP
    ...     print(release.id, len(particles), foot is not None)

    A project run on one machine has no ``params.RDS``; give the
    ``smooth_factor`` from its ``run_stilt.r``:

    >>> sims = stilt.migration.read_stilt_r(
    ...     "out/by-id", smooth_factor=1
    ... )  # doctest: +SKIP

    The particles of the transport-error run:

    >>> for release, perturbed, _ in stilt.migration.read_stilt_r(  # doctest: +SKIP
    ...     "out/by-id", error=True
    ... ):
    ...     print(release.id, len(perturbed))
    """
    root, runs = _runs(by_id_dir)
    rdata = import_optional("rdata", "stilt-r")
    params = _rslurm_params(root, rdata)
    return (
        _read_simulation(folder, rdata, params, smooth_factor, error) for folder in runs
    )


def _runs(by_id_dir: str | Path) -> tuple[Path, list[Path]]:
    """
    Return a ``by-id`` folder and its run folders, those that hold ``<id>_traj.rds``, in name order.

    Raises
    ------
    FileNotFoundError
        If *by_id_dir* is not a folder, holds no run, or a run has no
        ``CONTROL`` file.
    """
    root = Path(by_id_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a folder.")
    folders = sorted(p for p in root.iterdir() if p.is_dir())
    runs = [p for p in folders if (p / f"{p.name}{_TRAJ}").is_file()]
    if not runs:
        raise FileNotFoundError(
            f"No folder in {root} holds a STILT-R <id>/<id>{_TRAJ} file. Give "
            "the by-id folder of a STILT-R or X-STILT project, such as "
            "my_project/out/by-id."
        )
    orphans = [p for p in folders if p not in runs and any(p.glob(f"*{_FOOT}"))]
    if orphans:
        warnings.warn(
            f"{len(orphans)} folders of {root} hold a footprint but no {_TRAJ} "
            f"file, and are skipped (the first is {orphans[0].name}).",
            stacklevel=3,
        )
    no_control = [p for p in runs if not (p / _CONTROL).is_file()]
    if no_control:
        raise FileNotFoundError(
            f"{len(no_control)} folders of {root} have no {_CONTROL} file, the "
            f"first {no_control[0]}. The release is read from the {_CONTROL} "
            "file STILT-R writes in every by-id folder."
        )
    return root, runs


def _posixct(obj: Any, attrs: Mapping[str, Any]) -> pd.DatetimeIndex:
    """
    Return R ``POSIXct`` values, seconds since 1970-01-01 UTC, as naive UTC times.

    The value is UTC whatever its ``tzone`` attribute, which only sets how R
    prints it. Times are rounded to the millisecond, below which a float64
    count of seconds holds no more.
    """
    millis = np.round(np.asarray(obj, dtype=float) * 1000)
    # int64 holds no NaN, so NA seconds are cast as 0 and set to NaT after
    times = pd.to_datetime(np.nan_to_num(millis).astype(np.int64), unit="ms")
    return pd.DatetimeIndex(times.where(~np.isnan(millis)))


def _read_rds(path: Path, rdata: Any) -> dict[str, Any]:
    """Return a ``_traj.rds`` file as a dict, with its times as times and its particles as a DataFrame."""
    classes = rdata.conversion.DEFAULT_CLASS_MAP
    constructors = {
        **classes,
        # dplyr leaves the particles a tibble, a data frame to Python.
        "tbl_df": classes["data.frame"],
        "POSIXct": _posixct,
    }
    output = rdata.read_rds(path, constructor_dict=constructors)
    if not isinstance(output, Mapping) or not isinstance(
        output.get("particle"), pd.DataFrame
    ):
        raise ValueError(
            f"{path} is not a STILT-R trajectory file: it holds no particle table."
        )
    return {str(k): v for k, v in output.items()}


def _rslurm_params(
    by_id: Path, rdata: Any
) -> tuple[Path, dict[str, set[float]]] | None:
    """
    Return rslurm's ``params.RDS`` of a STILT-R project, and the values of its columns that are read.

    ``stilt_apply`` hands rslurm one row per simulation, holding every
    argument of ``simulation_step``, and rslurm saves them in
    ``_rslurm_<job name>/params.RDS``. The job name is the project folder's
    name, the folder ``out/`` is in. ``None`` when there is no such file, as
    after a run without Slurm. Columns of R functions (the
    ``before_trajec`` and ``before_footprint`` hooks) cannot be converted,
    so only the columns needed are.
    """
    project = by_id.resolve().parent.parent
    path = project / f"_rslurm_{project.name}" / "params.RDS"
    if not path.is_file():
        return None
    table = rdata.parser.parse_file(path, extension=".rds").object
    convert = rdata.conversion.SimpleConverter().convert
    attrs = rdata.conversion.convert_attrs(table, convert)
    names = [str(name) for name in attrs.get("names", [])]
    if "data.frame" not in [str(c) for c in attrs.get("class", [])]:
        raise ValueError(f"{path} is not a table of STILT-R runs.")
    values = {
        name: {float(v) for v in np.ravel(convert(table.value[names.index(name)]))}
        for name in _PARAMS_COLUMNS
        if name in names
    }
    return path, values


def _smooth_factor(
    foot: Path,
    n_hours: int,
    stored_params: Any,
    rslurm: tuple[Path, dict[str, set[float]]] | None,
    given: float | None,
) -> float:
    """
    Return the ``smooth_factor`` a STILT-R footprint was made with.

    It is rslurm's ``params.RDS`` value when that file's ``n_hours`` is the
    run's ``CONTROL`` value and its ``numpar`` the one HYSPLIT ran (the
    ``.rds`` file's ``params``, when it has them); otherwise the value given.
    """
    if rslurm is None:
        if given is None:
            raise ValueError(
                f"{foot}: the footprint's smooth_factor is not recorded. STILT-R's "
                "Slurm runs record it in _rslurm_<project>/params.RDS beside out/, "
                "and this project has none. Give the value from run_stilt.r: "
                "read_stilt_r(by_id_dir, smooth_factor=1)."
            )
        return given
    path, values = rslurm
    stored = {str(k): v for k, v in (stored_params or {}).items()}
    ran = {"n_hours": float(n_hours)}
    if "numpar" in stored:
        ran["numpar"] = float(np.ravel(stored["numpar"])[0])
    for name, value in ran.items():
        if values.get(name) != {value}:
            recorded = ", ".join(f"{v:g}" for v in sorted(values.get(name, ())))
            raise ValueError(
                f"{foot}: {path} and this run disagree: it gives {name} "
                f"{recorded or 'no value'}, and the run's files give {value:g}. "
                "That params.RDS is not from this run."
            )
    smooth = sorted(values.get("smooth_factor", ()))
    if len(smooth) != 1:
        raise ValueError(
            f"{path} gives smooth_factor {', '.join(f'{v:g}' for v in smooth) or 'no value'}; "
            "one value is needed to read the footprints."
        )
    if given is not None and given != smooth[0]:
        raise ValueError(
            f"smooth_factor={given:g} was given, but {path} records "
            f"{smooth[0]:g} for this project's runs."
        )
    return smooth[0]


def _control(path: Path) -> ControlFile:
    """Return a run's ``CONTROL`` file, read as PYSTILT reads its own."""
    # STILT-R runs HYSPLIT, so its CONTROL file is HYSPLIT's.
    from runtraj.models.hysplit import ControlFile

    try:
        return ControlFile.read(path)
    except (ValueError, IndexError) as error:
        raise ValueError(f"{path} cannot be read as a CONTROL file: {error}") from None


def _release(stored: Any, control: ControlFile, path: Path) -> Release:
    """
    Return the release of a run: its release points from ``CONTROL``, its time from the ``.rds``, floored to the minute.

    STILT-R writes ``CONTROL``'s time to the minute, so HYSPLIT ran from the
    minute; the ``.rds`` keeps the seconds (:func:`_run_time`). Every point
    is released at the first ``run_time`` (``write_control``).
    """
    time = _run_time(stored, path).floor("min")
    return Release.from_points(time, control.locations)


def _run_time(stored: Any, path: Path) -> pd.Timestamp:
    """Return the release time the ``.rds`` saved, with its seconds."""
    stored = {str(k): v for k, v in (stored or {}).items()}
    if "run_time" not in stored:
        raise ValueError(f"{path}: the release has no run_time.")
    return pd.DatetimeIndex(stored["run_time"])[0]


def _particles(stored: pd.DataFrame, release: Release, path: Path) -> pd.DataFrame:
    """Return STILT-R's particle table with PYSTILT's column names and a UTC ``time`` column."""
    particles = stored.rename(columns=_COLUMNS).reset_index(drop=True)
    try:
        check_particles(particles)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from None
    for name in ("particle", "age"):
        particles[name] = particles[name].astype("float64")
    # STILT-R's time and samt are in minutes, as HYSPLIT writes them;
    # PYSTILT's age and surface_layer_time are in seconds.
    for name in ("age", "surface_layer_time"):
        if name in particles.columns:
            particles[name] = particles[name] * 60
    particles["time"] = pd.Timestamp(release.time) + pd.to_timedelta(
        particles["age"].to_numpy(), unit="s"
    )
    return particles


def _axis(centers: np.ndarray, name: str, path: Path) -> tuple[float, float, float]:
    """Return the lower edge, upper edge, and cell size of an axis of cell centers."""
    if centers.size < 2:
        raise ValueError(f"{path}: the footprint needs two {name} cells or more.")
    res = float((centers[-1] - centers[0]) / (centers.size - 1))
    low = round(float(centers[0]) - res / 2, 10)
    high = round(float(centers[-1]) + res / 2, 10)
    # Keep short decimals such as 0.025 exact in the settings. For a cell
    # of 1/60 degree, rounding each step would move the far edge.
    res = round(res, 10)
    if round(low + centers.size * res, 10) != high:
        res = (high - low) / centers.size
    return low, high, res


def _footprint(
    path: Path,
    release: Release,
    backward: bool,
    smooth_factor: float,
    n_hours: int,
) -> xr.DataArray:
    """
    Return a STILT-R ``_foot.nc`` as a PYSTILT footprint.

    STILT-R writes ``foot`` with dimensions ``lon``, ``lat``, and ``time``
    (seconds since 1970-01-01 UTC), at cell centers. The grid is rebuilt from
    the centers and checked against them, so the footprint has the
    coordinates of a PYSTILT footprint on the same grid. Cell sizes can
    be fractions of a degree, such as one arc minute (1/60°). A backward
    footprint STILT-R summed over time has one layer, at the release time;
    it becomes one layer of *n_hours*, layer -1, which starts where the run
    ends.
    """
    with xr.open_dataset(path, decode_times=False) as ds:
        foot = ds["foot"].load()
        crs = str(ds.attrs.get("crs", "+proj=longlat"))
    if not {"lon", "lat"} <= set(foot.dims):
        raise ValueError(
            f"{path}: only footprints on a longitude/latitude grid are read, and "
            f"this one is on {crs!r}. Open it with xarray.open_dataset."
        )
    foot = foot.transpose("time", "lat", "lon")
    lon, lat = foot["lon"].to_numpy(), foot["lat"].to_numpy()
    xmin, xmax, xres = _axis(lon, "lon", path)
    ymin, ymax, yres = _axis(lat, "lat", path)
    grid = Grid(xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, xres=xres, yres=yres)
    x, y = grid.axes
    if not (
        x.shape == lon.shape
        and y.shape == lat.shape
        and np.allclose(x, lon, rtol=0, atol=1e-6 * xres)
        and np.allclose(y, lat, rtol=0, atol=1e-6 * yres)
    ):
        raise ValueError(f"{path}: the footprint's cells are not evenly spaced.")

    # Seconds since 1970 in UTC; the units say so with a trailing "Z".
    times = _posixct(foot["time"].to_numpy(), {}).floor("min")
    offsets = (times - pd.Timestamp(release.time)) / pd.Timedelta(hours=1)
    hours = np.round(offsets.to_numpy(dtype=float))
    if not np.allclose(offsets, hours, rtol=0, atol=1e-6):
        raise ValueError(
            f"{path}: the footprint's layers are not whole hours from the "
            f"release time {release.time}."
        )
    tres = "1h"
    if backward and hours.size == 1 and hours[0] == 0:
        tres, hours = f"{abs(n_hours)}h", np.array([-1.0])
    config = FootprintConfig(grid=grid, smooth_factor=smooth_factor, tres=tres)
    values = foot.to_numpy().astype("float64")
    return _footprint_array(values, hours.astype(int), release, config, "", x, y)


def _read_simulation(
    folder: Path,
    rdata: Any,
    rslurm: tuple[Path, dict[str, set[float]]] | None,
    smooth_factor: float | None,
    error: bool = False,
) -> tuple[Release, pd.DataFrame, xr.DataArray | None]:
    """Return the release, particles, and footprint of one ``by-id`` folder, or the release and its error particles."""
    traj = folder / f"{folder.name}{_TRAJ}"
    output = _read_rds(traj, rdata)
    control = _control(folder / _CONTROL)
    release = _release(output.get("receptor"), control, traj)
    if error:
        return release, _error_particles(output, release, traj), None
    particles = _particles(output["particle"], release, traj)
    foot = _folder_footprint(
        folder, release, particles, control, output, rslurm, smooth_factor
    )
    return release, particles, foot


def _error_particles(
    output: Mapping[str, Any], release: Release, path: Path
) -> pd.DataFrame:
    """Return the particles of a run's transport-error set, with PYSTILT's column names."""
    stored = output.get("particle_error")
    if not isinstance(stored, pd.DataFrame):
        raise ValueError(
            f"{path} holds no transport-error particles (particle_error): "
            "STILT-R ran it without wind or mixed-layer errors."
        )
    return _particles(stored, release, path)


def _folder_footprint(
    folder: Path,
    release: Release,
    particles: pd.DataFrame,
    control: ControlFile,
    output: Mapping[str, Any],
    rslurm: tuple[Path, dict[str, set[float]]] | None,
    smooth_factor: float | None,
) -> xr.DataArray | None:
    """Return a folder's ``<id>_foot.nc`` as a PYSTILT footprint, or ``None`` when it has none."""
    foot_path = folder / f"{folder.name}{_FOOT}"
    if not foot_path.is_file():
        return None
    smooth = _smooth_factor(
        foot_path, control.n_hours, output.get("params"), rslurm, smooth_factor
    )
    # STILT-R reads the run's direction the same way (calc_footprint).
    backward = bool(np.median(particles["age"]) < 0)
    return _footprint(foot_path, release, backward, smooth, control.n_hours)


def import_stilt_r(
    by_id_dir: str | Path,
    output_dir: str | Path,
    version: str,
    *,
    name: str = "stilt-r",
    smooth_factor: float | None = None,
    met_path: str | None = None,
) -> tuple[list[Release], dict[str, Any]]:
    """
    Write the runs of a STILT-R or X-STILT ``by-id`` folder into a PYSTILT output directory.

    Each run's particles and footprint, as :func:`read_stilt_r` reads them,
    go to the folders of a variant whose model is ``stilt-r``, a ``models:``
    block with ``class: stilt.migration.StiltRModel``
    (:class:`~stilt.migration.StiltRModel`). A project whose
    ``config.yaml`` has that variant reads them as its own results:
    ``project.status``, ``project.particles``, ``project.footprints``, and
    ``project.jacobian``. The import returns the releases, and the variant
    and its met as the blocks of a config (``mets``, ``models``, ``stages``,
    ``variants``), for :meth:`stilt.Project.init` or, written with
    ``yaml.safe_dump``, ``config.yaml``. A run released at a time with
    seconds is released at the minute (:func:`read_stilt_r`), and a
    warning says how many were.

    Every folder of an output directory is named by the hash of its
    settings, and an imported run's settings are only what STILT-R's files
    record, never a default standing in for a value they do not give:

    - HYSPLIT's settings from each run's ``SETUP.CFG``; ``n_hours``,
      ``w_option``, ``z_top``, and ``emisshrs`` from its ``CONTROL``; and
      ``ziscale`` from its ``ZICONTROL`` file when ``SETUP.CFG`` says
      STILT-R wrote one (``ZICONTROLTF``), else 1 (no scaling).
    - The footprint's ``hnf_plume`` from the particles: STILT-R's near-field
      correction adds the ``foot_no_hnf_dilution`` column. The particles are
      stored with that column as ``flux_sensitivity``, uncorrected, as PYSTILT stores
      its own runs; the footprint applies the correction.
    - The met: the directory the ``CONTROL`` files name, as they name it.
      Each run's met files are recorded in its particle file, and need not
      exist any more.
    - The footprint's grid and ``tres`` from ``<id>_foot.nc``, and
      its ``smooth_factor`` from ``params.RDS`` or *smooth_factor*, as
      :func:`read_stilt_r` reads them.
    - The STILT-R version, which no file records: *version*.

    The second set of particles of a run with transport error
    (``particle_error``) goes to the folder of a second variant,
    ``<name>-err``, with the wind and mixed-layer error settings STILT-R
    saved with it (``particle_error_params``). It has particles only:
    STILT-R makes no footprint of them. A run whose ``stilt.log`` says that
    no particle reached the footprint grid gets an empty footprint, as a
    PYSTILT run would. Results already in the output directory are kept, so
    an import can be run again after more STILT-R runs finish.

    Parameters
    ----------
    by_id_dir : str or Path
        The ``by-id`` folder, such as ``my_project/out/by-id``.
    output_dir : str or Path
        The output directory, as ``output:`` in ``config.yaml`` names it.
    version : str
        The STILT-R version that made the runs, such as the commit of
        uataq/stilt the project was made from (``git rev-parse --short
        HEAD`` in a STILT-R project folder).
    name : str, default "stilt-r"
        Name of the variant and of its met. The transport-error variant is
        ``<name>-err``.
    smooth_factor : float, optional
        The ``smooth_factor`` STILT-R made the footprints with, for a project
        without ``params.RDS``, as for :func:`read_stilt_r`.
    met_path : str, optional
        The met directory to record when the ``CONTROL`` files name more than
        one, such as STILT-R's ``met_path`` with its files in yearly
        folders. Every directory they name must be in it.

    Returns
    -------
    releases : list of Release
        The releases of the runs, in folder order, for
        :meth:`stilt.Project.add_releases`.
    config : dict
        The blocks that name the imported folders:
        ``Project.init(path, releases, output=output_dir, **config)`` makes a
        project that reads them.

    Raises
    ------
    ImportError
        If the rdata package is not installed.
    FileNotFoundError
        As :func:`read_stilt_r` raises it, or if a run has no ``SETUP.CFG``
        or no ``ZICONTROL`` file that its ``SETUP.CFG`` says it has.
    ValueError
        As :func:`read_stilt_r` raises it, or if *name* is not a variant
        name; if two runs were made with different settings, which is said
        by name (import each set from a ``by-id`` folder of its own, under a
        name of its own); if ``SETUP.CFG`` holds a setting PYSTILT does not
        have, or ``KMSL`` other than 0 (heights above sea level); if the
        ``CONTROL`` files name several met directories and *met_path* is not
        given or does not hold them all; or if ``SETUP.CFG`` and the
        ``.rds`` disagree on whether a run had transport error.

    Examples
    --------
    >>> releases, config = stilt.migration.import_stilt_r(  # doctest: +SKIP
    ...     "my_project/out/by-id", "output", version="1d936c1"
    ... )
    >>> print(yaml.safe_dump(config, sort_keys=False))  # doctest: +SKIP
    mets:
      stilt-r:
        met_path: /data/hrrr
    models:
      stilt-r:
        class: stilt.migration.StiltRModel
    variants:
      stilt-r:
        model: stilt-r
        met: stilt-r
        version: 1d936c1
        capemin: -1
        ...
    >>> project = stilt.Project.init(  # doctest: +SKIP
    ...     "my_project_py", releases, output="output", **config
    ... )
    """
    if not VARIANT_NAME_RE.fullmatch(name):
        raise ValueError(
            f"name {name!r} must be a variant name, matching {VARIANT_NAME_RE.pattern}."
        )
    root, runs = _runs(by_id_dir)
    controls = {folder: _control(folder / _CONTROL) for folder in runs}
    recorded = {folder: _hysplit_settings(folder, controls[folder]) for folder in runs}
    first = runs[0]
    for folder in runs[1:]:
        _agree(
            recorded[first][0], recorded[folder][0], "HYSPLIT settings", first, folder
        )
    met = StiltRMetConfig(met_path=_met_path(list(controls.values()), met_path))
    rdata = import_optional("rdata", "stilt-r")
    rslurm = _rslurm_params(root, rdata)
    output = Output(output_dir)

    # The first run's variants, and its folder; every later run must have
    # the same settings.
    made: dict[str, tuple[Variant, Path]] = {}
    # The first footprint's settings, and its folder.
    first_foot: tuple[FootprintConfig, Path] | None = None
    empty: list[Release] = []
    floored: list[Release] = []
    releases = []
    for folder in runs:
        hysplit, winderrtf = recorded[folder]
        control = controls[folder]
        traj = folder / f"{folder.name}{_TRAJ}"
        stored = _read_rds(traj, rdata)
        release = _release(stored.get("receptor"), control, traj)
        releases.append(release)
        if _run_time(stored.get("receptor"), traj) != release.time:
            floored.append(release)
        log = folder / _LOG

        particles = _particles(stored["particle"], release, traj)
        hnf_plume = "foot_no_hnf_dilution" in particles.columns
        particles = _uncorrected(particles)
        settings = {**hysplit, **dict.fromkeys(_ERROR_SETTINGS)}
        base = _variant(made, name, name, met, settings, version, folder)
        _write_particles(output, base, release, particles, control, log)

        foot = _folder_footprint(
            folder, release, particles, control, stored, rslurm, smooth_factor
        )
        if foot is not None:
            # STILT-R's footprints are made from HYSPLIT's foot, so the
            # depth is the run's veght, as the footprint stage resolves it.
            foot_config = foot.stilt.config.model_copy(
                update={"hnf_plume": hnf_plume, "footprint_depth": hysplit["veght"]}
            )
            first_foot = first_foot or (foot_config, folder)
            _agree(
                footprint_settings(first_foot[0]),
                footprint_settings(foot_config),
                "footprint settings",
                first_foot[1],
                folder,
            )
            with_foot = _with_footprint(base, first_foot[0])
            if _missing(output, "footprint", with_foot, release.id):
                store_footprint(output, with_foot, foot)
        elif log.is_file() and _EMPTY_FOOTPRINT in log.read_text(errors="replace"):
            empty.append(release)

        if stored.get("particle_error") is None:
            if winderrtf:
                raise ValueError(
                    f"{folder / _SETUP} says the run had transport error "
                    f"(WINDERRTF={winderrtf}), and {traj.name} holds no "
                    "particle_error."
                )
            continue
        errors, recorded_tf = _error_settings(stored.get("particle_error_params"), traj)
        if recorded_tf != winderrtf:
            raise ValueError(
                f"{folder / _SETUP} gives WINDERRTF={winderrtf}, and the "
                f"particle_error_params of {traj.name} {recorded_tf}."
            )
        perturbed = _uncorrected(_error_particles(stored, release, traj))
        error_settings = {**hysplit, **errors}
        error = _variant(
            made, f"{name}-err", name, met, error_settings, version, folder
        )
        _write_particles(output, error, release, perturbed, control, log)

    printed = [made[name][0]]
    if first_foot is not None:
        printed[0] = _with_footprint(printed[0], first_foot[0])
        for release in empty:
            if _missing(output, "footprint", printed[0], release.id):
                store_empty_footprint(output, printed[0], release)
    if f"{name}-err" in made:
        printed.append(made[f"{name}-err"][0])
    config: dict[str, Any] = {
        "mets": {name: met.settings()},
        "models": {StiltRModel.name: {"class": STILT_R_MODEL}},
    }
    footprints = any("footprint" in v.stages for v in printed)
    if footprints:
        config["stages"] = {"footprint": {"class": FOOTPRINT_STAGE}}
    config["variants"] = {v.name: _variant_entry(v, footprints) for v in printed}
    if floored:
        warnings.warn(
            f"{len(floored)} of {len(releases)} runs were released at a time with "
            f"seconds, floored to the minute (the first: {floored[0].id}).",
            stacklevel=2,
        )
    return releases, config


def _uncorrected(particles: pd.DataFrame) -> pd.DataFrame:
    """Return STILT-R's particles with ``flux_sensitivity`` before its near-field correction, as PYSTILT stores particles."""
    if "foot_no_hnf_dilution" not in particles.columns:
        return particles
    return particles.assign(flux_sensitivity=particles["foot_no_hnf_dilution"]).drop(
        columns="foot_no_hnf_dilution"
    )


def _hysplit_settings(folder: Path, control: ControlFile) -> tuple[dict[str, Any], int]:
    """
    Return the HYSPLIT settings a run's ``SETUP.CFG``, ``CONTROL``, and ``ZICONTROL`` record, and its ``WINDERRTF``.

    STILT-R writes ``SETUP.CFG`` again for its transport-error run, the same
    but for ``WINDERRTF``, so that flag is returned on its own. STILT-R
    writes no ``SEED``: HYSPLIT seeded its random numbers itself, which is
    ``seed: null``. The entries of
    :data:`~runtraj.models.hysplit.config.FIXED_SETUP` (``ICHEM`` and
    ``IDSP``) are left out: every run writes them, and they are no settings.
    """
    path = folder / _SETUP
    if not path.is_file():
        raise FileNotFoundError(
            f"{folder} has no {_SETUP}, which holds the HYSPLIT settings of its run."
        )
    setup = read_namelist(path)
    setup = {k: v for k, v in setup.items() if k not in FIXED_SETUP}
    unknown = sorted(set(setup) - set(StiltRConfig.model_fields) - set(_SETUP_ONLY))
    if unknown:
        raise ValueError(
            f"{path} holds {', '.join(k.upper() for k in unknown)}, which "
            "PYSTILT has no setting for, so the run's settings cannot be "
            "recorded in full."
        )
    if setup.get("kmsl", 0) != 0:
        raise ValueError(
            f"{path} gives KMSL={setup['kmsl']}: release heights above sea "
            "level. The import reads heights above ground only."
        )
    settings = {k: v for k, v in setup.items() if k not in _SETUP_ONLY}
    settings.setdefault("seed", None)
    settings.update(
        n_hours=control.n_hours,
        w_option=control.w_option,
        z_top=control.z_top,
        emisshrs=control.emisshrs,
        ziscale=_ziscale(folder, setup) if setup.get("zicontroltf") else 1.0,
    )
    return settings, int(setup.get("winderrtf", 0))


def _ziscale(folder: Path, setup: Mapping[str, Any]) -> list[float]:
    """Return the hourly mixed-layer factors of a run's ``ZICONTROL`` file: a count, then the factors."""
    path = folder / "ZICONTROL"
    if not path.is_file():
        raise FileNotFoundError(
            f"{folder / _SETUP} gives ZICONTROLTF={setup['zicontroltf']}, and "
            f"{folder} has no ZICONTROL file."
        )
    values = path.read_text().split()
    factors = [float(v) for v in values[1:]]
    if not values or int(float(values[0])) != len(factors):
        raise ValueError(
            f"{path} does not give as many factors as its first line says."
        )
    return factors


def _error_settings(params: Any, path: Path) -> tuple[dict[str, float | None], int]:
    """
    Return the transport-error settings STILT-R saved with a run (``particle_error_params``), and its ``winderrtf``.

    An unset setting is R's ``NA``, which is ``None``.
    """
    stored = {str(k): v for k, v in (params or {}).items()}
    missing = [k for k in (*_ERROR_SETTINGS, "winderrtf") if k not in stored]
    if missing:
        raise ValueError(f"{path}: particle_error_params has no {', '.join(missing)}.")
    values: dict[str, float | None] = {}
    for key in (*_ERROR_SETTINGS, "winderrtf"):
        value = np.ma.masked_invalid(
            np.ma.ravel(np.ma.asarray(stored[key], dtype=float))
        )
        values[key] = None if value.size == 0 or value.mask.any() else float(value[0])
    winderrtf = values.pop("winderrtf")
    return values, 0 if winderrtf is None else int(winderrtf)


def _met_path(controls: list[ControlFile], given: str | None) -> str:
    """Return the met directory to record: the one the runs' ``CONTROL`` files name, or *given*, which must hold them all."""
    directories = sorted({str(f.parent) for c in controls for f in c.met_files})
    if given is None:
        if len(directories) == 1:
            return directories[0]
        raise ValueError(
            f"The runs' CONTROL files name {len(directories)} met directories "
            f"({', '.join(directories[:3])}{', ...' if len(directories) > 3 else ''}). "
            "Give the folder that holds them as met_path=, such as the "
            "met_path of run_stilt.r."
        )
    outside = [d for d in directories if not Path(d).is_relative_to(given)]
    if outside:
        raise ValueError(
            f"{outside[0]}, a met directory a CONTROL file names, is not in "
            f"met_path {given}."
        )
    return str(Path(given))


def _variant(
    made: dict[str, tuple[Variant, Path]],
    name: str,
    met_name: str,
    met: StiltRMetConfig,
    settings: dict[str, Any],
    version: str,
    folder: Path,
) -> Variant:
    """
    Return the variant of a run's settings, checked against the first run's.

    The first run's variant is kept in *made* under *name*.

    Raises
    ------
    ValueError
        If the settings are not valid, or not the first run's.
    """
    try:
        config = StiltRConfig.model_validate({**settings, "version": version})
    except ValueError as error:
        raise ValueError(
            f"{folder}: the run's settings are not valid HYSPLIT settings: {error}"
        ) from None
    variant = Variant(
        name=name,
        met=met_name,
        met_config=met,
        transport=config,
        model=STILT_R_MODEL,
    )
    if name not in made:
        made[name] = (variant, folder)
    first, first_folder = made[name]
    _agree(first.run_settings, variant.run_settings, "settings", first_folder, folder)
    return first


def _with_footprint(variant: Variant, footprint: FootprintConfig) -> Variant:
    """Return *variant* with the footprint stage, under the settings *footprint*."""
    return dataclasses.replace(
        variant,
        stages={"footprint": footprint},
        stage_classes={"footprint": FOOTPRINT_STAGE},
    )


def _agree(
    first: Mapping[str, Any],
    other: Mapping[str, Any],
    what: str,
    first_folder: Path,
    folder: Path,
) -> None:
    """Raise when two runs' settings differ, naming the first setting that does."""
    keys = sorted(
        k for k in first.keys() | other.keys() if first.get(k) != other.get(k)
    )
    if keys:
        key = keys[0]
        raise ValueError(
            f"{folder.name} and {first_folder.name} were made with different "
            f"{what}: {key} is {other.get(key)!r} and {first.get(key)!r}. The "
            "runs of one import share their settings: import each set from a "
            "by-id folder of its own, under a name of its own."
        )


def _missing(output: Output, kind: str, variant: Variant, release_id: str) -> bool:
    """Whether a release's result of *kind* is not in the output directory yet."""
    path = output.path(kind, variant, release_id)
    return path is None or not path.exists()


def _write_particles(
    output: Output,
    variant: Variant,
    release: Release,
    particles: pd.DataFrame,
    control: ControlFile,
    log: Path,
) -> None:
    """Write a run's particles, with the met files its ``CONTROL`` names and its ``stilt.log``, unless they are there."""
    if not _missing(output, "particles", variant, release.id):
        return
    output.write_result(variant, release, particles, control.met_files)
    if log.is_file():
        output.write_log(variant, release.id, log.read_text(errors="replace"))


def _variant_entry(variant: Variant, footprints: bool) -> dict[str, Any]:
    """
    Return a variant as ``config.yaml`` names its folders: the keys of each ``_settings.yaml``.

    With *footprints*, the config has a footprint stage, so a variant
    without a footprint sets the stage to null.
    """
    settings = variant.transport.settings()
    entry: dict[str, Any] = {
        "model": StiltRModel.name,
        "met": variant.met,
        "version": settings.pop("version"),
    }
    entry.update({k: settings[k] for k in sorted(settings)})
    if "footprint" in variant.stages:
        written = variant.stages["footprint"].model_dump(
            mode="json", exclude={"geometry_hash"}
        )
        entry["stages"] = {"footprint": written}
    elif footprints:
        entry["stages"] = {"footprint": None}
    return entry


__all__ = [
    "STILT_R_MODEL",
    "StiltRConfig",
    "StiltRMetConfig",
    "StiltRModel",
    "import_stilt_r",
    "read_stilt_r",
]
