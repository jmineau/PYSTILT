"""
What STILT computes from a particle table before gridding it: ``flux_sensitivity`` and the near-field correction.

:func:`add_foot` gives each particle its sensitivity to surface fluxes
(``flux_sensitivity``) for a transport model that writes only positions, or with
another mixed-layer height (``pbl_height``). :func:`correct_near_field`
corrects ``flux_sensitivity`` for the thin plume close to the release, as STILT-R's
``calc_plume_dilution`` does. The footprint stage applies both, and
:func:`footprint_particles` chooses which ``flux_sensitivity`` it uses: the transport
model's own, or one :func:`add_foot` computes. A particle file holds what
the model wrote.
"""

from __future__ import annotations

import datetime as dt
import logging
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import xarray as xr
from arlmet.vertical import G
from runtraj import Bounds
from runtraj.models import MetConfig, get_model
from runtraj.particles import particles_metadata
from runtraj.releases import PointRelease, Release
from runtraj.sampling import calc_pbl_height, sample_met
from runtraj.transforms import WEIGHT, apply_transforms

from stilt.footprint.config import FootprintConfig

if TYPE_CHECKING:
    from runtraj.simulation import Simulation
    from runtraj.variant import Variant
    from upath import UPath

logger = logging.getLogger(__name__)

#: Particle columns the near-field plume correction reads (``varsiwant`` must include them).
HNF_PLUME_COLUMNS: tuple[str, ...] = (
    "density",
    "surface_layer_time",
    "vertical_wind_std",
    "lagrangian_timescale",
    "flux_sensitivity",
    "mixed_layer_height",
)

#: Molar mass of dry air, kg/mol.
_MOLAR_MASS_DRY_AIR = 0.02897


def _above_ground(p: pd.DataFrame, start: pd.Series) -> pd.Series:
    """
    Return release heights above sea level (*start*, one per row) as heights above ground.

    The terrain under a release height is the median ``terrain_height`` of the first
    rows of the particles released there: a step after release they have
    moved a little, so the median stands for the terrain at the release
    point. A height below that terrain is the ground.
    """
    first = (
        p.assign(_age=p["age"].abs(), _start=start)
        .sort_values("_age", kind="stable")
        .drop_duplicates(subset="particle")
    )
    terrain = first.groupby("_start")["terrain_height"].median()
    return (start - start.map(terrain)).clip(lower=0.0)


def _mixing_depth(mlht: pd.Series, footprint_depth: float) -> pd.Series | float:
    """Return the depth surface fluxes are mixed through: *footprint_depth* of *mlht*, or *footprint_depth* meters above 1."""
    return footprint_depth * mlht if footprint_depth <= 1 else footprint_depth


def add_foot(
    particles: pd.DataFrame,
    met: Iterable[str | os.PathLike[str]] | xr.Dataset,
    footprint_depth: float,
    pbl_height: str | float | None = None,
    pbl_height_min: float = 0.0,
    z_top: float | None = None,
) -> pd.DataFrame:
    """
    Add ``flux_sensitivity``, each particle's sensitivity to surface fluxes, for a transport model that writes only positions.

    A particle below the depth surface fluxes are mixed through,
    *footprint_depth* times ``mixed_layer_height`` (or *footprint_depth* meters when it is
    above 1), takes up the
    flux for the time it spends there. Its ``flux_sensitivity`` for one output step is
    that time divided by the air in the layer, STILT's footprint (Lin et
    al., 2003)::

        flux_sensitivity = M · t / (ρ̄ · depth)

    in ppm per (µmol m⁻² s⁻¹), with M = 0.02897 kg mol⁻¹, the molar mass of
    dry air, t the time in seconds, and ρ̄ the mean air density below the
    depth. ρ̄ · depth, the mass of air in the layer, is the drop in pressure
    from the ground to the depth over g, from the met files under the
    particle. The time is ``surface_layer_time`` when the table has it. Otherwise the
    particle counts for the whole step when it is below the depth at the
    end of the step, and not at all when it is above. A step is the time
    since the particle's previous row, or since its release for its first
    row, so a release row at ``age = 0`` gets zero.

    The mixed-layer height comes from *pbl_height*. Unset, a ``mixed_layer_height``
    column is used as it is, with ``surface_layer_time``; without one, the met's
    boundary-layer height is sampled. Set, ``mixed_layer_height`` is replaced with the
    height it names, and ``surface_layer_time``, which counts the seconds below the
    model's own layer, is not used. Every model moved its particles with
    its own mixed layer, so a height found here can differ from the one the
    particles were moved with.

    HYSPLIT computes ``flux_sensitivity`` itself in STILT mode, the same way in its
    turbulence steps. :doc:`/development/validation` says how far a
    footprint made from this ``flux_sensitivity`` is from one made from HYSPLIT's. The
    footprint stage calls it when it needs a ``flux_sensitivity`` the particles do not
    have (:func:`stilt.footprint.footprint_particles`), and stores it
    nowhere.

    Parameters
    ----------
    particles : pandas.DataFrame
        Particle table with ``time``, the release time plus ``age``
        seconds. A ``mixed_layer_height`` column (m above ground) is used as it is
        unless *pbl_height* is set.
    met : iterable of path-like, or xarray.Dataset
        ARL met files that cover the particles' times, such as the files
        the run read, or met in another format as one Dataset in
        :func:`arlmet.open_dataset`'s layout (:meth:`runtraj.models.MetConfig.open`
        returns the met of a run either way). It is read on its own levels,
        which start at the ground.
    footprint_depth : float
        Height that surface fluxes are mixed through (``VEGHT`` in HYSPLIT
        and STILT-R): a fraction of the mixed-layer height when 1 or less,
        else meters above ground.
    pbl_height : {"met", "richardson"}, float, or None, default None
        The mixed-layer height: ``"met"`` samples the met's ``PBLH``
        (:func:`runtraj.sampling.sample_met`), ``"richardson"`` finds it from
        the met's profile as HYSPLIT's ``kmixd: 3`` does
        (:func:`runtraj.sampling.calc_pbl_height`), and a number is a fixed
        height in meters. ``None`` uses the particles' ``mixed_layer_height``, or the
        met's ``PBLH`` when they have none.
    pbl_height_min : float, default 0
        Lowest mixed-layer height in meters, for a height found here rather
        than the particles' own, as ``kmix0`` is for HYSPLIT.
    z_top : float, optional
        The top of a HYSPLIT run's domain in meters, which sets the internal
        levels ``"richardson"`` works on, as in that run. ``None`` uses
        HYSPLIT's default, 25000 m. Only ``"richardson"`` reads it.

    Returns
    -------
    pandas.DataFrame
        A copy of *particles* with ``flux_sensitivity``, and ``mixed_layer_height`` when it was
        found here. A row off the met's grid gets NaN, which no footprint
        counts.

    Raises
    ------
    ValueError
        If *particles* has a ``flux_sensitivity`` column already, has no ``time``
        column, or has a row outside the met's times.

    Examples
    --------
    >>> particles = sim.particles.drop(columns="flux_sensitivity")  # doctest: +SKIP
    >>> meta = runtraj.particles.particles_metadata(
    ...     sim.particles_path
    ... )  # doctest: +SKIP
    >>> stilt.footprint.add_foot(
    ...     particles, meta.met_files, footprint_depth=0.5
    ... )  # doctest: +SKIP
    """
    if "flux_sensitivity" in particles.columns:
        raise ValueError(
            "The particles have a flux_sensitivity column already. Drop it first to compute it."
        )
    met = met if isinstance(met, xr.Dataset) else list(met)
    own_mlht = pbl_height is None and "mixed_layer_height" in particles.columns
    out = particles.copy()
    if not own_mlht:
        found = _pbl_height(
            out.drop(columns="mixed_layer_height", errors="ignore"),
            met,
            pbl_height,
            z_top,
        )
        out["mixed_layer_height"] = np.maximum(found, pbl_height_min)
    depth = np.broadcast_to(
        np.asarray(
            _mixing_depth(out["mixed_layer_height"], footprint_depth), dtype=float
        ),
        len(out),
    )
    # The pressure at the ground and at the depth, in one call.
    where = out[["lon", "lat", "time"]]
    ends = pd.concat(
        [where.assign(zagl=0.0), where.assign(zagl=depth)], ignore_index=True
    )
    pres = sample_met(ends, met, ["pressure"], z_top=None)["pressure"].to_numpy()
    air = 100.0 * (pres[: len(out)] - pres[len(out) :]) / G  # kg m⁻²
    if own_mlht and "surface_layer_time" in out.columns:
        seconds = out["surface_layer_time"].to_numpy(dtype=float)
    else:
        below = out["zagl"].to_numpy(dtype=float) < depth
        seconds = np.where(below, _step_seconds(out), 0.0)
    out["flux_sensitivity"] = _MOLAR_MASS_DRY_AIR * seconds / air
    return out


def _pbl_height(
    particles: pd.DataFrame,
    met: list[Any] | xr.Dataset,
    pbl_height: str | float | None,
    z_top: float | None = None,
) -> np.ndarray:
    """Return the mixed-layer height at each row that *pbl_height* names, the met's ``PBLH`` for ``None``."""
    if pbl_height is None or pbl_height == "met":
        return sample_met(particles, met, ["mixed_layer_height"], z_top=None)[
            "mixed_layer_height"
        ].to_numpy()
    if pbl_height == "richardson":
        if z_top is None:
            return calc_pbl_height(particles, met, method="hysplit")
        return calc_pbl_height(particles, met, method="hysplit", z_top=z_top)
    if isinstance(pbl_height, str):
        raise ValueError(
            "pbl_height must be met, richardson, or a height in meters; "
            f"got {pbl_height!r}."
        )
    return np.full(len(particles), float(pbl_height))


def _step_seconds(particles: pd.DataFrame) -> np.ndarray:
    """Return each row's seconds since the particle's previous row, or since its release for its first."""
    elapsed = np.abs(particles["age"].to_numpy(dtype=float))
    number = particles["particle"].to_numpy()
    order = np.lexsort((elapsed, number))
    walked = elapsed[order]
    step = np.diff(walked, prepend=0.0)
    first = np.r_[True, number[order][1:] != number[order][:-1]]
    step[first] = walked[first]
    seconds = np.empty_like(step)
    seconds[order] = step
    return seconds


def correct_near_field(
    particles: pd.DataFrame, release: Release, footprint_depth: float
) -> pd.DataFrame:
    """
    Correct ``flux_sensitivity`` for plume dilution in the hyper-near field, as STILT-R's ``calc_plume_dilution`` does.

    ``flux_sensitivity`` assumes surface fluxes are mixed through the air below
    *footprint_depth*: a fraction of the mixed-layer height when it is 1 or
    less, and a height in meters above ground when it is larger, as HYSPLIT
    reads ``VEGHT``. Close to the release, the plume from the release point is
    thinner than that. Following STILT-R, the plume depth grows from the
    release height with the turbulence each particle meets. While it is
    below that height, ``flux_sensitivity`` is recalculated with the plume
    depth in its place. :func:`stilt.calc_footprint` applies it to any
    model's particles when ``hnf_plume`` is set, so a stored particle file
    holds the uncorrected ``flux_sensitivity``; call it yourself before gridding the
    particles another way, or before ``particles.stilt.enhancement``.

    Needs the columns :data:`HNF_PLUME_COLUMNS`, and the release height:
    ``release_height`` (:func:`runtraj.particles.add_release_heights`) or the altitude of a point
    release. The plume grows from the ground, so for a release whose
    heights are above sea level (``altitude_ref="msl"``) it starts at the
    release height minus the terrain under it, the median ``terrain_height`` of the
    first rows of the particles released there, which must be a column too.

    Parameters
    ----------
    particles : pandas.DataFrame
        Particle table.
    release : Release
        Release the particles were released from.
    footprint_depth : float
        Height that surface fluxes are mixed through (``VEGHT`` in HYSPLIT
        and STILT-R): a fraction of the mixed-layer height when 1 or less,
        else meters above ground.

    Returns
    -------
    pandas.DataFrame
        A copy of *particles* with ``flux_sensitivity`` corrected and the original
        values in ``foot_no_hnf_dilution``.

    Raises
    ------
    ValueError
        If a required column is missing, or the release height is unknown.
    """
    missing = set(HNF_PLUME_COLUMNS) - set(particles.columns)
    if release.altitude_ref == "msl" and "terrain_height" not in particles.columns:
        missing.add("terrain_height")
    if missing:
        raise ValueError(
            "The near-field correction needs the particle columns "
            f"{', '.join(sorted(missing))}."
        )
    r_zagl = release.altitude if isinstance(release, PointRelease) else None

    p = particles.copy()
    p["foot_no_hnf_dilution"] = p["flux_sensitivity"]

    abs_time_s = np.abs(p["age"])
    # STILT-R's plume growth takes surface_layer_time in minutes.
    p["sigma"] = (
        p["surface_layer_time"]
        / 60
        * np.sqrt(2)
        * p["vertical_wind_std"]
        * np.sqrt(
            p["lagrangian_timescale"] * abs_time_s
            + p["lagrangian_timescale"] ** 2
            * np.exp(-abs_time_s / p["lagrangian_timescale"])
            - 1
        )
    )
    p["pbl_mixing"] = _mixing_depth(p["mixed_layer_height"], footprint_depth)

    start_h = p["release_height"] if "release_height" in p.columns else r_zagl
    if start_h is None:
        raise ValueError(
            "The near-field correction needs each particle's release height: "
            "add release_height first (add_release_heights)."
        )
    if release.altitude_ref == "msl":
        # mixed_layer_height and footprint_depth are heights above ground, so the plume is too.
        start_h = _above_ground(p, pd.Series(start_h, index=p.index, dtype=float))
    # The plume grows outward from the release point, so the cumsum must walk
    # each particle track in order of elapsed time since release. That is
    # |time| ascending, which covers forward runs as well as backward ones.
    p["elapsed"] = abs_time_s
    p["plume"] = start_h + (
        p.sort_values("elapsed")
        .groupby("particle", sort=False)["sigma"]
        .cumsum()
        .reindex(p.index)
    )
    p["flux_sensitivity"] = np.where(
        p["plume"] < p["pbl_mixing"],
        _MOLAR_MASS_DRY_AIR / (p["plume"] * p["density"]) * p["surface_layer_time"],
        p["flux_sensitivity"],
    )
    return p.drop(columns=["sigma", "pbl_mixing", "plume", "elapsed"])


def _near_field(
    particles: pd.DataFrame, release: Release, footprint_depth: float
) -> pd.DataFrame:
    """
    Return *particles* with the near-field correction, or as they are when they lack its columns.

    A transport model that writes no ``density``, ``surface_layer_time``, ``vertical_wind_std``,
    ``lagrangian_timescale``, or ``mixed_layer_height`` (or no ``terrain_height``, for a release above sea level)
    gets no correction, and a warning says so.
    """
    needed = set(HNF_PLUME_COLUMNS) | (
        {"terrain_height"} if release.altitude_ref == "msl" else set()
    )
    missing = sorted(needed - set(particles.columns))
    if missing:
        logger.warning(
            "%s: near-field correction skipped: no %s columns",
            release.id,
            ", ".join(missing),
        )
        return particles
    return correct_near_field(particles, release, footprint_depth)


def _weighted(
    particles: pd.DataFrame,
    transforms: Iterable[Any],
    release: Release | None = None,
    directory: str | Path | None = None,
) -> pd.DataFrame:
    """
    Return the particles with *transforms* applied and ``flux_sensitivity`` multiplied by their ``weight``.

    A transform multiplies the ``weight`` column (:mod:`runtraj.transforms`);
    the footprint is gridded from ``flux_sensitivity``, so the two meet here. Returns
    ``particles`` itself when there are no transforms.
    """
    transforms = list(transforms)
    if not transforms:
        return particles
    out = apply_transforms(particles, transforms, release, directory)
    if WEIGHT in out.columns:
        out = out.assign(flux_sensitivity=out["flux_sensitivity"] * out[WEIGHT])
    return out


def footprint_particles(
    particles: pd.DataFrame,
    config: FootprintConfig,
    met_files: Iterable[str | os.PathLike[str]],
    *,
    z_top: float | None = None,
    variant: Variant | None = None,
) -> pd.DataFrame:
    """
    Return the particles a footprint under *config* is made from, with the ``flux_sensitivity`` it uses.

    The particles are returned as they are when they have ``flux_sensitivity`` and
    ``pbl_height`` is unset: the transport model's own ``flux_sensitivity``, such as
    HYSPLIT's. Otherwise PYSTILT computes ``flux_sensitivity`` with ``footprint_depth``,
    ``pbl_height`` and ``pbl_height_min`` (:func:`stilt.footprint.add_foot`),
    in place of the model's, and returns a copy with it. The particles
    passed in are not changed, and the computed ``flux_sensitivity`` is stored
    nowhere: each footprint computes it again.

    Parameters
    ----------
    particles : pandas.DataFrame
        A particle table, such as ``sim.particles``.
    config : FootprintConfig
        The footprint settings.
    met_files : iterable of path-like
        The met files the run read, which a particle file records
        (:func:`runtraj.particles.particles_metadata`). They are read only
        when ``flux_sensitivity`` is computed, and must still be at those paths then.
    z_top : float, optional
        The top of the run's domain, HYSPLIT's ``z_top``, which
        ``pbl_height: richardson`` reads.
    variant : runtraj.variant.Variant, optional
        The variant that made the particles, such as ``sim.variant``. Its
        met opens its files in the format its transport model reads
        (:meth:`runtraj.models.MetConfig.open`), around the particles. Without it
        the files are read as ARL files, as HYSPLIT's are, so pass it for a
        transport model whose met is in another format.

    Returns
    -------
    pandas.DataFrame
        The particles, with ``flux_sensitivity``.

    Raises
    ------
    FileNotFoundError
        If ``flux_sensitivity`` is computed and the run named no met files, or one of
        them is no longer there.

    Examples
    --------
    >>> meta = runtraj.particles.particles_metadata(
    ...     sim.particles_path
    ... )  # doctest: +SKIP
    >>> config = stilt.FootprintConfig(
    ...     grid=grid, pbl_height="richardson"
    ... )  # doctest: +SKIP
    >>> particles = stilt.footprint.footprint_particles(
    ...     sim.particles, config, meta.met_files, variant=sim.variant
    ... )  # doctest: +SKIP
    """
    if not _computes_foot(particles, config):
        return particles
    files = [Path(f) for f in met_files]
    if not files:
        raise FileNotFoundError(
            "The footprint needs a flux_sensitivity computed by PYSTILT, from the met "
            "files the run read, and the run named none."
        )
    gone = [f for f in files if not f.exists()]
    if gone:
        raise FileNotFoundError(
            f"The footprint needs a flux_sensitivity computed by PYSTILT from the met files "
            f"the run read, and {gone[0]} is not there any more"
            f"{f' (nor {len(gone) - 1} more)' if len(gone) > 1 else ''}. Put the "
            "met files back where the run read them."
        )
    had_foot = "flux_sensitivity" in particles.columns
    out = particles.drop(columns="flux_sensitivity") if had_foot else particles
    met = (
        files
        if variant is None
        else variant.met_config.open(files, _particle_bounds(particles))
    )
    out = add_foot(
        out,
        met,
        config.footprint_depth,
        pbl_height=config.pbl_height,
        pbl_height_min=config.pbl_height_min,
        z_top=z_top,
    )
    logger.info(
        "flux_sensitivity computed by PYSTILT from %s and the air below it in the met files "
        "(stilt.footprint.add_foot)%s",
        _mixed_layer(particles, config),
        " in place of the model's flux_sensitivity" if had_foot else "",
    )
    return out


def _particle_bounds(particles: pd.DataFrame) -> Bounds | None:
    """
    Return the smallest box around the particles' longitudes and latitudes, or ``None`` when none is finite.

    Longitudes count modulo 360, so particles on both sides of 180 degrees
    get a box across it (``xmin > xmax``), not one around the globe. A box
    needs a width and a height: particles at one longitude or latitude get
    0.01 degrees on each side; the model adds its own margin.
    """
    lon = particles["lon"].to_numpy(dtype=float)
    lat = particles["lat"].to_numpy(dtype=float)
    keep = np.isfinite(lon) & np.isfinite(lat)
    if not keep.any():
        return None
    ymin, ymax = float(lat[keep].min()), float(lat[keep].max())
    if ymin == ymax:
        ymin, ymax = max(ymin - 0.01, -90.0), min(ymax + 0.01, 90.0)
    # The box starts after the widest gap between the sorted longitudes;
    # when that gap is the one across 180 degrees, it is the plain box.
    lon = np.unique(_to_180(lon[keep]))
    gaps = np.diff(lon, append=lon[0] + 360.0)
    widest = int(np.argmax(gaps))
    xmin, xmax = float(lon[(widest + 1) % lon.size]), float(lon[widest])
    if xmin == xmax:
        xmin, xmax = xmin - 0.01, xmax + 0.01
    return Bounds(xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)


def _to_180(lon: np.ndarray) -> np.ndarray:
    """Return longitudes in degrees from -180 up to 180, those already there as they are."""
    inside = (lon >= -180.0) & (lon < 180.0)
    return np.where(inside, lon, (lon + 180.0) % 360.0 - 180.0)


def _mixed_layer(particles: pd.DataFrame, config: FootprintConfig) -> str:
    """Say where the mixed-layer height of a ``flux_sensitivity`` PYSTILT computes comes from."""
    pbl_height = config.pbl_height
    if pbl_height is None and "mixed_layer_height" in particles.columns:
        return "the model's mixed_layer_height"
    if pbl_height is None or pbl_height == "met":
        found = "the met's PBLH"
    elif pbl_height == "richardson":
        found = "the mixed layer found from the met's profile (HYSPLIT's kmixd 3)"
    else:
        found = f"a mixed layer of {pbl_height:g} m"
    if config.pbl_height_min > 0:
        found += f", at least {config.pbl_height_min:g} m,"
    return found


def stored_particles(
    particles: pd.DataFrame,
    config: FootprintConfig,
    path: Path | UPath | None,
    *,
    start: dt.datetime | pd.Timestamp | None = None,
    z_top: float | None = None,
    variant: Variant | None = None,
) -> pd.DataFrame:
    """
    Return particles read from the file at *path* with the ``flux_sensitivity`` a footprint under *config* uses (:func:`footprint_particles`).

    The met files are read from the particle file's metadata only when
    ``flux_sensitivity`` is computed. For that, particles without ``time`` (the run's
    own, in memory) get it from *start*, the release time, and lose it
    again. *variant*, the variant that made the particles, says how its
    transport model opens the met files (:func:`footprint_particles`).

    Raises
    ------
    ValueError
        If ``flux_sensitivity`` is computed, *variant* is not given, and the particle
        file's transport model reads met that is not in ARL files.
    """
    if not _computes_foot(particles, config):
        return particles
    met_files = []
    if path is not None:
        meta = particles_metadata(path)
        met_files = meta.met_files
        model = meta.settings.get("model", {}).get("name")
        if variant is None and model is not None:
            _refuse_own_met(model, path)
    added_time = "time" not in particles.columns and start is not None
    if added_time:
        particles = particles.assign(
            time=pd.Timestamp(start)
            + pd.to_timedelta(particles["age"].to_numpy(), unit="s")
        )
    out = footprint_particles(
        particles, config, met_files, z_top=z_top, variant=variant
    )
    return out.drop(columns="time") if added_time else out


def _refuse_own_met(model: str, path: Path | UPath) -> None:
    """Refuse to read the met of *model* as ARL files when its met opens its own (:meth:`runtraj.models.MetConfig.open`)."""
    try:
        found = get_model(model)
    except (ImportError, ValueError):  # not installed here: nothing to ask it
        return
    if found.met_config_class.open is not MetConfig.open:
        raise ValueError(
            f"The particles in {path} were made by the transport model "
            f"{model!r}, whose met files are not ARL files. Pass the variant "
            "that made them (variant=sim.variant), so the model opens its met."
        )


def simulation_particles(sim: Simulation, config: FootprintConfig) -> pd.DataFrame:
    """Return a simulation's particles with the ``flux_sensitivity`` a footprint under *config* uses (:func:`stored_particles`)."""
    return stored_particles(
        sim.particles,
        config,
        sim.particles_path,
        start=sim.release.time,
        z_top=getattr(sim.transport, "z_top", None),
        variant=sim.variant,
    )


def variant_footprint(variant: Variant) -> FootprintConfig:
    """
    Return *variant*'s footprint settings, or the defaults when it has no footprint.

    The defaults get the depth of the transport model's own ``flux_sensitivity``, as
    :meth:`stilt.footprint.FootprintStage.resolve` gives it (:func:`model_foot_depth`), so a
    footprint made from particles of a variant without one corrects the
    near field as its run would.
    """
    own = variant.stages.get("footprint")
    if own is not None:
        return own
    own = FootprintConfig.model_validate({})
    depth = model_foot_depth(own, variant.transport.settings())
    return own if depth is None else own.model_copy(update={"footprint_depth": depth})


def _computes_foot(particles: pd.DataFrame, config: FootprintConfig) -> bool:
    """Whether a footprint under *config* is made from a ``flux_sensitivity`` PYSTILT computes: ``pbl_height`` is set, or *particles* have none."""
    return config.pbl_height is not None or "flux_sensitivity" not in particles.columns


def model_foot_depth(
    config: FootprintConfig, model_settings: Mapping[str, Any]
) -> float | None:
    """
    Return the depth the transport model made its ``flux_sensitivity`` with when the footprint uses it, else ``None``.

    The depth is HYSPLIT's ``veght``. A model that records none, or that is
    not asked for ``foot`` (HYSPLIT's ``varsiwant``), or ``pbl_height``
    set, gives ``None``: then PYSTILT computes ``flux_sensitivity`` with
    ``footprint_depth``.
    """
    depth = model_settings.get("veght")
    columns = model_settings.get("varsiwant")
    if config.pbl_height is not None or depth is None:
        return None
    if columns is not None and "foot" not in columns:
        return None
    return float(depth)


__all__ = [
    "HNF_PLUME_COLUMNS",
    "add_foot",
    "correct_near_field",
    "footprint_particles",
    "model_foot_depth",
    "simulation_particles",
    "stored_particles",
    "variant_footprint",
]
