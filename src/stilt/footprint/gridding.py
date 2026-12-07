"""
Calculating a footprint from particles, as STILT-R's ``calc_footprint`` does.

Footprints match STILT-R at ``rtol=1e-7`` per cell, except on a projected
grid, where the smoothing (``_compute_kernel_bandwidths``) and the test for
the early-time interpolation (``_interpolate_early_timesteps``) differ on
purpose, in the smoothing of a cloud across 180 degrees on a grid that
goes all the way around (``_unwrap_around_cloud``,
``_fold_padding_around_the_globe``), for particles across 180 degrees
from the edge of a regional grid (``_onto_padded_axis``), and in the
early-time interpolation of a particle that crosses 180 degrees
(``_interpolate_longitudes``). A global grid keeps the longitudes it is
written with (0 to 360), where STILT-R labels it from -180 to 180.
Footprints are also made on grids STILT-R cannot use, such as -10 to 190
degrees. Run the ``fidelity`` tests before merging any change to this module.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from runtraj.particles import check_particles
from runtraj.releases import Release
from runtraj.spatial import haversine_km

from stilt.exceptions import EmptyFootprint
from stilt.footprint.config import FootprintConfig
from stilt.footprint.foot import _near_field, _weighted
from stilt.footprint.grid import Grid, _east_edge, _grid_cell_starts, _is_longlat
from stilt.particles import _need_foot

from .io import _footprint_array


def _make_gauss_kernel(rs: tuple[float, float], sigma: float) -> np.ndarray:
    """2D Gaussian smoothing kernel on a physical-unit grid, normalized to sum=1."""
    if sigma == 0:
        return np.array([[1.0]])
    d = 3 * sigma
    nx = 1 + 2 * int(np.floor(d / rs[0]))
    ny = 1 + 2 * int(np.floor(d / rs[1]))
    x = (np.arange(nx) - nx // 2) * rs[0]
    y = (np.arange(ny) - ny // 2) * rs[1]
    xx, yy = np.meshgrid(x, y, indexing="ij")
    m = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    w = m / m.sum()
    return np.where(np.isnan(w), 1.0, w)


#: The particle columns a footprint is made from. STILT-R's ``simulation_step``
#: passes ``calc_footprint`` only these (``footprint_varsiwant``), so the rows the
#: early-time interpolation inserts have no missing values and are kept.
_FOOTPRINT_INPUTS = ("particle", "age", "lon", "lat", "flux_sensitivity")


#: How far a particle's first row may be from its release point, in km, before
#: the particles are taken to come from another release: a margin, plus
#: 100 m/s (6 km a minute, jet-stream speed) for the minutes to that row.
_RELEASE_MARGIN_KM = 10.0
_MAX_KM_PER_MINUTE = 6.0


def _check_particles_for_footprint(particles: pd.DataFrame, release: Release) -> None:
    """
    Refuse a particle table that would give a wrong footprint, and warn about rows left out.

    Refused: an infinite ``flux_sensitivity``; two rows of one particle at one ``age``
    (a table concatenated twice, or several releases' particles); a
    ``time`` column that does not equal the release time plus ``age``
    (another release's time, or ``age`` in minutes or hours); and first
    positions farther from every release point than the particles could
    have gone by then (another release's place). Rows with no ``particle``,
    ``age``, ``lon``, ``lat`` or ``flux_sensitivity`` are left out of the footprint, with a
    warning that counts them.
    """
    p = particles.loc[:, list(_FOOTPRINT_INPUTS)]
    n_inf = int(np.isinf(p["flux_sensitivity"].to_numpy(dtype=float)).sum())
    if n_inf:
        raise ValueError(
            f"flux_sensitivity is infinite on {n_inf:,} of {len(p):,} particle rows; a "
            "footprint needs a finite flux_sensitivity on every row."
        )
    missing = p.isna()
    n_missing = int(missing.any(axis=1).sum())
    if n_missing:
        columns = ", ".join(c for c in _FOOTPRINT_INPUTS if missing[c].any())
        warnings.warn(
            f"{release.id}: {n_missing:,} of {len(p):,} particle rows have no "
            f"{columns} and are left out of the footprint.",
            stacklevel=4,
        )
    p = p.dropna()
    if p.empty:
        return
    repeated = p.duplicated(["particle", "age"])
    if repeated.any():
        first = p[repeated].iloc[0]
        raise ValueError(
            f"{int(repeated.sum()):,} particle rows repeat a particle at an age it "
            f"already has, the first particle {first['particle']:g} at age "
            f"{first['age']:g}. A particle has one row per time step: give one "
            "release's particles, from one run, once."
        )
    _check_release_time(particles, release)
    _check_release_point(p, release)


def _check_release_time(particles: pd.DataFrame, release: Release) -> None:
    """Refuse particles whose ``time`` minus ``age`` is not the release time; a table without ``time`` passes."""
    if "time" not in particles.columns or not pd.api.types.is_datetime64_any_dtype(
        particles["time"]
    ):
        return
    time = particles["time"]
    if time.dt.tz is not None:
        time = time.dt.tz_convert("UTC").dt.tz_localize(None)
    released = (time - pd.to_timedelta(particles["age"], unit="s")).dropna()
    if released.empty:
        return
    release_time = pd.Timestamp(release.time)
    off = (released - release_time).abs() >= pd.Timedelta(minutes=1)
    if not off.any():
        return
    if released.max() - released.min() < pd.Timedelta(minutes=1):
        raise ValueError(
            f"These particles were released at {released.iloc[0]:%Y-%m-%d %H:%M} "
            f"(their time minus age), not at the release's time, "
            f"{release_time:%Y-%m-%d %H:%M}. Give the release they were "
            "released from."
        )
    raise ValueError(
        f"age does not agree with time on {int(off.sum()):,} of {len(off):,} "
        "particle rows: time is the release time plus age, and age is in "
        "seconds since release. Is age in minutes or hours?"
    )


def _check_release_point(p: pd.DataFrame, release: Release) -> None:
    """Refuse particles whose first positions are farther from every release point than they could have gone."""
    first = (
        p.assign(_age=p["age"].abs())
        .sort_values("_age", kind="stable")
        .drop_duplicates(subset="particle")
    )
    points = np.asarray(release.coords(), dtype=float)
    distance = haversine_km(
        first["lon"].to_numpy(dtype=float)[:, None],
        first["lat"].to_numpy(dtype=float)[:, None],
        points[None, :, 0],
        points[None, :, 1],
    ).min(axis=1)
    median = float(np.median(distance))
    minutes = float(np.median(first["_age"])) / 60
    if median > _RELEASE_MARGIN_KM + _MAX_KM_PER_MINUTE * minutes:
        where = "release point" if len(points) == 1 else "nearest release point"
        raise ValueError(
            f"These particles' first positions, {minutes:g} minutes from release, "
            f"are a median {median:,.0f} km from the release's {where}, farther "
            "than particles travel in that time. Give the release they were "
            "released from."
        )


def _r_seq(start: float, stop: float, by: float) -> np.ndarray:
    """Return R's ``seq(start, stop, by = by)``: ``start + (0:n) * by``, capped at ``stop``."""
    n = int((stop - start) / by + 1e-10)
    return np.minimum(start + np.arange(n + 1) * by, stop)


def _interpolation_times(time_sign: int) -> np.ndarray:
    """
    Return STILT-R's interpolation times for the first 100 minutes, in minutes.

    They are built as R builds them, so they match STILT-R's to the last bit:
    R's ``seq(0, 10, by = 0.1)`` holds ``2.9000000000000004``, not ``2.9``.
    A position interpolated at a time one bit off can fall in the next grid
    cell, which moves that step's ``flux_sensitivity`` with it.
    """
    times = np.concatenate(
        [_r_seq(0, 10, 0.1), _r_seq(10.2, 20, 0.2), _r_seq(20.5, 100, 0.5)]
    )
    return times * time_sign


def _wrap_longitudes(lon: Any, *, west: Any = 0.0) -> Any:
    """Return *lon* shifted by whole turns into ``[west, west + 360)``; both are numbers, arrays, or Series."""
    return (((lon - west) % 360) + 360) % 360 + west


def _onto_padded_axis(lon: pd.Series, *, west: float, east: float) -> pd.Series:
    """
    Return *lon*, each longitude off ``[west, east)`` moved by whole turns when that puts it on.

    Particles are written from -180 to 180, and the padded axis, the grid
    and the padding smoothing reaches across, can pass 180 degrees. On a
    grid from 170 to 190 a particle written at -175 is at 185. A grid from
    -180 to -170 is padded to west of -180, and a particle written at 179.9
    is in that padding, as -180.1. Longitudes already on
    the axis are returned as they are, to the last bit, so only a padded
    axis that passes 180 degrees gets a different footprint.
    """
    turned = _wrap_longitudes(lon, west=west)
    move = ((lon < west) | (lon >= east)) & (turned < east)
    return lon.where(~move, turned)


def _interpolate_early_timesteps(
    p: pd.DataFrame,
    *,
    xres: float,
    yres: float,
    time_sign: int,
    crs: str = "+proj=longlat",
) -> pd.DataFrame:
    """
    Add interpolated positions in the first 100 minutes when particles jump grid cells.

    Near the release, particles can move more than a grid cell per output
    step. When the median step does, along either axis of the grid,
    positions and ``flux_sensitivity`` are linearly interpolated onto finer times (every
    0.1 min to 10 min, 0.2 min to 20 min, and 0.5 min to 100 min). ``flux_sensitivity``
    is then rescaled so each of those three windows keeps its total, as
    STILT-R does.

    *p* holds longitudes and latitudes in degrees. On a projected *crs* the
    steps are measured on the grid, from the particles' positions projected
    to it, so they compare with *xres* and *yres* in its units. STILT-R
    compares the steps in degrees with the cell size in the grid's units,
    which on a grid in meters never interpolates. The interpolation itself
    is done in degrees on any grid.

    Longitudes are interpolated the short way round
    (``_interpolate_longitudes``): a step from 179.99 to -179.97 passes
    180, not 0. The positions added are from -180 to 180, as HYSPLIT writes
    them. On a longitude/latitude grid a step is
    measured the short way round as well. STILT-R interpolates and measures
    the longitudes as written, so a step across the seam is taken through
    the other side of the earth.
    """
    early = p.loc[np.abs(p["age"]) < 100]
    if early.empty:
        return p

    # Match R: per-particle median(abs(diff(lon/lat))), then median across particles.
    # should_interpolate = median(dx) > xres OR median(dy) > yres
    sorted_early = early.sort_values(by=["particle", "age"])
    if not _is_longlat(crs):
        # The steps along the grid's axes, in its units.
        from pyproj import Transformer

        tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        x, y = tr.transform(
            sorted_early["lon"].to_numpy(), sorted_early["lat"].to_numpy()
        )
        sorted_early = sorted_early.assign(lon=x, lat=y)
    diffs = sorted_early.groupby("particle", sort=False)[["lon", "lat"]].diff().abs()
    if _is_longlat(crs):
        # A step across the seam is the short way round, not nearly 360 degrees.
        diffs["lon"] = diffs["lon"].where(diffs["lon"] <= 180.0, 360.0 - diffs["lon"])
    per_particle_med = diffs.groupby(sorted_early["particle"]).median()
    dx_values = per_particle_med["lon"].dropna().to_numpy()
    dy_values = per_particle_med["lat"].dropna().to_numpy()
    dx_med = float(np.median(dx_values)) if dx_values.size else np.nan
    dy_med = float(np.median(dy_values)) if dy_values.size else np.nan

    if (np.isnan(dx_med) or dx_med <= xres) and (np.isnan(dy_med) or dy_med <= yres):
        return p

    t_new = _interpolation_times(time_sign)

    # Store pre-interpolation foot sums per window for rescaling later.
    atime = np.abs(p["age"])
    foot_sums = [
        p.loc[atime <= 10, "flux_sensitivity"].sum(),
        p.loc[(atime > 10) & (atime <= 20), "flux_sensitivity"].sum(),
        p.loc[(atime > 20) & (atime <= 100), "flux_sensitivity"].sum(),
    ]

    p = _interpolate_particle_tracks(p, t_new=t_new)
    p["age"] = p["age"].round(1)

    # Rescale foot so total influence per window matches original.
    atime = np.abs(p["age"])
    masks = [
        atime <= 10,
        (atime > 10) & (atime <= 20),
        (atime > 20) & (atime <= 100),
    ]
    for mask, total in zip(masks, foot_sums, strict=False):
        s = p.loc[mask, "flux_sensitivity"].sum()
        if s > 0:
            p.loc[mask, "flux_sensitivity"] *= total / s

    return p


def _interpolate_particle_tracks(p: pd.DataFrame, *, t_new: np.ndarray) -> pd.DataFrame:
    """
    Interpolate lon/lat/foot for each particle on a dense time grid.

    Longitudes go the short way round (``_interpolate_longitudes``).
    """
    frames: list[pd.DataFrame] = []
    original_columns = list(p.columns)
    for number, group in p.groupby("particle", sort=False):
        source_time = group["age"].to_numpy(dtype=float)
        target_time = np.unique(np.concatenate([source_time, t_new]))
        order = np.argsort(source_time)
        sorted_time = source_time[order]
        unique_time, unique_idx = np.unique(sorted_time, return_index=True)

        # Mirror STILT-R's full_join(expand.grid(...), by = c("particle", "time")):
        # original rows keep every column, while inserted rows only receive the
        # interpolated lon/lat/foot values below.  A later dropna() therefore
        # matches R's na.omit() across all columns.
        expanded = pd.DataFrame(
            {
                "particle": np.full(len(target_time), number),
                "age": target_time,
            }
        )
        join_group = group.copy(deep=False)
        join_group["age"] = join_group["age"].astype(float)
        frame = expanded.merge(
            join_group, on=["particle", "age"], how="left", sort=False
        )
        for col in ["lon", "lat", "flux_sensitivity"]:
            values = group[col].to_numpy(dtype=float)[order][unique_idx]
            if len(unique_time) >= 2 and col == "lon":
                frame[col] = _interpolate_longitudes(target_time, unique_time, values)
            elif len(unique_time) >= 2:
                # left/right=nan matches R's na_interp: no extrapolation
                # beyond the observed [min_time, max_time] range.
                frame[col] = np.interp(
                    target_time, unique_time, values, left=np.nan, right=np.nan
                )
            elif len(unique_time) == 1:
                frame[col] = np.full(len(target_time), values[0])
            else:
                frame[col] = np.full(len(target_time), np.nan)
        frames.append(frame.loc[:, original_columns])
    if not frames:
        return p.iloc[0:0].copy()
    return (
        pd.concat(frames, ignore_index=True)
        .dropna()
        .sort_values(["particle", "age"], ascending=[True, False], kind="stable")
        .reset_index(drop=True)
    )


def _interpolate_longitudes(
    target_time: np.ndarray, time: np.ndarray, lon: np.ndarray
) -> np.ndarray:
    """
    Return one particle's longitudes *lon*, written at *time*, interpolated to *target_time* the short way round.

    *target_time* holds every *time*, and nothing is extrapolated past
    them (NaN, as R's ``na_interp``). HYSPLIT writes longitudes from -180
    to 180, so a particle that crosses 180 degrees jumps from 179.99 to
    -179.97, and a straight line between the two passes through 0. Here
    each step of more than 180 degrees is taken as the shorter step the
    other way (``numpy.unwrap``), and an interpolated position that comes
    out past 180 is moved back by whole turns. The written positions are
    returned as written. A track with no step over 180 degrees is interpolated as
    before, to the last bit.
    """
    if not (np.abs(np.diff(lon)) > 180.0).any():
        return np.interp(target_time, time, lon, left=np.nan, right=np.nan)
    out = np.interp(
        target_time, time, np.unwrap(lon, period=360.0), left=np.nan, right=np.nan
    )
    off = (out < -180.0) | (out > 180.0)
    out = np.where(off, _wrap_longitudes(out, west=-180.0), out)
    out[np.searchsorted(target_time, time)] = lon
    return out


def _project_particles_to_crs(p: pd.DataFrame, *, crs: str) -> pd.DataFrame:
    """Return the particles with their ``lon`` and ``lat`` projected to the grid's CRS."""
    from pyproj import Transformer

    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    p = p.copy()
    p["lon"], p["lat"] = tr.transform(p["lon"].values, p["lat"].values)
    return p


def _compute_kernel_bandwidths(
    p: pd.DataFrame, *, smooth_factor: float, crs: str = "+proj=longlat"
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Return ``(kernel_df, w)``, the Gaussian kernel width for each ``rtime``, in *crs* units.

    *p* holds the particles' longitudes and latitudes in degrees, before any
    projection. The width grows with the spread of the particles and the
    time since release, as in STILT-R, and is divided by ``cos(lat)`` so it
    covers the same distance at high latitudes::

        w = smooth_factor * 0.06 * varsum**0.25 * (|rtime| / 1440)**0.5 / cos(lat)

    This is in degrees of longitude. On a projected grid it is converted to
    the grid's units by the length of one degree of longitude at the
    particles' mean position (``_grid_units_per_degree_longitude``), so the
    kernel is as wide from east to west, on the ground, as on a
    longitude/latitude grid. STILT-R applies the formula to the projected
    coordinates instead, which on a grid in meters gives a kernel a few
    meters wide.

    On any grid, each ``rtime``'s longitudes are first shifted by whole
    turns to within 180 degrees of that step's circular mean
    (``_unwrap_around_cloud``), so a cloud has the spread and mean position
    it has on the ground wherever on the globe it is, across 180 degrees
    included, and wherever it was released. STILT-R measures the spread of
    the longitudes as written, so on a global grid (where it does not shift
    them) a cloud across 180 degrees gets a kernel many times too wide.
    """
    p = p.assign(lon=_unwrap_around_cloud(p))
    kernel_df = (
        p.groupby("rtime")
        .agg(
            long_var=("lon", "var"),
            lati_var=("lat", "var"),
            lat_mean=("lat", "mean"),
            lon_mean=("lon", "mean"),
        )
        .reset_index()
        .dropna()
    )
    if kernel_df.empty:
        # Single-particle / no-variance case: zero-width kernel per rtime.
        rtime_vals = np.sort(np.asarray(p["rtime"].dropna().unique()))
        kernel_df = pd.DataFrame(
            {
                "rtime": rtime_vals,
                "lat_mean": [float(p["lat"].to_numpy().mean())] * len(rtime_vals),
            }
        )
        return kernel_df, np.zeros(len(kernel_df), dtype=float)

    kernel_df["varsum"] = kernel_df["long_var"] + kernel_df["lati_var"]
    di = kernel_df["varsum"].to_numpy() ** 0.25
    ti = (np.abs(kernel_df["rtime"].to_numpy()) / 1440) ** 0.5
    grid_conv = np.cos(kernel_df["lat_mean"].to_numpy() * np.pi / 180)
    w = smooth_factor * 0.06 * di * ti / grid_conv
    if not _is_longlat(crs):
        # The mean of unwrapped longitudes can pass 180; only those go back.
        lon_mean = kernel_df["lon_mean"].to_numpy()
        outside = (lon_mean < -180.0) | (lon_mean >= 180.0)
        lon_mean = np.where(outside, _wrap_longitudes(lon_mean, west=-180.0), lon_mean)
        w = w * _grid_units_per_degree_longitude(
            crs, lon=lon_mean, lat=kernel_df["lat_mean"].to_numpy()
        )
        # A step whose cloud is centered where the projection has no value
        # (UTM near the equator 81 to 99 degrees from its meridian, a
        # geostationary grid off the disk) has no width. Its particles cannot
        # reach the grid, so the step is dropped, as STILT-R's na.omit drops a
        # step whose particles project to infinity.
        # If no step has a width, the particles are not smoothed, as when no
        # step has a spread (above).
        finite = np.isfinite(w)
        if not finite.any():
            w = np.zeros(len(w), dtype=float)
        elif not finite.all():
            kernel_df, w = kernel_df[finite].reset_index(drop=True), w[finite]
    return kernel_df, w


def _unwrap_around_cloud(p: pd.DataFrame) -> pd.Series:
    """
    Return the longitudes of *p*, each ``rtime``'s within 180 degrees of that step's circular mean.

    The circular mean is the direction of the mean of the unit vectors, so
    it is the cloud's center wherever the cloud is, and the window it opens
    has its seam on the far side of the globe from the cloud. The center is
    expressed in the range the longitudes are written in, so a longitude is shifted,
    by whole turns (``_wrap_longitudes``), only when it lies more than 180
    degrees from the center. The others are returned as they are, to the
    last bit.
    """
    lon = p["lon"]
    rad = np.radians(lon.to_numpy(dtype=float))
    steps = p["rtime"]
    mean_sin = pd.Series(np.sin(rad), index=p.index).groupby(steps).transform("mean")
    mean_cos = pd.Series(np.cos(rad), index=p.index).groupby(steps).transform("mean")
    circular = np.degrees(np.arctan2(mean_sin, mean_cos))
    # The same center, a whole number of turns away, nearest the plain mean.
    plain = lon.groupby(steps).transform("mean")
    center = plain + ((circular - plain + 180.0) % 360.0 - 180.0)
    west = center - 180.0
    outside = (lon < west) | (lon >= west + 360.0)
    return lon.where(~outside, _wrap_longitudes(lon, west=west))


def _grid_units_per_degree_longitude(
    crs: str, *, lon: np.ndarray, lat: np.ndarray
) -> np.ndarray:
    """
    Return the length of one degree of longitude at each ``(lon, lat)``, in *crs* units.

    It is measured with the projection itself: the distance between the
    points a hundredth of a degree east and west, divided by the
    difference in degrees. So it includes the projection's scale at that
    point and its units (meters, feet, kilometers), and does not depend on
    how the projection's axes are turned. It is NaN where the projection
    has no value. Next to a projection's cut (a
    Lambert conformal or Mercator grid is cut at ``lon_0 + 180``) one of
    the two points is across it, so the distances from the point to each
    side differ by more than a factor of two; there the shorter one is
    used.
    """
    from pyproj import Transformer

    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    step = 0.01
    x, y = (np.asarray(v) for v in tr.transform(lon, lat))
    x_west, y_west = (np.asarray(v) for v in tr.transform(lon - step, lat))
    x_east, y_east = (np.asarray(v) for v in tr.transform(lon + step, lat))
    # Where the projection has no value it gives inf, and the length is NaN.
    with np.errstate(invalid="ignore"):
        across = np.hypot(x_east - x_west, y_east - y_west) / (2 * step)
        west = np.hypot(x - x_west, y - y_west) / step
        east = np.hypot(x_east - x, y_east - y) / step
        cut = np.maximum(west, east) > 2 * np.minimum(west, east)
    return np.where(cut, np.minimum(west, east), across)


def _padded_axes(
    *,
    xmin: float,
    ymin: float,
    xres: float,
    yres: float,
    n_lon: int,
    n_lat: int,
    xbuf: int,
    ybuf: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the lower cell edges of the output grid padded by *xbuf* and *ybuf* cells per side.

    The padding, the size of the largest kernel, lets particles just outside
    the grid be smoothed into it.
    """
    glong_buf = xmin - xbuf * xres + np.arange(n_lon + 2 * xbuf) * xres
    glati_buf = ymin - ybuf * yres + np.arange(n_lat + 2 * ybuf) * yres
    return glong_buf, glati_buf


def _filter_and_rasterize_particles(
    p: pd.DataFrame,
    *,
    glong_buf: np.ndarray,
    glati_buf: np.ndarray,
    xbufh: int,
    ybufh: int,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    xres: float,
    yres: float,
    layer_minutes: int,
    time_sign: int,
    longlat: bool = False,
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Sum ``flux_sensitivity`` by padded grid cell and time step for particles on the padded grid.

    Returns ``(p, layers)``. ``p`` has columns ``loi, lai, time, rtime,
    foot, layer``, and ``layers`` holds the sorted layer indices, each
    *layer_minutes* minutes long from the release time (a row at the end of
    a layer belongs to it: ``floor(age / layer_minutes)`` backward,
    ``ceil(age / layer_minutes) - 1`` forward). Both are empty when no particle is on the padded grid. On a *longlat* grid a particle a whole turn from the
    padded grid is on it (``_onto_padded_axis``).
    """
    if longlat:
        p = p.assign(
            lon=_onto_padded_axis(
                p["lon"], west=xmin - xbufh * xres, east=xmax + xbufh * xres
            )
        )
    filtered = p.loc[
        (p["flux_sensitivity"] > 0)
        & (p["lon"] >= xmin - xbufh * xres)
        & (p["lon"] < xmax + xbufh * xres)
        & (p["lat"] >= ymin - ybufh * yres)
        & (p["lat"] < ymax + ybufh * yres)
    ].copy()

    if filtered.empty:
        return filtered, np.zeros(0, dtype=int)

    filtered["loi"] = (
        np.searchsorted(
            glong_buf,
            filtered["lon"].to_numpy(dtype=float),
            side="right",
        )
        - 1
    )
    filtered["lai"] = (
        np.searchsorted(
            glati_buf,
            filtered["lat"].to_numpy(dtype=float),
            side="right",
        )
        - 1
    )
    # Sum foot for particles in the same cell at the same time step.
    p = (
        filtered.groupby(["loi", "lai", "age", "rtime"])[["flux_sensitivity"]]
        .sum()
        .reset_index()
    )

    # Bin the time steps into layers of layer_minutes (tres).
    # A row holds the step that ends at its age, so a row on a layer's far edge
    # belongs to that layer: the row at +60 is the last minute of layer 0.
    steps = p["age"] / layer_minutes
    p["layer"] = (np.floor(steps) if time_sign < 0 else np.ceil(steps) - 1).astype(int)
    layers = np.sort(np.asarray(p["layer"].unique(), dtype=int))
    return p, layers


# Most (cell, kernel cell) pairs ``_stamp_kernel`` holds at once, about 16 to
# 50 bytes each. It keeps memory bounded when late-time kernels are wide.
_MAX_STAMP_PAIRS = 2**20


def _stamp_kernel(
    out: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    values: np.ndarray,
    kernel: np.ndarray,
) -> None:
    """
    Add ``values[j] * kernel``, centered on cell ``(rows[j], cols[j])``, to *out* in place.

    This is STILT-R's ``permute.f90``: the kernel is added at each occupied
    cell, so the cost is cells x kernel cells. Kernel mass that falls outside
    *out* is dropped, as a convolution with zeros beyond the edge drops it.
    Cells are stamped in chunks of at most ``_MAX_STAMP_PAIRS`` (cell, kernel
    cell) pairs, so memory stays bounded however wide the kernel is.
    """
    n_rows, n_cols = out.shape
    hx, hy = kernel.shape[0] // 2, kernel.shape[1] // 2
    dx, dy = np.meshgrid(np.arange(-hx, hx + 1), np.arange(-hy, hy + 1), indexing="ij")
    dx, dy, weights = dx.ravel(), dy.ravel(), kernel.ravel()
    chunk = max(1, _MAX_STAMP_PAIRS // weights.size)
    for start in range(0, len(values), chunk):
        r = rows[start : start + chunk]
        c = cols[start : start + chunk]
        v = values[start : start + chunk]
        # The box these kernels cover, cut to the edges of out.
        r0, r1 = r.min() - hx, r.max() + hx + 1
        c0, c1 = c.min() - hy, c.max() + hy + 1
        crosses_edge = r0 < 0 or c0 < 0 or r1 > n_rows or c1 > n_cols
        r0, r1 = max(r0, 0), min(r1, n_rows)
        c0, c1 = max(c0, 0), min(c1, n_cols)
        width = c1 - c0
        # Flat index in the box of each (cell, kernel cell) pair, and its mass.
        idx = ((r - r0) * width + (c - c0))[:, None] + (dx * width + dy)
        mass = v[:, None] * weights
        if crosses_edge:
            rr = r[:, None] + dx
            cc = c[:, None] + dy
            inside = (rr >= 0) & (rr < n_rows) & (cc >= 0) & (cc < n_cols)
            idx, mass = idx[inside], mass[inside]
        out[r0:r1, c0:c1] += np.bincount(
            idx.ravel(), weights=mass.ravel(), minlength=(r1 - r0) * width
        ).reshape(r1 - r0, width)


def _fold_padding_around_the_globe(
    foot_arr: np.ndarray, *, pad: int, n_lon: int
) -> np.ndarray:
    """
    Add the padding of a padded array to the cells it lies beside, around the globe.

    *foot_arr* has *pad* cells of padding on each side of its first axis and
    *n_lon* cells between them. On a grid that goes all the way around, the
    cells past the east edge are the first cells again, and the cells past
    the west edge are the last, so the smoothing that spilled into the
    padding is returned to them instead of being dropped.
    """
    folded = np.zeros((n_lon, *foot_arr.shape[1:]), dtype=foot_arr.dtype)
    start = 0
    while start < foot_arr.shape[0]:
        cell = (start - pad) % n_lon
        stop = min(start + n_lon - cell, foot_arr.shape[0])
        folded[cell : cell + stop - start] += foot_arr[start:stop]
        start = stop
    return folded


def _accumulate_smoothed_footprint(
    p: pd.DataFrame,
    *,
    layers: np.ndarray,
    n_lon_buf: int,
    n_lat_buf: int,
    rtimes: np.ndarray,
    w: np.ndarray,
    rs: tuple[float, float],
) -> np.ndarray:
    """
    Grid each time step's ``flux_sensitivity`` on the padded grid and smooth it with a Gaussian kernel.

    Returns an array of shape ``(n_lon_buf, n_lat_buf, n_layers)``. Each
    step's particles are summed by cell, then the step's kernel is added at
    each occupied cell (``_stamp_kernel``), as STILT-R's ``permute.f90``
    does. This equals a convolution of the gridded step with the kernel, but
    costs cells x kernel cells instead of grid cells x kernel cells.
    """
    # Layer first, so the kernels are added into contiguous memory.
    foot_arr = np.zeros((len(layers), n_lon_buf, n_lat_buf), dtype=float)
    kernel_cache: dict[float, np.ndarray] = {}

    layer_index = {int(layer): i for i, layer in enumerate(layers)}
    for (layer, rtime_val), step in p.groupby(["layer", "rtime"], sort=False):
        i = layer_index[int(layer)]

        # Nearest-neighbor kernel bandwidth for this rtime.
        step_w_idx = int(np.argmin(np.abs(rtimes - rtime_val)))
        step_w = float(w[step_w_idx])
        if step_w not in kernel_cache:
            kernel_cache[step_w] = _make_gauss_kernel(rs, step_w)
        k = kernel_cache[step_w]

        loi_arr = step["loi"].to_numpy().astype(int)
        lai_arr = step["lai"].to_numpy().astype(int)
        foot_vals = step["flux_sensitivity"].to_numpy(dtype=float)
        valid = (
            (loi_arr >= 0)
            & (loi_arr < n_lon_buf)
            & (lai_arr >= 0)
            & (lai_arr < n_lat_buf)
        )
        # Sum the particles in each occupied cell, then stamp the kernel once per cell.
        cells, inverse = np.unique(
            loi_arr[valid] * n_lat_buf + lai_arr[valid], return_inverse=True
        )
        if len(cells) == 0:
            continue
        cell_foot = np.bincount(inverse, weights=foot_vals[valid])
        _stamp_kernel(foot_arr[i], cells // n_lat_buf, cells % n_lat_buf, cell_foot, k)

    return np.moveaxis(foot_arr, 0, -1)


def calc_footprint(
    particles: pd.DataFrame,
    release: Release,
    grid: Grid,
    *,
    smooth_factor: float = 1.0,
    tres: str | timedelta = "1h",
    hnf_plume: bool = True,
    footprint_depth: float = 0.5,
    transforms: Sequence[Any] = (),
    name: str = "",
    directory: str | Path | None = None,
    geometry_hash: str | None = None,
) -> xr.DataArray:
    """
    Calculate a footprint from particles, as STILT-R's ``calc_footprint`` does.

    The near-field correction is applied first (*hnf_plume*), then the
    particle *transforms*, in order, so the footprint records exactly what
    it was made with. Near the release,
    particle tracks are interpolated to finer times when particles cross
    more than a grid cell per step. Each particle's ``flux_sensitivity`` is added to the
    cell it is in, and each time step is smoothed with a Gaussian kernel
    that widens with the particles' spread and age. The sum is divided by
    the number of particles and binned into time layers *tres* long
    (an hour by default). Sum the layers, ``foot.sum("time")``, for one map
    of the whole run.

    A grid that goes all the way around the earth (``xmin=-180``,
    ``xmax=180``, with cells that fit 360 degrees) is treated as a circle:
    a particle cloud across 180 degrees is measured as one cloud, and
    smoothing that spills past the east edge returns at the west edge, and
    the other way. STILT-R measures the cloud's longitudes as written, from
    -180 to 180, and drops what is smoothed past the edge, so on such a grid
    it smooths a cloud near 180 degrees with a far too wide kernel and loses
    part of the footprint. On a grid that ends at or near 180 degrees
    (``xmin=-180``, ``xmax=-170``), particles just across 180 degrees
    smooth onto the grid, as particles just past any other edge do.
    STILT-R drops them. A particle that crosses 180 degrees in its first
    100 minutes is interpolated the short way round, on any grid; STILT-R
    interpolates it through 0 degrees.

    The kernel has one width on both axes of the grid. On a
    longitude/latitude grid that width is in degrees, so on the ground the
    kernel is ``1 / cos(latitude)`` times wider from north to south than
    from east to west (1.32 times at 40.7° N). STILT-R does the same. On a
    projected grid the width is worked out in degrees, as on a
    longitude/latitude grid, and converted to the grid's units by the length
    of one degree of longitude, so the kernel is as wide from east to west as
    on a longitude/latitude grid and round on the ground. STILT-R applies its
    formula to the projected coordinates, which makes the kernel a few meters
    wide and barely smooths a footprint. The step
    that decides the early-time interpolation is measured on the projected
    grid, in its units, so a grid of 100 m cells is interpolated as a 0.001°
    grid is. STILT-R measures it in degrees and never interpolates on a grid
    in meters.

    The particle table is checked first for mistakes that would otherwise
    give a plausible footprint. A particle with two rows at one ``age`` (a
    table concatenated with itself, or several releases' particles) is
    refused, as is an infinite ``flux_sensitivity``. When the table has a ``time``
    column, ``time`` minus ``age`` must be the release time, which catches
    another release's particles and an ``age`` in minutes or hours; without
    one, the time is not checked. Each particle's first row must be within
    10 km of a release point, plus 6 km (100 m/s) for each minute since
    release. Rows with no ``particle``, ``age``, ``lon``, ``lat`` or
    ``flux_sensitivity`` are left out of the footprint, with a warning that counts them.

    Parameters
    ----------
    particles : pandas.DataFrame
        Particle table, such as :func:`stilt.run_trajectories` returns or
        ``sim.particles``, with columns ``particle``, ``age`` (seconds since
        release), ``lon``, ``lat``, and ``flux_sensitivity``.
    release : Release
        Release the particles were released from.
    grid : Grid
        Domain and resolution of the footprint. Its longitudes count modulo
        360, so ``xmin=-10, xmax=190`` is a grid across 180 degrees. For a
        footprint given by a geometry, derive it first:
        ``stilt.Mesh.from_spec(geometry).to_grid()``.
    smooth_factor : float, default 1.0
        Factor on the width of the Gaussian smoothing kernel. 0 turns
        smoothing off.
    tres : str or timedelta, default "1h"
        Length of each time layer from the release time, a duration in
        whole minutes such as ``"15min"``, ``"1h"`` or ``"1D"``. A particle
        row ``age`` from release falls in layer ``floor(age / tres)`` on a
        backward run and ``ceil(age / tres) - 1`` on a forward one, so a
        row on the far edge of a layer is in it.
    hnf_plume : bool, default True
        Correct ``flux_sensitivity`` for the thin plume near the release first
        (:func:`stilt.footprint.correct_near_field`), as STILT-R does by
        default. Particles without the columns it reads get no correction,
        and a warning is logged.
    footprint_depth : float, default 0.5
        The depth surface fluxes are mixed through, which the near-field
        correction reads: the depth ``flux_sensitivity`` was made with. For HYSPLIT's
        own ``flux_sensitivity`` that is the run's ``veght``
        (``sim.variant.transport.veght``); for a ``flux_sensitivity`` the footprint
        stage computes (``pbl_height``), the footprint's ``footprint_depth``.
        ``sim.variant.stages["footprint"].footprint_depth`` is the right one
        either way.
    transforms : sequence, optional
        Particle transforms applied before the footprint is calculated, as
        objects or as the mappings ``config.yaml`` takes
        (``{"kind": "pressure_weighting"}``).
    name : str, optional
        Name of the footprint, usually the variant name.
    directory : str or Path, optional
        Where a relative file name in a transform's settings starts, such as
        an averaging-kernel table: the project directory.
    geometry_hash : str, optional
        Hash of the geometry the grid was derived for
        (:attr:`stilt.Mesh.hash`), recorded with the footprint so
        aggregating it onto another mesh warns.

    Returns
    -------
    xarray.DataArray
        The footprint, named ``foot``, with dimensions ``(time, lat, lon)``
        or ``(time, y, x)`` on a projected grid. Coordinates are cell
        centers, those of ``Grid.axes``, so longitudes are the ones the grid
        is written with: 170.25 to 189.75 on a grid from 170 to 190, 0.5
        degree cells. ``time`` is the start of each layer. The ``.stilt``
        accessor has the methods that use it.

    Raises
    ------
    ImportError
        If a transform is a mapping whose ``kind`` cannot be imported.
    ValueError
        If *tres* is not a positive whole number of minutes, or the
        particles fail a check above: rows repeated, an infinite ``flux_sensitivity``,
        a ``time`` that is not the release time plus ``age``, or first
        positions too far from the release.
    EmptyFootprint
        If no particle is over the grid, no row has a positive ``flux_sensitivity``,
        or the table has no rows. Its message says which.

    Examples
    --------
    >>> grid = stilt.Grid(  # doctest: +SKIP
    ...     xmin=-113, xmax=-110.5, ymin=40, ymax=42, xres=0.01, yres=0.01
    ... )
    >>> foot = stilt.calc_footprint(
    ...     particles, release, grid, smooth_factor=0.5
    ... )  # doctest: +SKIP
    """
    # Checks the settings, and builds the transforms given as mappings.
    config = FootprintConfig.model_validate(
        {
            "grid": grid,
            "smooth_factor": smooth_factor,
            "tres": tres,
            "hnf_plume": hnf_plume,
            "footprint_depth": footprint_depth,
            "transforms": list(transforms),
            "geometry_hash": geometry_hash,
        }
    )
    return _calc_footprint(particles, release, config, name, directory)


def _footprint_inputs(
    particles: pd.DataFrame,
    release: Release,
    config: FootprintConfig,
    directory: str | Path | None = None,
) -> pd.DataFrame:
    """
    Return the particles a footprint under *config* is gridded from: checked, near-field corrected when ``hnf_plume`` is on, and weighted by its transforms.

    The footprint, ``sim.enhancement`` and :func:`stilt.transport_error` all
    start from these, so the three agree. Raises the particle checks' errors
    (:func:`calc_footprint`).
    """
    if not particles.empty:
        _need_foot(particles)
        check_particles(particles, need=("flux_sensitivity",))
        _check_particles_for_footprint(particles, release)
        if config.hnf_plume:
            particles = _near_field(particles, release, config.footprint_depth)
    return _weighted(particles, config.transforms, release, directory)


def _calc_footprint(
    particles: pd.DataFrame,
    release: Release,
    config: FootprintConfig,
    name: str = "",
    directory: str | Path | None = None,
) -> xr.DataArray:
    """
    Calculate a footprint under *config*, which the footprint records whole.

    This is :func:`calc_footprint` for a caller that holds the settings as a
    :class:`FootprintConfig`, as the footprint stage and ``sim.calc_footprint``
    do: no setting is passed one by one, and none is added to the record
    afterwards. Raises the same errors.
    """
    grid = config.grid
    if grid is None:
        raise ValueError(
            "A footprint needs a grid. Give one, or derive it from a geometry "
            "with stilt.Mesh.from_spec(geometry).to_grid()."
        )
    particles = _footprint_inputs(particles, release, config, directory)
    crs = grid.crs
    xmin, xmax, xres = grid.xmin, grid.xmax, grid.xres
    ymin, ymax, yres = grid.ymin, grid.ymax, grid.yres
    smooth_factor = config.smooth_factor
    layer_minutes = config.tres_minutes

    if particles.empty:
        raise EmptyFootprint("The particle table has no rows.")

    # Only the columns the footprint is made from, as STILT-R passes them.
    p = particles.loc[:, list(_FOOTPRINT_INPUTS)]
    # The footprint works in minutes since release, as STILT-R does.
    p = p.assign(age=p["age"] / 60)
    n_particles = p["particle"].nunique()
    # time_sign: -1 for backward runs, +1 for forward.
    time_sign = int(np.sign(p["age"].median()))

    if grid.is_longlat:
        xmax = _east_edge(xmin, xmax)

    p = _interpolate_early_timesteps(
        p, xres=xres, yres=yres, time_sign=time_sign, crs=crs
    )

    # rtime = time elapsed since each particle's first output step.
    # Used below to compute kernel bandwidth (particles spread more with time).
    min_abs_time = p["age"].abs().groupby(p["particle"], sort=False).transform("min")
    p["rtime"] = p["age"] - time_sign * min_abs_time

    # The kernel width comes from the spread in degrees, before projecting,
    # and is returned in the grid's units.
    kernel_df, w = _compute_kernel_bandwidths(p, smooth_factor=smooth_factor, crs=crs)

    if not grid.is_longlat:
        p = _project_particles_to_crs(p, crs=crs)

    # Output grid lower-left corners for half-open extents [min, max).
    glong = _grid_cell_starts(xmin, xmax, xres)
    glati = _grid_cell_starts(ymin, ymax, yres)
    n_lon = len(glong)
    n_lat = len(glati)
    rs = (xres, yres)
    # Cells that go all the way around: the east edge meets the west edge.
    around_the_globe = grid.is_longlat and bool(np.isclose(n_lon * xres, 360.0))

    max_kernel = (
        _make_gauss_kernel(rs, float(np.max(w))) if len(w) > 0 else np.array([[1.0]])
    )
    xbuf, ybuf = max_kernel.shape
    glong_buf, glati_buf = _padded_axes(
        xmin=xmin,
        ymin=ymin,
        xres=xres,
        yres=yres,
        n_lon=n_lon,
        n_lat=n_lat,
        xbuf=xbuf,
        ybuf=ybuf,
    )

    any_foot = bool((p["flux_sensitivity"] > 0).any())
    p, layers = _filter_and_rasterize_particles(
        p,
        glong_buf=glong_buf,
        glati_buf=glati_buf,
        xbufh=(xbuf - 1) // 2,
        ybufh=(ybuf - 1) // 2,
        xmin=xmin,
        xmax=xmax,
        ymin=ymin,
        ymax=ymax,
        xres=xres,
        yres=yres,
        layer_minutes=layer_minutes,
        time_sign=time_sign,
        longlat=grid.is_longlat,
    )

    if p.empty:
        raise EmptyFootprint(
            "No particle is over the footprint grid."
            if any_foot
            else "No particle row has a positive flux_sensitivity."
        )

    foot_arr = _accumulate_smoothed_footprint(
        p,
        layers=layers,
        n_lon_buf=len(glong_buf),
        n_lat_buf=len(glati_buf),
        rtimes=kernel_df["rtime"].to_numpy(),
        w=w,
        rs=rs,
    )

    # Trim the padding and normalize by the particle count. A grid whose cells
    # close the circle is periodic: what was smoothed past an edge is added to
    # the cells at the other edge.
    foot_arr = foot_arr[:, ybuf : ybuf + n_lat, :]
    if around_the_globe:
        foot_arr = _fold_padding_around_the_globe(foot_arr, pad=xbuf, n_lon=n_lon)
    else:
        foot_arr = foot_arr[xbuf : xbuf + n_lon]
    foot_arr = foot_arr / n_particles

    values = foot_arr.transpose(2, 1, 0)  # (time, y, x)
    # Rounded as Grid.axes rounds them, so a footprint read back from its
    # file has the same coordinates as the one calculated.
    x_coords = np.round(glong + xres / 2, 10)
    y_coords = np.round(glati + yres / 2, 10)
    return _footprint_array(values, layers, release, config, name, x_coords, y_coords)
