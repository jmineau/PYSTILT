"""
Synthetic footprint tests: PYSTILT vs STILT-R on hand-crafted particle tables.

They bypass HYSPLIT entirely, and exercise code paths the seeded end-to-end
tests cannot reliably target:

  test_single_particle_gaussian     One particle; verify Gaussian rasterization.
  test_all_outside_domain           All particles off-grid → zero footprint.
  test_boundary_particles           Particles at exact grid-edge fencepost.
  test_time_integrate               STILT-R's summed map is one layer as long as the run.
  test_smooth_factor_scaling        smooth_factor=0.5 produces narrower Gaussian.
  test_hnf_dilution_active          plume < mixing-depth → foot corrected.
  test_hnf_dilution_inactive        plume >> mixing-depth → foot unchanged.
  test_early_time_multi_timestep    Multiple timesteps in the 100-min window.
  test_latitude_kernel_scaling      cos(lat) bandwidth scaling agrees between tools.
  test_committed_reference_matches_stilt_r
                                    The unit suite's saved STILT-R footprint is current.

Each test:
  1. Constructs a minimal synthetic particle DataFrame.
  2. Runs PYSTILT's Python implementation.
  3. Writes particles to a tmp parquet and calls the matching STILT-R function
     via Rscript.
  4. Compares both results at rtol=1e-7.

Requires STILT_R_DIR and Rscript (fixtures in tests/conftest.py skip
automatically when either is absent).
"""

from __future__ import annotations

import datetime as dt
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from runtraj.releases import MultiPointRelease, PointRelease

from stilt.exceptions import EmptyFootprint
from stilt.footprint import calc_footprint, correct_near_field
from stilt.footprint.grid import Grid, _east_edge, _grid_cell_starts
from stilt.footprint.gridding import (
    _compute_kernel_bandwidths,
    _filter_and_rasterize_particles,
    _interpolate_early_timesteps,
    _make_gauss_kernel,
    _padded_axes,
    _project_particles_to_crs,
)

from ..fixtures.factories import projected_grid
from ..fixtures.footprint_reference.make_reference import GRID as REFERENCE_GRID
from ..fixtures.footprint_reference.make_reference import HERE as REFERENCE_DIR
from ..fixtures.particles import point_at
from ..fixtures.r_stilt_reference import (
    PYSTILT_NAMES,
    STILT_R_NAMES,
    stilt_r_bounds,
)

# The fast half of fidelity: hand-built particles, no met and no HYSPLIT, so
# `-m r_only` runs it anywhere R is installed.
pytestmark = [pytest.mark.r_only]

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

_R_HELPERS = Path(__file__).parents[1] / "fixtures" / "r_helpers"

_RELEASE_TIME = dt.datetime(2015, 12, 10, 0, 0)

_GRID = Grid(
    xmin=-113.0,
    xmax=-111.0,
    ymin=39.5,
    ymax=41.5,
    xres=0.01,
    yres=0.01,
)

_VEGHT = 0.5  # default STILT veght


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


#: The tables here are built with STILT-R's names and units (minutes), which
#: its helpers read; PYSTILT gets them renamed (``PYSTILT_NAMES``), with
#: ``age`` and ``surface_layer_time`` in seconds.


def _as_py(particles: pd.DataFrame) -> pd.DataFrame:
    """Return a STILT-R particle table with PYSTILT's column names and units."""
    minutes = [c for c in ("time", "samt") if c in particles.columns]
    return particles.assign(**{c: particles[c] * 60 for c in minutes}).rename(
        columns=PYSTILT_NAMES
    )


def _as_r(particles: pd.DataFrame) -> pd.DataFrame:
    """Return a PYSTILT particle table with STILT-R's column names."""
    return particles.rename(columns=STILT_R_NAMES)


def _r_footprint(
    tmp_path: Path,
    rscript: str,
    r_stilt_dir: Path,
    particles: pd.DataFrame,
    grid: Grid = _GRID,
    smooth_factor: float = 1.0,
    time_integrate: bool = False,
) -> xr.Dataset:
    """Call STILT-R calc_footprint on *particles*, return xr.Dataset."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    p_path = tmp_path / "particles.parquet"
    nc_path = tmp_path / "r_foot.nc"
    particles.to_parquet(p_path, index=False)

    result = subprocess.run(
        [
            rscript,
            str(_R_HELPERS / "calc_footprint.r"),
            str(p_path),
            str(nc_path),
            *(str(v) for v in stilt_r_bounds(grid)),
            str(grid.xres),
            str(grid.yres),
            str(smooth_factor),
            str(time_integrate).upper(),
            str(r_stilt_dir),
            grid.crs,
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"calc_footprint.r failed (exit {result.returncode}):\n{result.stderr}"
        )

    if not nc_path.exists():
        # calc_footprint returned NULL (all particles outside domain).
        # Use cell centres (+ 0.5*res) to match PYSTILT's coordinate convention.
        glong = _grid_cell_starts(grid.xmin, grid.xmax, grid.xres)
        glati = _grid_cell_starts(grid.ymin, grid.ymax, grid.yres)
        lon = glong + grid.xres / 2
        lat = glati + grid.yres / 2
        n_lat = len(lat)
        n_lon = len(lon)
        return xr.Dataset(
            {
                "foot": (
                    ["time", "lat", "lon"],
                    np.zeros((1, n_lat, n_lon), dtype=np.float32),
                )
            },
            coords={"lat": lat, "lon": lon, "time": [0.0]},
        )

    ds = xr.open_dataset(nc_path)
    ds.load()
    ds.close()
    return ds


def _r_footprint_stages(
    tmp_path: Path,
    rscript: str,
    r_stilt_dir: Path,
    particles: pd.DataFrame,
    grid: Grid = _GRID,
    smooth_factor: float = 1.0,
    time_integrate: bool = False,
) -> dict[str, pd.DataFrame]:
    """Call the R debug helper and return calc_footprint intermediate tables."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    p_path = tmp_path / "particles.parquet"
    out_dir = tmp_path / "debug"
    particles.to_parquet(p_path, index=False)

    result = subprocess.run(
        [
            rscript,
            str(_R_HELPERS / "calc_footprint_stages.r"),
            str(p_path),
            str(out_dir),
            *(str(v) for v in stilt_r_bounds(grid)),
            str(grid.xres),
            str(grid.yres),
            str(smooth_factor),
            str(time_integrate).upper(),
            str(r_stilt_dir),
            grid.crs,
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"calc_footprint_stages.r failed (exit {result.returncode}):\n"
            f"STDERR:\n{result.stderr}\nSTDOUT:\n{result.stdout}"
        )

    return {
        name: pd.read_parquet(out_dir / f"{name}.parquet")
        for name in [
            "p_after_interp",
            "p_with_rtime",
            "grid_x",
            "grid_y",
            "kernel",
            "raster",
            "metadata",
        ]
    }


def _released_from(particles: pd.DataFrame) -> PointRelease | MultiPointRelease:
    """
    Return a release released from *particles*' first positions.

    STILT-R's ``calc_footprint`` takes no release; PYSTILT's checks that the
    particles start near one of its release points. The hand-built tables
    here start particles anywhere on the grid, so each first position is a
    release point.
    """
    first = (
        particles.assign(_age=particles["time"].abs())
        .sort_values("_age", kind="stable")
        .drop_duplicates(subset="indx")
    )
    points = (
        pd.DataFrame(
            {
                "lon": ((first["long"] + 180.0) % 360.0) - 180.0,
                "lat": first["lati"],
            }
        )
        .drop_duplicates()
        .to_numpy()
    )
    if len(points) == 1:
        lon, lat = points[0]
        return PointRelease(
            time=_RELEASE_TIME, longitude=lon, latitude=lat, altitude=5.0
        )
    return MultiPointRelease(
        time=_RELEASE_TIME,
        longitudes=points[:, 0].tolist(),
        latitudes=points[:, 1].tolist(),
        altitudes=[5.0] * len(points),
    )


def _py_footprint(
    tmp_path: Path,
    particles: pd.DataFrame,
    release: PointRelease | MultiPointRelease | None = None,
    grid: Grid = _GRID,
    smooth_factor: float = 1.0,
    time_integrate: bool = False,
) -> xr.Dataset:
    """
    Call PYSTILT's calc_footprint on *particles*, return xr.Dataset.

    The release, unless given, is released from the particles' first
    positions (``_released_from``). For STILT-R's *time_integrate*, PYSTILT makes one
    layer as long as the run: ``tres`` the whole hours that hold the oldest
    particle row.
    """
    tmp_path.mkdir(parents=True, exist_ok=True)
    if release is None:
        release = _released_from(particles)
    tres = "1h"
    if time_integrate:
        tres = f"{max(1, int(np.ceil(np.abs(particles['time']).max() / 60)))}h"
    foot = calc_footprint(
        _as_py(particles),
        release,
        grid,
        smooth_factor=smooth_factor,
        tres=tres,
        hnf_plume=False,  # STILT-R's calc_footprint grids foot as given
        name="test",
    )
    nc_path = tmp_path / "py_foot.nc"
    foot.stilt.to_netcdf(nc_path)
    ds = xr.open_dataset(nc_path)
    ds.load()
    ds.close()
    return ds


def _py_footprint_stages(
    particles: pd.DataFrame,
    grid: Grid = _GRID,
    smooth_factor: float = 1.0,
) -> dict[str, pd.DataFrame]:
    """Return Python-side calc_footprint intermediate tables matching the R helper."""
    projection = grid.crs
    xmin, xmax, xres = grid.xmin, grid.xmax, grid.xres
    ymin, ymax, yres = grid.ymin, grid.ymax, grid.yres
    is_longlat = "+proj=longlat" in projection

    # The footprint's own steps, in minutes as STILT-R's.
    p = particles.rename(columns=PYSTILT_NAMES)
    time_sign = int(np.sign(p["age"].median()))
    if is_longlat:
        xmax = _east_edge(xmin, xmax)

    # As calc_footprint does: on a projected grid the steps are measured in
    # the grid's units, which STILT-R does not do.
    p_after_interp = _interpolate_early_timesteps(
        p, xres=xres, yres=yres, time_sign=time_sign, crs=projection
    )
    p_with_rtime = p_after_interp.copy()
    min_abs_time = (
        p_with_rtime["age"]
        .abs()
        .groupby(p_with_rtime["particle"], sort=False)
        .transform("min")
    )
    p_with_rtime["rtime"] = p_with_rtime["age"] - time_sign * min_abs_time
    # As calc_footprint does: the kernel width from the spread in degrees,
    # before projecting, in the grid's units.
    kernel_df, w = _compute_kernel_bandwidths(
        p_with_rtime, smooth_factor=smooth_factor, crs=projection
    )

    if not is_longlat:
        p_with_rtime = _project_particles_to_crs(p_with_rtime, crs=projection)

    glong = _grid_cell_starts(xmin, xmax, xres)
    glati = _grid_cell_starts(ymin, ymax, yres)
    max_kernel = (
        _make_gauss_kernel((xres, yres), float(np.max(w)))
        if len(w) > 0
        else np.array([[1.0]])
    )
    xbuf, ybuf = max_kernel.shape
    glong_buf, glati_buf = _padded_axes(
        xmin=xmin,
        ymin=ymin,
        xres=xres,
        yres=yres,
        n_lon=len(glong),
        n_lat=len(glati),
        xbuf=xbuf,
        ybuf=ybuf,
    )
    raster, _ = _filter_and_rasterize_particles(
        p_with_rtime,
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
        layer_minutes=60,
        time_sign=-1,
        longlat=is_longlat,
    )

    kernel_out = kernel_df.copy()
    if "varsum" not in kernel_out.columns:
        kernel_out["varsum"] = 0.0
    kernel_out["lati"] = kernel_out["lat_mean"]
    kernel_out["w"] = w

    return {
        "p_after_interp": _as_r(p_after_interp).reset_index(drop=True),
        "p_with_rtime": _as_r(p_with_rtime).reset_index(drop=True),
        "grid_x": pd.DataFrame({"axis": "x", "value": glong}),
        "grid_y": pd.DataFrame({"axis": "y", "value": glati}),
        "kernel": kernel_out[["rtime", "varsum", "lati", "w"]].reset_index(drop=True),
        "raster": raster.rename(
            columns={"age": "time", "flux_sensitivity": "foot"}
        ).reset_index(drop=True),
    }


def _assert_stages_close(
    py: dict[str, pd.DataFrame],
    r: dict[str, pd.DataFrame],
    *,
    source_particles: pd.DataFrame,
    label: str,
    kernel: bool = True,
) -> None:
    """
    Compare Python and R calc_footprint debug tables.

    ``kernel=False`` leaves out the kernel width table, which differs from
    STILT-R's on a projected grid on purpose
    (``test_calc_footprint_utm_kernel_width_intentionally_differs_from_r``).
    """
    particle_cols = [
        "time",
        "indx",
        "long",
        "lati",
        "zagl",
        "foot",
        "mlht",
        "dens",
        "samt",
        "sigw",
        "tlgr",
    ]
    py_interp = py["p_after_interp"].sort_values(
        ["indx", "time"], ascending=[True, False]
    )
    r_interp = r["p_after_interp"].sort_values(
        ["indx", "time"], ascending=[True, False]
    )
    np.testing.assert_allclose(
        py_interp[particle_cols].to_numpy(dtype=float),
        r_interp[particle_cols].to_numpy(dtype=float),
        rtol=1e-12,
        atol=1e-15,
        err_msg=f"[{label}] post-interpolation particle table differs",
    )

    rtime_cols = [*particle_cols, "rtime"]
    py_rtime = py["p_with_rtime"].sort_values(["indx", "time"], ascending=[True, False])
    r_rtime = r["p_with_rtime"].sort_values(["indx", "time"], ascending=[True, False])
    np.testing.assert_allclose(
        py_rtime[rtime_cols].to_numpy(dtype=float),
        r_rtime[rtime_cols].to_numpy(dtype=float),
        rtol=1e-10,
        atol=1e-8,
        err_msg=f"[{label}] rtime particle table differs",
    )

    np.testing.assert_allclose(
        py["grid_x"]["value"].to_numpy(),
        r["grid_x"]["value"].to_numpy(),
        rtol=1e-12,
        atol=1e-8,
        err_msg=f"[{label}] x grid starts differ",
    )
    np.testing.assert_allclose(
        py["grid_y"]["value"].to_numpy(),
        r["grid_y"]["value"].to_numpy(),
        rtol=1e-12,
        atol=1e-8,
        err_msg=f"[{label}] y grid starts differ",
    )

    if kernel:
        py_kernel = py["kernel"].sort_values("rtime").reset_index(drop=True)
        r_kernel = r["kernel"].sort_values("rtime").reset_index(drop=True)
        np.testing.assert_allclose(
            py_kernel[["rtime", "varsum", "lati", "w"]].to_numpy(dtype=float),
            r_kernel[["rtime", "varsum", "lati", "w"]].to_numpy(dtype=float),
            rtol=1e-10,
            atol=1e-8,
            err_msg=f"[{label}] kernel bandwidth table differs",
        )

    py_raster = (
        py["raster"]
        .sort_values(["loi", "lai", "time", "rtime", "layer"])
        .reset_index(drop=True)
    )
    r_raster = r["raster"].copy()
    r_raster["loi"] = r_raster["loi"] - 1
    r_raster["lai"] = r_raster["lai"] - 1
    r_raster = r_raster.sort_values(
        ["loi", "lai", "time", "rtime", "layer"]
    ).reset_index(drop=True)
    raster_cols = ["loi", "lai", "time", "rtime", "foot", "layer"]
    np.testing.assert_allclose(
        py_raster[raster_cols].to_numpy(dtype=float),
        r_raster[raster_cols].to_numpy(dtype=float),
        rtol=1e-12,
        atol=1e-15,
        err_msg=f"[{label}] pre-smoothing raster table differs",
    )

    assert int(r["metadata"]["np"].iloc[0]) == source_particles["indx"].nunique()


def _r_plume_dilution(
    tmp_path: Path,
    rscript: str,
    r_stilt_dir: Path,
    particles: pd.DataFrame,
    r_zagl: float,
    numpar: int = 1000,
    veght: float = _VEGHT,
) -> pd.DataFrame:
    """Call STILT-R calc_plume_dilution on *particles*, return DataFrame."""
    p_in = tmp_path / "particles_in.parquet"
    p_out = tmp_path / "particles_out.parquet"
    particles.to_parquet(p_in, index=False)

    result = subprocess.run(
        [
            rscript,
            str(_R_HELPERS / "calc_plume_dilution.r"),
            str(p_in),
            str(p_out),
            str(numpar),
            str(r_zagl),
            str(veght),
            str(r_stilt_dir),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"calc_plume_dilution.r failed (exit {result.returncode}):\n{result.stderr}"
        )

    return pd.read_parquet(p_out)


def _particles(
    *,
    n: int = 1,
    times: list[float] | None = None,
    long: list[float] | None = None,
    lati: list[float] | None = None,
    foot: list[float] | None = None,
    # HNF columns — supply to test calc_plume_dilution
    mlht: list[float] | None = None,
    dens: list[float] | None = None,
    samt: list[float] | None = None,
    sigw: list[float] | None = None,
    tlgr: list[float] | None = None,
    zagl: list[float] | None = None,
) -> pd.DataFrame:
    """Build a minimal synthetic particle DataFrame."""
    times = times or [-1.0] * n
    long = long or [-112.0] * n
    lati = lati or [40.5] * n
    foot = foot or [1e-4] * n
    zagl = zagl or [5.0] * n

    df = pd.DataFrame(
        {
            "time": [float(t) for t in times],
            "indx": [float(i + 1) for i in range(n)],
            "long": [float(v) for v in long],
            "lati": [float(v) for v in lati],
            "zagl": [float(v) for v in zagl],
            "foot": [float(v) for v in foot],
        }
    )

    # Add HNF columns when provided (needed for calc_plume_dilution)
    for col, vals in [
        ("mlht", mlht),
        ("dens", dens),
        ("samt", samt),
        ("sigw", sigw),
        ("tlgr", tlgr),
    ]:
        if vals is not None:
            df[col] = [float(v) for v in vals]

    return df


def _assert_footprint_close(
    py_ds: xr.Dataset, r_ds: xr.Dataset, *, label: str = ""
) -> None:
    """Compare PYSTILT and STILT-R footprint datasets."""
    prefix = f"[{label}] " if label else ""

    # Coord tolerance must scale with magnitude: longlat coords are <360°,
    # but projected coords (e.g. UTM meters) can be ~10^7, where pyproj/proj4
    # float64 round-tripping introduces O(machine-eps × magnitude) ≈ 1e-10
    # absolute noise. rtol=1e-13 gives sub-mm at UTM scales and stays tighter
    # than 2e-11 for longlat.
    np.testing.assert_allclose(
        py_ds.lat.values,
        r_ds.lat.values,
        rtol=1e-13,
        atol=1e-12,
        err_msg=f"{prefix}lat coordinates differ",
    )
    np.testing.assert_allclose(
        py_ds.lon.values,
        r_ds.lon.values,
        rtol=1e-13,
        atol=1e-12,
        err_msg=f"{prefix}lon coordinates differ",
    )
    np.testing.assert_allclose(
        py_ds.foot.values.astype(np.float64),
        r_ds.foot.values.astype(np.float64),
        rtol=1e-7,
        atol=1e-15,
        err_msg=f"{prefix}footprint values differ",
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_single_particle_gaussian(rscript, r_stilt_dir, tmp_path):
    """
    Cluster of particles at grid centre → Gaussian blob centred on (-112, 40.5).

    STILT-R's kernel bandwidth requires ≥2 particles so that var(long) is
    non-NA.  We use 100 particles drawn from a tight normal distribution;
    this is realistic (STILT always runs an ensemble) and exercises the full
    Gaussian rasterization path.  Both tools must agree on kernel shape,
    binning, and cell-area normalization.
    """
    rng = np.random.default_rng(42)
    n = 100
    p = _particles(
        n=n,
        long=rng.normal(-112.0, 0.05, n).tolist(),
        lati=rng.normal(40.5, 0.05, n).tolist(),
        foot=[1e-3] * n,
    )

    py_ds = _py_footprint(tmp_path / "py", p)
    r_ds = _r_footprint(tmp_path / "r", rscript, r_stilt_dir, p)

    _assert_footprint_close(py_ds, r_ds, label="single_particle_gaussian")


def test_all_outside_domain(rscript, r_stilt_dir, tmp_path):
    """
    All particles well outside the grid: neither tool makes a footprint.

    STILT-R returns NULL (read here as an all-zero array). PYSTILT raises
    EmptyFootprint, which a simulation records as its ``.empty`` marker.
    """
    p = _particles(
        n=5,
        long=[-120.0, -121.0, -122.0, -123.0, -124.0],
        lati=[40.5] * 5,
        foot=[1e-4] * 5,
    )

    with pytest.raises(EmptyFootprint):
        _py_footprint(tmp_path / "py", p)
    r_ds = _r_footprint(tmp_path / "r", rscript, r_stilt_dir, p)

    assert np.all(r_ds.foot.values == 0), (
        "STILT-R: expected no footprint for out-of-domain particles"
    )


def test_boundary_particles(rscript, r_stilt_dir, tmp_path):
    """
    Particles placed at the exact grid fencepost (xmin, xmax, ymin, ymax).

    Both tools must handle these the same way — the test catches any
    off-by-one disagreement in grid-edge binning.
    """
    p = _particles(
        n=4,
        long=[_GRID.xmin, _GRID.xmax, -112.0, -112.0],
        lati=[40.5, 40.5, _GRID.ymin, _GRID.ymax],
        foot=[1e-4] * 4,
    )

    py_ds = _py_footprint(tmp_path / "py", p)
    r_ds = _r_footprint(tmp_path / "r", rscript, r_stilt_dir, p)

    _assert_footprint_close(py_ds, r_ds, label="boundary_particles")


def test_irregular_grid_extent_matches_r_cell_centers(rscript, r_stilt_dir, tmp_path):
    """
    Domain spans that are not exact multiples of resolution keep complete cells.

    STILT-R uses lower-left cell starts from head(seq(xmn, xmx, by = xres), -1).
    PYSTILT should expose the matching cell centers without inventing a partial
    upper-bound cell.
    """
    grid = Grid(
        xmin=-114.0,
        xmax=-113.0,
        ymin=39.0,
        ymax=40.0,
        xres=0.3,
        yres=0.4,
    )
    p = _particles(
        n=4,
        long=[-113.85, -113.55, -113.25, -113.55],
        lati=[39.2, 39.6, 39.2, 39.6],
        foot=[1e-4, 2e-4, 3e-4, 4e-4],
    )

    py_ds = _py_footprint(tmp_path / "py", p, grid=grid, smooth_factor=0.0)
    r_ds = _r_footprint(
        tmp_path / "r", rscript, r_stilt_dir, p, grid=grid, smooth_factor=0.0
    )

    np.testing.assert_allclose(py_ds.lon.values, [-113.85, -113.55, -113.25])
    np.testing.assert_allclose(py_ds.lat.values, [39.2, 39.6])
    _assert_footprint_close(py_ds, r_ds, label="irregular_grid_extent")


_UTM_GRID = Grid(
    xmin=388_000.0,
    xmax=442_000.0,
    ymin=4_450_000.0,
    ymax=4_518_000.0,
    xres=1_000.0,
    yres=1_000.0,
    crs="+proj=utm +zone=12 +datum=WGS84 +units=m +no_defs",
)


def _skip_without_utm(rscript: str) -> None:
    """Skip unless pyproj and R's proj4 can both project to UTM."""
    pytest.importorskip("pyproj", reason="pyproj is needed for a projected grid")
    r_proj4 = subprocess.run(
        [
            rscript,
            "-e",
            "if (!requireNamespace('proj4', quietly = TRUE)) quit(status = 1)",
        ],
        capture_output=True,
        text=True,
    )
    if r_proj4.returncode != 0:
        pytest.skip("R proj4 package is required for STILT-R non-longlat comparison")


def _day_old_particles(n: int = 200, seed: int = 290) -> pd.DataFrame:
    """
    Particles at (-112, 40.5) in their first two minutes and 0.03 degrees apart a day later.

    Two rows each in the first 100 minutes, so the R helper adds no anchor
    rows and both sides have the same ``rtime`` steps.
    """
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "time": [-1.0] * n + [-2.0] * n + [-1441.0] * n,
            "indx": [float(i + 1) for i in range(n)] * 3,
            "long": np.concatenate(
                [np.full(2 * n, -112.0), rng.normal(-112.0, 0.03, n)]
            ).tolist(),
            "lati": np.concatenate(
                [np.full(2 * n, 40.5), rng.normal(40.5, 0.03, n)]
            ).tolist(),
            "zagl": [5.0] * (3 * n),
            "foot": [0.0] * (2 * n) + [1e-3] * n,
        }
    )


def test_utm_projection_matches_r(rscript, r_stilt_dir, tmp_path):
    """
    Non-longlat grid: lon/lat particles are projected to UTM before rasterization.

    This catches projection-bound conversion, projected grid coordinates, and
    projected NetCDF dimensions. It compares unsmoothed footprints: the
    smoothing on a projected grid differs from STILT-R's on purpose
    (``test_utm_smoothing_intentionally_differs_from_r``). The particles
    move about 400 m in their hour, under a cell, so neither interpolates:
    deciding that differs too
    (``test_utm_early_interpolation_intentionally_differs_from_r``).
    """
    _skip_without_utm(rscript)
    grid = _UTM_GRID
    rng = np.random.default_rng(21)
    n = 80
    long0 = rng.normal(-112.0, 0.01, n)
    lati0 = rng.normal(40.5, 0.01, n)
    p = pd.DataFrame(
        {
            "time": [0.0] * n + [-60.0] * n,
            "indx": [float(i + 1) for i in range(n)] * 2,
            "long": np.concatenate(
                [long0, long0 + rng.normal(-0.004, 0.002, n)]
            ).tolist(),
            "lati": np.concatenate(
                [lati0, lati0 + rng.normal(-0.003, 0.002, n)]
            ).tolist(),
            "zagl": [5.0] * (2 * n),
            "foot": [0.0] * n + [1e-3] * n,
        }
    )

    py_ds = _py_footprint(tmp_path / "py", p, grid=grid, smooth_factor=0.0)
    r_ds = _r_footprint(
        tmp_path / "r", rscript, r_stilt_dir, p, grid=grid, smooth_factor=0.0
    )

    assert "x" in py_ds.coords
    assert "y" in py_ds.coords
    py_compare = py_ds.rename({"x": "lon", "y": "lat"})
    r_compare = r_ds.rename({"x": "lon", "y": "lat"})
    _assert_footprint_close(py_compare, r_compare, label="utm_projection")


def test_utm_smoothing_intentionally_differs_from_r(rscript, r_stilt_dir, tmp_path):
    """
    On a UTM grid PYSTILT smooths a footprint; STILT-R barely does.

    STILT-R applies its kernel width formula to the projected coordinates,
    so a day after release its kernel is tens of meters wide, below one
    cell of 1 km, and its footprint equals its unsmoothed one. PYSTILT works
    the width out in degrees and converts it to meters, about 2 km here.
    Both keep the same total. Guarding the difference keeps someone from
    "restoring parity" by computing the width in meters again.
    """
    _skip_without_utm(rscript)
    p = _day_old_particles()

    def as_lonlat(ds: xr.Dataset) -> xr.Dataset:
        return ds.rename({"x": "lon", "y": "lat"})

    r_ds = as_lonlat(
        _r_footprint(tmp_path / "r", rscript, r_stilt_dir, p, grid=_UTM_GRID)
    )
    r_unsmoothed = as_lonlat(
        _r_footprint(
            tmp_path / "r0", rscript, r_stilt_dir, p, grid=_UTM_GRID, smooth_factor=0.0
        )
    )
    py_ds = as_lonlat(_py_footprint(tmp_path / "py", p, grid=_UTM_GRID))

    _assert_footprint_close(r_ds, r_unsmoothed, label="stilt_r_utm_unsmoothed")
    r_foot = r_ds.foot.fillna(0).values
    py_foot = py_ds.foot.fillna(0).values
    assert np.count_nonzero(py_foot) > 2 * np.count_nonzero(r_foot)
    assert py_foot.max() < 0.75 * r_foot.max()
    np.testing.assert_allclose(py_foot.sum(), r_foot.sum(), rtol=1e-6)


def test_time_integrate(rscript, r_stilt_dir, tmp_path):
    """
    Particles at three distinct time steps, summed over time.

    STILT-R's ``time_integrate=TRUE`` gives one layer, the sum of the
    per-time-step footprints. PYSTILT's one layer as long as the run must
    hold the same values.
    """
    rng = np.random.default_rng(0)
    n_per_step = 20
    times = [-1.0, -2.0, -3.0]
    longs = rng.uniform(_GRID.xmin + 0.05, _GRID.xmax - 0.05, n_per_step * len(times))
    latis = rng.uniform(_GRID.ymin + 0.05, _GRID.ymax - 0.05, n_per_step * len(times))
    foot_vals = rng.exponential(1e-4, n_per_step * len(times))
    time_col = np.repeat(times, n_per_step).tolist()

    p = _particles(
        n=len(time_col),
        times=time_col,
        long=longs.tolist(),
        lati=latis.tolist(),
        foot=foot_vals.tolist(),
    )

    py_ds = _py_footprint(tmp_path / "py", p, time_integrate=True)
    r_ds = _r_footprint(tmp_path / "r", rscript, r_stilt_dir, p, time_integrate=True)

    assert py_ds.foot.values.shape[0] == 1, "PYSTILT: expected single time layer"
    assert r_ds.foot.values.shape[0] == 1, "STILT-R: expected single time layer"
    _assert_footprint_close(py_ds, r_ds, label="time_integrate")


def test_smooth_factor_scaling(rscript, r_stilt_dir, tmp_path):
    """
    smooth_factor=0.5 (half the default kernel) vs smooth_factor=1.0.

    At 0.5, the Gaussian is narrower: the peak cell must be higher and the
    spread smaller.  Both tools should agree on the 0.5-smoothed values.
    Uses the same 100-particle cluster as test_single_particle_gaussian so
    the kernel bandwidth is well-defined (non-zero variance).
    """
    # Two-step tracks (t=0 release + t=-360 min = 6 h back) so that
    # min(|time|)=0 per particle, giving rtime=-360 for the 6 h step.
    # Without t=0, rtime collapses to 0 for all steps → zero-width kernel
    # for every smooth_factor → both peaks identical.
    # foot=0 at t=0 is filtered before rasterization.
    rng = np.random.default_rng(42)
    n = 100
    longs = rng.normal(-112.0, 0.05, n).tolist()
    latis = rng.normal(40.5, 0.05, n).tolist()
    indx = [float(i + 1) for i in range(n)]
    p = pd.DataFrame(
        {
            "time": [0.0] * n + [-360.0] * n,
            "indx": indx * 2,
            "long": longs * 2,
            "lati": latis * 2,
            "zagl": [5.0] * (2 * n),
            "foot": [0.0] * n + [1e-3] * n,
        }
    )

    py_half = _py_footprint(tmp_path / "py_half", p, smooth_factor=0.5)
    r_half = _r_footprint(
        tmp_path / "r_half", rscript, r_stilt_dir, p, smooth_factor=0.5
    )

    py_full = _py_footprint(tmp_path / "py_full", p, smooth_factor=1.0)

    # Narrower kernel → higher peak
    assert py_half.foot.values.max() > py_full.foot.values.max(), (
        "smooth_factor=0.5 should produce a higher peak than smooth_factor=1.0"
    )

    _assert_footprint_close(py_half, r_half, label="smooth_factor_0.5")


def test_hnf_dilution_active(rscript, r_stilt_dir, tmp_path):
    """
    HNF correction active: plume << mixing depth → foot value is corrected.

    Single particle at t = -0.1 h with small sigw → small sigma → plume ≈ 12 m,
    well within pbl_mixing = veght * mlht = 0.5 * 2000 = 1000 m.
    The corrected foot differs from the raw value; both tools must agree.
    """
    r_zagl = 5.0
    p = _particles(
        times=[-0.1],
        foot=[1e-4],
        mlht=[2000.0],
        dens=[1.2],
        samt=[10.0],
        sigw=[0.01],
        tlgr=[50.0],
    )

    py_result = correct_near_field(_as_py(p), point_at(r_zagl), _VEGHT)
    r_result = _r_plume_dilution(tmp_path, rscript, r_stilt_dir, p, r_zagl=r_zagl)

    # Correction should have changed foot
    assert not np.isclose(
        py_result["flux_sensitivity"].iloc[0], p["foot"].iloc[0], rtol=1e-3
    ), "HNF correction was expected to modify foot but it did not"
    np.testing.assert_allclose(
        py_result["flux_sensitivity"].values,
        r_result["foot"].values,
        rtol=1e-7,
        err_msg="[hnf_active] corrected foot disagrees between PYSTILT and STILT-R",
    )
    np.testing.assert_allclose(
        py_result["foot_no_hnf_dilution"].values,
        r_result["foot_no_hnf_dilution"].values,
        rtol=1e-12,
        err_msg="[hnf_active] foot_no_hnf_dilution (raw foot) disagrees",
    )


def test_hnf_dilution_inactive(rscript, r_stilt_dir, tmp_path):
    """
    HNF correction inactive: plume >> mixing depth → foot value unchanged.

    Single particle at t = -6 h with large sigw → large sigma → plume ≈ 200 km,
    far above pbl_mixing = 0.5 * 100 = 50 m.
    foot_no_hnf_dilution must equal foot; both tools must agree.
    """
    r_zagl = 5.0
    p = _particles(
        times=[-6.0],
        foot=[1e-4],
        mlht=[100.0],
        dens=[1.2],
        samt=[500.0],
        sigw=[1.0],
        tlgr=[200.0],
    )

    py_result = correct_near_field(_as_py(p), point_at(r_zagl), _VEGHT)
    r_result = _r_plume_dilution(tmp_path, rscript, r_stilt_dir, p, r_zagl=r_zagl)

    # Correction should NOT have changed foot
    np.testing.assert_allclose(
        py_result["flux_sensitivity"].values,
        p["foot"].values,
        rtol=1e-12,
        err_msg="[hnf_inactive] foot should be unchanged when plume >> mixing depth",
    )
    np.testing.assert_allclose(
        py_result["flux_sensitivity"].values,
        r_result["foot"].values,
        rtol=1e-7,
        err_msg="[hnf_inactive] foot disagrees between PYSTILT and STILT-R",
    )


def _one_track(times: list[float]) -> pd.DataFrame:
    """One particle with a row per time, in the order given, and the HNF columns."""
    n = len(times)
    p = _particles(
        n=n,
        times=times,
        mlht=[2000.0] * n,
        dens=[1.2] * n,
        samt=[10.0] * n,
        sigw=[0.05] * n,
        tlgr=[50.0] * n,
    )
    p["indx"] = 1.0
    return p


def test_hnf_dilution_forward_run(rscript, r_stilt_dir, tmp_path):
    """
    HNF correction on a forward run: the plume grows outward from the release.

    One particle with rows 3 h, 0.5 h and 0.05 h after release, listed out of
    order. Both tools accumulate the plume by particle age, so the row nearest
    the release has the thinnest plume and the largest corrected foot.
    """
    r_zagl = 5.0
    p = _one_track([0.5, 3.0, 0.05])

    py_result = correct_near_field(_as_py(p), point_at(r_zagl), _VEGHT)
    r_result = _r_plume_dilution(tmp_path, rscript, r_stilt_dir, p, r_zagl=r_zagl)

    # STILT-R returns the rows sorted by particle age, PYSTILT in the order given
    py_foot = pd.Series(
        py_result["flux_sensitivity"].values, index=p["time"].values
    ).sort_index()
    r_foot = pd.Series(r_result["foot"].values, index=r_result["time"].values)
    np.testing.assert_allclose(
        py_foot.values,
        r_foot.sort_index().values,
        rtol=1e-7,
        err_msg="[hnf_forward] corrected foot disagrees between PYSTILT and STILT-R",
    )
    assert py_foot.is_monotonic_decreasing, "foot should fall as the plume grows"


def test_hnf_dilution_veght_in_meters(rscript, r_stilt_dir, tmp_path):
    """
    HNF correction with veght above 1: a height in meters above ground.

    With veght = 100 the correction applies while the plume is below 100 m, so
    the 3 h row, whose plume is deeper, keeps its foot. Read as a fraction of
    the mixed-layer height (100 * 2000 m) it would be corrected too.
    """
    r_zagl = 5.0
    p = _one_track([-0.05, -0.5, -3.0])

    py_result = correct_near_field(_as_py(p), point_at(r_zagl), 100.0)
    r_result = _r_plume_dilution(
        tmp_path, rscript, r_stilt_dir, p, r_zagl=r_zagl, veght=100.0
    )

    np.testing.assert_allclose(
        py_result["flux_sensitivity"].values,
        r_result["foot"].values,
        rtol=1e-7,
        err_msg="[veght_meters] corrected foot disagrees between PYSTILT and STILT-R",
    )
    corrected = ~np.isclose(
        py_result["flux_sensitivity"].values, p["foot"].values, rtol=1e-3
    )
    assert corrected.tolist() == [True, True, False]


def test_early_time_multi_timestep(rscript, r_stilt_dir, tmp_path):
    """
    Multiple timesteps within the 100-minute early-time window, slow movement.

    All existing synthetic tests use a single non-zero timestep per particle
    (anchor rows copy the release position, so only t=-1 has foot>0).  This
    means every particle has the same rtime, and the kernel is only computed
    once.  Here particles have genuine foot values at five timesteps spanning
    0–50 minutes, so the kernel bandwidth is computed at five distinct rtimes
    and the footprint accumulates over multiple independent raster layers.

    Particle movement is kept small (0.001° per step, far below xres=0.01°)
    so should_interpolate=FALSE and we avoid the sub-minute interpolation path.
    """
    rng = np.random.default_rng(7)
    n = 20
    times = [0.0, -1.0, -5.0, -20.0, -50.0]
    base_long = rng.normal(-112.0, 0.02, n)
    base_lati = rng.normal(40.5, 0.02, n)
    rows = []
    for i, t in enumerate(times):
        rows.append(
            pd.DataFrame(
                {
                    "time": [t] * n,
                    "indx": [float(j + 1) for j in range(n)],
                    # Slow drift: 0.001° per step << xres=0.01° → no sub-minute interp
                    "long": (base_long - i * 0.001).tolist(),
                    "lati": (base_lati + i * 0.001).tolist(),
                    "zagl": [5.0] * n,
                    "foot": [0.0 if t == 0.0 else 1e-3] * n,
                }
            )
        )
    p = pd.concat(rows, ignore_index=True)

    py_ds = _py_footprint(tmp_path / "py", p)
    r_ds = _r_footprint(tmp_path / "r", rscript, r_stilt_dir, p)

    assert py_ds.foot.values.sum() > 0, "footprint should be non-zero"
    _assert_footprint_close(py_ds, r_ds, label="early_time_multi_timestep")


def test_early_interpolation_with_hysplit_columns_matches_r(
    rscript, r_stilt_dir, tmp_path
):
    """
    Fast early tracks with extra HYSPLIT columns are interpolated, as STILT-R does.

    STILT-R's simulation_step passes calc_footprint only time, indx, long,
    lati and foot, so the rows its sub-minute interpolation inserts survive
    na.omit(). PYSTILT's calc_footprint keeps the same columns, so a real
    trajectory table with zagl, mlht, dens and the rest is interpolated too
    (#288).
    """
    rng = np.random.default_rng(17)
    n = 20
    times = [0.0, -1.0, -5.0, -50.0, -120.0]
    base_long = rng.normal(-112.0, 0.02, n)
    base_lati = rng.normal(40.5, 0.02, n)
    rows = []
    for t in times:
        rows.append(
            pd.DataFrame(
                {
                    "time": [t] * n,
                    "indx": [float(j + 1) for j in range(n)],
                    "long": (base_long + abs(t) * 0.005).tolist(),
                    "lati": (base_lati - abs(t) * 0.001).tolist(),
                    "zagl": [5.0 + abs(t) * 0.01] * n,
                    "foot": [0.0 if t == 0.0 else 1e-3] * n,
                    "mlht": [1000.0] * n,
                    "dens": [1.2] * n,
                    "samt": [abs(t) * 60.0] * n,
                    "sigw": [0.5] * n,
                    "tlgr": [100.0] * n,
                }
            )
        )
    p = pd.concat(rows, ignore_index=True)

    py_ds = _py_footprint(tmp_path / "py", p)
    r_ds = _r_footprint(tmp_path / "r", rscript, r_stilt_dir, p)

    assert py_ds.foot.values.sum() > 0, "footprint should be non-zero"
    _assert_footprint_close(py_ds, r_ds, label="early_interp_hysplit_columns")


def test_calc_footprint_intermediate_tables_match_r(rscript, r_stilt_dir, tmp_path):
    """
    STILT-R parity at the main calc_footprint intermediate stages.

    Final footprint agreement can hide where a future drift starts.  This
    checks the post-interpolation particle table, rtime calculation, half-open
    grid starts, kernel bandwidth table, and pre-smoothing raster bins.
    """
    rng = np.random.default_rng(31)
    n = 20
    times = [0.0, -1.0, -5.0, -50.0, -120.0]
    base_long = rng.normal(-112.0, 0.02, n)
    base_lati = rng.normal(40.5, 0.02, n)
    rows = []
    for t in times:
        rows.append(
            pd.DataFrame(
                {
                    "time": [t] * n,
                    "indx": [float(j + 1) for j in range(n)],
                    "long": (base_long + abs(t) * 0.005).tolist(),
                    "lati": (base_lati - abs(t) * 0.001).tolist(),
                    "zagl": [5.0 + abs(t) * 0.01] * n,
                    "foot": [0.0 if t == 0.0 else 1e-3] * n,
                    "mlht": [1000.0] * n,
                    "dens": [1.2] * n,
                    "samt": [abs(t) * 60.0] * n,
                    "sigw": [0.5] * n,
                    "tlgr": [100.0] * n,
                }
            )
        )
    p = pd.concat(rows, ignore_index=True)

    py = _py_footprint_stages(p)
    r = _r_footprint_stages(tmp_path, rscript, r_stilt_dir, p)

    _assert_stages_close(py, r, source_particles=p, label="longlat")


def test_calc_footprint_utm_intermediate_tables_match_r(rscript, r_stilt_dir, tmp_path):
    """
    STILT-R parity for projected calc_footprint intermediate stages.

    This extends the final UTM footprint comparison by checking that both tools
    project particle coordinates and grid limits the same way before computing
    grid starts and raster bins. It runs unsmoothed, so the padding the raster
    bins count from is the same in both: the kernel width on a projected grid
    differs from STILT-R's on purpose
    (``test_calc_footprint_utm_kernel_width_intentionally_differs_from_r``).
    Each particle drifts a few hundred meters in its first hour, under a
    cell, so neither interpolates: deciding that differs too
    (``test_utm_early_interpolation_intentionally_differs_from_r``).
    """
    _skip_without_utm(rscript)
    grid = _UTM_GRID

    rng = np.random.default_rng(32)
    n = 40
    long0 = rng.normal(-112.0, 0.015, n)
    lati0 = rng.normal(40.5, 0.015, n)
    rows = []
    for t, foot in [(0.0, 0.0), (-60.0, 1e-3), (-180.0, 2e-3)]:
        rows.append(
            pd.DataFrame(
                {
                    "time": [t] * n,
                    "indx": [float(j + 1) for j in range(n)],
                    "long": (
                        long0 + abs(t) * 0.00005 + rng.normal(0, 0.002, n)
                    ).tolist(),
                    "lati": (
                        lati0 - abs(t) * 0.00002 + rng.normal(0, 0.002, n)
                    ).tolist(),
                    "zagl": [5.0 + abs(t) * 0.01] * n,
                    "foot": [foot] * n,
                    "mlht": [1000.0] * n,
                    "dens": [1.2] * n,
                    "samt": [abs(t) * 60.0] * n,
                    "sigw": [0.5] * n,
                    "tlgr": [100.0] * n,
                }
            )
        )
    p = pd.concat(rows, ignore_index=True)

    py = _py_footprint_stages(p, grid=grid, smooth_factor=0.0)
    r = _r_footprint_stages(
        tmp_path, rscript, r_stilt_dir, p, grid=grid, smooth_factor=0.0
    )

    _assert_stages_close(py, r, source_particles=p, label="utm", kernel=False)


def _northward_r_particles(n: int = 50, seed: int = 307) -> pd.DataFrame:
    """
    Particles leaving (-112, 40.5) north at about 7 m/s, one row a minute for 100 minutes.

    Each step is about 0.005 degrees of latitude, 555 m: more than a cell of
    0.001 degree or of 100 m. Only the columns STILT-R's ``simulation_step``
    passes to ``calc_footprint``: with another column, such as ``zagl``,
    ``na.omit`` drops every row the interpolation adds.
    """
    rng = np.random.default_rng(seed)
    times = -np.arange(1.0, 101.0)
    frames = []
    for i in range(n):
        speed = 0.005 * (1 + 0.1 * rng.normal())
        frames.append(
            pd.DataFrame(
                {
                    "time": times,
                    "indx": float(i + 1),
                    "long": -112.0 + 0.0005 * rng.normal(),
                    "lati": 40.5 + speed * np.abs(times),
                    "foot": 1e-3,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_utm_early_interpolation_intentionally_differs_from_r(
    rscript, r_stilt_dir, tmp_path
):
    """
    On 100 m UTM cells PYSTILT interpolates 555 m steps; STILT-R does not.

    STILT-R measures the steps in degrees and compares them with ``xres`` and
    ``yres`` in meters, so on a grid in meters it never interpolates. PYSTILT
    measures them on the projected grid (#307), so it interpolates exactly
    as STILT-R does on 0.001 degree cells, about the same size. Guarding the
    difference keeps someone from "restoring parity" by comparing degrees
    with meters again.
    """
    _skip_without_utm(rscript)
    p = _northward_r_particles()
    bounds = {"xmin": -112.05, "xmax": -111.95, "ymin": 40.45, "ymax": 41.05}
    utm = projected_grid(**bounds, xres=100.0, yres=100.0, crs=_UTM_GRID.crs)
    longlat = Grid(**bounds, xres=0.001, yres=0.001)
    cols = ["time", "indx", "long", "lati", "foot"]

    def interpolated(stages: dict[str, pd.DataFrame]) -> pd.DataFrame:
        table = stages["p_after_interp"][cols].astype(float)
        return table.sort_values(["indx", "time"], ascending=[True, False]).reset_index(
            drop=True
        )

    r_utm = interpolated(
        _r_footprint_stages(tmp_path / "r_utm", rscript, r_stilt_dir, p, grid=utm)
    )
    r_longlat = interpolated(
        _r_footprint_stages(
            tmp_path / "r_longlat", rscript, r_stilt_dir, p, grid=longlat
        )
    )
    py_utm = interpolated(_py_footprint_stages(p, grid=utm))

    assert len(r_utm) == len(p)  # STILT-R: not interpolated
    assert len(r_longlat) > 2 * len(p)
    np.testing.assert_allclose(
        py_utm.to_numpy(),
        r_longlat.to_numpy(),
        rtol=1e-12,
        atol=1e-15,
        err_msg="PYSTILT on UTM no longer interpolates as STILT-R does on 0.001 degree",
    )


def test_calc_footprint_utm_kernel_width_intentionally_differs_from_r(
    rscript, r_stilt_dir, tmp_path
):
    """
    On a UTM grid PYSTILT's kernel is the longitude/latitude one in meters; STILT-R's is not.

    STILT-R computes ``0.06 * varsum**0.25 * sqrt(|rtime| / 1440)`` from the
    projected coordinates, in square roots of meters. PYSTILT computes the
    longitude/latitude grid's width in degrees and multiplies it by the
    length of a degree of longitude, measured with the projection. Both are
    checked here, and the gap pinned: a day after release PYSTILT's kernel
    is more than 30 times wider.
    """
    _skip_without_utm(rscript)
    from stilt.footprint.gridding import _grid_units_per_degree_longitude

    p = _day_old_particles()
    py = _py_footprint_stages(p, grid=_UTM_GRID)
    r = _r_footprint_stages(tmp_path, rscript, r_stilt_dir, p, grid=_UTM_GRID)
    py_lonlat = _py_footprint_stages(p)

    py_kernel = py["kernel"].sort_values("rtime").reset_index(drop=True)
    r_kernel = r["kernel"].sort_values("rtime").reset_index(drop=True)
    ll_kernel = py_lonlat["kernel"].sort_values("rtime").reset_index(drop=True)
    np.testing.assert_array_equal(py_kernel["rtime"], r_kernel["rtime"])

    # STILT-R: its formula on the projected coordinates, in sqrt(meters).
    x, y = py["p_with_rtime"]["long"], py["p_with_rtime"]["lati"]
    rtime = py["p_with_rtime"]["rtime"]
    varsum_m = (x.groupby(rtime).var() + y.groupby(rtime).var()).sort_index()
    r_expected = (
        0.06
        * varsum_m.to_numpy() ** 0.25
        * np.sqrt(np.abs(varsum_m.index.to_numpy()) / 1440)
    )
    np.testing.assert_allclose(r_kernel["w"], r_expected, rtol=1e-10, atol=1e-12)

    # PYSTILT: the longitude/latitude width, converted to meters.
    per_degree = _grid_units_per_degree_longitude(
        _UTM_GRID.crs,
        lon=np.full(len(ll_kernel), -112.0),
        lat=ll_kernel["lati"].to_numpy(),
    )
    np.testing.assert_allclose(py_kernel["w"], ll_kernel["w"] * per_degree, rtol=1e-3)

    # The steps whose particles have spread (the first two minutes have not).
    spread = r_kernel["w"] > 0
    assert spread.any()
    assert (py_kernel["w"][spread] > 30 * r_kernel["w"][spread]).all()


def test_mass_conservation_smooth_zero(rscript, r_stilt_dir, tmp_path):
    """
    smooth_factor=0 footprint sum equals total in-domain foot / n_particles.

    When smooth_factor=0 the kernel is a 1×1 delta function, so convolution
    is a no-op and no mass moves between cells.  The footprint array sum must
    therefore equal sum(foot_values) / n_particles for particles that land
    inside the domain — a discrete mass-conservation identity.

    Both tools are checked independently against the analytical expected value,
    then against each other.
    """
    n_par = 20
    rng = np.random.default_rng(42)
    rows = []
    for t in [-1.0, -61.0]:
        rows.append(
            pd.DataFrame(
                {
                    "time": [t] * n_par,
                    "indx": [float(i + 1) for i in range(n_par)],
                    "long": rng.normal(-112.0, 0.05, n_par).tolist(),
                    "lati": rng.normal(40.5, 0.05, n_par).tolist(),
                    "zagl": [5.0] * n_par,
                    "foot": [1e-4] * n_par,
                }
            )
        )
    p = pd.concat(rows, ignore_index=True)
    grid = Grid(xmin=-112.5, xmax=-111.5, ymin=40.0, ymax=41.0, xres=0.1, yres=0.1)

    py_ds = _py_footprint(tmp_path / "py", p, grid=grid, smooth_factor=0.0)
    r_ds = _r_footprint(
        tmp_path / "r", rscript, r_stilt_dir, p, grid=grid, smooth_factor=0.0
    )

    expected_sum = float(p["foot"].sum()) / n_par

    np.testing.assert_allclose(
        float(py_ds.foot.values.sum()),
        expected_sum,
        rtol=1e-6,
        err_msg="PYSTILT smooth_factor=0 footprint violates mass conservation.",
    )
    np.testing.assert_allclose(
        float(r_ds.foot.values.sum()),
        expected_sum,
        rtol=1e-6,
        err_msg="STILT-R smooth_factor=0 footprint violates mass conservation.",
    )
    np.testing.assert_allclose(
        py_ds.foot.values.astype(np.float64),
        r_ds.foot.values.astype(np.float64),
        rtol=1e-7,
        atol=1e-8,
        err_msg="smooth_factor=0: PYSTILT and R footprints differ.",
    )


def test_gaussian_convolution_does_not_create_mass(tmp_path):
    """
    Gaussian smoothing must not increase total footprint mass.

    Convolution with a kernel that sums to 1 is mass-conserving for interior
    particles.  For particles near the domain edge the kernel is truncated by
    zero-padding, so the smoothed total can only decrease.  Tests smooth_factor
    1.0 and 2.0 (larger kernel → more edge truncation).

    This is a Python-only invariant test; the equivalent R check is covered by
    the live fidelity scenarios (SMOOTH, HIGH_SMOOTH) via test_footprint_matches_r.
    """
    rng = np.random.default_rng(7)
    n = 50
    p = _particles(
        n=n,
        long=rng.normal(-112.0, 0.02, n).tolist(),
        lati=rng.normal(40.5, 0.02, n).tolist(),
        foot=[1e-3] * n,
    )
    grid = Grid(xmin=-112.5, xmax=-111.5, ymin=40.0, ymax=41.0, xres=0.01, yres=0.01)

    py_zero = _py_footprint(tmp_path / "py0", p, grid=grid, smooth_factor=0.0)
    py_one = _py_footprint(tmp_path / "py1", p, grid=grid, smooth_factor=1.0)
    py_two = _py_footprint(tmp_path / "py2", p, grid=grid, smooth_factor=2.0)

    s0 = float(py_zero.foot.values.sum())
    s1 = float(py_one.foot.values.sum())
    s2 = float(py_two.foot.values.sum())

    assert s1 <= s0 * (1 + 1e-10), f"smooth_factor=1 created mass: {s1:.6e} > {s0:.6e}"
    assert s2 <= s0 * (1 + 1e-10), f"smooth_factor=2 created mass: {s2:.6e} > {s0:.6e}"
    np.testing.assert_allclose(
        s1,
        s0,
        rtol=1e-4,
        err_msg="Interior particles: smooth_factor=1 should be nearly mass-conserving.",
    )


def test_extreme_foot_gridding_matches_r(rscript, r_stilt_dir, tmp_path):
    """
    Gridding with large foot values (as after HNF at near-surface) matches R.

    Synthetic particles carry foot=0.1, mimicking the amplified sensitivity
    that HNF correction produces at very low AGL.  HNF itself is NOT applied
    here — foot is set directly to exercise the bincount accumulation and
    kernel convolution at extreme magnitudes.  The actual HNF pathway is
    covered end-to-end by the LOW_AGL live fidelity scenario.

    atol=1e-8 accommodates summation-order drift that scales with max_foot:
    O(N * ε * 0.1) ≈ 2e-14 — well within the tolerance.
    """
    n_par = 15
    rng = np.random.default_rng(99)
    rows = []
    for t in [-1.0, -61.0]:
        rows.append(
            pd.DataFrame(
                {
                    "time": [t] * n_par,
                    "indx": [float(i + 1) for i in range(n_par)],
                    "long": rng.normal(-112.0, 0.02, n_par).tolist(),
                    "lati": rng.normal(40.5, 0.02, n_par).tolist(),
                    "zagl": [0.5] * n_par,
                    "foot": [0.1] * n_par,
                }
            )
        )
    p = pd.concat(rows, ignore_index=True)

    py_ds = _py_footprint(tmp_path / "py", p, smooth_factor=1.0)
    r_ds = _r_footprint(tmp_path / "r", rscript, r_stilt_dir, p, smooth_factor=1.0)

    np.testing.assert_allclose(
        py_ds.foot.values.astype(np.float64),
        r_ds.foot.values.astype(np.float64),
        rtol=1e-7,
        atol=1e-8,
        err_msg="Extreme foot values: PYSTILT and R footprints differ.",
    )


def test_latitude_kernel_scaling(rscript, r_stilt_dir, tmp_path):
    """
    Kernel bandwidth scales with cos(lat) for longlat projections.

    STILT-R computes grid_conv = cos(lat * π/180) and divides it into the
    bandwidth: w = smooth_factor * 0.06 * di * ti / grid_conv.  At lat=60°
    (cos≈0.50) the kernel is ~1.9× wider than at lat=20° (cos≈0.94).

    Both Python and R are run on identical particle clusters centred at each
    latitude; the test passes only if both agree at rtol=1e-7.  If either
    implementation omits or mismeasures the cos correction the footprint
    values will diverge.
    """
    rng = np.random.default_rng(99)
    n = 100
    spread_lon = rng.normal(0.0, 0.03, n)
    spread_lat = rng.normal(0.0, 0.03, n)

    for lat_center, lon_center in [(20.0, -112.0), (60.0, -112.0)]:
        grid = Grid(
            xmin=lon_center - 1.0,
            xmax=lon_center + 1.0,
            ymin=lat_center - 1.0,
            ymax=lat_center + 1.0,
            xres=0.01,
            yres=0.01,
        )
        p = _particles(
            n=n,
            long=(lon_center + spread_lon).tolist(),
            lati=(lat_center + spread_lat).tolist(),
            foot=[1e-3] * n,
        )
        tag = str(int(lat_center))
        py_ds = _py_footprint(tmp_path / f"py_{tag}", p, grid=grid)
        r_ds = _r_footprint(tmp_path / f"r_{tag}", rscript, r_stilt_dir, p, grid=grid)
        _assert_footprint_close(py_ds, r_ds, label=f"lat_{tag}")


@pytest.mark.parametrize(("xres", "yres"), [(0.02, 0.01), (0.01, 0.02)])
def test_non_square_cells_match_r(rscript, r_stilt_dir, tmp_path, xres, yres):
    """
    Smoothing on cells with ``xres`` different from ``yres``.

    The kernel has a different number of cells along longitude and latitude.
    STILT-R's ``permute.f90`` read it as if the two were equal until
    uataq/stilt#148, which gave a footprint total off by several percent or a
    read past the end of the kernel. Both orders of the two resolutions are
    checked against the pinned commit, which has the fix.
    """
    grid = Grid(xmin=-112.5, xmax=-111.5, ymin=40.0, ymax=41.0, xres=xres, yres=yres)
    p = _day_old_particles()

    py = _py_footprint(tmp_path / "py", p, grid=grid)
    r = _r_footprint(tmp_path / "r", rscript, r_stilt_dir, p, grid=grid)

    _assert_footprint_close(py, r, label=f"xres{xres}_yres{yres}")


def test_global_grid_matches_r(rscript, r_stilt_dir, tmp_path):
    """
    Global 360°-wide grid (xmin=-180, xmax=180).

    STILT-R (calc_footprint.r:87-91) detects ``xdist == 0`` and re-anchors
    bounds to [-180, 180], which is how the grid is written here.  The full pipeline must agree
    on a wide-grid scenario where the kernel doesn't span the antimeridian.
    """
    rng = np.random.default_rng(7)
    n = 150
    p = _particles(
        n=n,
        long=rng.normal(-112.0, 0.5, n).tolist(),
        lati=rng.normal(40.0, 0.5, n).tolist(),
        foot=[1e-3] * n,
    )
    grid = Grid(
        xmin=-180.0,
        xmax=180.0,
        ymin=-90.0,
        ymax=90.0,
        xres=1.0,
        yres=1.0,
    )

    py_ds = _py_footprint(tmp_path / "py", p, grid=grid)
    r_ds = _r_footprint(tmp_path / "r", rscript, r_stilt_dir, p, grid=grid)

    _assert_footprint_close(py_ds, r_ds, label="global_grid")


def test_global_grid_across_180_intentionally_differs_from_r(
    rscript, r_stilt_dir, tmp_path
):
    """
    On a global grid a cloud across 180° is smoothed differently from STILT-R, on purpose.

    STILT-R takes the variance of the longitudes as written (-180 to 180), so a
    cloud at 179.9° gets a kernel many times too wide, and what it spreads past
    the grid's edges is lost. PYSTILT measures the cloud as one and wraps the
    smoothing across the seam (#311). The same cloud at 175° does not meet the
    seam, and both agree there. Guarding the difference keeps someone from
    "restoring parity" by measuring the longitudes as written again.
    """
    grid = Grid(xmin=-180.0, xmax=180.0, ymin=48.0, ymax=52.0, xres=0.05, yres=0.05)
    rng = np.random.default_rng(7)
    n = 150
    dlon, dlat = rng.normal(0.0, 0.3, n), rng.normal(0.0, 0.3, n)

    def cloud(lon0: float) -> pd.DataFrame:
        """Each particle: two release rows (no influence), then a day later its spread position."""
        late = lon0 + dlon
        lon = ((np.r_[np.full(2 * n, lon0), late] + 180.0) % 360.0) - 180.0
        p = _particles(
            n=3 * n,
            times=[-1.0] * n + [-2.0] * n + [-1441.0] * n,
            long=lon.tolist(),
            lati=(50.0 + np.r_[np.zeros(2 * n), dlat]).tolist(),
            foot=[0.0] * (2 * n) + [1e-3] * n,
        )
        p["indx"] = np.tile(np.arange(1.0, n + 1), 3)
        return p

    kw = {"grid": grid, "time_integrate": True}
    py_beside = _py_footprint(tmp_path / "py175", cloud(175.0), **kw)
    r_beside = _r_footprint(tmp_path / "r175", rscript, r_stilt_dir, cloud(175.0), **kw)
    _assert_footprint_close(py_beside, r_beside, label="global_175")

    py = _py_footprint(tmp_path / "py", cloud(179.9), **kw)
    r = _r_footprint(tmp_path / "r", rscript, r_stilt_dir, cloud(179.9), **kw)
    py_foot, r_foot = py.foot.fillna(0).to_numpy(), r.foot.fillna(0).to_numpy()
    np.testing.assert_allclose(py_foot.sum(), 1e-3, rtol=1e-9)
    assert r_foot.sum() < 0.9 * py_foot.sum(), "STILT-R no longer loses the footprint."
    assert np.count_nonzero(r_foot) > 3 * np.count_nonzero(py_foot)


def test_grid_edge_at_180_intentionally_differs_from_r(rscript, r_stilt_dir, tmp_path):
    """
    Particles just across 180° from a grid's edge are smoothed onto it, unlike STILT-R, on purpose.

    On a grid from -180° to -170° STILT-R leaves the longitudes as written, so
    a cloud at 179.85° is 360° from the grid and is dropped: no footprint.
    PYSTILT pads the grid across 180° as it pads any edge, and gives the
    footprint of the same cloud and grid turned by 180°, where both agree
    (#321). Guarding the difference keeps someone from "restoring parity" by
    dropping the particles again.
    """
    rng = np.random.default_rng(3)
    n = 400
    dlon, dlat = rng.normal(0.0, 0.03, n), rng.normal(0.0, 0.3, n)

    def cloud(lon0: float) -> pd.DataFrame:
        """Each particle: two release rows (no influence), then its position ten days later."""
        late = lon0 + dlon
        lon = ((np.r_[np.full(2 * n, lon0), late] + 180.0) % 360.0) - 180.0
        p = _particles(
            n=3 * n,
            times=[-1.0] * n + [-2.0] * n + [-14401.0] * n,
            long=lon.tolist(),
            lati=(50.0 + np.r_[np.zeros(2 * n), dlat]).tolist(),
            foot=[0.0] * (2 * n) + [1e-3] * n,
        )
        p["indx"] = np.tile(np.arange(1.0, n + 1), 3)
        return p

    def grid(xmin: float) -> Grid:
        return Grid(
            xmin=xmin, xmax=xmin + 10.0, ymin=45.0, ymax=55.0, xres=0.1, yres=0.1
        )

    away = {"grid": grid(0.0), "time_integrate": True}
    py_away = _py_footprint(tmp_path / "py_away", cloud(-0.15), **away)
    r_away = _r_footprint(
        tmp_path / "r_away", rscript, r_stilt_dir, cloud(-0.15), **away
    )
    _assert_footprint_close(py_away, r_away, label="edge_away_from_180")

    edge = {"grid": grid(-180.0), "time_integrate": True}
    py = _py_footprint(tmp_path / "py", cloud(179.85), **edge)
    r = _r_footprint(tmp_path / "r", rscript, r_stilt_dir, cloud(179.85), **edge)
    assert np.all(r.foot.fillna(0).to_numpy() == 0), "STILT-R now keeps the particles."
    # Both are read back from their files, so compared at the files' precision.
    np.testing.assert_allclose(py.foot.to_numpy(), py_away.foot.to_numpy(), rtol=1e-6)
    assert float(py.foot.sum()) > 1e-5


def test_early_interpolation_across_180_intentionally_differs_from_r(
    rscript, r_stilt_dir, tmp_path
):
    """
    Positions interpolated across 180° stay near the particles, unlike STILT-R's, on purpose.

    HYSPLIT writes longitudes from -180 to 180, and STILT-R interpolates
    them as written, so a step from 179.99° to -179.95° on a global grid
    passes through 0° and puts part of its ``foot`` on the far side of the
    earth. PYSTILT interpolates the short way round (#316). The same cloud
    crossing 0° instead has no such step, and both agree there. Guarding the
    difference keeps someone from "restoring parity" by interpolating the
    longitudes as written again.
    """
    grid = Grid(xmin=-180.0, xmax=180.0, ymin=48.0, ymax=52.0, xres=0.05, yres=0.05)
    rng = np.random.default_rng(5)
    n, t = 40, np.arange(1.0, 101.0)
    offsets = rng.normal(0.0, 0.002, n)

    def cloud(lon0: float) -> pd.DataFrame:
        """Each particle moves east 0.06° a minute, more than a cell, for 100 minutes."""
        lon = lon0 + offsets[:, None] + 0.06 * (t - 1.0)
        p = _particles(
            n=n * len(t),
            times=np.tile(-t, n).tolist(),
            long=(((lon + 180.0) % 360.0) - 180.0).ravel().tolist(),
            lati=np.tile(50.0 + 0.001 * (t - 1.0), n).tolist(),
            foot=[1e-5] * (n * len(t)),
        )
        p["indx"] = np.repeat(np.arange(1.0, n + 1), len(t))
        return p

    kw = {"grid": grid, "smooth_factor": 0.0, "time_integrate": True}
    py_away = _py_footprint(tmp_path / "py_away", cloud(-3.0037), **kw)
    r_away = _r_footprint(
        tmp_path / "r_away", rscript, r_stilt_dir, cloud(-3.0037), **kw
    )
    _assert_footprint_close(py_away, r_away, label="interpolation_across_0")

    py = _py_footprint(tmp_path / "py", cloud(176.9963), **kw)
    r = _r_footprint(tmp_path / "r", rscript, r_stilt_dir, cloud(176.9963), **kw)
    far = np.abs(py.lon.to_numpy()) < 90.0
    py_foot, r_foot = py.foot.fillna(0).to_numpy(), r.foot.fillna(0).to_numpy()
    assert py_foot[..., far].sum() == 0
    np.testing.assert_allclose(py_foot.sum(), r_foot.sum(), rtol=1e-6)
    assert r_foot[..., far].sum() > 0, "STILT-R now interpolates the short way round."


@pytest.mark.parametrize("xmax", [190.0, -170.0])
def test_grid_across_180_matches_stilt_r(rscript, r_stilt_dir, tmp_path, xmax):
    """
    A grid across 180° has STILT-R's footprint, longitudes included.

    STILT-R shifts such a grid and its particles to 0° to 360°, and labels
    the cells east from ``xmin``: 170° to 190°. PYSTILT moves the particles
    onto the grid by whole turns instead, and gets the same cells.
    """
    grid = Grid(xmin=170.0, xmax=xmax, ymin=48.0, ymax=52.0, xres=0.05, yres=0.05)
    rng = np.random.default_rng(11)
    n, t = 40, np.arange(1.0, 121.0)
    lon = 179.9 + rng.normal(0.0, 0.3, n)[:, None] * np.sqrt(t / t[-1])
    lat = 50.0 + rng.normal(0.0, 0.3, n)[:, None] * np.sqrt(t / t[-1])
    p = _particles(
        n=n * len(t),
        times=np.tile(-t, n).tolist(),
        long=(((lon + 180.0) % 360.0) - 180.0).ravel().tolist(),
        lati=lat.ravel().tolist(),
        foot=[1e-3] * (n * len(t)),
    )
    p["indx"] = np.repeat(np.arange(1.0, n + 1), len(t))

    kw = {"grid": grid, "smooth_factor": 1.0, "time_integrate": True}
    py = _py_footprint(tmp_path / "py", p, **kw)
    r = _r_footprint(tmp_path / "r", rscript, r_stilt_dir, p, **kw)

    np.testing.assert_allclose(py.lon[[0, -1]], [170.025, 189.975], atol=1e-9)
    _assert_footprint_close(py, r, label="across_180")


def test_committed_reference_matches_stilt_r(rscript, r_stilt_dir, tmp_path):
    """
    The saved STILT-R footprint the unit suite compares against is still STILT-R's.

    ``tests/footprint/test_stilt_r_reference.py`` compares PYSTILT with
    ``tests/fixtures/footprint_reference/stilt_r_foot.nc``; when this fails
    after a ``STILT_R_SHA`` bump, rerun ``make_reference.py`` there.
    """
    p = pd.read_csv(REFERENCE_DIR / "particles.csv")
    r_ds = _r_footprint(tmp_path, rscript, r_stilt_dir, p, grid=Grid(**REFERENCE_GRID))
    with xr.open_dataset(REFERENCE_DIR / "stilt_r_foot.nc") as saved:
        _assert_footprint_close(saved.load(), r_ds, label="committed reference")
