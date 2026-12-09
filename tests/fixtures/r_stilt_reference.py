"""
Single source of truth for the seeded STILT-R reference cases.

Defines all canonical scenarios used by the PYSTILT fidelity integration tests.
Each scenario is represented by a :class:`ReferenceScenario` instance that knows
how to build the PYSTILT objects it needs.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Literal

import pandas as pd
from runtraj.models.hysplit.config import PARTICLE_COLUMNS

# ---------------------------------------------------------------------------
# Shared reference constants
# ---------------------------------------------------------------------------

REFERENCE_MET = "hrrr"
REFERENCE_TIME = dt.datetime(2021, 1, 15, 6, 0)
REFERENCE_SUMMER_TIME = dt.datetime(2021, 7, 15, 6, 0)
REFERENCE_LONGITUDE = -112.0
REFERENCE_LATITUDE = 40.5
REFERENCE_ALTITUDE = 5.0

REFERENCE_N_HOURS = -6
REFERENCE_NUMPAR = 1000
REFERENCE_KRAND = 2
REFERENCE_SEED = 42
REFERENCE_MET_FILE_FORMAT = "%Y%m%d_%H"

REFERENCE_XMIN = -113.0
REFERENCE_XMAX = -111.0
REFERENCE_YMIN = 39.5
REFERENCE_YMAX = 41.5
REFERENCE_XRES = 0.01
REFERENCE_YRES = 0.01

REFERENCE_VARSIWANT = [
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

#: PYSTILT's names for STILT-R's particle columns, which are HYSPLIT's codes:
#: runtraj's names for them, the one map from STILT-R's tables to PYSTILT's.
PYSTILT_NAMES = {r: py for r, py in PARTICLE_COLUMNS.items() if r != py}
#: STILT-R's names for PYSTILT's particle columns.
STILT_R_NAMES = {py: r for r, py in PYSTILT_NAMES.items()}
#: Particle columns STILT-R writes in minutes and PYSTILT in seconds.
_MINUTE_COLUMNS = ("time", "samt")


def as_pystilt(r_particles: pd.DataFrame) -> pd.DataFrame:
    """STILT-R's particle table in PYSTILT's names and units (seconds)."""
    minutes = [c for c in _MINUTE_COLUMNS if c in r_particles.columns]
    return r_particles.assign(**{c: r_particles[c] * 60 for c in minutes}).rename(
        columns=PYSTILT_NAMES
    )


def as_stilt_r(particles: pd.DataFrame) -> pd.DataFrame:
    """PYSTILT's particle table in STILT-R's names and units (minutes)."""
    r = particles.rename(columns=STILT_R_NAMES)
    minutes = [c for c in _MINUTE_COLUMNS if c in r.columns]
    return r.assign(**{c: r[c] / 60 for c in minutes})


# Trajectory columns present when hnf_plume=True, in PYSTILT's names
_TRAJ_COLS_WITH_HNF: tuple[str, ...] = (
    "age",
    "particle",
    "lon",
    "lat",
    "zagl",
    "flux_sensitivity",
    "mixed_layer_height",
    "density",
    "surface_layer_time",
    "vertical_wind_std",
    "lagrangian_timescale",
    "foot_no_hnf_dilution",
)

# Trajectory columns present when hnf_plume=False (no foot_no_hnf_dilution column)
_TRAJ_COLS_NO_HNF: tuple[str, ...] = (
    "age",
    "particle",
    "lon",
    "lat",
    "zagl",
    "flux_sensitivity",
    "mixed_layer_height",
    "density",
    "surface_layer_time",
    "vertical_wind_std",
    "lagrangian_timescale",
)


# ---------------------------------------------------------------------------
# ReferenceScenario dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReferenceScenario:
    """
    A seeded fidelity case, run in PYSTILT and compared with STILT-R run live.

    It holds every parameter both runs need.

    Attributes
    ----------
    name
        Short slug used as a scenario identifier (e.g. ``"point"``).
    description
        Human-readable label shown in pytest output.
    release_type
        ``"point"`` | ``"column"`` | ``"multipoint"``.
    longitude, latitude
        Scalar for point/column releases; tuple for multipoint.
    altitude
        Scalar for point; ``(bottom, top)`` tuple for column;
        tuple of per-point altitudes for multipoint.
    n_hours, numpar, krand, seed
        Transport controls passed to :class:`~runtraj.config.ProjectConfig`.
    hnf_plume
        Whether to apply hyper-near-field plume dilution.
    veght
        Height below which a particle counts toward ``foot``: a fraction of the
        mixed-layer height when 1 or less, meters above ground when larger.
    smooth_factor
        Gaussian footprint smoothing scale (1.0 = default).
    time_integrate
        If True, STILT-R sums the footprint over time, and PYSTILT makes one
        layer as long as the run (``tres`` of ``n_hours``), which must hold
        the same values.
    xmin, xmax, ymin, ymax, xres, yres
        Output footprint grid.
    compare_columns
        Trajectory column names used in comparisons.
    """

    name: str
    description: str
    # The rest default to the reference point case; a scenario sets what differs.
    release_type: Literal["point", "column", "multipoint"] = "point"
    longitude: float | tuple[float, ...] = REFERENCE_LONGITUDE
    latitude: float | tuple[float, ...] = REFERENCE_LATITUDE
    altitude: float | tuple[float, ...] = REFERENCE_ALTITUDE
    n_hours: int = REFERENCE_N_HOURS
    numpar: int = REFERENCE_NUMPAR
    krand: int = REFERENCE_KRAND
    seed: int = REFERENCE_SEED
    hnf_plume: bool = True
    veght: float = 0.5
    smooth_factor: float = 1.0
    time_integrate: bool = False
    xmin: float = REFERENCE_XMIN
    xmax: float = REFERENCE_XMAX
    ymin: float = REFERENCE_YMIN
    ymax: float = REFERENCE_YMAX
    xres: float = REFERENCE_XRES
    yres: float = REFERENCE_YRES
    compare_columns: tuple[str, ...] = _TRAJ_COLS_WITH_HNF
    time: dt.datetime = field(default_factory=lambda: REFERENCE_TIME)
    met_file_format: str = field(default_factory=lambda: REFERENCE_MET_FILE_FORMAT)
    met_file_tres: str = "6h"
    # If set, this scenario's trajectory is physically identical to the named scenario.
    # The fixture skips the R+HYSPLIT trajectory run and test_trajectory_matches_r skips.
    shares_trajectory_with: str | None = field(default=None)
    # Footprint grid projection (PROJ string); "+proj=longlat" is geographic lon/lat.
    projection: str = field(default="+proj=longlat")
    # Release vertical reference: "agl" (default) or "msl".
    altitude_ref: str = field(default="agl")
    # Particle columns PYSTILT asks HYSPLIT for beyond REFERENCE_VARSIWANT
    # (STILT-R's run keeps its own varsiwant).
    extra_varsiwant: tuple[str, ...] = field(default=())
    # XY wind-error parameters; all four must be set together or all None.
    siguverr: float | None = field(default=None)
    tluverr: float | None = field(default=None)
    zcoruverr: float | None = field(default=None)
    horcoruverr: float | None = field(default=None)

    # ------------------------------------------------------------------
    # PYSTILT object factories (lazy imports to avoid circular load)
    # ------------------------------------------------------------------

    def make_release(self):
        """Return the appropriate release subtype for this scenario."""
        from runtraj.releases import ColumnRelease, MultiPointRelease, PointRelease

        if self.release_type == "point":
            return PointRelease(
                time=self.time,
                longitude=float(self.longitude),  # type: ignore[arg-type]
                latitude=float(self.latitude),  # type: ignore[arg-type]
                altitude=float(self.altitude),  # type: ignore[arg-type]
                altitude_ref=self.altitude_ref,  # type: ignore[arg-type]
            )
        if self.release_type == "column":
            bottom, top = self.altitude  # type: ignore[misc]
            return ColumnRelease(
                time=self.time,
                longitude=float(self.longitude),  # type: ignore[arg-type]
                latitude=float(self.latitude),  # type: ignore[arg-type]
                bottom=float(bottom),
                top=float(top),
                altitude_ref=self.altitude_ref,  # type: ignore[arg-type]
            )
        return MultiPointRelease(
            time=self.time,
            longitudes=list(self.longitude),  # type: ignore[arg-type]
            latitudes=list(self.latitude),  # type: ignore[arg-type]
            altitudes=list(self.altitude),  # type: ignore[arg-type]
            altitude_ref=self.altitude_ref,  # type: ignore[arg-type]
        )

    def make_grid(self):
        """Return the :class:`~runtraj.config.Grid` for this scenario."""
        from stilt.footprint.grid import Grid

        return Grid(
            xmin=self.xmin,
            xmax=self.xmax,
            ymin=self.ymin,
            ymax=self.ymax,
            xres=self.xres,
            yres=self.yres,
            crs=self.projection,
        )

    def make_footprint_config(self):
        """Return the :class:`~runtraj.config.FootprintConfig` for this scenario."""
        from stilt.footprint.config import FootprintConfig

        return FootprintConfig(
            grid=self.make_grid(),
            smooth_factor=self.smooth_factor,
            tres=f"{abs(self.n_hours)}h" if self.time_integrate else "1h",
            hnf_plume=self.hnf_plume,
        )

    @property
    def error_variant(self) -> str | None:
        """Name of the wind-error variant, when the scenario has one."""
        return f"{REFERENCE_MET}-err" if self.siguverr is not None else None

    def make_model_config(self, met_dir):
        """Return a :class:`~runtraj.config.ProjectConfig` configured for this scenario."""
        from runtraj.config import ProjectConfig

        from stilt.footprint import FOOTPRINT_STAGE
        from stilt.project import STILT_R_HYSPLIT

        config: dict = {
            "mets": {
                REFERENCE_MET: {
                    "directory": met_dir,
                }
            },
            "models": {
                "hysplit": {
                    # STILT-R's values where HYSPLIT's own differ, as
                    # Project.init writes them, then the scenario's.
                    **STILT_R_HYSPLIT,
                    "n_hours": self.n_hours,
                    "numpar": self.numpar,
                    "krand": self.krand,
                    "seed": self.seed,
                    "veght": self.veght,
                    "varsiwant": [*REFERENCE_VARSIWANT, *self.extra_varsiwant],
                }
            },
            "stages": {
                "footprint": {
                    "class": FOOTPRINT_STAGE,
                    # The settings written, not every default: a footprint
                    # on HYSPLIT's foot takes veght as its footprint_depth.
                    **self.make_footprint_config().model_dump(exclude_unset=True),
                }
            },
            # The fidelity tests read SETUP.CFG afterwards.
            "execution": {"keep_workdir": True},
            "variants": {REFERENCE_MET: {}},
        }
        if self.error_variant is not None:
            # STILT-R's error run: a second HYSPLIT call with WINDERR and the
            # same seed. In PYSTILT that is a variant of its own, with no
            # footprint (STILT-R rasterizes only the unperturbed particles).
            config["variants"] = {
                REFERENCE_MET: {},
                self.error_variant: {
                    "siguverr": self.siguverr,
                    "tluverr": self.tluverr,
                    "zcoruverr": self.zcoruverr,
                    "horcoruverr": self.horcoruverr,
                    "stages": {"footprint": None},
                },
            }
        return ProjectConfig.model_validate(config)

    def py_sim_id(self, variant: str = REFERENCE_MET) -> tuple[str, str]:
        """Return the PYSTILT simulation, ``(release_id, variant)``."""
        return (self.make_release().id, variant)


# ---------------------------------------------------------------------------
# Canonical scenarios
# ---------------------------------------------------------------------------

#: Baseline single-point WBB release with default footprint settings.
POINT = ReferenceScenario(
    name="point",
    description="Single WBB point release, 6 h backward, default smooth_factor, hnf_plume=True",
)

#: Column release spanning 0–1000 m AGL at the WBB location.
COLUMN = ReferenceScenario(
    name="column",
    description="Column release (0–1000 m AGL), 6 h backward, hnf_plume=True",
    release_type="column",
    altitude=(0.0, 1000.0),  # (bottom, top)
)

#: Three-location multipoint release spread across the SLV.
MULTIPOINT = ReferenceScenario(
    name="multipoint",
    description="Three-location multipoint release, 6 h backward, hnf_plume=True",
    release_type="multipoint",
    longitude=(-112.0, -111.5, -111.0),
    latitude=(40.5, 41.0, 41.5),
    altitude=(0.0, 500.0, 1000.0),
    xmax=-110.5,
    ymax=42.0,
)

#: Point release with hyper-near-field plume dilution disabled.
NO_HNF = ReferenceScenario(
    name="no_hnf",
    description="Point release, hnf_plume=False — no near-field plume dilution correction",
    hnf_plume=False,
    compare_columns=_TRAJ_COLS_NO_HNF,
)

#: Point release with Gaussian footprint smoothing at half the default scale.
SMOOTH = ReferenceScenario(
    name="smooth",
    description="Point release, smooth_factor=0.5 — reduced Gaussian kernel smoothing",
    smooth_factor=0.5,
    shares_trajectory_with="point",
)

#: Point release with all time steps collapsed into a single 2-D footprint layer.
TIME_INTEGRATE = ReferenceScenario(
    name="time_integrate",
    description="Point release, time_integrate=True — single 2-D footprint layer",
    time_integrate=True,
    shares_trajectory_with="point",
)

#: Point release, smooth_factor=0 — pure binning, no Gaussian spread.
#
# STILT-R calls permute.f90 with a 1×1 kernel; PYSTILT uses np.bincount with no
# convolution step.  This path is not exercised by any other fidelity scenario
# and has different edge-case behaviour (particle at a cell boundary goes to
# exactly one cell with full weight, not spread across neighbours).
SMOOTH_ZERO = ReferenceScenario(
    name="smooth_zero",
    description="Point release, smooth_factor=0.0 — 1×1 identity kernel, no Gaussian spread",
    smooth_factor=0.0,
    shares_trajectory_with="point",
)

#: Point release, coarse grid (0.05° × 0.05°) — 5× larger cells than the default.
#
# Coarser resolution produces different kernel sizes in grid-cell units (the same
# physical sigma covers fewer cells) and changes the bin-assignment edge cases.
# Exercises that grid-cell start computation, rasterization, and kernel scaling
# are consistent at resolutions coarser than the reference 0.01°.
COARSE_GRID = ReferenceScenario(
    name="coarse_grid",
    description="Point release, xres=yres=0.05° — 5× coarser than reference grid",
    xres=0.05,
    yres=0.05,
    shares_trajectory_with="point",
)

#: Full 24-hour backward run from the reference release.
#
# Uses four met files (20151209.00z through 20151209.18z) plus the boundary
# 20151210.00z file — all present in the stilt-tutorials met directory.
# This is the most realistic scenario for operational SLV methane inversions
# and tests met-file chaining, longer trajectory accumulation, and that the
# trajectory parser handles 24 hours of HYSPLIT particle output correctly.
DAY_BACKWARD = ReferenceScenario(
    name="day_backward",
    description="Point release, n_hours=-24 — full day backward, four met files",
    n_hours=-24,
)

#: Summer convective PBL — boundary layer depth drives HNF dilution very differently
#: from the winter reference scenarios.
HRRR_SUMMER = ReferenceScenario(
    name="hrrr_summer",
    description="Point release, 2021-07-15 06Z — summer convective PBL, hnf_plume=True",
    time=REFERENCE_SUMMER_TIME,
)

#: Release placed near the SW corner of the footprint domain so that a
#: significant fraction of back-trajectories exit the grid.  Exercises
#: particle-binning at grid boundaries and the out-of-domain mask.
EDGE_RELEASE = ReferenceScenario(
    name="edge_release",
    description="Release at SW domain corner (-112.95°, 39.55°) — particle binning near grid boundary",
    longitude=-112.95,
    latitude=39.55,
)

#: Three-location multipoint release in summer — highest-risk combination for
#: operational SLV inversions: HNF correction + convective PBL + multipoint.
SUMMER_MULTIPOINT = ReferenceScenario(
    name="summer_multipoint",
    description="Three-location multipoint release, 2021-07-15 06Z — summer HNF + multipoint",
    release_type="multipoint",
    longitude=(-112.0, -111.5, -111.0),
    latitude=(40.5, 41.0, 41.5),
    altitude=(0.0, 500.0, 1000.0),
    xmax=-110.5,
    ymax=42.0,
    time=REFERENCE_SUMMER_TIME,
)

#: Release at 0.5 m AGL — maximises HNF plume dilution correction.
#: At near-surface height sigma is very small so the HNF conditional
#: (plume < pbl_mixing) is almost always active, amplifying foot by 1/sigma.
LOW_AGL = ReferenceScenario(
    name="low_agl",
    description="Point release at zagl=0.5 m — near-surface HNF stress",
    altitude=0.5,
)

#: Release 0.2° from western and 0.1° from southern edge of the bbox-cropped
#: HRRR met domain (bbox = -114, 39, -110, 42).  Back-trajectories rapidly
#: exit the met boundary, exercising HYSPLIT's boundary termination and the
#: footprint gridding with a highly sparse particle set.
#:
#: Domain is shifted SW to include the release (-113.8°, 39.1°), which lies
#: outside the standard WBB domain.  Using the standard domain would place all
#: particles outside the grid and produce trivially-zero footprints that test
#: nothing meaningful.
MET_GRID_EDGE = ReferenceScenario(
    name="met_grid_edge",
    description=("Release at (-113.8°, 39.1°) near SW edge of cropped HRRR met domain"),
    longitude=-113.8,
    latitude=39.1,
    xmin=-114.0,
    xmax=-112.0,
    ymin=38.5,
    ymax=40.5,
)

#: smooth_factor=2.0 — kernel spans many grid cells and the buffer extent
#: must be enlarged accordingly.  Tests buffer construction, edge zero-padding,
#: and that the larger convolution does not introduce spurious mass.
HIGH_SMOOTH = ReferenceScenario(
    name="high_smooth",
    description="Point release with smooth_factor=2.0 — large kernel buffer stress",
    smooth_factor=2.0,
    shares_trajectory_with="point",
)

#: Forward 6-hour run from 2021-01-14 12Z to 18Z — verifies time_sign=+1 in both
#: PYSTILT footprint calculation and STILT-R, and that both grow the near-field
#: plume outward from the release point (STILT-R sorts by particle age).  Met
#: files 20210114_12 and 20210114_18 are present in the test cache.
FORWARD = ReferenceScenario(
    name="forward",
    description="Point release, n_hours=+6 — forward trajectory; time_sign=+1 in footprint",
    n_hours=6,
    time=dt.datetime(2021, 1, 14, 12, 0),
)

#: UTM Zone 12N projected footprint — trajectory is identical to POINT (same
#: release/met), only the grid CRS changes.  Tests that particle projection and
#: gridding work correctly in a projected coordinate system. Unsmoothed: on a
#: projected grid PYSTILT's kernel width differs from STILT-R's on purpose, and
#: test_projected_smoothing_intentionally_differs_from_r pins the gap.
PROJECTED_CRS = ReferenceScenario(
    name="projected_crs",
    description=(
        "Point release, UTM Zone 12N grid (xres=yres=2000 m), unsmoothed — "
        "projected CRS footprint"
    ),
    smooth_factor=0.0,
    # The reference box in UTM 12N, rounded out to whole cells.
    xmin=328_000.0,
    xmax=500_000.0,
    ymin=4_372_000.0,
    ymax=4_598_000.0,
    xres=2000.0,
    yres=2000.0,
    projection="+proj=utm +zone=12 +datum=WGS84 +units=m +no_defs",
    shares_trajectory_with="point",
)

#: MSL-altitude release — WBB sits at ~1330 m MSL; 5 m AGL = 1335 m MSL.
#: Setting altitude_ref="msl" sets kmsl=1 in SETUP.CFG so HYSPLIT interprets
#: the release height as MSL.  Trajectory should be nearly identical to POINT
#: (negligible height difference) but validates the kmsl pathway. PYSTILT also
#: asks for zsfc, which its near-field correction of an MSL release needs.
MSL_ALTITUDE = ReferenceScenario(
    name="msl_altitude",
    description="Point release at 1335 m MSL (altitude_ref='msl', kmsl=1) — tests kmsl pathway",
    altitude=1335.0,
    altitude_ref="msl",
    extra_varsiwant=("zsfc",),
)

#: XY wind-error trajectory — sets siguverr/tluverr/zcoruverr/horcoruverr,
#: triggering a second HYSPLIT run with WINDERR.  Compares both the main
#: trajectory (should be identical to POINT) and the error trajectory against
#: STILT-R's second HYSPLIT run.
WINDERR = ReferenceScenario(
    name="winderr",
    description=(
        "Point release with XY wind-error params (siguverr=1 m/s) — "
        "second HYSPLIT run with WINDERR"
    ),
    siguverr=1.0,
    tluverr=60.0,
    zcoruverr=500.0,
    horcoruverr=40.0,
)

#: Tight 0.2° × 0.2° domain around WBB — particles exit the footprint grid
#: within the first ~20 minutes of the back-trajectory.
#
# At 40.5°N a 0.2° box is ~22 km north–south and ~17 km east–west; at a
# typical 10 m/s synoptic wind, particles drift one full box width in
# ~30 min, so the bulk of a 6h back-trajectory falls outside.  This exercises
# three branches the other scenarios never hit together:
#
#   1. The ``foot > 0 & inside-buffered-bounds`` filter at
#      ``footprint/gridding.py:_filter_and_rasterize_particles`` drops most particles.
#   2. The ``n_particles`` denominator (computed pre-filter, line 843) divides
#      by the original ensemble size, not the surviving count — both R and
#      PYSTILT must agree on this denominator.
#   3. The convolution bounding box from ``np.nonzero(sparse)`` shrinks to a
#      small patch, so the kernel-padding logic gets tested on a near-empty
#      grid.
#
# Release at -112, 40.5 sits at the western edge of the lon range, so
# particles drifting west exit immediately on every step regardless of
# synoptic wind direction; lat is centred on the release.
SPARSE_TIGHT_DOMAIN = ReferenceScenario(
    name="sparse_tight_domain",
    description=(
        "Point release in tight 0.2° domain — most particles exit early; "
        "tests filter + n_particles denominator on dropped-particle branch"
    ),
    xmin=-112.0,
    xmax=-111.8,
    ymin=40.4,
    ymax=40.6,
    shares_trajectory_with="point",
)

#: veght above 1 is meters above ground, as HYSPLIT reads it: the near-field
#: plume is corrected only while it is below 100 m.  The default 0.5 would put
#: that height at half the mixed-layer height.  HYSPLIT also counts a particle
#: toward foot only below 100 m, so the trajectory differs from POINT's.
VEGHT_METERS = ReferenceScenario(
    name="veght_meters",
    description="Point release, veght=100 — near-field correction below 100 m above ground",
    veght=100.0,
)

#: All canonical scenarios in priority order.
ALL_SCENARIOS: list[ReferenceScenario] = [
    POINT,
    COLUMN,
    MULTIPOINT,
    NO_HNF,
    SMOOTH,
    TIME_INTEGRATE,
    SMOOTH_ZERO,
    COARSE_GRID,
    DAY_BACKWARD,
    HRRR_SUMMER,
    EDGE_RELEASE,
    SUMMER_MULTIPOINT,
    LOW_AGL,
    MET_GRID_EDGE,
    HIGH_SMOOTH,
    FORWARD,
    PROJECTED_CRS,
    MSL_ALTITUDE,
    WINDERR,
    SPARSE_TIGHT_DOMAIN,
    VEGHT_METERS,
]


# ---------------------------------------------------------------------------
# Helper functions (delegate to POINT scenario)
# ---------------------------------------------------------------------------


def reference_release():
    return POINT.make_release()


def reference_grid():
    return POINT.make_grid()


def stilt_r_bounds(grid) -> tuple[float, float, float, float]:
    """
    Return the ``(xmin, xmax, ymin, ymax)`` that give STILT-R's ``calc_footprint`` *grid*'s cells.

    STILT-R takes a projected grid's bounds in degrees and lays the cells
    out between its two projected corners; PYSTILT takes them in the grid's
    units. Given the longitude/latitude of PYSTILT's lower-left cell corner
    and of a point a quarter cell past its upper-right one, STILT-R lays out
    the same cells: its ``head(seq(xmn, xmx, by = xres), -1)`` drops the
    quarter cell. A longitude/latitude grid is returned as written.
    """
    if grid.is_longlat:
        return grid.xmin, grid.xmax, grid.ymin, grid.ymax
    from pyproj import Transformer

    x, y = grid.axes
    tr = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
    (west, east), (south, north) = tr.transform(
        [x[0] - grid.xres / 2, x[-1] + 0.75 * grid.xres],
        [y[0] - grid.yres / 2, y[-1] + 0.75 * grid.yres],
    )
    return west, east, south, north
