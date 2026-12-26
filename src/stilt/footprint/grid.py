"""
The grid a footprint is made on: bounds, cell size and CRS.

:class:`Grid` is a rectilinear raster, such as the grid the footprint stage
sums particles onto. Its bounds are a :class:`runtraj.spatial.Bounds`.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any, Self

import numpy as np
import pandas as pd
from pydantic import ConfigDict, Field, model_validator
from runtraj.spatial import Bounds

if TYPE_CHECKING:
    import xarray as xr


@functools.lru_cache(maxsize=64)
def _is_longlat(crs: str) -> bool:
    """
    Return whether ``crs`` uses unrotated longitude and latitude.

    This is the one test for grids, meshes, and plots alike.
    ``+proj=longlat`` and the common names are read by eye; every other form,
    such as ``+proj=latlong`` or ``EPSG:4326``, is left to pyproj.
    """
    if "+proj=longlat" in crs:
        return True
    if crs.upper() in {"EPSG:4326", "WGS84", "OGC:CRS84"}:
        return True
    try:
        from pyproj import CRS

        parsed = CRS.from_user_input(crs)
        return bool(parsed.is_geographic and not parsed.is_derived)
    except Exception:  # not a CRS pyproj can read
        return False


def _same_crs(a: str, b: str) -> bool:
    """Return whether two CRS strings describe the same CRS, however they are spelled."""
    if a == b:
        return True
    if _is_longlat(a) and _is_longlat(b):
        return True
    try:
        from pyproj import CRS

        return CRS.from_user_input(a) == CRS.from_user_input(b)
    except Exception:  # not a CRS pyproj can read
        return False


#: CF's names for the units a projected CRS commonly uses, by pyproj's name.
_CF_UNITS = {
    "metre": "m",
    "kilometre": "km",
    "foot": "ft",
    "US survey foot": "US_survey_foot",
}


def _cf_axis_attrs(dim: str) -> dict[str, str]:
    """Return the CF attributes for one coordinate axis: ``lon``, ``lat``, ``x`` or ``y`` (``x`` and ``y`` without ``units``: they are the CRS's)."""
    return {
        "lon": {
            "standard_name": "longitude",
            "long_name": "longitude",
            "units": "degrees_east",
            "axis": "X",
        },
        "lat": {
            "standard_name": "latitude",
            "long_name": "latitude",
            "units": "degrees_north",
            "axis": "Y",
        },
        "x": {
            "standard_name": "projection_x_coordinate",
            "long_name": "x coordinate of projection",
            "axis": "X",
        },
        "y": {
            "standard_name": "projection_y_coordinate",
            "long_name": "y coordinate of projection",
            "axis": "Y",
        },
    }[dim]


def _grid_cell_count(minimum: float, maximum: float, resolution: float) -> int:
    """
    Return the number of whole cells between two grid bounds.

    Cells start at ``minimum`` and step by ``resolution`` while the whole cell
    fits inside ``[minimum, maximum]``, so ``maximum`` is the outer edge of
    the last cell.

    Decimal bounds are not exact in binary, so ``maximum - minimum`` carries a
    rounding error that grows with the bounds (``40.93 - 40.45`` is
    ``0.4799999999999969``). The tolerance is sized to that error so the last
    intended cell is kept (48 cells here at 0.01) and a partial cell is
    still dropped.

    Raises
    ------
    ValueError
        If *resolution* is not positive or no whole cell fits.
    """
    if resolution <= 0:
        raise ValueError("Grid resolution must be positive.")
    quotient = (maximum - minimum) / resolution
    scale = max(abs(minimum), abs(maximum), abs(maximum - minimum))
    tol = 16 * np.finfo(float).eps * scale / resolution
    n_cells = int(np.floor(quotient + tol))
    if n_cells < 1:
        raise ValueError("Grid extent must contain at least one complete cell.")
    return n_cells


def _grid_cell_starts(minimum: float, maximum: float, resolution: float) -> np.ndarray:
    """Return the lower edges of the whole cells between two grid bounds (:func:`_grid_cell_count`)."""
    n_cells = _grid_cell_count(minimum, maximum, resolution)
    return minimum + np.arange(n_cells, dtype=float) * resolution


def _cf_grid_mapping_attrs(projection: str) -> dict[str, object]:
    """Return CF-style grid-mapping attributes for a PROJ string."""
    attrs: dict[str, object] = {"proj4_params": projection}
    from pyproj import CRS

    crs = CRS.from_user_input(projection)
    attrs.update(crs.to_cf())
    wkt = crs.to_wkt()
    attrs["spatial_ref"] = wkt
    attrs["crs_wkt"] = wkt
    return {
        key: value
        for key, value in attrs.items()
        if isinstance(value, str | int | float | np.number)
    }


def _with_cf_grid(ds: xr.Dataset, crs: str) -> xr.Dataset:
    """Add the CF-1.8 grid mapping for *crs* and the axis attributes to *ds*, and return it."""
    import xarray as xr

    ds.attrs.setdefault("Conventions", "CF-1.8")
    ds["crs"] = xr.DataArray(0, attrs=_cf_grid_mapping_attrs(crs))
    for dim in ("lon", "lat", "x", "y"):
        if dim in ds.coords:
            ds[dim].attrs.update(_cf_axis_attrs(dim))
    unit = _crs_unit(crs)
    for dim in ("x", "y"):
        if dim in ds.coords:
            ds[dim].attrs["units"] = _CF_UNITS.get(unit, unit)
    return ds


def _east_edge(xmin: float, xmax: float) -> float:
    """Return a grid's east edge in degrees, a turn later when *xmax* is written west of *xmin*."""
    return xmax + 360.0 if xmax < xmin else xmax


def _wrap_longitudes(lon: Any, *, west: Any = 0.0) -> Any:
    """Return *lon* shifted by whole turns into ``[west, west + 360)``; both are numbers, arrays, or Series."""
    return (((lon - west) % 360) + 360) % 360 + west


def _to_180(lon: Any) -> Any:
    """Return longitudes in degrees from -180 up to 180, those already there as they are to the last bit."""
    inside = (lon >= -180.0) & (lon < 180.0)
    return np.where(inside, lon, _wrap_longitudes(lon, west=-180.0))


#: The most cells a grid may have. An array on a grid holds a number per
#: cell, so a grid past this needs more than 8 GB, which is
#: most often a resolution in the wrong units (degrees on a grid in meters).
_MAX_GRID_CELLS = 10**9


def _crs_unit(crs: str) -> str:
    """Return the name of the unit of *crs*'s first axis, such as ``metre`` or ``degree``."""
    from pyproj import CRS

    return CRS.from_user_input(crs).axis_info[0].unit_name


class Grid(Bounds):
    """
    A rectilinear grid: bounds, cell size, and CRS.

    The bounds and the cell size are in the units of ``crs``: degrees of
    longitude and latitude on the default ``+proj=longlat``, and ``x`` and
    ``y`` (meters for ``EPSG:32612``) on a projected grid. Longitudes count
    modulo 360, so a grid across 180 degrees is written ``xmin=170,
    xmax=190`` or ``xmin=170, xmax=-170``. Either has longitudes 170 to
    190. A grid spans at most 360 degrees of longitude.

    Notes
    -----
    An ``xmax`` written west of ``xmin`` is read as crossing 180 degrees
    when ``xmin`` is east of 0 and ``xmax`` west of it, as in
    ``xmin=170, xmax=-170``, or when an edge is written past 180 degrees
    (``xmin=-190, xmax=-170``). A box written as ``xmin=-170, xmax=-190``
    would be 340 degrees wide and is refused, as swapped edges. With both in
    one hemisphere and
    within 180 degrees, such as ``xmin=-110.5, xmax=-113``, the two are
    most likely swapped, and the grid is refused rather than read as one
    357.5 degrees wide. To have a grid that wide, write its east edge past
    its west edge: ``xmin=-110.5, xmax=247``.

    A projected grid has the cells from ``(xmin, ymin)`` east and north
    that fit inside ``(xmax, ymax)``, as a longitude/latitude grid does, and
    as STILT-R lays out a grid between its two projected corners. To put a
    longitude/latitude box on a projected grid, give the box's extent in the
    projection, such as pyproj's ``Transformer.transform_bounds`` returns, or
    let :meth:`stilt.Mesh.to_grid` pick the grid for a mesh.

    A rotated pole changes the coordinates of a point. ``Grid`` refuses
    derived geographic coordinates. To sum a footprint over those cells,
    supply their polygons as a :class:`stilt.Mesh`.

    A projected grid whose four bounds could all be degrees (``xmin`` and
    ``xmax`` within 360 of 0, ``ymin`` and ``ymax`` within 90) is refused,
    because a grid that small is almost always a longitude/latitude box
    given with a projected ``crs``. A grid that close to the projection's origin can be given
    a false easting or northing in ``crs`` (``+x_0``, ``+y_0``).

    A grid is refused when pyproj cannot read its ``crs``, when no whole
    cell fits in it, or when it has more than a billion cells (8 GB for
    one array of numbers). The last is most often a resolution in
    degrees on a projected grid, whose ``xres`` and ``yres`` are in meters
    for ``EPSG:32612``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    xmin: float = Field(
        ..., description="Western edge: degrees longitude, or x in ``crs`` units."
    )
    xmax: float = Field(
        ..., description="Eastern edge: degrees longitude, or x in ``crs`` units."
    )
    ymin: float = Field(
        ..., description="Southern edge: degrees latitude, or y in ``crs`` units."
    )
    ymax: float = Field(
        ..., description="Northern edge: degrees latitude, or y in ``crs`` units."
    )
    xres: float = Field(
        ...,
        gt=0,
        description="Cell width in projection units (degrees for longlat, meters for UTM).",
    )
    yres: float = Field(
        ...,
        gt=0,
        description="Cell height in projection units (degrees for longlat, meters for UTM).",
    )
    crs: str = Field(
        "+proj=longlat",
        description=(
            "Coordinate reference system of the grid, such as a PROJ "
            "string or ``EPSG:32612``. The bounds and resolution are in its "
            "units, and particles are projected to it before gridding. "
            "A grid with a rotated pole is unsupported."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _crs_not_projection(cls, data: object) -> object:
        """Point a STILT-R user to ``crs``: STILT-R's name for it, ``projection``, is no near spelling of it."""
        if isinstance(data, dict) and "projection" in data:
            raise ValueError("'projection' is not a grid setting. Did you mean 'crs'?")
        return data

    @model_validator(mode="after")
    def _on_the_globe(self) -> Self:
        """Check the bounds as :class:`Bounds` does on a longitude/latitude grid; on a projected one, refuse edges out of order or that look like degrees."""
        if self.is_longlat:
            # pydantic types a decorated validator as its descriptor, which is
            # a plain method once the class is built.
            # pyrefly: ignore[not-callable]
            return super()._on_the_globe()
        from pyproj import CRS
        from pyproj.exceptions import CRSError

        try:
            crs = CRS.from_user_input(self.crs)
        except CRSError as error:
            raise ValueError(
                f"crs={self.crs!r} is not a coordinate reference system pyproj "
                f"can read ({error})."
            ) from None
        if crs.is_geographic and crs.is_derived:
            raise ValueError(
                "Grid does not support a rotated pole or other derived geographic "
                f"CRS (crs={self.crs!r}). Use a longitude/latitude or projected "
                "grid, or sum the footprint over the model cells with stilt.Mesh."
            )
        edges = (self.xmin, self.xmax, self.ymin, self.ymax)
        written = (
            f"xmin={self.xmin:g}, xmax={self.xmax:g}, ymin={self.ymin:g}, "
            f"ymax={self.ymax:g}"
        )
        if not np.isfinite(edges).all():
            raise ValueError(f"Bounds need four finite numbers; got {written}.")
        if (
            max(abs(self.xmin), abs(self.xmax)) <= 360.0
            and max(abs(self.ymin), abs(self.ymax)) <= 90.0
        ):
            raise ValueError(
                f"The bounds of a grid with crs={self.crs!r} are x and y in its "
                f"units ({_crs_unit(self.crs)}), and {written} look like "
                "longitude and latitude. Give the box's extent in the projection, "
                "such as pyproj's Transformer.transform_bounds returns, or derive "
                "the grid from a mesh with stilt.Mesh.to_grid."
            )
        if not (self.xmin < self.xmax and self.ymin < self.ymax):
            raise ValueError(
                f"A projected grid needs xmin < xmax and ymin < ymax; got {written}."
            )
        return self

    @model_validator(mode="after")
    def _at_most_one_turn(self) -> Self:
        """Refuse a grid wider than 360 degrees of longitude: it would hold some longitudes twice."""
        if self.is_longlat and not -360.0 < self.xmax - self.xmin <= 360.0:
            raise ValueError(
                f"A grid spans at most 360 degrees of longitude; xmin={self.xmin:g} "
                f"to xmax={self.xmax:g} does not. A grid "
                "across 180 degrees can be written either way, such as xmin=170, "
                "xmax=190 or xmin=170, xmax=-170."
            )
        return self

    @model_validator(mode="after")
    def _latitudes_and_cells(self) -> Self:
        """Refuse equal or swapped longitudes, and a grid with no whole cell or too many (:meth:`_on_the_globe` checks the rest)."""
        if self.is_longlat and self.xmax == self.xmin:
            raise ValueError(
                f"A grid needs xmin and xmax to differ; both are {self.xmin:g}."
            )
        one_hemisphere = not self.xmax < 0.0 < self.xmin
        written_as_a_wrap = max(abs(self.xmin), abs(self.xmax)) > 180.0
        if (
            self.is_longlat
            and self.xmax < self.xmin
            and one_hemisphere
            and not written_as_a_wrap
        ):
            east = _east_edge(self.xmin, self.xmax)
            raise ValueError(
                f"xmax={self.xmax:g} is west of xmin={self.xmin:g}, and both are "
                "between 0 and 180 degrees on one side, so this grid would go "
                f"{east - self.xmin:g} degrees east around the globe. If xmin and "
                "xmax are swapped, swap them back. For a grid that wide, write its "
                f"east edge past its west edge: xmax={east:g}."
            )
        xmax = _east_edge(self.xmin, self.xmax) if self.is_longlat else self.xmax
        extent = (self.xmin, xmax, self.ymin, self.ymax)
        # The grid's own message, with the axis it is about.
        cells = 1
        for axis, low, high, res in (
            ("x", extent[0], extent[1], self.xres),
            ("y", extent[2], extent[3], self.yres),
        ):
            try:
                cells *= _grid_cell_count(low, high, res)
            except ValueError as error:
                raise ValueError(
                    f"{error} The {axis} axis runs {low:g} to {high:g} "
                    f"with {axis}res={res:g}."
                ) from None
        if cells > _MAX_GRID_CELLS:
            units = (
                "degrees"
                if self.is_longlat
                else f"the units of crs={self.crs!r} ({_crs_unit(self.crs)})"
            )
            raise ValueError(
                f"This grid has {cells:,} cells, more than the {_MAX_GRID_CELLS:,} "
                f"a grid may have. Its xres and yres are in {units}."
            )
        return self

    @property
    def is_longlat(self) -> bool:
        """Whether the grid is in longitude/latitude degrees."""
        return _is_longlat(self.crs)

    def contains(self, longitude, latitude) -> np.ndarray:
        """
        Return whether each longitude/latitude point is inside the grid's bounds.

        On a longitude/latitude grid this is :meth:`Bounds.contains`, which
        counts longitudes modulo 360. On a projected grid the points are
        projected to ``crs`` first (which needs ``pyproj``); a point the
        projection cannot place is outside.
        """
        if self.is_longlat:
            return super().contains(longitude, latitude)
        from pyproj import Transformer

        tr = Transformer.from_crs("EPSG:4326", self.crs, always_xy=True)
        x, y = tr.transform(
            np.asarray(longitude, dtype=float), np.asarray(latitude, dtype=float)
        )
        x, y = np.asarray(x), np.asarray(y)
        return (x >= self.xmin) & (x <= self.xmax) & (y >= self.ymin) & (y <= self.ymax)

    @property
    def dims(self) -> tuple[str, str]:
        """The names of the horizontal dimensions of an array on this grid, ``("lat", "lon")`` or ``("y", "x")``."""
        return ("lat", "lon") if self.is_longlat else ("y", "x")

    @property
    def axes(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Cell-center coordinates ``(x, y)`` in projection units, ascending.

        These are the coordinates of an array on this grid. On a
        longitude/latitude grid they run east from ``xmin``, past 180 if the
        grid does: a grid from 170 to -170 has longitudes 170 to 190. They are rounded
        to 10 decimals (``40.35`` rather than ``40.349999999999994``) so they
        match labels built elsewhere from the same bounds and resolution.
        """
        xmax = _east_edge(self.xmin, self.xmax) if self.is_longlat else self.xmax
        x_centers = _grid_cell_starts(self.xmin, xmax, self.xres) + self.xres / 2
        y_centers = _grid_cell_starts(self.ymin, self.ymax, self.yres) + self.yres / 2
        return np.round(x_centers, 10), np.round(y_centers, 10)

    @property
    def cells(self) -> tuple[np.ndarray, np.ndarray]:
        """Every cell center as flat ``(x, y)`` arrays, with ``x`` varying slowest."""
        x, y = self.axes
        xx, yy = np.meshgrid(x, y, indexing="ij")
        return xx.ravel(), yy.ravel()

    @property
    def index(self) -> pd.MultiIndex:
        """
        Index of every cell, in the same order as ``cells``.

        The levels are named ``lon`` and ``lat`` for a longitude/latitude grid
        and ``x`` and ``y`` for a projected one.
        """
        import pandas as pd

        x, y = self.axes
        names = ["lon", "lat"] if self.is_longlat else ["x", "y"]
        return pd.MultiIndex.from_product([pd.Index(x), pd.Index(y)], names=names)

    def to_xarray(self) -> xr.Dataset:
        """
        Return the grid as a CF-1.8 dataset of cell centers.

        The dataset has ``lon`` and ``lat`` coordinates (``x`` and ``y`` when
        projected), and a ``crs`` grid-mapping variable. Use it to regrid a
        field onto this grid, or with other tools that read CF grids.
        Projected grids need ``pyproj``.
        """
        import xarray as xr

        x_centers, y_centers = self.axes
        y_dim, x_dim = self.dims
        ds = xr.Dataset(coords={x_dim: x_centers, y_dim: y_centers})
        return _with_cf_grid(ds, self.crs)


__all__ = ["Grid"]
