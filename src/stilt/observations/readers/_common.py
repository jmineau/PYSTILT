"""Small helpers shared by the product readers."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _float(var: Any, idx: Any = Ellipsis) -> np.ndarray:
    """Read a netCDF variable as float with fill values as NaN."""
    a = var[idx]
    if np.ma.isMaskedArray(a):
        return np.ma.filled(a.astype(float), np.nan)
    return np.asarray(a, dtype=float)


def _wrap_azimuth(a: np.ndarray) -> np.ndarray:
    """Return azimuths wrapped to [0, 360) degrees."""
    return np.mod(a, 360.0)


def _in_bbox(
    lon: np.ndarray,
    lat: np.ndarray,
    bbox: tuple[float, float, float, float] | None,
) -> np.ndarray:
    """
    Return a mask of the points inside *bbox*, ``(west, south, east, north)``.

    Raises
    ------
    ValueError
        If *bbox* is not four numbers with west < east and
        -90 <= south < north <= 90.
    """
    keep = np.isfinite(lon) & np.isfinite(lat)
    if bbox is None:
        return keep
    try:
        west, south, east, north = (float(x) for x in bbox)
    except (TypeError, ValueError):
        raise ValueError(
            f"bbox must be four numbers (west, south, east, north); got {bbox!r}."
        ) from None
    # shortcut: no box across the dateline (west > east), the products' longitudes
    # run -180 to 180; split the box in two reads when a use needs it.
    if not (west < east and -90.0 <= south < north <= 90.0):
        raise ValueError(
            "bbox is (west, south, east, north) in degrees with west < east and "
            f"-90 <= south < north <= 90; got {bbox!r}."
        )
    return keep & (lon >= west) & (lon <= east) & (lat >= south) & (lat <= north)


def _span(rows: np.ndarray) -> tuple[slice, np.ndarray]:
    """
    Return the slice that spans *rows*, and the rows' positions within it.

    A reader reads that one block of each variable and picks the rows out
    of it, which is much faster than reading the rows one by one.
    """
    if rows.size == 0:
        return slice(0, 0), rows
    start = int(rows.min())
    return slice(start, int(rows.max()) + 1), rows - start


def _seconds_since(var: Any, idx: Any = Ellipsis) -> pd.DatetimeIndex:
    """Return the times of a ``seconds since <origin>`` variable, as naive UTC."""
    units = str(getattr(var, "units", "seconds since 1970-01-01 00:00:00"))
    origin = units.split("since", 1)[1].strip() if "since" in units else "1970-01-01"
    return pd.to_datetime(_float(var, idx), unit="s", origin=pd.Timestamp(origin))


def _rows(arr: np.ndarray) -> list[np.ndarray]:
    """Return one array per row, for a column of arrays."""
    return [np.asarray(r) for r in arr]


def _orbit_from_name(path: Path) -> str:
    """Return the orbit number in an S5P file name, or the file stem."""
    m = re.search(r"_(\d{5})_\d{2}_\d{6}_", path.name)
    return m.group(1) if m else path.stem
