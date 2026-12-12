"""
Small objects many tests need, built in one place.

A test that needs a met config, a project config, a resolved variant, or a
release calls these, so a change to :class:`runtraj.models.hysplit.HysplitMetConfig`,
:class:`runtraj.variant.Variant`, or the release types is one edit here, not
one in every test module.
"""

from __future__ import annotations

import datetime as dt
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from runtraj.config import ProjectConfig
from runtraj.models import TransportConfig
from runtraj.models.hysplit import HysplitConfig, HysplitMetConfig
from runtraj.releases import PointRelease
from runtraj.variant import Variant

from stilt.footprint import FOOTPRINT_STAGE
from stilt.footprint.config import FootprintConfig
from stilt.footprint.grid import Grid

#: The source id the ARL files these factories write carry.
SOURCE = "HRRR"

_ARL_BYTES: dict[tuple[str, tuple[str, ...], bool], bytes] = {}


def write_arl_file(
    path: Path,
    source: str = SOURCE,
    *,
    times: Sequence[Any] = ("2000-01-01",),
    partial: bool = False,
) -> Path:
    """
    Write a small ARL file whose header names *source*, and return its path.

    One time step per entry in *times* on a 20 x 20 grid of whole degrees,
    125 W to 106 W and 30 N to 49 N (so it holds the tests' releases), each with PRSS
    at the surface and TEMP above it: enough for a met's source to be read
    from it (:meth:`runtraj.models.hysplit.HysplitMetConfig.source`) and for
    arlmet to check it, not for HYSPLIT to run on it. With *partial*, the
    last time step has no TEMP, as a write stopped partway leaves it.
    """
    key = (source, tuple(str(t) for t in times), partial)
    if key not in _ARL_BYTES:
        import tempfile

        import numpy as np
        import pandas as pd
        from arlmet import File, Grid, Projection
        from arlmet.vertical import PressureAxis

        grid = Grid(
            projection=Projection(
                pole_lat=90.0,
                pole_lon=0.0,
                tangent_lat=1.0,
                tangent_lon=1.0,
                grid_size=0.0,
                orientation=0.0,
                cone_angle=0.0,
                sync_x=1.0,
                sync_y=1.0,
                sync_lat=30.0,
                sync_lon=-125.0,
            ),
            nx=20,
            ny=20,
        )
        field = np.ones((20, 20), np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            arl = Path(tmp) / "arl"
            with File(
                arl,
                mode="w",
                source=source,
                grid=grid,
                vertical_axis=PressureAxis(levels=[0.0, 850.0]),
            ) as f:
                for i, time in enumerate(times):
                    rs = f.create_recordset(pd.Timestamp(time))
                    rs.create_datarecord("PRSS", level=0, forecast=0, data=field)
                    if not (partial and i == len(times) - 1):
                        rs.create_datarecord(
                            "TEMP", level=1, forecast=0, data=field * 280
                        )
            _ARL_BYTES[key] = arl.read_bytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_ARL_BYTES[key])
    return path


def make_met_config(directory: str | Path, **fields: Any) -> HysplitMetConfig:
    """
    Return a met config of the files under *directory*.

    When *directory* holds no files yet, an ARL file, ``header.arl``, is
    written there, so the met's source can be read as a project reads it. It
    holds one time in 2000, before any run. A directory of real met files is
    left alone.
    """
    directory = Path(directory)
    if not (directory.is_dir() and any(directory.iterdir())):
        write_arl_file(directory / "header.arl")
    return HysplitMetConfig(directory=directory, **fields)


def make_met_files(directory: Path, time: Any, n_hours: int) -> list[Path]:
    """
    Write hourly met files that cover a run of *n_hours* from *time*, and return them.

    They reach one hour beyond the run on each side, so :class:`runtraj.models.hysplit.Met` finds them.
    Each holds its own hour and half past it (:func:`write_arl_file`), since
    HYSPLIT cannot read a file with one time period and
    :meth:`runtraj.models.hysplit.Met.check` refuses it; the transport
    model cannot run on them.
    """
    import pandas as pd
    from runtraj.models import run_window

    start, end = run_window(time, n_hours)
    hours = pd.date_range(
        pd.Timestamp(start).floor("h") - pd.Timedelta(hours=1),
        pd.Timestamp(end).ceil("h") + pd.Timedelta(hours=1),
        freq="h",
    )
    directory.mkdir(parents=True, exist_ok=True)
    files = []
    for hour in hours:
        times = [hour, hour + pd.Timedelta(minutes=30)]
        files.append(write_arl_file(directory / f"{hour:%Y%m%d_%H}", times=times))
    return files


_CONFIG_KEYS = frozenset(ProjectConfig.model_fields)
_FOOTPRINT_KEYS = frozenset(FootprintConfig.model_fields)


def blocks(**settings: Any) -> dict[str, Any]:
    """
    Return the blocks of a :class:`~stilt.ProjectConfig` from settings given by name alone.

    For a test that needs a config and is not about its layout. A footprint
    setting goes to the ``footprint`` block under ``stages``, and any other
    to the ``hysplit`` block under ``models``; the config's own keys
    (``mets``, ``variants``, ``execution``, ``output``, and ``models`` and
    ``stages`` themselves) stay as given. A variant's footprint settings
    go under its ``stages``. A variant left with neither a grid nor a
    geometry, or one that says ``grid: None``, makes particles only.
    ``n_hours`` is -24 unless given, when the settings give no ``models``.
    """
    if "models" not in settings:
        settings.setdefault("n_hours", -24)
    config = {k: v for k, v in settings.items() if k in _CONFIG_KEYS}
    footprint = {k: v for k, v in settings.items() if k in _FOOTPRINT_KEYS}
    model = {
        k: v for k, v in settings.items() if k not in _CONFIG_KEYS | _FOOTPRINT_KEYS
    }
    if model:
        config["models"] = {"hysplit": model, **config.get("models", {})}
    variants = {
        name: dict(spec or {}) for name, spec in config.get("variants", {}).items()
    }
    own = {
        name: {k: spec.pop(k) for k in list(spec) if k in _FOOTPRINT_KEYS}
        for name, spec in variants.items()
    }
    if not (footprint or any(own.values())):
        return config
    if footprint.get("grid") is None:
        footprint.pop("grid", None)
    config["stages"] = {"footprint": {"class": FOOTPRINT_STAGE, **footprint}}
    for name, spec in variants.items():
        merged = {**footprint, **own[name]}
        if merged.get("grid") is None and merged.get("geometry") is None:
            spec["stages"] = {"footprint": None}
        elif own[name]:
            spec["stages"] = {"footprint": own[name]}
    config["variants"] = variants
    return config


def make_project_config(tmp_path: Path, **settings: Any) -> ProjectConfig:
    """
    Return a project config with one met, ``hrrr``, and one variant of the defaults.

    The met is :func:`make_met_config` under ``tmp_path / "met"``. *settings*
    are other settings, sorted into the config's blocks by :func:`blocks`,
    and replace the met and the variant when they name ``mets`` or
    ``variants``.
    """
    settings.setdefault("mets", {"hrrr": make_met_config(tmp_path / "met")})
    settings.setdefault("variants", {"hrrr": {}})
    return ProjectConfig(**blocks(**settings))


#: A met that reads no file: an archive's, enough for a variant's settings.
MET = HysplitMetConfig(directory="/data/hrrr", download="hrrr")


def make_variant(
    name: str = "hrrr",
    *,
    transport: TransportConfig | None = None,
    met_config: HysplitMetConfig | None = None,
    footprint: FootprintConfig | None = None,
    realizations: int | None = None,
    **fields: Any,
) -> Variant:
    """
    Return a resolved variant without a project.

    *fields* are HYSPLIT parameters over ``n_hours=-24, numpar=100``, used
    when *transport* is not given. The met is :data:`MET` unless given.
    """
    if transport is None:
        transport = HysplitConfig(**{"n_hours": -24, "numpar": 100, **fields})
    elif fields:
        raise TypeError("Give HYSPLIT fields or a transport config, not both.")
    return Variant(
        name=name,
        met="hrrr",
        met_config=met_config if met_config is not None else MET,
        transport=transport,
        model="hysplit",
        realizations=realizations,
        **with_footprint(footprint),
    )


def with_footprint(footprint: FootprintConfig | None) -> dict[str, Any]:
    """Return the ``stages`` and ``stage_classes`` of a variant with the footprint stage under *footprint*, or without it."""
    if footprint is None:
        return {"stages": {}, "stage_classes": {}}
    return {
        "stages": {"footprint": footprint},
        "stage_classes": {"footprint": FOOTPRINT_STAGE},
    }


def make_grid(xres: float = 0.1, yres: float | None = None) -> Grid:
    """Return the one-degree box from 114 to 113 W and 39 to 40 N; *yres* is *xres* unless given."""
    return Grid(
        xmin=-114.0,
        xmax=-113.0,
        ymin=39.0,
        ymax=40.0,
        xres=xres,
        yres=xres if yres is None else yres,
    )


def make_release(
    time: dt.datetime = dt.datetime(2023, 1, 1, 12),
    longitude: float = -111.85,
    latitude: float = 40.77,
    altitude: float = 5.0,
    **attrs: Any,
) -> PointRelease:
    """Return a point release at the University of Utah's WBB site; *attrs* become its extra columns."""
    return PointRelease(
        time=time,
        longitude=longitude,
        latitude=latitude,
        altitude=altitude,
        attrs=attrs,
    )


def make_release_at(
    hour: float = 12,
    longitude: float = -111.85,
    latitude: float = 40.77,
    **attrs: Any,
) -> PointRelease:
    """Return a :func:`make_release` *hour* hours after 2023-01-01 00:00 UTC."""
    return make_release(
        dt.datetime(2023, 1, 1) + dt.timedelta(hours=hour), longitude, latitude, **attrs
    )


#: Stand-ins for HYSPLIT's data tables, which PYSTILT does not include. The
#: sixth line of ASCDATA.CFG says where the tables are, as HYSPLIT's own does.
STAND_IN_TABLES = {
    "ASCDATA.CFG": (
        "-90.0  -180.0  lat/lon of lower left corner\n"
        "1.0     1.0     lat/lon spacing in degrees\n"
        "180     360     lat/lon number of data points\n"
        "2               default land use category\n"
        "0.2             default roughness length (m)\n"
        "'../bdyfiles/'  directory location of data files\n"
    ),
    "LANDUSE.ASC": "stand-in land use\n",
    "ROUGLEN.ASC": "stand-in roughness\n",
    "TERRAIN.ASC": "stand-in terrain\n",
}


def make_hysplit_dir(
    directory: Path,
    version: str | None = "hysplit.v5.1.0",
    body: str = "exit 2\n",
    executable: bool = True,
    tables: bool = True,
) -> Path:
    """
    Make a HYSPLIT folder as its download unpacks, with a stand-in ``exec/hycs_std``, and return it.

    The stand-in prints ``HYSPLIT version: <version>`` as ``hycs_std`` does
    when it starts (nothing for ``None``), then runs the shell lines *body*. On Windows it is a ``hycs_std.cmd`` that
    prints the version and stops, with *body* kept as comments.
    With *tables*, ``bdyfiles/`` holds :data:`STAND_IN_TABLES`.
    """
    exe = directory / "exec" / "hycs_std"
    exe.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        # A .cmd is the program Windows can run without a compiler: it prints
        # the version and stops, and keeps *body* as comments, so stand-ins
        # with different bodies are different files. *executable* does not
        # apply: Windows runs a .cmd by its name.
        said = "" if version is None else f"echo  HYSPLIT version: {version}\r\n"
        comments = "".join(f"rem {line}\r\n" for line in body.splitlines())
        exe.with_suffix(".cmd").write_text(
            f"@echo off\r\n{said}{comments}exit /b 2\r\n", newline=""
        )
    else:
        said = "" if version is None else f"echo ' HYSPLIT version: {version}'\n"
        exe.write_text(f"#!/bin/sh\n{said}{body}")
        exe.chmod(0o755 if executable else 0o644)
    if tables:
        (directory / "bdyfiles").mkdir(exist_ok=True)
        for name, text in STAND_IN_TABLES.items():
            (directory / "bdyfiles" / name).write_text(text)
    return directory


def projected_grid(
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    *,
    xres: float,
    yres: float,
    crs: str,
):
    """Return the grid in *crs* over a longitude/latitude box: its projected extent, rounded out to whole cells."""
    import math

    from pyproj import Transformer

    from stilt.footprint.grid import Grid

    east = xmax + 360.0 if xmax < xmin else xmax
    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    left, bottom, right, top = tr.transform_bounds(
        xmin, ymin, east, ymax, densify_pts=101
    )
    return Grid(
        xmin=math.floor(left / xres) * xres,
        xmax=math.ceil(right / xres) * xres,
        ymin=math.floor(bottom / yres) * yres,
        ymax=math.ceil(top / yres) * yres,
        xres=xres,
        yres=yres,
        crs=crs,
    )
