"""
A footprint as an array, and as a file.

A footprint is an :class:`xarray.DataArray` that carries its release and
settings in its attributes. This module builds that array, records the
settings as JSON, and reads and writes footprint files: the sparse Parquet
files of an output directory, and CF-1.8 NetCDF. :func:`store_footprint`
writes a footprint made elsewhere into an output directory, and
:func:`open_footprints` opens many stored footprints as one dataset.
"""

from __future__ import annotations

import itertools
import json
import os
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pyarrow as pa
import xarray as xr
from runtraj.identity import file_stamp
from runtraj.particles import release_metadata, stored_release
from runtraj.releases import Release
from runtraj.spatial import horizontal_dims

from stilt._paths import location, readable, write_parquet
from stilt.footprint.config import (
    FootprintConfig,
    footprint_settings,
    read_footprint_settings,
)
from stilt.footprint.grid import Grid, _with_cf_grid

if TYPE_CHECKING:
    from runtraj.output import Output
    from runtraj.variant import Variant
    from upath import UPath


def _naive_utc(values: Any) -> pd.DatetimeIndex:
    """Return times as a naive DatetimeIndex in UTC; naive input is taken as UTC."""
    return pd.DatetimeIndex(pd.to_datetime(values, utc=True)).tz_localize(None)


def _naive_utc_ns(values: Any) -> np.ndarray:
    """Return times as nanoseconds since the epoch, in UTC; naive times are taken as UTC."""
    return np.asarray(_naive_utc(values), dtype="datetime64[ns]").astype(np.int64)


def _footprint_array(
    values: np.ndarray,
    layers: Any,
    release: Release,
    config: FootprintConfig,
    name: str,
    x: np.ndarray,
    y: np.ndarray,
) -> xr.DataArray:
    """
    Return a footprint: *values* in ``(time, y, x)`` order, at cell centers *x* and *y*.

    Layer ``k`` starts ``layers[k]`` layers of ``config.tres`` after the
    release time, and is stamped there, as in STILT-R; a backward run's
    first layer is -1. With the default ``tres`` of ``1h``, a layer is an
    hour. This is the one place a footprint array is made, for
    :func:`calc_footprint` and for :func:`read_footprint` alike.
    """
    if config.grid is None:
        raise ValueError("Footprint settings need a grid.")
    step = pd.Timedelta(minutes=config.tres_minutes)
    times = _naive_utc([release.time + int(k) * step for k in layers])
    y_dim, x_dim = config.grid.dims
    data = xr.DataArray(
        values,
        dims=["time", y_dim, x_dim],
        coords={"time": times, y_dim: y, x_dim: x},
    )
    return _describe(data, release, config, name)


def _with_cf_metadata(ds: xr.Dataset, *, grid: Grid) -> xr.Dataset:
    """Add CF coordinate and CRS attributes to a footprint dataset."""
    ds = _with_cf_grid(ds, grid.crs)
    ds["foot"].attrs["grid_mapping"] = "crs"
    if "time" in ds.coords:
        ds["time"].attrs.update({"standard_name": "time", "axis": "T"})
    return ds


#: Units of a footprint, ppm per (µmol m⁻² s⁻¹).
UNITS = "ppm m2 s umol-1"


def _settings_json(config: FootprintConfig) -> str:
    """Return a footprint's settings as JSON (:func:`stilt.footprint.config.footprint_settings`)."""
    return json.dumps(footprint_settings(config))


def _describe(
    data: xr.DataArray,
    release: Release,
    config: FootprintConfig,
    name: str,
) -> xr.DataArray:
    """
    Name a footprint array and attach what it belongs to.

    The release id is a scalar coordinate, which xarray keeps through
    arithmetic in every version. The full release and the settings are
    attributes, which the ``.stilt`` accessor reads.
    """
    return (
        data.rename("foot")
        .assign_coords(release=str(release.id))
        .assign_attrs(
            {
                "units": UNITS,
                "long_name": "footprint",
                "stilt_name": name,
                "stilt_release": release.to_json(),
                "stilt_footprint": _settings_json(config),
            }
        )
    )


def _from_sparse_table(
    table: Any, config: FootprintConfig, path: str | Path | UPath = "A stored footprint"
) -> xr.DataArray | None:
    """Return the dense footprint of a stored sparse table, or ``None`` when it is empty."""
    meta = table.schema.metadata or {}
    if _is_empty(meta):
        return None
    release = stored_release(meta, path)
    layers = _stored_layers(meta)
    name = meta.get(b"stilt:name", b"").decode()
    grid = config.grid
    if grid is None:
        raise ValueError("A stored footprint needs settings with a grid.")

    x_axis, y_axis = grid.axes
    values = np.zeros((len(layers), len(y_axis), len(x_axis)), dtype=np.float64)
    if table.num_rows:
        t = _layer_rows(_stored_layer(table).to_numpy(), layers, path)
        values[t, table["y"].to_numpy(), table["x"].to_numpy()] = table[
            "foot"
        ].to_numpy()

    return _footprint_array(values, layers, release, config, name, x_axis, y_axis)


def read_footprint(
    path: str | Path | UPath,
    *,
    chunks: Any | None = None,
) -> xr.DataArray | None:
    """
    Read a footprint file, NetCDF or the Parquet files PYSTILT stores.

    Each file holds its release and settings, so it needs nothing else.

    Parameters
    ----------
    path : str or Path
        A ``.nc`` file written by ``foot.stilt.to_netcdf``, or a footprint
        file from an output directory.
    chunks : dict, int or "auto", optional
        For a NetCDF file, passed to :func:`xarray.open_dataset` to load the
        data lazily with dask.

    Returns
    -------
    xarray.DataArray or None
        The footprint, or ``None`` for an empty one (no particle reached the
        grid). A footprint from an output directory also says which PYSTILT
        version made it (``attrs["stilt_version"]``) and the settings hash of
        the particles it was made from (``attrs["stilt_particles_hash"]``),
        which ``foot.stilt.to_netcdf`` keeps.

    Examples
    --------
    >>> foot = stilt.read_footprint(sim.footprint_path)  # doctest: +SKIP
    >>> foot.stilt.release  # doctest: +SKIP
    """
    import pyarrow.parquet as pq

    path = location(path)
    if path.suffix == ".nc":
        if not isinstance(path, Path):
            raise ValueError(
                f"{path}: a NetCDF footprint is read from this filesystem. "
                "Copy it here first."
            )
        if chunks is not None:
            foot = xr.open_dataset(path, chunks=chunks)["foot"]
        else:
            with xr.open_dataset(path) as ds:
                foot = ds["foot"].load()
        foot.attrs.pop("grid_mapping", None)
        return foot
    # One file alone, without the settings= and date= columns that reading
    # an output directory as a dataset adds from the folder names.
    with readable(path) as source:
        table = pq.ParquetFile(source).read()
    stored = (table.schema.metadata or {}).get(b"stilt:footprint")
    if stored is None:
        raise ValueError(f"{path} does not record its footprint settings.")
    config = read_footprint_settings(json.loads(stored), path.name)
    foot = _from_sparse_table(table, config, path)
    if foot is not None:
        meta = table.schema.metadata or {}
        made = {
            "stilt_version": meta.get(b"stilt:pystilt", b"").decode(),
            "stilt_particles_hash": meta.get(b"stilt:particles_hash", b"").decode(),
        }
        foot.attrs.update({key: value for key, value in made.items() if value})
    return foot


def _stored_layers(meta: dict[bytes, bytes]) -> list[int]:
    """Return the layers a stored footprint records; files written by earlier versions call them ``stilt:hours``."""
    return json.loads(
        meta[b"stilt:layers" if b"stilt:layers" in meta else b"stilt:hours"]
    )


def _stored_layer(table: Any) -> Any:
    """Return the ``layer`` column of a stored footprint's cells; files written by earlier versions call it ``hour``."""
    return table["layer" if "layer" in table.column_names else "hour"]


def _layer_rows(cells: np.ndarray, layers: Any, path: str | Path | UPath) -> np.ndarray:
    """Return where each cell's layer sits in *layers* (any order), or raise if a cell's layer is not there."""
    layers = np.asarray(layers)
    if cells.size == 0:
        return np.zeros(0, dtype=np.intp)
    order = np.argsort(layers)
    rows = np.zeros(cells.size, dtype=np.intp)
    if layers.size:
        at = np.searchsorted(layers, cells, sorter=order)
        rows = order[np.minimum(at, layers.size - 1)]
    if not layers.size or not np.array_equal(layers[rows], cells):
        raise ValueError(f"{path} has cells outside the layers it records.")
    return rows


def _is_empty(meta: dict[bytes, bytes]) -> bool:
    """Whether a stored footprint's metadata marks it empty: no particle reached the grid."""
    return meta.get(b"stilt:empty") == b"true"


#: About how many bytes of footprint values one chunk of :func:`open_footprints` holds.
_CHUNK_BYTES = 128 * 2**20

#: The most threads that read or sum footprints when not told how many.
#: Summing stops getting faster at about 8 (#190).
MAX_THREADS = 8


def _threads(workers: int | None) -> int:
    """
    Return *workers*; ``None`` or ``-1`` give the CPUs this process may use, at most :data:`MAX_THREADS`.

    In a Slurm job or a container that is what the job was given, not the
    machine's CPUs (``os.cpu_count``). ``-1`` is every CPU as in lair and
    uataq, with the cap.

    Raises
    ------
    ValueError
        If *workers* is 0 or below -1.
    """
    if workers is not None and workers != -1:
        if workers < 1:
            raise ValueError(f"workers must be >= 1 or -1, got {workers}.")
        return workers
    try:
        cpus = len(os.sched_getaffinity(0))  # Linux
    except AttributeError:  # macOS and Windows
        cpus = os.cpu_count() or 1
    return min(cpus, MAX_THREADS)


def _footer(path: Path | UPath) -> dict[bytes, bytes]:
    """Return the metadata of a stored footprint, reading only its footer."""
    import pyarrow.parquet as pq

    with readable(path) as source:
        return dict(pq.read_schema(source).metadata or {})


def _dense_block(
    paths: list[Path | UPath], layers: np.ndarray, ny: int, nx: int
) -> np.ndarray:
    """Read stored footprints into one ``(release, layer, y, x)`` block of ``float32``."""
    import pyarrow.parquet as pq

    block = np.zeros((len(paths), len(layers), ny, nx), dtype=np.float32)
    for i, path in enumerate(paths):
        with readable(path) as source:
            file = pq.ParquetFile(source)
            table = file.read(
                columns=[n for n in file.schema_arrow.names if n != "release"]
            )
        k = _layer_rows(_stored_layer(table).to_numpy(), layers, path)
        block[i, k, table["y"].to_numpy(), table["x"].to_numpy()] = table[
            "foot"
        ].to_numpy()
    return block


def open_footprints(
    paths: Iterable[str | Path | UPath], *, workers: int | None = None
) -> xr.Dataset:
    """
    Open stored footprints as one dataset, stacked on the layer from each release's time.

    Footprints of many releases are stacked by their layer offset rather
    than by absolute time, so releases at different times share one
    layer axis (``hour`` for hourly layers). Only the files' metadata is read here. The values are
    read with dask when they are used, a block of releases from one date
    folder at a time. :meth:`stilt.Project.footprints` opens a selection
    of a project's footprints this way.

    Parameters
    ----------
    paths : iterable of str or Path
        Footprint files from an output directory, all made with the same
        settings (one variant's). URLs read from an object store.
    workers : int, optional
        Threads that read the files' metadata. Defaults to the CPUs this
        process may use, at most 8; ``-1`` is the same.

    Returns
    -------
    xarray.Dataset
        ``foot`` with dims ``(release, hour, lat, lon)`` (``y`` and ``x``
        on a projected grid), as ``float32`` like the stored values. The
        layer dimension is named for the unit ``tres`` is written in and
        counts each layer's start from the release time in it: ``hour``
        -1, -2, ... for ``1h``; ``hour`` -6, -12, ... for ``6h``; ``day`` -1,
        -2, ... for ``1D``; ``minute`` -15, -30, ... for ``15min``. The
        ``time`` coordinate, with dims ``(release, <unit>)``, is that start
        as a date and time. A release whose footprint is empty has no
        row; ``attrs["empty"]`` lists them.

    Raises
    ------
    ValueError
        If there are no files, or they were made with different settings.

    Examples
    --------
    >>> ds = open_footprints(
    ...     sorted(folder.glob("date=2024-07-*/*.parquet"))
    ... )  # doctest: +SKIP
    >>> ds.foot.sum("hour").mean("release").plot()  # doctest: +SKIP
    """
    import dask.array as da
    from dask.delayed import delayed

    located = [location(p) for p in paths]
    if not located:
        raise ValueError("No footprint files to open.")
    threads = _threads(workers)
    if threads > 1 and len(located) > 1:
        with ThreadPoolExecutor(max_workers=threads) as pool:
            footers = list(pool.map(_footer, located))
    else:
        footers = [_footer(p) for p in located]

    stored = {meta.get(b"stilt:footprint") for meta in footers}
    if None in stored:
        raise ValueError("A footprint file does not record its settings.")
    if len(stored) > 1:
        raise ValueError(
            "These footprints were made with different settings. Open one "
            "variant's footprints at a time."
        )
    config = read_footprint_settings(json.loads(stored.pop() or b"{}"), located[0].name)
    grid = config.grid
    if grid is None:
        raise ValueError("Stored footprints need settings with a grid.")

    releases = [
        stored_release(meta, path) for meta, path in zip(footers, located, strict=True)
    ]
    is_empty = [_is_empty(meta) for meta in footers]
    kept = [i for i, empty in enumerate(is_empty) if not empty]
    recorded = [k for i in kept for k in _stored_layers(footers[i])]
    layers = (
        np.arange(min(recorded), max(recorded) + 1)
        if recorded
        else np.zeros(0, dtype=int)
    )

    x_axis, y_axis = grid.axes
    y_dim, x_dim = grid.dims
    ny, nx = len(y_axis), len(x_axis)
    per_block = max(1, _CHUNK_BYTES // max(1, len(layers) * ny * nx * 4))
    blocks = []
    for _, run in itertools.groupby(kept, key=lambda i: located[i].parent):
        ids = list(run)
        for start in range(0, len(ids), per_block):
            files = [located[i] for i in ids[start : start + per_block]]
            read = delayed(_dense_block, pure=True)(files, layers, ny, nx)
            shape = (len(files), len(layers), ny, nx)
            blocks.append(da.from_delayed(read, shape=shape, dtype=np.float32))
    values = (
        da.concatenate(blocks, axis=0)
        if blocks
        else np.zeros((0, len(layers), ny, nx), dtype=np.float32)
    )

    start_times = _naive_utc([releases[i].time for i in kept])
    offsets = (layers * config.tres_minutes).astype("timedelta64[m]")
    times = start_times.to_numpy()[:, None] + offsets[None, :]
    # The layer dimension is named for tres's unit and counts in it.
    unit, unit_minutes = config.layer_unit
    foot = xr.DataArray(
        values,
        dims=("release", unit, y_dim, x_dim),
        coords={
            "release": [str(releases[i].id) for i in kept],
            unit: layers * (config.tres_minutes // unit_minutes),
            y_dim: y_axis,
            x_dim: x_axis,
            "time": (("release", unit), times),
        },
        name="foot",
        attrs={"units": UNITS, "long_name": "footprint"},
    )
    ds = foot.to_dataset()
    ds.attrs.update(
        {
            "stilt_name": footers[0].get(b"stilt:name", b"").decode(),
            "stilt_footprint": _settings_json(config),
            "empty": [
                str(r.id) for r, empty in zip(releases, is_empty, strict=True) if empty
            ],
        }
    )
    realization = footers[0].get(b"runtraj:realization")
    if realization is not None:
        ds.attrs["realization"] = int(realization)
    return _with_cf_metadata(ds, grid=grid)


#: The columns of a stored footprint, whose rows are its non-zero cells, indexed into its grid.
FOOTPRINT_SCHEMA = pa.schema(
    [
        ("release", pa.dictionary(pa.int32(), pa.string())),
        ("layer", pa.int16()),
        ("y", pa.int16()),
        ("x", pa.int16()),
        ("foot", pa.float32()),
    ]
)


def _cell_indices(coords: np.ndarray, axis: np.ndarray, name: str) -> np.ndarray:
    """Return the index of each coordinate's cell on a regular grid axis, or raise."""
    step = axis[1] - axis[0] if len(axis) > 1 else 1.0
    idx = np.rint((coords - axis[0]) / step).astype(np.intp)
    if (
        idx.min() < 0
        or idx.max() >= len(axis)
        or not np.allclose(axis[idx], coords, rtol=0, atol=1e-8)
    ):
        raise ValueError(f"Footprint {name} coordinates are not cells of the grid.")
    return idx


def _pystilt_version() -> str:
    """Return the installed PYSTILT version, which a footprint file records and ``stilt.__version__`` is."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("pystilt")
    except PackageNotFoundError:
        return "0+unknown"


def _file_metadata(
    release: Release,
    config: FootprintConfig,
    name: str,
    layers: list[int],
    empty: bool,
    metadata: dict[bytes, bytes] | None,
) -> dict[bytes, bytes]:
    """Return what a footprint file records so that it reads alone."""
    return {
        **release_metadata(release),
        b"stilt:pystilt": _pystilt_version().encode(),
        b"stilt:name": name.encode(),
        b"stilt:layers": json.dumps(layers).encode(),
        b"stilt:empty": b"true" if empty else b"false",
        b"stilt:footprint": _settings_json(config).encode(),
        **(metadata or {}),
    }


def write_footprint(
    path: str | Path | UPath,
    foot: xr.DataArray,
    config: FootprintConfig | None = None,
    metadata: dict[bytes, bytes] | None = None,
) -> Path | UPath:
    """
    Write a footprint to a Parquet file that :func:`read_footprint` reads alone.

    Only the non-zero cells are stored, as ``layer`` (the offset of the time
    layer from the release time, in layers of ``tres``: hours by
    default), ``y`` and ``x`` (the cell's place on the grid), and ``foot``
    in float32. Every layer is recorded in the metadata, so the dense array
    reads back with the same shape. The metadata also
    holds the release and the footprint settings.

    Parameters
    ----------
    path : str or Path
        File to write.
    foot : xarray.DataArray
        The footprint, as :func:`calc_footprint` returns it.
    config : FootprintConfig, optional
        Settings to record, whose grid the footprint must be on. Defaults to
        the footprint's own, ``foot.stilt.config``.
    metadata : dict, optional
        More file metadata, such as the settings hash.

    Returns
    -------
    Path
        The path written to.

    Raises
    ------
    ValueError
        If the footprint is not on the grid, the grid has more cells along
        an axis than ``x`` and ``y`` can hold (32,767), a time layer is
        not a whole number of layers (``tres``) from the release
        time, or more layers from the release time than ``layer`` can hold
        (32,767).
    """
    settings = foot.stilt.config if config is None else config
    if settings.grid is None:
        raise ValueError("Footprint settings need a grid.")
    release = foot.stilt.release
    y_dim, x_dim = horizontal_dims(foot)
    x_axis, y_axis = settings.grid.axes
    most = int(np.iinfo(np.int16).max)
    if max(len(x_axis), len(y_axis)) > most:
        raise ValueError(
            f"The footprint grid has {len(x_axis)} by {len(y_axis)} cells, and a "
            f"stored footprint holds at most {most} along each axis. Use a "
            "coarser or smaller grid."
        )
    xi = _cell_indices(np.asarray(foot[x_dim].values, dtype=float), x_axis, x_dim)
    yi = _cell_indices(np.asarray(foot[y_dim].values, dtype=float), y_axis, y_dim)

    times = _naive_utc(foot["time"].values)
    step = pd.Timedelta(minutes=settings.tres_minutes)
    layers = np.asarray((times - pd.Timestamp(release.time)) / step, dtype=float)
    if not np.allclose(layers, np.round(layers)):
        raise ValueError(
            "Footprint time layers are not whole layers of "
            f"{settings.tres} (tres) from the release time."
        )
    if layers.size and np.abs(layers).max() > most:
        raise ValueError(
            f"The footprint has a layer {int(np.abs(layers).max())} layers of "
            f"{settings.tres} from the release time, and a stored footprint "
            f"holds at most {most}. Use longer layers (tres)."
        )
    stored = np.round(layers).astype(np.int16)

    values = foot.transpose("time", y_dim, x_dim).to_numpy()
    t, y, x = np.nonzero(np.nan_to_num(values, nan=0.0))
    table = pa.table(
        {
            "release": pa.array([str(release.id)] * len(t)).dictionary_encode(),
            "layer": pa.array(stored[t]),
            "y": pa.array(yi[y].astype(np.int16)),
            "x": pa.array(xi[x].astype(np.int16)),
            "foot": pa.array(values[t, y, x].astype(np.float32)),
        },
        schema=FOOTPRINT_SCHEMA,
    )
    meta = _file_metadata(
        release,
        settings,
        foot.stilt.name,
        stored.tolist(),
        False,
        metadata,
    )
    return write_parquet(table.replace_schema_metadata(meta), location(path))


def write_empty_footprint(
    path: str | Path | UPath,
    release: Release,
    config: FootprintConfig,
    name: str = "",
    metadata: dict[bytes, bytes] | None = None,
) -> Path | UPath:
    """
    Record in a footprint file that a release's footprint is empty: no particle reached the grid.

    The file has no rows and is marked ``stilt:empty``;
    :func:`read_footprint` returns ``None`` for it.
    """
    meta = _file_metadata(release, config, name, [], True, metadata)
    table = FOOTPRINT_SCHEMA.empty_table().replace_schema_metadata(meta)
    return write_parquet(table, location(path))


def store_footprint(
    output: Output, variant: Variant, foot: xr.DataArray, realization: int | None = None
) -> Path | UPath:
    """
    Write a footprint into *variant*'s footprint folder of an output directory, without calculating it.

    For a footprint made elsewhere, as one imported from STILT-R is; a run
    calculates its own (:meth:`stilt.footprint.FootprintStage.run`). The
    footprint must be on the variant's grid. The file records the footprint
    settings, the folder's hash, and the hash of the particles it was made
    from, so it reads alone.
    """
    release = foot.stilt.release
    name = "footprint"
    path = output.make_path(name, variant, str(release.id), realization)
    return _write(path, variant.stages[name], variant, release, foot, realization)


def store_empty_footprint(
    output: Output, variant: Variant, release: Release, realization: int | None = None
) -> Path | UPath:
    """Record in *variant*'s footprint folder that a release's footprint is empty: no particle reached the grid."""
    name = "footprint"
    path = output.make_path(name, variant, str(release.id), realization)
    return _write(path, variant.stages[name], variant, release, None, realization)


def _write(
    path: Path | UPath,
    config: FootprintConfig,
    variant: Variant,
    release: Release,
    foot: xr.DataArray | None,
    realization: int | None,
    stage: str = "footprint",
) -> Path | UPath:
    """
    Write a release's footprint, made with *config*, at *path*; the empty one when *foot* is ``None``.

    The file records what every result file does
    (:func:`runtraj.identity.file_stamp`, with the hash of *variant*'s folder
    of *stage*), and the hash of the particles it was made from.
    """
    stamp = file_stamp(variant.stage_hashes[stage], realization)
    stamp[b"stilt:particles_hash"] = variant.result_hash.encode()
    if foot is None:
        return write_empty_footprint(path, release, config, variant.name, stamp)
    return write_footprint(path, foot, config, stamp)


__all__ = [
    "FOOTPRINT_SCHEMA",
    "UNITS",
    "open_footprints",
    "read_footprint",
    "write_empty_footprint",
    "write_footprint",
]
