"""
Summing footprints onto the cells of another grid or set of polygons, per time bin.

:func:`aggregate` does it for one footprint (``foot.stilt.aggregate``) and
:func:`jacobian` for many at once. Both hand one footprint's cells, each
with its time bin, to :func:`_row`, which applies the overlap weights and
returns that footprint's row of the Jacobian.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np
import pandas as pd
import pyarrow as pa
import xarray as xr
from runtraj.releases import parse_release_id
from runtraj.spatial import horizontal_dims
from scipy import sparse

from stilt._optional import import_optional
from stilt.footprint.config import FootprintConfig
from stilt.footprint.grid import Grid

from .io import UNITS, _naive_utc, _naive_utc_ns, _stored_layer, _threads
from .targets import Geometry, Mesh, Zones, check_resolution, overlap_weights


def _bin_edges(time_bins: pd.IntervalIndex) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the left and right edges of *time_bins*, as :func:`_naive_utc_ns` gives them.

    Raises
    ------
    TypeError
        If *time_bins* is not a :class:`pandas.IntervalIndex`, such as a
        frequency string.
    ValueError
        If the bins are not closed on the left, are not in increasing order,
        or overlap.
    """
    if not isinstance(time_bins, pd.IntervalIndex):
        raise TypeError(
            f"time_bins must be a pandas.IntervalIndex, not {time_bins!r}. "
            "Build the bins from a start, an end, and a frequency, for "
            "example pd.interval_range(start, end, freq='6h', closed='left')."
        )
    if time_bins.closed != "left":
        raise ValueError(
            f"time_bins must be closed on the left, not {time_bins.closed!r}. "
            "A footprint time is the start of its layer, so each bin takes "
            "the layers that start in it. Build the bins with "
            "closed='left', for example "
            "pd.interval_range(start, end, freq='1h', closed='left')."
        )
    if not time_bins.is_monotonic_increasing:
        raise ValueError(
            "time_bins must be in increasing order, since each layer is put "
            "in a bin by searching the bins' left edges. Sort the bins, for "
            "example time_bins.sort_values()."
        )
    if time_bins.is_overlapping:
        raise ValueError(
            "time_bins must not overlap, since a layer goes in one bin only. "
            "Use bins that end where the next one starts, as "
            "pd.interval_range gives them."
        )
    return _naive_utc_ns(time_bins.left), _naive_utc_ns(time_bins.right)


def _check_steps_hold_layers(
    steps: pd.Index, layer_minutes: int, name: str = "flux"
) -> None:
    """
    Raise when a step of the flux, or a time bin, is shorter than a footprint layer.

    A layer is put whole in the step where it starts, so a step shorter than
    the layer would give the rest of the layer the wrong flux. *steps* is a
    flux's ``time`` index or the time bins: an interval index gives each
    step's length from its bounds, and plain labels, which start their
    steps, from the gaps between them. A single label has no gaps (a static
    flux), so nothing is checked, and labels that do not strictly increase
    are left for :func:`runtraj.sampling.sample_field` to refuse.
    """
    if isinstance(steps, pd.IntervalIndex):
        lengths = steps.right - steps.left
    elif steps.is_monotonic_increasing and steps.is_unique:
        lengths = steps[1:] - steps[:-1]
    else:
        return
    if not len(lengths):
        return
    shortest = lengths.min()
    layer = pd.Timedelta(minutes=layer_minutes)
    if shortest < layer:
        raise ValueError(
            f"The footprint's layers are {layer} long but a step of the {name} "
            f"is {shortest}, so a layer would take the flux of the one step "
            "where it starts in place of the mean over its whole length. Make "
            "the footprints with a tres no longer than the shortest step, or "
            f"average the {name} onto the footprint's layers first."
        )


def _time_bin(times_ns: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Return the bin each time falls in, or -1 for a time in no bin."""
    b = np.searchsorted(left, times_ns, side="right") - 1
    inside = (b >= 0) & (times_ns < right[np.clip(b, 0, len(left) - 1)])
    return np.where(inside, b, -1)


def _require_geometry(target: object) -> Geometry:
    """Return *target*, raising unless it is a geometry a footprint can be summed onto."""
    if not isinstance(target, (Grid, Mesh, Zones)):
        raise TypeError(
            "The target must be a stilt.Grid, stilt.Mesh, or stilt.Zones, "
            f"not {type(target).__name__}."
        )
    return target


def _target_weights(
    target: object,
    grid: Grid,
    geometry_hash: str | None,
    x: np.ndarray,
    y: np.ndarray,
    name: str = "",
) -> sparse.csr_matrix:
    """
    Return the overlap weights of footprint cells at *x*, *y* onto *target*, raster cells by target cells.

    Raises when the target is not a geometry, warns when it is not the mesh
    the footprint grid was chosen for, and warns when the grid is too coarse
    for the target's cells.
    """
    target = _require_geometry(target)
    expected = geometry_hash
    mesh = target.base if isinstance(target, Zones) else target
    if expected and isinstance(mesh, Mesh) and mesh.hash != expected:
        warnings.warn(
            f"Footprint {name!r} was derived for geometry {expected} but is "
            f"being aggregated onto geometry {mesh.hash}; the geometry source may "
            "have changed since the footprint was computed, so the raster "
            "resolution and extent may no longer suit it.",
            stacklevel=4,
        )
    check_resolution(target, grid.xres, grid.yres, grid.crs)
    return overlap_weights(target, x, y, grid.xres, grid.yres, grid.crs).T.tocsr()


#: A Jacobian row with this many entries or fewer (64 MB of float64) is
#: summed in a dense array, which is fastest; a longer one in a sparse one.
_DENSE_ROW_MAX = 1 << 23


def _row(
    weights: sparse.csr_matrix,
    n_bins: int,
    bin_idx: np.ndarray,
    cell: np.ndarray,
    foot: np.ndarray,
) -> sparse.csr_matrix:
    """
    Sum one footprint's cells onto a target, per time bin: its row of the Jacobian.

    Each cell is given by its time bin (-1 for none), its flat raster index
    (``y * nx + x``), and its value. *weights* maps raster cells (rows) onto
    target cells (columns).

    Returns
    -------
    scipy.sparse.csr_matrix
        Shape ``(1, n_bins * n_cells)``: every target cell for the first
        bin, then the second. Cells outside the bins are dropped.
    """
    keep = bin_idx >= 0
    bin_idx, cell = bin_idx[keep], cell[keep]
    foot = foot[keep].astype(np.float64)
    n_cells = weights.get_shape()[1]
    # Each raster cell overlaps a few target cells, listed in its row of
    # the weights: one for an aligned grid, several for polygons. Look them
    # up for every footprint cell at once.
    start = weights.indptr[cell]
    counts = weights.indptr[cell + 1] - start
    total = int(counts.sum())
    which = np.repeat(np.arange(len(cell)), counts)
    pos = np.repeat(start - (np.cumsum(counts) - counts), counts) + np.arange(total)
    column = bin_idx[which].astype(np.int64) * n_cells + weights.indices[pos]
    value = foot[which] * weights.data[pos]
    n = n_bins * n_cells
    if n <= _DENSE_ROW_MAX:
        return sparse.csr_matrix(
            np.bincount(column, weights=value, minlength=n)[None, :]
        )
    return sparse.csr_matrix(
        (value, (np.zeros(total, dtype=np.int64), column)), shape=(1, n)
    )


def _release_row(
    table: pa.Table,
    release_id: str,
    weights: sparse.csr_matrix,
    nx: int,
    edges: tuple[np.ndarray, np.ndarray],
    layer_minutes: int,
) -> sparse.csr_matrix | None:
    """
    Return a release's Jacobian row from the stored cells of its footprint.

    *table* holds the footprint's ``layer``, ``y``, ``x``, and ``foot``
    columns, ``layer`` counting layers of *layer_minutes*. ``None`` when it
    has no rows: the footprint is empty.
    """
    if not table.num_rows:
        return None
    layer = _stored_layer(table).to_numpy()
    # The layers are few, so find each layer's bin once and look it up per cell.
    first, last = int(layer.min()), int(layer.max())
    release = _naive_utc_ns([parse_release_id(release_id)[0]])
    step = np.int64(layer_minutes) * 60_000_000_000
    starts = release + np.arange(first, last + 1, dtype=np.int64) * step
    bin_idx = _time_bin(starts, *edges)[layer.astype(np.intp) - first]
    cell = (
        table.column("y").to_numpy().astype(np.int64) * nx
        + table.column("x").to_numpy()
    )
    return _row(weights, len(edges[0]), bin_idx, cell, table.column("foot").to_numpy())


def _by_release(table: pa.Table) -> dict[str, pa.Table]:
    """Return the rows of *table* split by release id, in one pass."""
    if not table.num_rows:
        return {}
    release = table.column("release")
    if not pa.types.is_dictionary(release.type):
        release = release.dictionary_encode()
    release = release.unify_dictionaries().combine_chunks()
    ids: list[str] = release.dictionary.to_pylist()
    idx = release.indices.to_numpy()
    order = np.argsort(idx, kind="stable")
    bounds = np.searchsorted(idx[order], np.arange(len(ids) + 1))
    ordered = table.take(order)
    return {
        rid: ordered.slice(bounds[k], bounds[k + 1] - bounds[k])
        for k, rid in enumerate(ids)
        if bounds[k + 1] > bounds[k]
    }


class Jacobian(NamedTuple):
    """
    Footprints of many releases summed onto a target, as one sparse matrix.

    Attributes
    ----------
    data : scipy.sparse.csr_matrix
        Shape ``(n_releases, n_bins * n_cells)``. Row ``i`` is
        ``releases[i]``; the columns run through every target cell for the
        first time bin, then the second, in ``columns`` order.
    releases : pandas.Index
        Release ids of the rows.
    columns : pandas.MultiIndex
        Each column's time bin and target cell. The first level, ``time``,
        is the left edge of the time bin; the others are the target's cell
        index: ``lon`` and ``lat`` (``x`` and ``y`` when projected) for a
        grid, ``cell`` for a mesh or zones.
    empty : list of str
        Releases whose footprint is empty. They have no row.
    missing : list of str
        Requested releases that have no footprint file. They have no row.
    """

    data: sparse.csr_matrix
    releases: pd.Index
    columns: pd.MultiIndex
    empty: list[str]
    missing: list[str]

    def to_frame(self, sparse: bool = False) -> pd.DataFrame:
        """
        Return the matrix as a DataFrame, releases by :attr:`columns`.

        Parameters
        ----------
        sparse : bool, default False
            Hold the values in pandas' sparse columns, built from the sparse
            matrix with no dense copy (``DataFrame.sparse``). By default
            they are a dense array.
        """
        if sparse:
            # pandas-stubs type the DataFrame.sparse accessor as `...`
            # pyrefly: ignore[missing-attribute]
            stored = pd.DataFrame.sparse.from_spmatrix(self.data)
            # A cell not stored is zero. pandas 3 fills from_spmatrix's
            # columns with NaN, so each is relabeled with a fill of 0: a
            # SparseArray built from a SparseArray keeps its stored positions
            # and values (the NaN was only the fill, never a stored value).
            columns = {
                j: pd.arrays.SparseArray(stored[j].array, fill_value=0.0)
                for j in stored.columns
            }
            frame = pd.DataFrame(columns, index=self.releases)
            frame.columns = self.columns
            return frame
        return pd.DataFrame(
            self.data.toarray(), index=self.releases, columns=self.columns
        )

    def to_xarray(self, dense: bool = False) -> xr.DataArray:
        """
        Return the matrix as a DataArray with dims ``(release, time, cell)``.

        ``time`` is the left edge of each time bin and ``cell`` the target
        cell, as in ``columns``. For a grid, ``cell`` has the coordinates
        ``lon`` and ``lat`` (``x`` and ``y`` when projected), and
        ``.unstack("cell")`` makes them dimensions. The releases with an
        empty footprint and those not run yet are the attributes ``empty``
        and ``missing``.

        Parameters
        ----------
        dense : bool, default False
            Hold the values in a NumPy array. By default they are a
            ``sparse.COO`` array from the optional ``sparse`` package
            (``pip install pystilt[sparse]``), whose entries not stored are
            zeros.

        Examples
        --------
        >>> H = project.jacobian(july, zones, bins).to_xarray()  # doctest: +SKIP
        >>> (H * flux).sum(["time", "cell"])  # ppm at each release  # doctest: +SKIP
        """
        times = pd.unique(self.columns.get_level_values("time"))
        n_cells = len(self.columns) // len(times) if len(times) else 0
        cells = self.columns.droplevel("time")[:n_cells]
        shape = (len(self.releases), len(times), n_cells)
        if dense:
            values = self.data.toarray().reshape(shape)
        else:
            pydata_sparse = import_optional("sparse", "sparse")
            values = pydata_sparse.COO.from_scipy_sparse(self.data).reshape(shape)
        if isinstance(cells, pd.MultiIndex):
            cell_coords = xr.Coordinates.from_pandas_multiindex(cells, "cell")
        else:
            cell_coords = xr.Coordinates({"cell": np.asarray(cells)})
        coords = xr.Coordinates({"release": self.releases, "time": times})
        return xr.DataArray(
            values,
            dims=("release", "time", "cell"),
            coords=coords.merge(cell_coords).coords,
            name="jacobian",
            attrs={
                "units": UNITS,
                "empty": list(self.empty),
                "missing": list(self.missing),
            },
        )


def jacobian(
    table: pa.Table,
    config: FootprintConfig,
    target: Geometry,
    time_bins: pd.IntervalIndex,
    releases: list[str],
    missing: list[str] | None = None,
) -> Jacobian:
    """
    Sum the footprints in *table* onto a target, per time bin, as one sparse matrix.

    The same operation as ``foot.stilt.aggregate``, for many footprints at
    once. *table* is what :meth:`runtraj.output.Output.table` reads: the
    stored non-zero cells of each release, all on the grid of *config*.
    :meth:`stilt.Project.jacobian` reads a project's footprints one
    release at a time instead, so a selection of any size fits in memory.

    Parameters
    ----------
    table : pyarrow.Table
        Footprint cells, with ``release``, ``layer``, ``y``, ``x``, ``foot``.
        A table read from a file written by an earlier version has ``hour``
        for ``layer``, which is read the same.
    config : FootprintConfig
        The footprints' settings, whose grid the cells index. When it names
        the geometry the grid was derived for (``geometry_hash``), a
        *target* that is another mesh gets a warning.
    target : Grid, Mesh, or Zones
        Cells to sum onto.
    time_bins : pandas.IntervalIndex
        Time intervals, closed on the left and each as long as the
        footprints' layers (``tres``) or longer. A layer that crosses a bin
        edge still goes into the bin where it starts.
    releases : list of str
        Releases to give rows, in row order. Those with no cells in *table*
        are empty footprints and get none.
    missing : list of str, optional
        Releases asked for that have no footprint file, to report.

    Returns
    -------
    Jacobian

    Raises
    ------
    TypeError
        If *time_bins* is not a :class:`pandas.IntervalIndex`.
    ValueError
        If *time_bins* is not closed on the left, not in increasing order, or
        overlapping, or a bin is shorter than the footprints' layers (use a
        shorter ``tres``).
    """
    cells = _by_release(table)
    none = table.schema.empty_table()
    return _jacobian(
        lambda release_id: cells.get(release_id, none),
        releases,
        config,
        target,
        time_bins,
        missing=missing,
    )


def _jacobian(
    read: Callable[[str], pa.Table],
    releases: list[str],
    config: FootprintConfig,
    target: Geometry,
    time_bins: pd.IntervalIndex,
    *,
    missing: list[str] | None = None,
    workers: int | None = None,
) -> Jacobian:
    """
    Sum footprints onto a target one release at a time, and stack the rows into one Jacobian.

    ``read(release_id)`` returns the stored cells of that release's
    footprint. Releases are read and summed in *workers* threads (by
    default the CPUs this process may use, at most 8), each holding one
    footprint at a time; the rows come back in *releases* order.
    """
    workers = _threads(workers)
    edges = _bin_edges(time_bins)  # refuses bins the layer search cannot use
    _check_steps_hold_layers(time_bins, config.tres_minutes, "time bins")
    grid = config.grid
    if grid is None:
        raise ValueError("The footprint settings have no grid.")
    x_axis, y_axis = grid.axes
    weights = _target_weights(target, grid, config.geometry_hash, x_axis, y_axis)

    def one(release_id: str) -> sparse.csr_matrix | None:
        return _release_row(
            read(release_id),
            release_id,
            weights,
            len(x_axis),
            edges,
            config.tres_minutes,
        )

    if workers <= 1 or len(releases) <= 1:
        rows = [one(r) for r in releases]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(one, releases))
    n_columns = len(time_bins) * len(target.index)
    blocks = [row for row in rows if row is not None]
    data = (
        sparse.csr_matrix(sparse.vstack(blocks, format="csr"))
        if blocks
        else sparse.csr_matrix((0, n_columns))
    )
    found = [r for r, row in zip(releases, rows, strict=True) if row is not None]
    empty = [r for r, row in zip(releases, rows, strict=True) if row is None]

    columns = _columns(_naive_utc(time_bins.left), target.index)
    return Jacobian(
        data, pd.Index(found, name="release"), columns, empty, list(missing or [])
    )


def _columns(times: pd.Index, cells: pd.Index) -> pd.MultiIndex:
    """
    Return the Jacobian's columns: each time bin, then each target cell within it.

    The levels are ``time`` and the target's own index levels (``lon`` and
    ``lat`` for a longitude/latitude grid, ``cell`` for a mesh or zones).
    Built from arrays, since a grid by its time bins can be millions of
    columns.
    """
    n_times, n_cells = len(times), len(cells)
    levels = (
        cells
        if isinstance(cells, pd.MultiIndex)
        else pd.MultiIndex.from_arrays([cells])
    )
    arrays = [np.repeat(np.asarray(times), n_cells)] + [
        np.tile(levels.get_level_values(i).to_numpy(), n_times)
        for i in range(levels.nlevels)
    ]
    return pd.MultiIndex.from_arrays(arrays, names=["time", *levels.names])


def aggregate(
    foot: xr.DataArray, target: Geometry, time_bins: pd.IntervalIndex
) -> pd.DataFrame:
    """
    Sum a footprint onto the cells of a target, per time bin.

    The body of ``foot.stilt.aggregate``, which documents it. :func:`jacobian`
    does the same for many footprints at once.
    """
    edges = _bin_edges(time_bins)  # refuses bins the layer search cannot use
    y_dim, x_dim = horizontal_dims(foot)
    _require_geometry(target)
    if "time" not in foot.dims:
        raise ValueError(
            "The footprint has no time dimension, so its layers cannot be put "
            "in time bins. Aggregate the footprint before summing it over time."
        )
    _check_steps_hold_layers(time_bins, foot.stilt.config.tres_minutes, "time bins")
    columns = _naive_utc(time_bins.left)
    if foot.size == 0:
        return pd.DataFrame(0.0, index=target.index, columns=columns)
    x = np.asarray(foot[x_dim].values, dtype=float)
    y = np.asarray(foot[y_dim].values, dtype=float)
    weights = _target_weights(
        target, foot.stilt.grid, foot.stilt.geometry_hash, x, y, foot.stilt.name
    )

    # The footprint's non-zero cells, as one release's row of a Jacobian.
    data = foot.transpose("time", y_dim, x_dim).to_numpy()
    t, iy, ix = np.nonzero(data)
    layer_bin = _time_bin(_naive_utc_ns(foot["time"].values), *edges)
    summed = _row(
        weights,
        len(time_bins),
        layer_bin[t],
        iy.astype(np.int64) * len(x) + ix,
        data[t, iy, ix],
    )
    n_cells = len(target.index)
    by_bin = summed.toarray().reshape(len(columns), n_cells).T
    return pd.DataFrame(by_bin, index=target.index, columns=columns)
