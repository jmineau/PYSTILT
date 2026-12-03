"""Tests for stilt.footprint.jacobian: the Jacobian of stored footprints."""

import datetime as dt
import sys

import numpy as np
import pandas as pd
import pytest
from runtraj.output import Output
from scipy import sparse

from stilt.footprint import Jacobian, jacobian
from stilt.footprint.grid import Grid
from stilt.footprint.stage import store_empty_footprint, store_footprint
from stilt.footprint.targets import Mesh

from ..fixtures.output import (
    FEET,
    GRID,
    QUARTERS,
    fake_footprint,
    release_at,
    six_hour_bins,
)


@pytest.fixture
def written_footprints(tmp_path):
    out = Output(tmp_path / "output")
    feet_by_id = {}
    for k, hour in enumerate([6, 12, 18]):
        release = release_at(hour=hour)
        foot = fake_footprint(release, hours=(-3, -2, -1, 0), seed=10 + k)
        store_footprint(out, FEET, foot)
        feet_by_id[str(release.id)] = foot
    empty = release_at(hour=23)
    store_empty_footprint(out, FEET, empty)
    return out, feet_by_id, str(empty.id)


@pytest.mark.parametrize(
    "target",
    [
        Grid(xmin=-112.0, xmax=-111.5, ymin=40.5, ymax=41.0, xres=0.25, yres=0.25),
        Mesh.from_windows([(-111.85, 40.75), (-111.65, 40.9)], (0.3, 0.3)),
    ],
    ids=["coarser-grid", "mesh"],
)
def test_jacobian_matches_footprint_aggregate(written_footprints, target):
    out, feet_by_id, empty_id = written_footprints
    bins = six_hour_bins()
    table = out.table("footprint", FEET)
    H = jacobian(
        table, FEET.stages.get("footprint"), target, bins, [*feet_by_id, empty_id]
    )

    assert list(H.releases) == list(feet_by_id)
    assert H.empty == [empty_id]
    assert H.missing == []
    assert H.data.shape == (3, len(bins) * len(target.index))
    # The target's own levels: lon, lat for a grid; cell for a mesh.
    assert H.columns.names == ["time", *target.index.names]

    frame = H.to_frame()
    for rid, foot in feet_by_id.items():
        expected = foot.stilt.aggregate(target, bins)  # (cells × bins)
        got = frame.loc[rid].to_numpy().reshape(len(bins), len(target.index)).T
        np.testing.assert_allclose(got, expected.to_numpy(), rtol=1e-6, atol=1e-12)


#: FEET with 15-minute footprint layers.
def test_jacobian_of_fifteen_minute_layers_matches_footprint_aggregate(tmp_path):
    """Each stored layer goes to the bin its 15-minute start falls in, not the hour's."""
    out = Output(tmp_path / "output")
    release = release_at(hour=12)
    foot = fake_footprint(release, hours=(-5, -4, -3, -2, -1), tres="15min")
    store_footprint(out, QUARTERS, foot)
    edges = pd.date_range("2024-07-15 10:30", "2024-07-15 12:00", freq="30min")
    bins = pd.IntervalIndex.from_breaks(edges, closed="left")
    target = Grid(xmin=-112.0, xmax=-111.5, ymin=40.5, ymax=41.0, xres=0.25, yres=0.25)

    H = jacobian(
        out.table("footprint", QUARTERS),
        QUARTERS.stages.get("footprint"),
        target,
        bins,
        [str(release.id)],
    )

    expected = foot.stilt.aggregate(target, bins)
    # The layer at 10:45 is in the first bin, so not every bin is empty.
    assert (expected.to_numpy().sum(axis=0) > 0).all()
    got = H.to_frame().iloc[0].to_numpy().reshape(len(bins), len(target.index)).T
    np.testing.assert_allclose(got, expected.to_numpy(), rtol=1e-6, atol=1e-12)


def test_jacobian_sparse_row_matches_dense(written_footprints, monkeypatch):
    """A row too long to sum densely is summed sparsely, to the same matrix."""
    import stilt.footprint.aggregation as aggregation

    out, feet_by_id, empty_id = written_footprints
    target = Mesh.from_windows([(-111.85, 40.75), (-111.65, 40.9)], (0.3, 0.3))
    table = out.table("footprint", FEET)
    dense = jacobian(
        table,
        FEET.stages.get("footprint"),
        target,
        six_hour_bins(),
        [*feet_by_id, empty_id],
    )
    monkeypatch.setattr(aggregation, "_DENSE_ROW_MAX", 0)
    sparse = jacobian(
        table,
        FEET.stages.get("footprint"),
        target,
        six_hour_bins(),
        [*feet_by_id, empty_id],
    )

    assert list(sparse.releases) == list(dense.releases)
    assert sparse.empty == dense.empty == [empty_id]
    np.testing.assert_allclose(
        sparse.data.toarray(), dense.data.toarray(), rtol=1e-12, atol=0
    )


def test_jacobian_takes_a_plain_release_column(written_footprints):
    """The release column may be strings rather than dictionary-encoded."""
    import pyarrow as pa

    out, feet_by_id, _ = written_footprints
    table = out.table("footprint", FEET)
    plain = table.set_column(
        table.schema.get_field_index("release"),
        "release",
        table.column("release").cast(pa.string()),
    )
    ids = list(feet_by_id)
    H = jacobian(table, FEET.stages.get("footprint"), GRID, six_hour_bins(), ids)
    H_plain = jacobian(plain, FEET.stages.get("footprint"), GRID, six_hour_bins(), ids)
    assert list(H_plain.releases) == ids
    np.testing.assert_array_equal(H_plain.data.toarray(), H.data.toarray())


def test_read_returns_one_releases_stored_columns(written_footprints):
    out, feet_by_id, empty_id = written_footprints
    one = next(iter(feet_by_id))
    table = out.read("footprint", FEET, one)
    assert table.column_names == ["release", "layer", "y", "x", "foot"]
    assert set(table.column("release").to_pylist()) == {one}
    many = out.table("footprint", FEET, [one])
    assert table.num_rows == many.num_rows == np.count_nonzero(feet_by_id[one].values)
    cells = out.read("footprint", FEET, one, columns=["layer", "foot"])
    assert cells.column_names == ["layer", "foot"]
    assert out.read("footprint", FEET, empty_id).num_rows == 0
    with pytest.raises(FileNotFoundError):
        out.read("footprint", FEET, "202407150000_-111.9_40.8_5")


def test_table_reads_the_date_folder_as_a_date32_column(written_footprints):
    import pyarrow as pa

    out, feet_by_id, empty_id = written_footprints
    table = out.table("footprint", FEET)
    assert table.schema.field("date").type == pa.date32()
    assert set(table.column("date").to_pylist()) == {dt.date(2024, 7, 15)}
    assert set(table.column("release").to_pylist()) == set(feet_by_id)
    assert out.table("footprint", FEET, []).num_rows == 0
    assert out.table("footprint", FEET, []).schema.field("date").type == pa.date32()
    one = next(iter(feet_by_id))
    assert set(out.table("footprint", FEET, [one]).column("release").to_pylist()) == {
        one
    }


def test_jacobian_rows_are_the_requested_releases(written_footprints):
    """Cells of releases in the table that were not asked for are left out."""
    out, feet_by_id, empty_id = written_footprints
    ids = list(feet_by_id)
    target = Grid(xmin=-112.0, xmax=-111.5, ymin=40.5, ymax=41.0, xres=0.25, yres=0.25)
    table = out.table("footprint", FEET)
    H = jacobian(
        table, FEET.stages.get("footprint"), target, six_hour_bins(), [ids[1], empty_id]
    )
    alone = jacobian(
        out.table("footprint", FEET, [ids[1]]),
        FEET.stages.get("footprint"),
        target,
        six_hour_bins(),
        [ids[1]],
    )
    assert list(H.releases) == [ids[1]]
    assert H.empty == [empty_id]
    assert H.missing == []
    np.testing.assert_array_equal(H.data.toarray(), alone.data.toarray())


@pytest.mark.parametrize("closed", ["right", "both", "neither"])
def test_jacobian_rejects_bins_not_closed_on_the_left(written_footprints, closed):
    """A right-closed bin would put footprint hours in the wrong bin without a word."""
    out, _, _ = written_footprints
    left = six_hour_bins()
    bins = pd.IntervalIndex.from_arrays(left.left, left.right, closed=closed)
    with pytest.raises(ValueError, match="closed on the left"):
        jacobian(
            out.table("footprint", FEET), FEET.stages.get("footprint"), GRID, bins, []
        )


def test_jacobian_with_no_footprints_is_empty(tmp_path):
    table = Output(tmp_path / "output").table("footprint", FEET)
    H = jacobian(table, FEET.stages.get("footprint"), GRID, six_hour_bins(), [])
    assert H.data.shape == (0, len(six_hour_bins()) * len(GRID.index))
    assert list(H.releases) == []


def test_jacobian_to_xarray_holds_the_matrix(written_footprints, monkeypatch):
    out, feet_by_id, empty_id = written_footprints
    target = Mesh.from_windows([(-111.85, 40.75), (-111.65, 40.9)], (0.3, 0.3))
    bins = six_hour_bins()
    H = jacobian(
        out.table("footprint", FEET),
        FEET.stages.get("footprint"),
        target,
        bins,
        [*feet_by_id, empty_id],
        missing=["not-run"],
    )

    dense = H.to_xarray(dense=True)
    assert dense.dims == ("release", "time", "cell")
    assert list(dense.release.values) == list(H.releases)
    assert list(dense.cell.values) == list(target.index)
    np.testing.assert_array_equal(dense.time.values, bins.left.values)
    np.testing.assert_array_equal(
        dense.values.reshape(len(H.releases), -1), H.to_frame().to_numpy()
    )
    assert dense.attrs["empty"] == [empty_id]
    assert dense.attrs["missing"] == ["not-run"]

    with monkeypatch.context() as m:
        m.setitem(sys.modules, "sparse", None)
        with pytest.raises(ImportError, match=r'pip install "pystilt\[sparse\]"'):
            H.to_xarray()

    pytest.importorskip("sparse")
    lazy = H.to_xarray()
    assert lazy.data.fill_value == 0
    np.testing.assert_array_equal(lazy.data.todense(), dense.values)


def test_a_grid_jacobian_names_its_cell_levels(written_footprints):
    out, feet_by_id, _ = written_footprints
    target = Grid(xmin=-112.0, xmax=-111.5, ymin=40.5, ymax=41.0, xres=0.25, yres=0.25)
    bins = six_hour_bins()
    H = jacobian(
        out.table("footprint", FEET),
        FEET.stages.get("footprint"),
        target,
        bins,
        list(feet_by_id),
    )

    assert H.columns.names == ["time", "lon", "lat"]
    assert list(H.columns[: len(target.index)].droplevel("time")) == list(target.index)
    dense = H.to_xarray(dense=True)
    assert list(dense.cell.values) == list(target.index)
    grid = dense.unstack("cell")
    assert grid.dims == ("release", "time", "lon", "lat")
    np.testing.assert_allclose(float(grid.sum()), H.data.sum())

    sparse_frame = H.to_frame(sparse=True)
    assert isinstance(sparse_frame.dtypes.iloc[0], pd.SparseDtype)
    np.testing.assert_array_equal(
        sparse_frame.sparse.to_dense().to_numpy(), H.to_frame().to_numpy()
    )


def test_a_sparse_jacobian_frame_keeps_the_stored_cells_and_fills_zero():
    # An empty column, a stored zero and a full column; a cell not stored is 0.
    data = sparse.csr_matrix(np.array([[0.0, 2.0, 0.0, 1.0], [0.0, 0.0, 0.0, 3.0]]))
    data.data[0] = 0.0
    columns = pd.MultiIndex.from_product([[0], [1, 2, 3, 4]], names=["time", "cell"])
    H = Jacobian(data, pd.Index(["a", "b"]), columns, empty=[], missing=[])

    frame = H.to_frame(sparse=True)

    assert list(frame.columns) == list(columns)
    assert list(frame.index) == ["a", "b"]
    arrays = [frame.iloc[:, j].array for j in range(frame.shape[1])]
    assert [a.fill_value for a in arrays] == [0.0] * 4
    assert [a.sp_index.to_int_index().indices.tolist() for a in arrays] == [
        [],
        [0],
        [],
        [0, 1],
    ]
    assert [a.sp_values.tolist() for a in arrays] == [[], [0.0], [], [1.0, 3.0]]
    np.testing.assert_array_equal(frame.sparse.to_dense().to_numpy(), H.data.toarray())
