"""Tests for the geometries footprints are summed onto: Mesh, Zones, and the overlap weights."""

import sys
import warnings

import numpy as np
import pytest
import shapely

from stilt import Grid, Mesh, Zones
from stilt.footprint.grid import _same_crs
from stilt.footprint.targets import (
    _mesh_weights,
    _mesh_weights_exactextract,
    check_resolution,
    overlap_weights,
)

# ---------------------------------------------------------------------------
# Grid as a geometry
# ---------------------------------------------------------------------------


def _raster(n: int, res: float):
    centers = (np.arange(n) + 0.5) * res
    return centers, centers, res, res


def test_mesh_to_grid_derives_resolution_and_snapped_bounds():
    # Smallest cell 0.0095 wide / 4 = 0.002375 -> rounded down to 0.002
    mesh = Mesh.from_windows([(-111.9, 40.7), (-112.05, 40.6)], (0.0095, 0.03))
    grid = mesh.to_grid()
    assert grid.xres == grid.yres == 0.002
    assert grid.crs == "+proj=longlat"
    xmin, ymin, xmax, ymax = mesh.bounds
    assert grid.xmin <= xmin and grid.xmax >= xmax
    assert grid.ymin <= ymin and grid.ymax >= ymax
    # snapped to whole cells
    assert grid.xmin == pytest.approx(round(grid.xmin / 0.002) * 0.002)
    # and the derived raster resolves the smallest cell by >= 4 cells
    assert mesh.min_cell_width / grid.xres >= 4


def test_mesh_to_grid_cells_per_target_knob():
    mesh = Mesh.from_windows([(0.5, 0.5)], 0.1)
    assert mesh.to_grid(cells_per_target=10).xres == pytest.approx(0.01)
    assert mesh.to_grid(cells_per_target=2).xres == pytest.approx(0.05)


def test_mesh_to_grid_warns_when_huge():
    mesh = Mesh.from_windows([(0.0, 0.0), (1.0, 1.0)], 0.001)
    with pytest.warns(UserWarning, match="cells"):
        mesh.to_grid(max_cells=1000)


def test_mesh_to_grid_in_another_crs():
    pytest.importorskip("pyproj")
    mesh = Mesh.from_windows([(-111.9, 40.7)], 0.05)  # about 4 km across
    grid = mesh.to_grid(crs="EPSG:32612")
    assert grid.crs == "EPSG:32612"
    assert grid.xres == grid.yres == pytest.approx(1000.0)  # 4.3 km / 4, rounded down
    assert grid.xmin < 423966 < grid.xmax and grid.ymin < 4505845 < grid.ymax


def test_mesh_from_windows_ids_index_bounds():
    mesh = Mesh.from_windows(
        [(-111.97, 40.515), (-112.015, 40.779)], 0.01, ids=["landfill", "wwtp"]
    )
    assert len(mesh) == 2
    assert mesh.index.tolist() == ["landfill", "wwtp"]
    assert mesh.index.name == "cell"
    assert mesh.is_longlat
    xmin, ymin, xmax, ymax = mesh.bounds
    assert xmin == pytest.approx(-112.02) and ymax == pytest.approx(40.784)
    assert mesh.min_cell_width == pytest.approx(0.01)
    assert len(mesh.hash) == 10


def test_mesh_from_windows_labels_sources_tens_of_meters_apart_differently():
    """Two sources 30 m apart get their own labels, as two cells of a fine grid do (#611)."""
    mesh = Mesh.from_windows([(-111.85012, 40.76121), (-111.85049, 40.76124)], 0.001)
    assert mesh.index.tolist() == ["-111.85012,40.76121", "-111.85049,40.76124"]


def test_mesh_default_ids_and_hash_changes_with_geometry():
    a = Mesh.from_windows([(1.0, 2.0)], 1.0)
    b = Mesh.from_windows([(1.0, 2.5)], 1.0)
    assert a.ids == ("1,2",)
    assert a.hash != b.hash


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(ids=(), geometries=(), crs="+proj=longlat"), "at least one"),
        (dict(ids=("a", "b"), geometries=(shapely.box(0, 0, 1, 1),)), "same length"),
        (
            dict(ids=("a", "a"), geometries=(shapely.box(0, 0, 1, 1),) * 2),
            "unique",
        ),
        (dict(ids=("a",), geometries=(shapely.Point(0, 0),)), "Polygon"),
    ],
)
def test_mesh_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        Mesh(**kwargs)


def test_mesh_from_geodataframe_uses_column_and_crs():
    gpd = pytest.importorskip("geopandas")
    gdf = gpd.GeoDataFrame(
        {"name": ["a", "b"]},
        geometry=[shapely.box(0, 0, 1, 1), shapely.box(1, 0, 2, 1)],
        crs="EPSG:4326",
    )
    mesh = Mesh.from_geodataframe(gdf, ids="name")
    assert mesh.ids == ("a", "b")
    assert mesh.is_longlat
    assert _same_crs(mesh.crs, "+proj=longlat")


def test_mesh_from_grid_matches_grid_index_order():
    grid = Grid(xmin=0.0, xmax=0.2, ymin=0.0, ymax=0.3, xres=0.1, yres=0.1)
    mesh = Mesh.from_grid(grid)
    assert len(mesh) == 6
    cx, cy = grid.cells
    centroids = shapely.centroid(np.asarray(mesh.geometries, dtype=object))
    np.testing.assert_allclose(shapely.get_x(centroids), cx)
    np.testing.assert_allclose(shapely.get_y(centroids), cy)


def test_mesh_from_grid_labels_ordinary_grid_by_center():
    grid = Grid(xmin=-112.0, xmax=-111.8, ymin=40.0, ymax=40.2, xres=0.1, yres=0.1)
    assert Mesh.from_grid(grid).ids[:2] == ("-111.95,40.05", "-111.95,40.15")


@pytest.mark.parametrize(
    "grid",
    [
        Grid(
            xmin=-111.9, xmax=-111.89, ymin=40.7, ymax=40.71, xres=0.0002, yres=0.0002
        ),
        Grid(
            xmin=415500,
            xmax=416350,
            ymin=4505900,
            ymax=4506450,
            xres=5,
            yres=5,
            crs="EPSG:32612",
        ),  # fmt: skip
    ],
    ids=["0.0002 degrees", "5 m in UTM"],
)
def test_mesh_from_grid_labels_a_fine_grid(grid):
    pytest.importorskip("pyproj")
    mesh = Mesh.from_grid(grid)
    assert len(mesh) == len(grid.cells[0]) > 1
    assert len(set(mesh.ids)) == len(mesh)


def test_mesh_to_crs_roundtrip():
    pytest.importorskip("pyproj")
    mesh = Mesh.from_windows([(-111.9, 40.7)], 0.01)
    utm = mesh.to_crs("EPSG:32612")
    assert not utm.is_longlat
    back = utm.to_crs("EPSG:4326")
    np.testing.assert_allclose(back.bounds, mesh.bounds, atol=1e-6)


def test_mesh_from_h3_requires_h3():
    h3 = pytest.importorskip("h3")
    mesh = Mesh.from_h3(7, (-112.1, 40.5, -111.8, 40.8))
    assert len(mesh) > 10
    assert all(h3.is_valid_cell(c) for c in mesh.ids)
    assert mesh.is_longlat


@pytest.mark.parametrize(
    ("module", "build"),
    [
        ("geopandas", lambda: Mesh.from_file("zones.shp")),
        ("h3", lambda: Mesh.from_h3(7, (-112.1, 40.5, -111.8, 40.8))),
    ],
)
def test_mesh_without_its_package_names_the_geometry_extra(monkeypatch, module, build):
    monkeypatch.setitem(sys.modules, module, None)
    with pytest.raises(ImportError, match=r'pip install "pystilt\[geometry\]"'):
        build()


def test_zones_index_and_membership():
    grid = Grid(xmin=0.0, xmax=0.2, ymin=0.0, ymax=0.2, xres=0.1, yres=0.1)
    part = Zones.from_labels(grid, ["A", "A", "B", "A"])
    assert part.index.tolist() == ["A", "B"]
    m = part.membership.toarray()
    np.testing.assert_array_equal(m, [[1, 1, 0, 1], [0, 0, 1, 0]])
    assert part.is_longlat


def test_zones_reject_wrong_label_count():
    grid = Grid(xmin=0.0, xmax=0.2, ymin=0.0, ymax=0.2, xres=0.1, yres=0.1)
    with pytest.raises(ValueError, match="one entry per base cell"):
        Zones.from_labels(grid, ["A"])


def test_zones_to_grid_over_a_grid_is_that_grid():
    # Zones over a grid used to derive a new grid from their bounds, which
    # crashed for a grid itself and gave a box near the equator for a
    # projected grid (its longitude/latitude bounds read as metres).
    lonlat = Grid(
        xmin=-112.05, xmax=-111.55, ymin=40.35, ymax=40.85, xres=0.1, yres=0.1
    )
    utm = Grid(
        xmin=410000.0,
        xmax=454000.0,
        ymin=4466000.0,
        ymax=4523000.0,
        xres=1000.0,
        yres=1000.0,
        crs="EPSG:32612",
    )
    for grid in (lonlat, utm):
        zones = Zones.from_labels(grid, ["a"] * len(grid.index))
        assert zones.to_grid() == grid
        assert zones.to_grid(crs=grid.crs) == grid


def test_zones_to_grid_over_a_grid_in_another_crs():
    pytest.importorskip("pyproj")
    utm = Grid(
        xmin=410000.0,
        xmax=454000.0,
        ymin=4466000.0,
        ymax=4523000.0,
        xres=1000.0,
        yres=1000.0,
        crs="EPSG:32612",
    )
    zones = Zones.from_labels(utm, ["a"] * len(utm.index))
    grid = zones.to_grid(crs="+proj=longlat")
    assert grid.is_longlat
    assert -112.2 < grid.xmin < -112.0 and -111.6 < grid.xmax < -111.4
    assert 40.2 < grid.ymin < 40.4 and 40.8 < grid.ymax < 41.0


def test_zones_to_grid_over_a_mesh_is_the_mesh_grid():
    mesh = Mesh.from_windows([(0.5, 0.5), (1.5, 0.5)], 0.1)
    zones = Zones.from_labels(mesh, ["z", "z"])
    assert zones.to_grid(cells_per_target=2) == mesh.to_grid(cells_per_target=2)


def test_check_resolution_is_quiet_for_zones_of_the_raster_cells():
    # The overlap is exact, so there is nothing to warn about. It used to
    # warn because zones were not recognised as cells of a grid.
    grid = Grid(xmin=0.0, xmax=0.2, ymin=0.0, ymax=0.2, xres=0.1, yres=0.1)
    zones = Zones.from_labels(grid, ["A", "A", "B", "A"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_resolution(grid, 0.1, 0.1, grid.crs)
        check_resolution(zones, 0.1, 0.1, grid.crs)


def test_check_resolution_warns_for_zones_of_a_small_mesh():
    mesh = Mesh.from_windows([(0.5, 0.5), (1.5, 0.5)], 0.1)
    zones = Zones.from_labels(mesh, ["z", "z"])
    for target in (mesh, zones):
        with pytest.warns(UserWarning, match="under-resolved"):
            check_resolution(target, 0.1, 0.1, "+proj=longlat")


def test_grid_weights_block_sum_partition_of_unity():
    x, y, xres, yres = _raster(6, 0.01)
    coarse = Grid(xmin=0.0, xmax=0.06, ymin=0.0, ymax=0.06, xres=0.03, yres=0.03)
    w = overlap_weights(coarse, x, y, xres, yres, "+proj=longlat")
    assert w.shape == (4, 36)
    # every native cell fully inside exactly one coarse cell
    np.testing.assert_allclose(np.asarray(w.sum(axis=0)).ravel(), 1.0)
    np.testing.assert_allclose(np.asarray(w.sum(axis=1)).ravel(), 9.0)


def test_grid_weights_row_order_matches_grid_index():
    x, y, xres, yres = _raster(4, 0.5)  # native 4x4 of 0.5 over [0, 2]
    coarse = Grid(xmin=0.0, xmax=2.0, ymin=0.0, ymax=2.0, xres=1.0, yres=1.0)
    w = overlap_weights(coarse, x, y, xres, yres, "+proj=longlat").toarray()
    cx, cy = coarse.cells
    # native flatten is y-outer/x-inner: idx = iy*4 + ix
    for row, (tx, ty) in enumerate(zip(cx, cy, strict=True)):
        ix = np.where(np.abs(x - tx) < 0.5)[0]
        iy = np.where(np.abs(y - ty) < 0.5)[0]
        expected = np.zeros(16)
        for j in iy:
            for i in ix:
                expected[j * 4 + i] = 1.0
        np.testing.assert_allclose(w[row], expected)


def test_mesh_weights_equal_grid_weights_for_same_boxes():
    x, y, xres, yres = _raster(6, 0.01)
    coarse = Grid(xmin=0.0, xmax=0.06, ymin=0.0, ymax=0.06, xres=0.03, yres=0.03)
    w_grid = overlap_weights(coarse, x, y, xres, yres, "+proj=longlat").toarray()
    w_mesh = overlap_weights(
        Mesh.from_grid(coarse), x, y, xres, yres, "+proj=longlat"
    ).toarray()
    np.testing.assert_allclose(w_mesh, w_grid, atol=1e-12)


def test_mesh_weights_triangle_area_fractions():
    x, y, xres, yres = _raster(2, 1.0)  # 2x2 unit cells over [0, 2]
    tri = Mesh(ids=("t",), geometries=(shapely.Polygon([(0, 0), (2, 0), (0, 2)]),))
    w = overlap_weights(tri, x, y, xres, yres, "+proj=longlat").toarray()
    # cells: (0,0) full, (1,0) half, (0,1) half, (1,1) none; flatten iy*2+ix
    np.testing.assert_allclose(w[0], [1.0, 0.5, 0.5, 0.0])


def test_zones_weights_merge_rows():
    x, y, xres, yres = _raster(6, 0.01)
    coarse = Grid(xmin=0.0, xmax=0.06, ymin=0.0, ymax=0.06, xres=0.03, yres=0.03)
    part = Zones.from_labels(coarse, ["west", "west", "east", "east"])
    w = overlap_weights(part, x, y, xres, yres, "+proj=longlat")
    assert w.shape == (2, 36)
    np.testing.assert_allclose(np.asarray(w.sum(axis=1)).ravel(), [18.0, 18.0])


def test_overlap_weights_are_cached():
    x, y, xres, yres = _raster(3, 1.0)
    mesh = Mesh.from_windows([(1.5, 1.5)], 1.0)
    a = overlap_weights(mesh, x, y, xres, yres, "+proj=longlat")
    b = overlap_weights(mesh, x, y, xres, yres, "+proj=longlat")
    assert a is b


def test_overlap_weights_reproject_mesh_to_raster_crs():
    pytest.importorskip("pyproj")
    # 1 km UTM raster; a lon/lat window 0.01 deg wide (~840 m x 1110 m at 40.7N)
    from pyproj import Transformer

    tr = Transformer.from_crs("EPSG:4326", "EPSG:32612", always_xy=True)
    cx, cy = tr.transform(-111.9, 40.7)
    x = cx + (np.arange(-3, 4)) * 1000.0
    y = cy + (np.arange(-3, 4)) * 1000.0
    mesh = Mesh.from_windows([(-111.9, 40.7)], 0.01)
    w = overlap_weights(mesh, x, y, 1000.0, 1000.0, "EPSG:32612")
    total_frac = w.sum()  # native-cell fractions -> window area in km^2
    assert 0.7 < total_frac < 1.1


def test_zones_over_mesh_merge_polygon_rows():
    x, y, xres, yres = _raster(4, 1.0)  # 4x4 unit cells over [0, 4]
    mesh = Mesh(
        ids=("a", "b", "c"),
        geometries=(
            shapely.box(0, 0, 2, 4),
            shapely.box(2, 0, 4, 2),
            shapely.box(2, 2, 4, 4),
        ),
    )
    zones = Zones.from_labels(mesh, ["west", "east", "east"])
    assert zones.index.tolist() == ["west", "east"]
    assert zones.crs == mesh.crs
    w = overlap_weights(zones, x, y, xres, yres, "+proj=longlat")
    np.testing.assert_allclose(np.asarray(w.sum(axis=1)).ravel(), [8.0, 8.0])
    np.testing.assert_allclose(np.asarray(w.sum(axis=0)).ravel(), 1.0)


def test_mesh_to_grid_projected_mesh_gets_bounds_in_its_crs():
    mesh = Mesh.from_windows([(424000.0, 4506000.0)], 2500.0, crs="EPSG:32612")
    grid = mesh.to_grid()
    assert grid.crs == "EPSG:32612"
    assert grid.xres == grid.yres == pytest.approx(600.0)  # 2500/4 = 625 -> 600
    # The window, 422750 to 425250 and 4504750 to 4507250, rounded out to 600 m.
    assert (grid.xmin, grid.xmax) == (422400.0, 425400.0)
    assert (grid.ymin, grid.ymax) == (4504200.0, 4507800.0)
    assert [len(a) for a in grid.axes] == [5, 6]


def _boxes(xs, ys):
    """Rectangles between consecutive ``xs`` and ``ys``."""
    return [
        shapely.box(xs[i], ys[j], xs[i + 1], ys[j + 1])
        for i in range(len(xs) - 1)
        for j in range(len(ys) - 1)
    ]


@pytest.mark.parametrize(
    ("crs", "xs", "ys"),
    [
        # The contiguous US in Lambert conformal: the grid used to miss a
        # fifth of the two southern cells (#503).
        (
            "+proj=lcc +lat_1=38.5 +lat_2=38.5 +lat_0=38.5 +lon_0=-97.5 "
            "+R=6371229 +units=m",
            [-2400e3, 0, 2400e3],
            [-1500e3, 0, 1500e3],
        ),
        # Around the North Pole, centered and not.
        (
            "+proj=stere +lat_0=90 +lat_ts=70 +lon_0=-45",
            [-2000e3, 0, 2000e3],
            [-2000e3, 0, 2000e3],
        ),
        (
            "+proj=stere +lat_0=90 +lat_ts=70 +lon_0=-45",
            [-500e3, 1000e3, 2500e3],
            [-3000e3, -1000e3, 200e3],
        ),
        # Antarctica
        ("EPSG:3031", [-3000e3, 0, 3000e3], [-3000e3, 0, 3000e3]),
        # Across 180 degrees
        (
            "+proj=lcc +lat_1=50 +lat_2=60 +lat_0=55 +lon_0=180 +units=m",
            [-500e3, 0, 500e3],
            [-500e3, 0, 500e3],
        ),
        # UTM, around Salt Lake City
        ("EPSG:32612", [400e3, 420e3, 440e3], [4480e3, 4500e3, 4520e3]),
    ],
)
def test_mesh_to_grid_covers_a_projected_mesh(crs, xs, ys):
    """A projected mesh's grid is its envelope, and every cell is on it (#503, #543)."""
    pytest.importorskip("pyproj")
    cells = _boxes(xs, ys)
    mesh = Mesh(
        ids=tuple(str(i) for i in range(len(cells))), geometries=tuple(cells), crs=crs
    )
    grid = mesh.to_grid(cells_per_target=100)
    # Exactly the mesh's envelope: its edges here are whole cells.
    assert (grid.xmin, grid.xmax, grid.ymin, grid.ymax) == (
        xs[0],
        xs[-1],
        ys[0],
        ys[-1],
    )
    x, y = grid.axes
    assert len(x) * grid.xres == xs[-1] - xs[0] and len(y) * grid.yres == ys[-1] - ys[0]
    w = overlap_weights(mesh, x, y, grid.xres, grid.yres, grid.crs)
    on_grid = np.asarray(w.sum(axis=1)).ravel() * grid.xres * grid.yres
    np.testing.assert_allclose(on_grid, [c.area for c in cells], rtol=1e-8)


def test_mesh_from_file_reads_geojson(tmp_path):
    gpd = pytest.importorskip("geopandas")
    gdf = gpd.GeoDataFrame(
        {"NAME": ["one", "two"]},
        geometry=[shapely.box(0, 0, 1, 1), shapely.box(1, 0, 2, 1)],
        crs="EPSG:4326",
    )
    path = tmp_path / "cells.geojson"
    gdf.to_file(path, driver="GeoJSON")
    mesh = Mesh.from_file(path, ids="NAME")
    assert mesh.ids == ("one", "two")
    assert mesh.is_longlat
    assert mesh.bounds == pytest.approx((0.0, 0.0, 2.0, 1.0))


def test_exactextract_backend_matches_shapely_on_triangle():
    pytest.importorskip("exactextract")
    x, y, xres, yres = _raster(2, 1.0)
    tri = Mesh(ids=("t",), geometries=(shapely.Polygon([(0, 0), (2, 0), (0, 2)]),))
    w = _mesh_weights_exactextract(tri, x, y, xres, yres)
    np.testing.assert_allclose(w.toarray()[0], [1.0, 0.5, 0.5, 0.0])


def test_exactextract_backend_matches_shapely_on_random_polygons():
    pytest.importorskip("exactextract")
    rng = np.random.default_rng(1)
    x = np.round((np.arange(30) + 0.5) * 0.1, 10)
    y = np.round((np.arange(20) + 0.5) * 0.1, 10)
    polys = [
        shapely.Point(rng.uniform(0, 3), rng.uniform(0, 2)).buffer(
            rng.uniform(0.05, 0.5)
        )
        for _ in range(12)
    ]
    mesh = Mesh(ids=tuple(str(i) for i in range(12)), geometries=tuple(polys))
    a = _mesh_weights(mesh, x, y, 0.1, 0.1)
    b = _mesh_weights_exactextract(mesh, x, y, 0.1, 0.1)
    assert a.shape == b.shape
    np.testing.assert_allclose(a.toarray(), b.toarray(), atol=1e-9)


@pytest.mark.parametrize(
    "raster",
    [(170.0, 190.0), (170.0, -170.0), (-190.0, -170.0), (-10.0, 190.0)],
)
def test_overlap_weights_count_longitudes_modulo_360(raster):
    """A raster across 180 degrees overlaps a target on its cells however either is written."""
    grid = Grid(xmin=raster[0], xmax=raster[1], ymin=0.0, ymax=2.0, xres=0.5, yres=0.5)
    x, y = grid.axes
    kw = {"ymin": 0.0, "ymax": 2.0, "xres": 2.0, "yres": 2.0}
    meshes = {
        "written west of 180": Mesh(
            ids=("a",), geometries=(shapely.box(-178.0, 0.0, -176.0, 2.0),)
        ),
        "written past 180": Mesh(
            ids=("a",), geometries=(shapely.box(182.0, 0.0, 184.0, 2.0),)
        ),
    }
    for mesh in meshes.values():
        w = overlap_weights(mesh, x, y, 0.5, 0.5, "+proj=longlat").toarray()
        # All 16 raster cells of the 2-degree box, each whole.
        np.testing.assert_allclose(w.sum(), 16.0)
    for west, east in [(-178.0, -176.0), (182.0, 184.0)]:
        target = Grid(xmin=west, xmax=east, **kw)
        w = overlap_weights(target, x, y, 0.5, 0.5, "+proj=longlat").toarray()
        np.testing.assert_allclose(w.sum(), 16.0)


def test_overlap_weights_on_a_global_raster_count_each_cell_once():
    """A global raster and a global target, written from different meridians, overlap once per cell."""
    grid = Grid(xmin=0.0, xmax=360.0, ymin=0.0, ymax=2.0, xres=2.0, yres=2.0)
    target = Grid(xmin=-180.0, xmax=180.0, ymin=0.0, ymax=2.0, xres=2.0, yres=2.0)
    x, y = grid.axes
    w = overlap_weights(target, x, y, 2.0, 2.0, "+proj=longlat").toarray()
    np.testing.assert_allclose(w.sum(axis=0), 1.0)
    np.testing.assert_allclose(w.sum(axis=1), 1.0)
