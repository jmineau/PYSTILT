"""Tests for stilt.Grid's refusals: bounds, longitude wrap, cell counts, keys and crs."""

import pytest

from stilt import Grid

_BOX = {"ymin": 40.0, "ymax": 42.0, "xres": 1.0, "yres": 1.0}


def test_a_grid_across_the_dateline_is_written_either_way():
    """xmin=170 with xmax=-170 or 190 is the same 20 cells east of 170 (not a swapped pair)."""
    west_first = Grid(xmin=170.0, xmax=-170.0, **_BOX)
    past_180 = Grid(xmin=170.0, xmax=190.0, **_BOX)
    assert len(west_first.axes[0]) == 20
    assert west_first.axes[0].tolist() == past_180.axes[0].tolist()
    assert west_first.axes[0][0] == 170.5 and west_first.axes[0][-1] == 189.5


def test_a_grid_with_xmax_west_of_xmin_past_180_is_not_swapped():
    """270 east to 60 (written past 180, so a wrap, not swapped edges) is 150 cells."""
    assert len(Grid(xmin=270.0, xmax=60.0, **_BOX).axes[0]) == 150


def test_a_grid_refuses_xmax_west_of_xmin_in_one_hemisphere():
    """-110.5 to -113 would be a grid 357.5 degrees wide: the edges are swapped (refused)."""
    with pytest.raises(ValueError, match="357.5"):
        Grid(xmin=-110.5, xmax=-113.0, **_BOX)


@pytest.mark.parametrize(("xmin", "xmax"), [(180.0, 0.0), (0.0, -180.0)])
def test_a_grid_refuses_swapped_edges_exactly_half_the_globe_wide(xmin, xmax):
    """The Grid's own swapped-edge rule: a pair the Bounds check lets through (180 degrees is not over 180)."""
    with pytest.raises(ValueError, match="is west of xmin"):
        Grid(xmin=xmin, xmax=xmax, **_BOX)


def test_a_grid_spans_at_most_360_degrees():
    assert len(Grid(xmin=-180.0, xmax=180.0, **_BOX).axes[0]) == 360
    # just over a turn, and a turn the other way: each would hold a longitude twice
    for xmin, xmax in [(-180.0, 180.5), (-180.0, 185.0), (170.0, -190.0)]:
        with pytest.raises(ValueError, match="at most 360 degrees"):
            Grid(xmin=xmin, xmax=xmax, **_BOX)


def test_a_grid_refuses_equal_longitudes():
    with pytest.raises(ValueError, match="xmin and xmax to differ"):
        Grid(xmin=-100.0, xmax=-100.0, **_BOX)


@pytest.mark.parametrize(
    ("box", "axis"),
    [
        ({"xmin": -113.0, "xmax": -110.0, "xres": 5.0}, "x"),
        ({"xmin": -113.0, "xmax": -110.0, "ymax": 40.5}, "y"),
    ],
)
def test_a_grid_refuses_an_axis_with_no_whole_cell(box, axis):
    """A grid whose extent is under one cell on an axis is refused, naming the axis."""
    with pytest.raises(
        ValueError, match=f"at least one complete cell. The {axis} axis"
    ):
        Grid(**{**_BOX, **box})


def test_a_grid_may_have_a_billion_cells_and_no_more():
    """The limit is on the cell count: 40,000 by 25,000 is allowed; one more column is not."""
    box = {"ymin": 4e6, "ymax": 4.025e6, "xres": 1.0, "yres": 1.0, "crs": "EPSG:32612"}
    assert len(Grid(xmin=4e5, xmax=4.4e5, **box).axes[0]) == 40_000
    with pytest.raises(ValueError, match="more than the 1,000,000,000"):
        Grid(xmin=4e5, xmax=4e5 + 40_001, **box)


def test_a_grid_in_degrees_refuses_a_resolution_in_the_wrong_units():
    """The whole globe at 0.001 degrees is 64.8 billion cells (refused, in degrees)."""
    with pytest.raises(ValueError, match="more than the 1,000,000,000.*in degrees"):
        Grid(xmin=-180.0, xmax=180.0, ymin=-90.0, ymax=90.0, xres=0.001, yres=0.001)


def test_grid_reads_crs_only_and_points_stilt_r_users_to_it():
    box = {"xmin": -113, "xmax": -110, "ymin": 40, "ymax": 42, "xres": 1, "yres": 1}
    with pytest.raises(
        ValueError, match="'projection' is not a grid setting. Did you mean 'crs'"
    ):
        Grid(**box, projection="EPSG:4326")
    assert Grid(**box, crs="EPSG:4326").crs == "EPSG:4326"


def test_grid_refuses_an_unknown_key_in_the_config(tmp_path):
    import stilt

    met = {"directory": str(tmp_path), "file_format": "%Y%m%d", "file_tres": "6h"}
    stage = "stilt.footprint.FootprintStage"
    grid = {
        "xmin": -113,
        "xmax": -110,
        "ymin": 40,
        "ymax": 42,
        "xres": 1000,
        "yres": 1000,
    }
    with pytest.raises(ValueError, match="'csr' is not a grid setting"):
        stilt.ProjectConfig(
            mets={"a": met},
            models={"hysplit": {}},
            stages={
                "footprint": {"class": stage, "grid": {**grid, "csr": "EPSG:32612"}}
            },
            variants={"a": {}},
        )
    with pytest.raises(ValueError, match="'xresolution' is not a grid setting"):
        stilt.ProjectConfig(
            mets={"a": met},
            models={"hysplit": {}},
            stages={"footprint": {"class": stage}},
            variants={
                "a": {"stages": {"footprint": {"grid": {**grid, "xresolution": 3}}}}
            },
        )


def test_a_grid_refuses_a_crs_pyproj_cannot_read():
    """A misspelled crs fails when the grid is made, not when a footprint is (#439)."""
    with pytest.raises(ValueError, match="not a coordinate reference system"):
        Grid(xmin=4e5, xmax=5e5, ymin=4.4e6, ymax=4.5e6, xres=1e3, yres=1e3, crs="nope")
