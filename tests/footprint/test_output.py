"""Tests for footprints in an output directory: folders, files, completion."""

import numpy as np
import pytest
import xarray as xr
import yaml
from runtraj.identity import settings_hash, stage_hash
from runtraj.output import Output, completed
from runtraj.particles import read_particles

from stilt.footprint import open_footprints, read_footprint
from stilt.footprint.config import FootprintConfig, footprint_settings
from stilt.footprint.stage import store_empty_footprint, store_footprint

from ..conftest import STAND_IN_VERSION
from ..fixtures.output import (
    FEET,
    GRID,
    VARIANT,
    as_written_before_the_rename,
    fake_footprint,
    fake_particles,
    output_variant,
    release_at,
    write_one,
)

# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------


def test_footprint_files_record_the_geometry_hash(tmp_path):
    """A footprint read back from its folder knows the geometry its grid was derived for."""
    from stilt.footprint import read_footprint

    out = Output(tmp_path / "output")
    spec = {"kind": "windows", "coords": [(-111.85, 40.77)], "size": 0.2}
    config = FootprintConfig(grid=GRID, geometry=spec)
    variant = output_variant(
        footprint=config.model_copy(update={"geometry_hash": "deadbeef00"})
    )
    release = release_at()
    path = store_footprint(out, variant, fake_footprint(release))
    store_empty_footprint(out, variant, release_at(hour=13))
    assert read_footprint(path).stilt.geometry_hash == "deadbeef00"
    folder = out.folder("footprint", variant)
    record = yaml.safe_load((folder / "_settings.yaml").read_text())
    assert record["settings"]["geometry_hash"] == "deadbeef00"
    # The same footprint config without the geometry hash is another folder.
    assert out.folder("footprint", output_variant(footprint=config)) is None


def test_run_folder_is_name_and_hash_with_settings_file(tmp_path):
    out = Output(tmp_path / "output")
    assert out.folder("particles", VARIANT) is None
    assert out.path("particles", VARIANT, release_at().id) is None
    write_one(out)
    digest = VARIANT.result_hash
    folder = out.folder("particles", VARIANT)
    assert folder == tmp_path / "output" / "particles" / f"settings=hrrr-{digest[:6]}"
    record = yaml.safe_load((folder / "_settings.yaml").read_text())
    assert record["name"] == "hrrr"
    assert record["hash"] == digest
    assert record["settings"]["numpar"] == 100
    # The version hycs_std prints is recorded beside the settings, not in them.
    assert record["model_version"] == STAND_IN_VERSION
    assert "version" not in record["settings"]["model"]
    assert (
        "directory" not in record["settings"]
        and "directory" not in record["settings"]["met"]
    )
    assert out.hashes("particles") == {f"hrrr-{digest[:6]}": digest}
    assert out.hashes("footprint") == {}


def test_kind_is_particles_or_footprints(tmp_path):
    with pytest.raises(ValueError, match="kind"):
        Output(tmp_path).present("logs", VARIANT)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Files written before a receptor was renamed a release
# ---------------------------------------------------------------------------

OLD = "written before receptors were renamed releases"


def test_a_footprint_file_from_before_the_rename_is_refused_with_its_name(tmp_path):
    from stilt.footprint import read_footprint

    out = Output(tmp_path / "output")
    path = as_written_before_the_rename(
        store_footprint(out, FEET, fake_footprint(release_at(), hours=(-1, 0)))
    )
    with pytest.raises(ValueError, match=OLD) as error:
        read_footprint(path)
    assert str(path) in str(error.value)
    with pytest.raises(ValueError, match=OLD):
        open_footprints([path])


def test_a_scan_of_footprints_from_before_the_rename_is_refused(tmp_path):
    out = Output(tmp_path / "output")
    for hour in (6, 18):
        store_footprint(
            out, FEET, fake_footprint(release_at(hour=hour), hours=(-1, 0), seed=hour)
        )
    old = as_written_before_the_rename(
        out.path("footprint", FEET, release_at(hour=6).id)
    )
    with pytest.raises(ValueError, match=OLD) as error:
        out.table("footprint", FEET)
    assert str(old) in str(error.value)


# ---------------------------------------------------------------------------
# Footprints
# ---------------------------------------------------------------------------


def test_footprint_folder_is_variant_name_and_combined_hash(tmp_path):
    out = Output(tmp_path / "output")
    config = FootprintConfig(grid=GRID, smooth_factor=1.0)
    variant = output_variant(footprint=config)
    release = release_at()
    store_footprint(out, variant, fake_footprint(release))
    digest = stage_hash("footprint", footprint_settings(config), VARIANT.result_hash)
    assert digest == settings_hash(
        {
            "particles": VARIANT.result_hash,
            "footprint": {**config.model_dump(mode="json"), "geometry_hash": None},
        }
    )
    folder = out.folder("footprint", variant)
    assert folder == tmp_path / "output" / "footprint" / f"settings=hrrr-{digest[:6]}"
    particles = out.folder("particles", variant)
    assert particles is not None  # made with the footprint folder
    record = yaml.safe_load((folder / "_settings.yaml").read_text())
    assert list(record) == [
        "name",
        "hash",
        "stage",
        "class",
        "reads",
        "versions",
        "settings",
    ]
    assert (record["name"], record["hash"], record["stage"]) == (
        "hrrr",
        digest,
        "footprint",
    )
    assert record["class"] == "stilt.footprint.FootprintStage"
    # What the footprints were made from: the particles folder, and its hash.
    assert record["reads"] == {
        "particles": {
            "folder": particles.name.removeprefix("settings="),
            "hash": VARIANT.result_hash,
        }
    }
    assert list(record["versions"]) == ["runtraj", "pystilt"]
    assert record["settings"] == footprint_settings(config)
    assert out.hashes("footprint") == {f"hrrr-{digest[:6]}": digest}

    smooth = output_variant(
        "hrrr-smooth", footprint=config.model_copy(update={"smooth_factor": 0.5})
    )
    store_footprint(out, smooth, fake_footprint(release))
    other = out.folder("footprint", smooth)
    assert other != folder and other.name.startswith("settings=hrrr-smooth-")
    assert len(out.hashes("footprint")) == 2
    # The same settings under another variant name reuse the folder.
    assert (
        out.folder("footprint", output_variant("renamed", footprint=config)) == folder
    )
    # The same footprint settings on other particles are another folder.
    assert out.folder("footprint", output_variant(footprint=config, numpar=200)) is None


def test_footprint_round_trip_is_exact_in_float32(tmp_path):
    from stilt.footprint import read_footprint

    out = Output(tmp_path / "output")
    release = release_at()
    foot = fake_footprint(release, hours=(-3, -2, -1, 0), seed=1)
    path = store_footprint(out, FEET, foot)
    folder = out.folder("footprint", FEET)
    assert path == folder / "date=2024-07-15" / f"{release.id}.parquet"
    assert folder.parent == tmp_path / "output" / "footprint"

    back = read_footprint(path)
    assert back is not None
    assert back.stilt.release == release
    assert back.stilt.name == "hrrr"
    assert list(back.dims) == ["time", "lat", "lon"]
    assert back.shape == foot.shape
    np.testing.assert_array_equal(back["time"].values, foot["time"].values)
    np.testing.assert_array_equal(
        back.values, foot.values.astype(np.float32).astype(np.float64)
    )
    assert _metadata(path)[b"stilt:empty"] == b"false"


def test_footprint_all_zero_layer_keeps_its_shape(tmp_path):
    from stilt.footprint import read_footprint

    foot = fake_footprint(release_at(), hours=(-2, -1, 0))
    foot[1] = 0.0
    back = read_footprint(store_footprint(Output(tmp_path / "output"), FEET, foot))
    assert back.shape == foot.shape
    assert float(back[1].sum()) == 0.0


def _metadata(path) -> dict[bytes, bytes]:
    """Return the metadata of a result file."""
    import pyarrow.parquet as pq

    return pq.read_schema(path).metadata


def test_empty_footprint_is_a_file_with_no_rows_marked_empty(tmp_path):
    from stilt.footprint import read_footprint

    out = Output(tmp_path / "output")
    release = release_at()
    path = store_empty_footprint(out, FEET, release)
    assert path.exists()
    assert read_footprint(path) is None
    assert _metadata(path)[b"stilt:empty"] == b"true"
    assert out.present("footprint", FEET) == {release.id}


def test_footprint_coordinates_off_by_rounding_still_match(tmp_path):
    """A stored footprint's axis can differ from the grid's by 1e-14, as real files do."""
    from stilt.footprint import read_footprint

    foot = fake_footprint(release_at(), seed=5)
    nudged = foot.assign_coords(
        lat=foot["lat"].values + 5e-15, lon=foot["lon"].values - 5e-15
    )
    back = read_footprint(store_footprint(Output(tmp_path / "output"), FEET, nudged))
    np.testing.assert_array_equal(back.values, foot.values.astype(np.float32))


def test_footprint_on_another_grid_is_rejected(tmp_path):
    foot = fake_footprint(release_at())
    shifted = foot.assign_coords(lon=foot["lon"].values + 0.03)
    with pytest.raises(ValueError, match="not cells of the grid"):
        store_footprint(Output(tmp_path / "output"), FEET, shifted)


def test_a_variant_without_a_grid_has_no_footprint_folder(tmp_path):
    out = Output(tmp_path / "output")
    assert out.folder("footprint", VARIANT) is None
    assert out.present("footprint", VARIANT) == frozenset()
    with pytest.raises(ValueError, match="Variant 'hrrr' has no footprint stage"):
        store_empty_footprint(out, VARIANT, release_at())


# ---------------------------------------------------------------------------
# Completion
# ---------------------------------------------------------------------------


def test_complete_is_particles_and_a_footprint_when_the_variant_has_a_grid(tmp_path):
    out = Output(tmp_path / "output")
    a, b, c = release_at(6), release_at(12), release_at(18)
    for release in (a, b):
        write_one(out, FEET, release)
    store_footprint(out, FEET, fake_footprint(a))
    store_empty_footprint(out, FEET, c)  # a footprint, no particles
    ids = [a.id, b.id, c.id]
    particles = out.present("particles", FEET, ids)
    assert completed(particles, out.present("footprint", FEET, ids)) == {a.id}
    assert completed(particles) == {a.id, b.id}  # particles alone


# ---------------------------------------------------------------------------
# Failure records
# ---------------------------------------------------------------------------


def test_failure_records_live_in_the_logs_of_the_folder_that_failed(tmp_path):
    out = Output(tmp_path / "output")
    rid = release_at().id
    assert out.failure("particles", VARIANT, rid) is None
    out.record_failure("particles", VARIANT, rid, {"stage": "particles", "reason": "X"})
    name = out.folder("particles", VARIANT).name
    assert (tmp_path / "output" / "logs" / name / "date=2024-07-15").is_dir()
    assert out.failure("particles", VARIANT, rid)["reason"] == "X"
    assert out.failures("particles", VARIANT) == {
        rid: {"stage": "particles", "reason": "X"}
    }
    assert out.failures("particles", VARIANT, [release_at(day=20).id]) == {}
    assert out.failure("footprint", FEET, rid) is None
    out.clear_failure("particles", VARIANT, rid)
    assert out.failure("particles", VARIANT, rid) is None


# ---------------------------------------------------------------------------
# What each file records
# ---------------------------------------------------------------------------


def test_each_result_file_names_its_settings_and_the_version_that_wrote_it(tmp_path):
    """A file copied out of the output directory still says where it came from."""
    import pyarrow.parquet as pq
    import runtraj

    import stilt

    release = release_at()
    out = Output(tmp_path / "output")
    particles = out.write_particles(FEET, release, fake_particles(release), [])
    footprint = store_footprint(out, FEET, fake_footprint(release))
    empty = store_empty_footprint(out, FEET, release_at(13))

    meta = pq.read_schema(particles).metadata
    assert meta[b"runtraj:hash"].decode() == FEET.result_hash
    assert meta[b"runtraj:version"].decode() == runtraj.__version__
    for path in (footprint, empty):
        meta = pq.read_schema(path).metadata
        assert meta[b"runtraj:hash"].decode() == FEET.stage_hashes.get("footprint")
        assert meta[b"runtraj:version"].decode() == runtraj.__version__
        assert meta[b"stilt:pystilt"].decode() == stilt.__version__


def test_a_stored_footprint_file_opens_on_its_own(tmp_path):
    """The file records its grid, so read_footprint needs nothing else (#107)."""
    import shutil

    from stilt.footprint import read_footprint

    release = release_at()
    path = store_footprint(
        Output(tmp_path / "output"), FEET, fake_footprint(release, seed=3)
    )

    copied = tmp_path / "elsewhere.parquet"  # away from the folder's _settings.yaml
    shutil.copy(path, copied)
    alone = read_footprint(copied)
    assert alone is not None
    xr.testing.assert_identical(alone, read_footprint(path))
    assert alone.stilt.grid == GRID
    assert alone.stilt.release == release


def test_a_footprint_file_without_its_settings_is_refused(tmp_path):
    """Each file is read alone, so a file must record its settings."""
    import pyarrow.parquet as pq

    from stilt.footprint import read_footprint

    path = store_footprint(
        Output(tmp_path / "output"), FEET, fake_footprint(release_at(), seed=3)
    )
    table = pq.ParquetFile(path).read()
    meta = {k: v for k, v in table.schema.metadata.items() if k != b"stilt:footprint"}
    pq.write_table(table.replace_schema_metadata(meta), path)

    with pytest.raises(ValueError, match="does not record its footprint settings"):
        read_footprint(path)


def test_a_footprint_folder_reads_its_particles_folder_once(tmp_path, monkeypatch):
    out = Output(tmp_path / "output")
    store_empty_footprint(out, FEET, release_at())

    import runtraj.output

    reads: list[int] = []
    real = runtraj.output.read_run_settings
    monkeypatch.setattr(
        runtraj.output, "read_run_settings", lambda s: reads.append(1) or real(s)
    )
    fresh = Output(tmp_path / "output")
    assert fresh.folder("footprint", FEET) == out.folder("footprint", FEET)
    assert fresh.folder("particles", FEET) == out.folder("particles", FEET)
    assert len(reads) == 1


def test_a_stored_footprint_says_what_made_it(tmp_path):
    from stilt.footprint import read_footprint

    out = Output(tmp_path / "output")
    release = release_at()
    path = store_footprint(out, FEET, fake_footprint(release))

    foot = read_footprint(path)

    assert foot is not None
    assert foot.attrs["stilt_particles_hash"] == FEET.result_hash
    assert foot.attrs["stilt_version"]
    nc = foot.stilt.to_netcdf(tmp_path / "foot.nc")
    back = read_footprint(nc)
    assert back is not None
    assert back.attrs["stilt_particles_hash"] == FEET.result_hash


# ---------------------------------------------------------------------------
# An object store
# ---------------------------------------------------------------------------


def test_output_on_an_object_store_writes_lists_and_reads(store):
    """
    The same Output code reads and writes a URL such as ``s3://bucket/output``.

    Listings go through fsspec, files are put directly, and pyarrow reads
    through the store's filesystem (a local S3 server, moto).
    """
    out = Output(f"{store}/output/")
    assert str(out.directory) == f"{store}/output"
    release = release_at()
    rid = str(release.id)

    path = write_one(out, VARIANT, release)
    assert str(path).startswith("s3://")
    assert out.present("particles", VARIANT) == {rid}
    assert out.hashes("particles") == {
        out.folder("particles", VARIANT).name[len("settings=") :]: VARIANT.result_hash  # type: ignore[union-attr]
    }
    particles = read_particles(path)
    assert len(particles) == len(fake_particles(release))
    assert out.table("particles", VARIANT).num_rows == len(particles)

    foot = fake_footprint(release)
    store_footprint(out, FEET, foot)
    assert out.present("footprint", FEET) == {rid}
    back = read_footprint(out.path("footprint", FEET, rid))  # type: ignore[arg-type]
    assert back is not None
    assert float(abs(back - foot).max()) < 1e-6
    ds = open_footprints([out.path("footprint", FEET, rid)])  # type: ignore[list-item]
    assert float(ds.foot.sum()) == pytest.approx(float(foot.sum()), rel=1e-6)

    later = release_at(hour=18)
    store_empty_footprint(out, FEET, later)
    assert out.present("footprint", FEET) == {rid, str(later.id)}
    assert read_footprint(out.path("footprint", FEET, str(later.id))) is None  # type: ignore[arg-type]
