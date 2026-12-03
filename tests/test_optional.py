import pytest

from stilt._optional import import_optional


def test_a_missing_package_the_module_needs_is_raised_unchanged(tmp_path, monkeypatch):
    # An installed module whose own import fails is a broken install, not a missing extra.
    (tmp_path / "half_installed.py").write_text("import not_a_real_package_xyz\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(ModuleNotFoundError, match="not_a_real_package_xyz"):
        import_optional("half_installed", "geometry")
