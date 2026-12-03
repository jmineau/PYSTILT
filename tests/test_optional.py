import sys

import pytest

from stilt._optional import import_optional
from stilt._plotting import _make_ax


def test_a_missing_package_the_module_needs_is_raised_unchanged(tmp_path, monkeypatch):
    # An installed module whose own import fails is a broken install, not a missing extra.
    (tmp_path / "half_installed.py").write_text("import not_a_real_package_xyz\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(ModuleNotFoundError, match="not_a_real_package_xyz"):
        import_optional("half_installed", "geometry")


def test_missing_matplotlib_names_the_visualization_extra(monkeypatch):
    # Hide matplotlib the way a missing install does: the finder raises for its name.
    class HideMatplotlib:
        def find_spec(self, name, path=None, target=None):
            if name.partition(".")[0] == "matplotlib":
                raise ModuleNotFoundError(
                    f"No module named {name!r}", name="matplotlib"
                )
            return None

    for name in [m for m in sys.modules if m.partition(".")[0] == "matplotlib"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [HideMatplotlib(), *sys.meta_path])
    with pytest.raises(ImportError, match=r"pystilt\[visualization\]"):
        _make_ax()
