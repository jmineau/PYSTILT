"""
Check that a new project's SETUP.CFG is the one STILT-R writes.

``HysplitConfig`` has HYSPLIT's own defaults; ``stilt init`` and
``Project.init`` write STILT-R's values where they differ
(:data:`runtraj.config.STILT_R_HYSPLIT`). The test has STILT-R's own
``write_setup()`` write ``SETUP.CFG`` from the values its ``run_stilt.r``
sets, and compares it entry by entry with what PYSTILT writes from the
starter config. It needs R and a STILT-R checkout, not HYSPLIT, so it runs
with ``-m r_only``.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml
from runtraj.models.hysplit import HysplitConfig
from runtraj.models.hysplit.driver import setup_entries, winderrtf
from runtraj.models.hysplit.namelist import NameList, read_namelist
from runtraj.models.hysplit.releases import maxpar_for

from stilt.project import STARTER_CONFIG

_R_HELPERS = Path(__file__).parents[1] / "fixtures" / "r_helpers"

#: Entries the driver writes for each run, from its release and error
#: settings, rather than from the config (``write_inputs``).
_PER_RUN = {"ivmax", "kmsl", "maxpar", "winderrtf"}

#: Entries STILT-R sets that HYSPLIT's particle mode never reads, so runtraj
#: refuses them in ``config.yaml`` and the starter leaves them at HYSPLIT's own.
_UNREAD = {"delt", "kagl", "mhrs"}

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.r_only
def test_a_new_projects_setup_cfg_is_the_one_stilt_r_writes(
    rscript, r_stilt_dir, tmp_path
) -> None:
    """
    Every SETUP.CFG entry of the starter config has STILT-R's value.

    PYSTILT adds ``pres`` to ``varsiwant``, which changes no particle, and
    leaves out the entries no particle run reads (``_UNREAD``). A
    setting left out of the starter would run HYSPLIT's own default and
    show here as missing from PYSTILT's file or as another value.
    """
    r_file = tmp_path / "r" / "SETUP.CFG"
    r_file.parent.mkdir()
    subprocess.run(
        [rscript, str(_R_HELPERS / "write_setup.r"), str(r_stilt_dir), str(r_file)],
        check=True,
        capture_output=True,
        text=True,
    )
    r_entries = read_namelist(r_file)

    config = HysplitConfig(**yaml.safe_load(STARTER_CONFIG)["models"]["hysplit"])
    py_file = tmp_path / "SETUP.CFG"
    namelist = NameList("SETUP")
    namelist.update(setup_entries(config))
    namelist.write(py_file)
    py_entries = read_namelist(py_file)

    assert [v for v in py_entries.pop("varsiwant") if v != "pres"] == r_entries.pop(
        "varsiwant"
    )
    # One release location gets maxpar = numpar, as in STILT-R.
    assert maxpar_for(config, 1) == r_entries["maxpar"]
    assert winderrtf(config) == r_entries["winderrtf"]
    differ = {
        name: (py_entries.get(name, "absent"), r_entries.get(name, "absent"))
        for name in (py_entries.keys() | r_entries.keys()) - _PER_RUN - _UNREAD
        if py_entries.get(name) != r_entries.get(name)
    }
    assert not differ, f"(PYSTILT, STILT-R) values that differ: {differ}"
