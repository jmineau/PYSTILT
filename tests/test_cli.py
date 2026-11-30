"""Tests for runtraj.cli - Typer command-line interface."""

import json
import re
from dataclasses import replace

import pandas as pd
import pytest
import yaml
from runtraj.config import ProjectConfig
from runtraj.project import Project
from typer.testing import CliRunner

import stilt.__main__
import stilt.cli
from stilt.cli import app
from stilt.footprint.grid import Grid
from stilt.project import STILT_R_HYSPLIT

from .fixtures.factories import make_hysplit_dir, make_project_config

runner = CliRunner()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_minimal_config(tmp_path):
    """Write a minimal config.yaml + releases.csv so _resolve_project succeeds."""
    cfg = make_project_config(
        tmp_path,
        # Local, with the time limit a Slurm run of it needs.
        execution={"slurm": {"time": "01:00:00"}},
    )
    cfg.to_yaml(tmp_path / "config.yaml")
    (tmp_path / "releases.csv").write_text(
        "time,longitude,latitude,altitude\n2023-01-01 12:00:00,-111.85,40.77,5.0\n"
    )


class _Calls(list):
    """What `stilt run` asked of the project; ``states`` is the status the fake run returns."""

    states: list[str] = []


@pytest.fixture
def calls(monkeypatch):
    """Record what `stilt run` asks of the project, and run nothing."""
    recorded = _Calls()

    def run(self, **kwargs):
        recorded.append(("run", kwargs))
        n = len(recorded.states)
        return pd.DataFrame(
            {
                "release": [f"r{i}" for i in range(n)],
                "variant": ["hrrr"] * n,
                "state": recorded.states,
                "reason": [
                    "met_missing" if s == "failed" else None for s in recorded.states
                ],
            }
        )

    def submit(self, **kwargs):
        recorded.append(("submit", kwargs))
        return "12345"

    monkeypatch.setattr("runtraj.cli.Project.run", run)
    monkeypatch.setattr("runtraj.cli.Project.submit", submit)
    return recorded


def test_python_m_entrypoint_invokes_cli(monkeypatch):
    called = False

    def fake_app() -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(stilt.__main__, "app", fake_app)

    stilt.__main__.main()

    assert called is True


# ---------------------------------------------------------------------------
# _resolve_project helper
# ---------------------------------------------------------------------------


def test_resolve_project_exits_when_no_config_yaml(tmp_path):
    """Exits with code 2 when no config.yaml is found: the command line named no project."""
    result = runner.invoke(app, ["run", str(tmp_path)])
    assert result.exit_code == 2


# ---------------------------------------------------------------------------
# status command
# ---------------------------------------------------------------------------


def test_status_exits_when_no_config(tmp_path):
    result = runner.invoke(app, ["status", str(tmp_path)])
    assert result.exit_code == 2


@pytest.mark.parametrize("command", ["check", "status", "run", "fetch"])
def test_commands_report_invalid_config_yaml(tmp_path, command):
    """A malformed project config is a usage error, not an internal traceback (#364)."""
    (tmp_path / "config.yaml").write_text("n_hours: [\n")

    result = runner.invoke(app, [command, str(tmp_path)])

    assert result.exit_code == 2
    assert result.output == (
        "Error: config.yaml is not valid YAML at line 2, column 1: "
        "expected the node content, but found '<stream end>'.\n"
    )


@pytest.mark.parametrize("command", ["check", "status", "run", "fetch"])
@pytest.mark.parametrize(
    ("table", "message"),
    [
        (
            "time,longitude,latitude,altitude\n2024-07-01 12:00:00,-111.85,140.77,10\n",
            "Error: row 0: latitude must be a number within [-90, 90].",
        ),
        (
            "time,longitude,latitude,altitude\nyesterday,-111.85,40.77,10\n",
            "Error: ",
        ),
        (
            "time,longitude,latitude\n2024-07-01 12:00:00,-111.85,40.77\n",
            "Error: The release table has no altitude column",
        ),
    ],
    ids=["latitude", "time", "columns"],
)
def test_commands_report_a_bad_releases_csv(tmp_path, command, table, message):
    """A bad row in releases.csv is a usage error for every command, as for check (#364)."""
    _write_minimal_config(tmp_path)
    (tmp_path / "releases.csv").write_text(table)

    result = runner.invoke(app, [command, str(tmp_path)])

    assert result.exit_code == 2, result.output
    assert result.output.startswith(message)
    assert result.output.count("\n") == 1


def test_status_counts_full_simulation_completion(tmp_path):
    """A complete trajectory without required footprints is not done yet."""
    from runtraj.project import Project
    from runtraj.releases import PointRelease

    cfg = make_project_config(
        tmp_path,
        grid=Grid(
            xmin=-114.0,
            xmax=-113.0,
            ymin=39.0,
            ymax=40.0,
            xres=0.1,
            yres=0.1,
        ),
        variants={"hrrr": {}},
    )

    release = PointRelease(
        time="2023-01-01 12:00:00",
        longitude=-111.85,
        latitude=40.77,
        altitude=5.0,
    )
    project = Project.init(tmp_path, config=cfg, releases=[release])

    # Particles exist but the required footprint does not: not complete.
    sim = project.simulation(release.id, "hrrr")
    particles = pd.DataFrame(
        {
            "age": [-3600.0],
            "particle": [1.0],
            "lon": [-113.5],
            "lat": [39.5],
            "zagl": [10.0],
            "foot": [1e-5],
        }
    )
    sim.output.write_particles(sim.variant, release, particles, [])

    result = runner.invoke(app, ["status", str(tmp_path)])

    assert result.exit_code == 0
    assert "total=1  complete=0  failed=0  interrupted=0  pending=1" in result.output

    # Once the footprint is present too, the simulation counts as complete.
    from .fixtures.footprints import run_footprint

    sim = project.simulation(release.id, "hrrr")  # a fresh value
    run_footprint(sim, sim.particles)

    result = runner.invoke(app, ["status", str(tmp_path)])

    assert result.exit_code == 0
    assert "total=1  complete=1  failed=0  interrupted=0  pending=0" in result.output


def test_cli_help_lists_current_commands():
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    expected = {
        "check",
        "fetch",
        "init",
        "run",
        "schedule",
        "status",
        "submit",
        "tick",
    }
    for command in expected:
        assert command in result.output

    registered = {
        cmd.name or cmd.callback.__name__.replace("_", "-")  # type: ignore[union-attr]
        for cmd in app.registered_commands
    }
    assert registered == expected


@pytest.mark.parametrize(
    "command", ["check", "fetch", "run", "schedule", "status", "submit", "tick"]
)
def test_the_help_names_stilt_commands_not_runtraj_ones(command):
    result = runner.invoke(app, [command, "--help"])

    assert result.exit_code == 0
    # typer colors the help whenever GITHUB_ACTIONS is set, and typer 0.15 splits a phrase with codes
    plain = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    text = " ".join(plain.replace("│", " ").split())
    assert not re.search(
        r"runtraj (check|fetch|run|submit|schedule|tick|status)\b", text
    )
    if command == "run":
        assert "use stilt submit to return" in text
    if command == "submit":
        assert "Check on them with stilt status" in text


def test_the_particle_commands_are_the_stilt_commands_but_init():
    # stilt init is STILT's: its starter config has STILT-R's values and the footprint.
    from runtraj import cli

    particle = [c.callback for c in cli.app.registered_commands]
    assert [c.callback for c in app.registered_commands] == [
        stilt.cli.init,
        *particle,
    ]
    assert stilt.cli.init not in particle


# ---------------------------------------------------------------------------
# check command
# ---------------------------------------------------------------------------


def _write_checkable_config(tmp_path, n_releases=1, files=True):
    """Write a project of hourly releases from noon, and met files for them unless ``files`` is false."""
    import datetime as dt

    from .fixtures.factories import make_met_files

    _write_minimal_config(tmp_path)
    times = [
        dt.datetime(2023, 1, 1, 12) + dt.timedelta(hours=h) for h in range(n_releases)
    ]
    (tmp_path / "releases.csv").write_text(
        "time,longitude,latitude,altitude\n"
        + "".join(f"{t:%Y-%m-%d %H:%M:%S},-111.85,40.77,5.0\n" for t in times)
    )
    if files:
        for time in times:
            make_met_files(tmp_path / "met", time, -24)


def _footprint_block(grid):
    """Return a ``stages`` block whose footprint has *grid*."""
    return {"footprint": {"class": "stilt.footprint.FootprintStage", "grid": grid}}


def test_check_exits_when_no_config(tmp_path):
    result = runner.invoke(app, ["check", str(tmp_path)])

    assert result.exit_code == 2


def test_check_tells_a_release_above_sea_level_to_add_zsfc_and_exits_1(tmp_path):
    _write_checkable_config(tmp_path)
    # A footprint, whose near-field correction reads zsfc for this release,
    # and STILT-R's varsiwant, which has no zsfc (HYSPLIT's own list has it).
    config = tmp_path / "config.yaml"
    settings = yaml.safe_load(config.read_text())
    settings["models"]["hysplit"]["varsiwant"] = STILT_R_HYSPLIT["varsiwant"]
    settings["stages"] = {
        "footprint": {
            "class": "stilt.footprint.FootprintStage",
            "grid": {
                "xmin": -113,
                "xmax": -110,
                "ymin": 40,
                "ymax": 42,
                "xres": 0.1,
                "yres": 0.1,
            },
        }
    }
    config.write_text(yaml.safe_dump(settings))
    (tmp_path / "releases.csv").write_text(
        "time,longitude,latitude,altitude,altitude_ref\n"
        "2023-01-01 12:00:00,-111.85,40.77,1500.0,msl\n"
    )

    result = runner.invoke(app, ["check", str(tmp_path)])

    assert result.exit_code == 1, result.output
    row = next(line for line in result.output.splitlines() if line.startswith("zsfc"))
    assert "zsfc is not in HYSPLIT's varsiwant" in row
    assert "varsiwant: [time, indx, long, lati, zagl, foot, mlht" in row
    assert "Found 1 problem: zsfc 1" in result.output


@pytest.mark.parametrize("command", ["check", "status", "run"])
def test_a_stage_that_does_not_fit_its_model_exits_2(tmp_path, command):
    """What a stage refuses when the variants are resolved stops every command the same way."""
    import yaml

    _write_checkable_config(tmp_path)
    config = tmp_path / "config.yaml"
    settings = yaml.safe_load(config.read_text())
    settings["models"]["hysplit"]["varsiwant"] = [
        "time",
        "indx",
        "long",
        "lati",
        "zagl",
    ]
    settings["stages"] = _footprint_block(
        {"xmin": -113, "xmax": -110, "ymin": 39, "ymax": 42, "xres": 0.1, "yres": 0.1}
    )
    config.write_text(yaml.safe_dump(settings))

    result = runner.invoke(app, [command, str(tmp_path)])

    assert result.exit_code == 2, result.output
    assert (
        "Error: Variant 'hrrr', stages: footprint: the near-field correction "
        "(hnf_plume) reads the particle columns"
    ) in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize(
    ("setting", "message"),
    [
        ({"models": {"hysplit": {"numpar": 0}}}, "numpar"),
        ({"models": {"hysplit": {"n_hours": 0}}}, "n_hours must not be 0"),
        (
            {
                "stages": _footprint_block(
                    {
                        "xmin": -111,
                        "xmax": -110,
                        "ymin": 40,
                        "ymax": 41,
                        "xres": 0,
                        "yres": 0.1,
                    }
                )
            },
            "xres",
        ),
        (
            {
                "stages": _footprint_block(
                    {
                        "xmin": -111,
                        "xmax": -110,
                        "ymin": 41,
                        "ymax": 40,
                        "xres": 0.1,
                        "yres": 0.1,
                    }
                )
            },
            "ymin < ymax",
        ),
    ],
)
def test_check_exits_2_for_a_run_setting_or_grid_no_run_can_use(
    tmp_path, setting, message
):
    """A numpar or n_hours of 0 and a grid with no cells were found only after the HYSPLIT run (#366)."""
    import yaml

    _write_checkable_config(tmp_path)
    config = tmp_path / "config.yaml"
    settings = yaml.safe_load(config.read_text())
    settings.update(setting)
    config.write_text(yaml.safe_dump(settings))

    result = runner.invoke(app, ["check", str(tmp_path)])

    assert result.exit_code == 2, result.output
    assert message in result.output


def test_check_exits_2_for_a_varsiwant_name_hycs_std_stops_on(tmp_path):
    """`zfx1` passed validation and stopped hycs_std; now check names the spelling it reads (#324)."""
    _write_checkable_config(tmp_path)
    config = tmp_path / "config.yaml"
    settings = yaml.safe_load(config.read_text())
    settings["models"]["hysplit"]["varsiwant"] = [
        "time",
        "indx",
        "long",
        "lati",
        "zfx1",
    ]
    config.write_text(yaml.safe_dump(settings))

    result = runner.invoke(app, ["check", str(tmp_path)])

    assert result.exit_code == 2
    assert "zfx1" in result.output
    assert "zcfx" in result.output


def _point_met_at(tmp_path, directory):
    """Point the project's met at *directory*, as an unedited `stilt init` project's placeholder does."""
    config = tmp_path / "config.yaml"
    text = config.read_text()
    assert str(tmp_path / "met") in text
    config.write_text(text.replace(str(tmp_path / "met"), str(directory)))


@pytest.mark.parametrize("command", [["run"], ["submit", "--backend", "slurm"]])
def test_a_met_directory_that_does_not_exist_exits_2_in_one_line(
    tmp_path, calls, command
):
    """The line `stilt check` lists, not a traceback, and 2: nothing ran (#280)."""
    _write_minimal_config(tmp_path)
    missing = tmp_path / "no-such-met"
    _point_met_at(tmp_path, missing)

    result = runner.invoke(app, [*command, str(tmp_path)])

    assert result.exit_code == 2, result.output
    assert result.output == f"Error: Met 'hrrr': {missing} does not exist.\n"
    assert calls == []
    checked = runner.invoke(app, ["check", str(tmp_path)])
    assert checked.exit_code == 1
    assert f"{missing} does not exist." in checked.output


def _make_results_folder(tmp_path, name="hrrr", **transport):
    """Make a particles folder, as a run of variant *name* with *transport* settings, under the project's output."""
    project = Project(tmp_path)
    variant = project.variants["hrrr"]
    if transport:
        variant = replace(
            variant, transport=variant.transport.model_copy(update=transport)
        )
    project.output.write_log(replace(variant, name=name), "202301011200_any", "")


@pytest.mark.parametrize("flags", [[], ["--json"]])
def test_status_with_an_unreadable_met_and_an_empty_output_is_all_pending(
    tmp_path, flags
):
    """A bare project, as pystiltctl asks about it: nothing can be there (pystiltctl#37)."""
    _write_minimal_config(tmp_path)
    _point_met_at(tmp_path, tmp_path / "no-such-met")

    result = runner.invoke(app, ["status", str(tmp_path), *flags])

    assert result.exit_code == 0, result.output
    if flags:
        data = json.loads(result.output)
        assert data["simulations"]["pending"] == data["simulations"]["total"] == 1
        assert data["folders"] == []
    else:
        assert "total=1  complete=0  failed=0  interrupted=0  pending=1" in (
            result.output
        )
        assert "this directory does not exist" in result.output


def test_status_with_an_unreadable_met_lists_folders_of_other_settings(tmp_path):
    """A folder of the variant's name that differs in a setting other than the met."""
    _write_minimal_config(tmp_path)
    _make_results_folder(tmp_path, numpar=7)
    _point_met_at(tmp_path, tmp_path / "no-such-met")

    result = runner.invoke(app, ["status", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert "pending=1" in result.output
    assert "Used by this project: none yet" in result.output
    assert "settings=hrrr-" in result.output
    assert "numpar" in result.output


@pytest.mark.parametrize("flags", [[], ["--json"]])
@pytest.mark.parametrize("name", ["hrrr", "renamed"])
def test_status_with_an_unreadable_met_and_a_folder_that_may_hold_results_exits_2(
    tmp_path, flags, name
):
    """
    Same settings but the met's: pending could be false, so the met is needed.

    The folder's name is the variant that first made it, so a renamed
    variant, or another project's, owns it under another name.
    """
    _write_minimal_config(tmp_path)
    _make_results_folder(tmp_path, name=name)
    missing = tmp_path / "no-such-met"
    _point_met_at(tmp_path, missing)

    result = runner.invoke(app, ["status", str(tmp_path), *flags])

    assert result.exit_code == 2, result.output
    assert result.output == f"Error: Met 'hrrr': {missing} does not exist.\n"


@pytest.mark.parametrize("command", [["run"], ["submit", "--backend", "slurm"]])
def test_without_hycs_std_run_and_submit_exit_2_in_one_line(
    tmp_path, calls, monkeypatch, command
):
    """PYSTILT includes no HYSPLIT: say where to put hycs_std, and run nothing."""
    _write_minimal_config(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path / "no-hysplit"))

    result = runner.invoke(app, [*command, str(tmp_path)])

    assert result.exit_code == 2, result.output
    assert result.output.startswith("Error: No hycs_std on PATH.")
    assert len(result.output.splitlines()) == 1
    assert calls == []


def test_status_without_hycs_std_exits_2_when_the_variant_ran_two_builds(
    tmp_path, monkeypatch
):
    """Two folders of hrrr that differ only in hycs_std: which is this machine's is unknown."""
    _write_minimal_config(tmp_path)
    build = make_hysplit_dir(tmp_path / "rebuilt", body="# rebuilt\nexit 2\n")
    _make_results_folder(tmp_path)
    _make_results_folder(tmp_path, directory=build)
    monkeypatch.setenv("PATH", str(tmp_path / "no-hysplit"))

    result = runner.invoke(app, ["status", str(tmp_path)])

    assert result.exit_code == 2, result.output
    assert result.output.startswith("Error: No hycs_std on PATH.")


def test_check_lists_a_missing_hycs_std(tmp_path, monkeypatch):
    _write_checkable_config(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path / "no-hysplit"))

    result = runner.invoke(app, ["check", str(tmp_path)])

    assert result.exit_code == 1, result.output
    row = next(line for line in result.output.splitlines() if line.startswith("model"))
    assert "No hycs_std on PATH" in row


def test_a_met_directory_with_no_arl_file_exits_2_in_one_line(tmp_path, calls):
    _write_minimal_config(tmp_path)
    empty = tmp_path / "empty-met"
    empty.mkdir()
    (empty / "README").write_text("not a met file")
    _point_met_at(tmp_path, empty)

    result = runner.invoke(app, ["run", str(tmp_path)])

    assert result.exit_code == 2, result.output
    assert result.output.startswith(f"Error: Met 'hrrr': No ARL file under {empty}.")
    assert len(result.output.splitlines()) == 1
    assert calls == []


# ---------------------------------------------------------------------------
# run command
# ---------------------------------------------------------------------------


def test_run_exits_when_no_config(tmp_path):
    result = runner.invoke(app, ["run", str(tmp_path)])
    assert result.exit_code == 2


def test_run_writes_to_the_output_given(tmp_path, calls, monkeypatch):
    _write_minimal_config(tmp_path)
    opened = []
    real = Project.__init__

    def record(self, path, *, output=None):
        opened.append(output)
        real(self, path, output=output)

    monkeypatch.setattr(Project, "__init__", record)

    elsewhere = str(tmp_path / "elsewhere")
    result = runner.invoke(app, ["run", str(tmp_path), "--output", elsewhere])

    assert result.exit_code == 0, result.output
    assert elsewhere in opened
    assert f"Output: {elsewhere}" in result.output


# ---------------------------------------------------------------------------
# An error the command did not expect: 3 to retry, 4 not to (#310)
# ---------------------------------------------------------------------------


def test_run_exits_3_when_ctrl_c_arrives_outside_the_workers(tmp_path, monkeypatch):
    """Ctrl-C while waiting for a Slurm job was "Aborted!" with exit 1."""
    _write_minimal_config(tmp_path)

    def run(self, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("runtraj.cli.Project.run", run)
    result = runner.invoke(app, ["run", str(tmp_path)])

    assert result.exit_code == 3, result.output


def test_a_value_error_of_the_run_is_still_2(tmp_path, monkeypatch):
    """The run's own refusals (a release that is not in the project) are the command line's."""
    _write_minimal_config(tmp_path)

    def run(self, **kwargs):
        raise ValueError("no such release")

    monkeypatch.setattr("runtraj.cli.Project.run", run)
    result = runner.invoke(app, ["run", str(tmp_path)])

    assert result.exit_code == 2
    assert "Error: no such release" in result.output


def test_submit_without_a_time_limit_says_so(tmp_path, calls):
    _write_minimal_config(tmp_path)
    config = yaml.safe_load((tmp_path / "config.yaml").read_text())
    del config["execution"]
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))

    result = runner.invoke(app, ["submit", str(tmp_path), "--backend", "slurm"])

    assert result.exit_code == 2
    assert "execution.slurm.time is required with backend: slurm" in result.output
    assert "Traceback" not in result.output
    assert calls == []


# ---------------------------------------------------------------------------
# init command
# ---------------------------------------------------------------------------


def test_init_creates_config_yaml(tmp_path):
    project = tmp_path / "new_project"
    result = runner.invoke(app, ["init", str(project)])
    assert result.exit_code == 0
    assert (project / "config.yaml").exists()


def test_init_creates_releases_csv(tmp_path):
    project = tmp_path / "new_project"
    result = runner.invoke(app, ["init", str(project)])
    assert result.exit_code == 0
    assert (project / "releases.csv").exists()


def test_init_releases_csv_reads_after_appending_a_row(tmp_path):
    """The starter releases.csv has no line that parses as a bad release (#49)."""
    from runtraj.releases import read_releases

    project = tmp_path / "new_project"
    result = runner.invoke(app, ["init", str(project)])
    assert result.exit_code == 0

    csv = project / "releases.csv"
    assert read_releases(csv) == []
    with csv.open("a") as f:
        f.write("2023-01-01 12:00:00,-111.85,40.77,5\n")
    releases = read_releases(csv)
    assert len(releases) == 1
    assert releases[0].altitude == 5


def test_init_prints_confirmation(tmp_path):
    project = tmp_path / "new_project"
    result = runner.invoke(app, ["init", str(project)])
    assert result.exit_code == 0
    assert "Initialized STILT project" in result.output


def test_init_writes_science_first_commented_config(tmp_path):
    project = tmp_path / "new_project"
    result = runner.invoke(app, ["init", str(project)])
    assert result.exit_code == 0

    text = (project / "config.yaml").read_text()
    parsed = yaml.safe_load(text)

    assert "#" in text
    assert ProjectConfig.from_yaml(project / "config.yaml")
    assert list(parsed) == ["mets", "models", "stages", "variants", "output"]
    assert parsed["output"] == "./output"
    assert list(parsed["models"]) == ["hysplit"]
    assert parsed["models"]["hysplit"] == {"n_hours": -24, **STILT_R_HYSPLIT}
    footprint = parsed["stages"]["footprint"]
    assert footprint["class"] == "stilt.footprint.FootprintStage"
    assert footprint["grid"]["xmin"] == -113.0
    assert parsed["variants"] == {"hrrr": {}}
    assert text.index("output:") < text.index("# execution:")


def test_init_config_omits_advanced_and_internal_knobs(tmp_path):
    project = tmp_path / "new_project"
    result = runner.invoke(app, ["init", str(project)])
    assert result.exit_code == 0

    text = (project / "config.yaml").read_text()

    assert "ichem" not in text
    assert "idsp" not in text


def test_init_aborts_when_config_exists(tmp_path):
    project = tmp_path / "existing"
    project.mkdir()
    (project / "config.yaml").write_text("mets:\n  hrrr: /data/hrrr\n")
    result = runner.invoke(app, ["init", str(project)])
    assert result.exit_code == 2
