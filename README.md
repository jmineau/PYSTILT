# PYSTILT

[![Tests](https://github.com/jmineau/PYSTILT/actions/workflows/tests.yml/badge.svg)](https://github.com/jmineau/PYSTILT/actions/workflows/tests.yml)
[![Documentation](https://github.com/jmineau/PYSTILT/actions/workflows/docs.yml/badge.svg)](https://github.com/jmineau/PYSTILT/actions/workflows/docs.yml)
[![Code Quality](https://github.com/jmineau/PYSTILT/actions/workflows/quality.yml/badge.svg)](https://github.com/jmineau/PYSTILT/actions/workflows/quality.yml)
[![codecov](https://codecov.io/gh/jmineau/PYSTILT/branch/main/graph/badge.svg)](https://codecov.io/gh/jmineau/PYSTILT)
[![STILT-R parity](https://github.com/jmineau/PYSTILT/actions/workflows/stilt-r.yml/badge.svg)](https://github.com/jmineau/PYSTILT/actions/workflows/stilt-r.yml)
[![PyPI version](https://badge.fury.io/py/pystilt.svg)](https://badge.fury.io/py/pystilt)
[![Python Version](https://img.shields.io/pypi/pyversions/pystilt.svg)](https://pypi.org/project/pystilt/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22211796.svg)](https://doi.org/10.5281/zenodo.22211796)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Pyrefly](https://img.shields.io/badge/types-pyrefly-blue.svg)](https://pyrefly.org)

PYSTILT is a Python version of the [STILT](https://uataq.github.io/stilt/) atmospheric transport model.
It follows air backward in time from a measurement with [HYSPLIT](https://www.ready.noaa.gov/HYSPLIT.php)
and computes a footprint, a map of which upwind surface areas influenced the measurement and by how much.
PYSTILT is built on [runtraj](https://github.com/jmineau/runtraj), which runs HYSPLIT and makes the
particles; PYSTILT adds the footprint and what is computed from it. Installing PYSTILT installs
runtraj, and some errors name it.
If you run HYSPLIT on its own, PYSTILT also runs it from Python for particles alone; see
[PYSTILT for HYSPLIT users](https://jmineau.github.io/PYSTILT/stable/guides/hysplit_users.html).

## Status

PYSTILT is alpha software. There are no backward compatibility guarantees before v1.0, and the
public API may still change.

The test suite covers HYSPLIT runs, trajectories and footprints,
agreement with STILT-R, and runs on a local machine and on Slurm.

## Installation

```bash
pip install "pystilt[visualization]"
```

This installs PYSTILT and matplotlib and cartopy for plotting maps. For projected grids,
aggregation over shapefiles, downloading meteorology from NOAA, and reading STILT-R output,
install everything:

```bash
pip install "pystilt[complete]"
```

PYSTILT runs NOAA's HYSPLIT program, `hycs_std`, but does not include it or its data tables.
Download HYSPLIT from [NOAA's Air Resources Laboratory](https://www.ready.noaa.gov/HYSPLIT.php),
which asks you to accept the
[HYSPLIT terms of use](https://www.ready.noaa.gov/HYSPLIT_agreement.php) first. Unpack it, then
set `directory` under `models: hysplit:` in `config.yaml` to the folder it makes, or put that
folder's `exec/` on `PATH`:

```yaml
models:
  hysplit:
    directory: /path/to/hysplit
```

[Installation](https://jmineau.github.io/PYSTILT/stable/getting_started/installation.html)
has the details and other builds.

## Quickstart

Describe a measurement as a release (STILT's receptor: a release placed at a
measurement and followed backward in time), follow particles back from it
through the meteorology, and calculate its footprint:

```python
import stilt

release = stilt.PointRelease(
    time="2023-07-15 18:00",   # UTC
    longitude=-111.848,
    latitude=40.766,
    altitude=10,               # meters above ground
)
met = "/data/hrrr"             # a folder of ARL files; change it to yours (see below)
grid = stilt.Grid(xmin=-113.0, xmax=-110.5, ymin=40.0, ymax=42.0, xres=0.01, yres=0.01)

particles = stilt.run_trajectories(release, met, model="hysplit", n_hours=-24, numpar=100)
foot = stilt.calc_footprint(particles, release, grid)
```

The met folder must hold ARL-format files that cover the release and the 24 hours before it;
without them the run stops with `MeteorologyError: No met file in ...`. If you have none,
PYSTILT can download them from NOAA's archive
(`pip install "pystilt[download]"`); the
[Meteorology guide](https://jmineau.github.io/PYSTILT/stable/guides/meteorology.html)
says how.

`particles` is a pandas DataFrame, one row per particle per step, and
`foot` an xarray DataArray, one map per hour.

## Documentation

The full documentation is at [https://jmineau.github.io/PYSTILT/](https://jmineau.github.io/PYSTILT/).
Where to go next:

- [Projects and variants](https://jmineau.github.io/PYSTILT/stable/guides/projects.html): many releases, `config.yaml`, and other settings for the same releases
- [Running](https://jmineau.github.io/PYSTILT/stable/guides/running.html) and [Slurm](https://jmineau.github.io/PYSTILT/stable/guides/slurm.html): the `stilt` commands, exit codes, and running on a cluster
- [Footprints and particles](https://jmineau.github.io/PYSTILT/stable/guides/outputs.html) and [Summing footprints](https://jmineau.github.io/PYSTILT/stable/guides/aggregation.html): loading results, and the Jacobian
- [Particle weighting](https://jmineau.github.io/PYSTILT/stable/guides/transforms.html): averaging kernels, pressure weighting, and species that decay
- [The satellite tutorial](https://jmineau.github.io/PYSTILT/stable/tutorials/satellite_column.html): from an orbit of soundings to modeled and observed enhancements
- [Coming from STILT-R](https://jmineau.github.io/PYSTILT/stable/guides/migration/stilt_r.html), and [STILT-R parity](https://jmineau.github.io/PYSTILT/stable/development/stilt_r_parity.html): PYSTILT's footprints match STILT-R's to a relative tolerance of 1e-7 on longitude/latitude grids, and the page lists every difference
- [Roadmap](https://jmineau.github.io/PYSTILT/stable/development/roadmap.html): what is implemented and what is planned

## Use of AI coding agents

This project is developed with the help of AI coding agents, directed and
reviewed by the maintainer, who owns the design and the science.

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for how to set up and submit changes.

## License

PYSTILT is released under the MIT License. See the LICENSE file.

PYSTILT runs HYSPLIT's `hycs_std`, which it does not include. HYSPLIT is NOAA Air
Resources Laboratory (ARL) software, not covered by the MIT License, and is subject to the
[HYSPLIT terms of use](https://www.ready.noaa.gov/HYSPLIT_agreement.php), which ask that
publications using it cite NOAA ARL (Stein et al., 2015,
[doi:10.1175/BAMS-D-14-00110.1](https://doi.org/10.1175/BAMS-D-14-00110.1)) and do not
present results as official NOAA material.

## Author

**James Mineau** - [jmineau](https://github.com/jmineau)
