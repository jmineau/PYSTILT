"""
Compare PYSTILT with STILT-R on the 200 releases at the WBB tower in ``releases.csv``.

This is the large-scale comparison on the STILT-R parity page. For each
release, PYSTILT and STILT-R's ``calc_trajectory`` each run HYSPLIT with
``krand=2`` and ``seed=42`` (1000 particles, 24 h backward), and their
particles are compared. Then PYSTILT's footprint and STILT-R's
``calc_footprint``, both made from PYSTILT's particles, are compared at 0.01,
0.05 and 0.1 degrees.

It needs what the fidelity tests need (``CONTRIBUTING.md``): ``Rscript``, a
checkout of uataq/stilt at the pinned commit built as CI builds it
(``STILT_R_DIR``), and that checkout's ``hycs_std`` on ``PATH`` as a HYSPLIT
folder. It also needs HRRR ARL files for 2016 to 2024 named as NOAA's archive
names them (``20160102_18-23_hrrr``). Each release is one call, so a scheduler
can run them at once (a Slurm array over 0 to 199). From the repository root::

    python -m tests.r_stilt.wbb.compare 0 --met-dir /data/hrrr --out results
    python -m tests.r_stilt.wbb.compare --summary results
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from stilt import Grid, PointRelease, calc_footprint, run_trajectories
from stilt.footprint import correct_near_field
from stilt.project import STILT_R_HYSPLIT

from ...fixtures.r_stilt_reference import (
    _TRAJ_COLS_WITH_HNF,
    REFERENCE_VARSIWANT,
    ReferenceScenario,
    as_pystilt,
)
from ..test_fidelity import _r_footprint_from_traj, _sorted_trajectory

RELEASES = Path(__file__).with_name("releases.csv")
R_HELPERS = Path(__file__).parents[2] / "fixtures" / "r_helpers"
SETTINGS = {
    **STILT_R_HYSPLIT,
    "n_hours": -24,
    "numpar": 1000,
    "krand": 2,
    "seed": 42,
    "varsiwant": REFERENCE_VARSIWANT,
}
RESOLUTIONS = (0.01, 0.05, 0.1)
BOUNDS = {"xmin": -114.0, "xmax": -111.0, "ymin": 39.0, "ymax": 42.0}


def _relative(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return ``|a - b|`` over the larger of ``|a|`` and ``|b|``, 0 where both are 0."""
    scale = np.maximum(np.abs(a), np.abs(b))
    return np.divide(np.abs(a - b), scale, out=np.zeros_like(scale), where=scale > 0)


def _stilt_r_particles(
    release: PointRelease, met_dir: Path, work: Path
) -> pd.DataFrame:
    """Run STILT-R's ``calc_trajectory`` for *release* and return its particles in PYSTILT's names."""
    out = work / "r_particles.parquet"
    subprocess.run(
        [
            "Rscript",
            str(R_HELPERS / "calc_trajectory.r"),
            str(out),
            str(work / "r_run"),
            os.environ["STILT_R_DIR"],
            str(met_dir),
            "%Y%m%d_%H",
            "6 hours",
            release.time.strftime("%Y-%m-%dT%H:%M:%S"),
            repr(release.longitude),
            repr(release.latitude),
            repr(release.altitude),
            str(SETTINGS["n_hours"]),
            str(SETTINGS["numpar"]),
            str(SETTINGS["krand"]),
            str(SETTINGS["seed"]),
            "TRUE",  # hnf_plume
            "TRUE",  # rm_dat
        ],
        check=True,
        capture_output=True,
    )
    return as_pystilt(pd.read_parquet(out))


def compare(index: int, met_dir: Path) -> dict:
    """Return how PYSTILT and STILT-R differ for release *index* of ``releases.csv``."""
    row = pd.read_csv(RELEASES).iloc[index]
    release = PointRelease(
        time=row.time,
        longitude=row.longitude,
        latitude=row.latitude,
        altitude=row.altitude,
    )
    result: dict = {"index": index, "time": str(row.time)}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        particles = run_trajectories(release, met_dir, model="hysplit", **SETTINGS)
        # STILT-R returns its particles with the near-field correction applied.
        corrected = correct_near_field(particles, release, 0.5)
        columns = list(_TRAJ_COLS_WITH_HNF)
        py = _sorted_trajectory(corrected, columns)
        r = _sorted_trajectory(_stilt_r_particles(release, met_dir, work), columns)
        result["rows"] = [len(py), len(r)]
        if len(py) == len(r):
            numbers = [c for c in columns if c not in ("particle", "age")]
            a, b = py[numbers].to_numpy(float), r[numbers].to_numpy(float)
            result["particles_abs"] = float(np.abs(a - b).max())
            result["particles_rel"] = float(_relative(a, b).max())

        corrected_path = work / "py_particles.parquet"
        # As a particle file stores them: age, not the UTC time run_trajectories adds.
        corrected.drop(columns="time").to_parquet(corrected_path)
        for res in RESOLUTIONS:
            grid = Grid(**BOUNDS, xres=res, yres=res)
            py_foot = calc_footprint(particles, release, grid).to_numpy()
            scenario = ReferenceScenario(
                name=f"wbb_{index}_{res}",
                description="",
                time=release.time,
                n_hours=SETTINGS["n_hours"],
                xres=res,
                yres=res,
                **BOUNDS,
            )
            r_foot = (
                _r_footprint_from_traj(
                    work / str(res),
                    "Rscript",
                    Path(os.environ["STILT_R_DIR"]),
                    corrected_path,
                    scenario,
                )["foot"]
                .fillna(0)
                .to_numpy()
            )
            entry: dict = {"shape": [py_foot.shape, r_foot.shape]}
            if py_foot.shape == r_foot.shape:
                either = (py_foot > 0) | (r_foot > 0)
                cells = _relative(py_foot, r_foot)[either]
                entry |= {
                    "cells_median": float(np.median(cells)),
                    "cells_max": float(cells.max()),
                    "nonzero": [int((py_foot > 0).sum()), int((r_foot > 0).sum())],
                    "total": float(_relative(py_foot.sum(), r_foot.sum())),
                }
            result[f"footprint_{res}"] = entry
    return result


def summary(folder: Path) -> pd.DataFrame:
    """Return the worst difference over the releases in *folder*, for each quantity."""
    results = [json.loads(p.read_text()) for p in folder.glob("*.json")]
    worst = {
        "releases": len(results),
        "particle rows differ": sum(r["rows"][0] != r["rows"][1] for r in results),
        "particles, absolute": max(r.get("particles_abs", np.inf) for r in results),
        "particles, relative": max(r.get("particles_rel", np.inf) for r in results),
    }
    for res in RESOLUTIONS:
        feet = [r[f"footprint_{res}"] for r in results]
        worst |= {
            f"{res}: cell, median": max(f.get("cells_median", np.inf) for f in feet),
            f"{res}: cell, max": max(f.get("cells_max", np.inf) for f in feet),
            f"{res}: nonzero cells differ": sum(
                f.get("nonzero", [0, 1])[0] != f.get("nonzero", [0, 1])[1] for f in feet
            ),
            f"{res}: total": max(f.get("total", np.inf) for f in feet),
        }
    return pd.Series(worst).to_frame("worst of all releases")


def main() -> None:
    """Compare one release, or summarize the results of many."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "index", type=int, nargs="?", help="row of releases.csv, from 0"
    )
    parser.add_argument("--met-dir", type=Path, help="folder of the HRRR ARL files")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--summary", type=Path, help="print the worst of these results")
    args = parser.parse_args()
    if args.summary:
        print(summary(args.summary).to_string())
        return
    args.out.mkdir(parents=True, exist_ok=True)
    result = compare(args.index, args.met_dir)
    (args.out / f"{args.index}.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
