.. _stilt-r-parity:

STILT-R Parity
==============

PYSTILT is tested against a fixed commit of
`STILT-R <https://github.com/uataq/stilt>`_. This page says what "matches
STILT-R" covers and how to move to a newer STILT-R commit.

Pinned upstream commit
----------------------

.. list-table::
   :header-rows: 1

   * - Field
     - Value
   * - Upstream
     - https://github.com/uataq/stilt
   * - Pinned SHA
     - ``278b1ef6d542efd21c6ccab2a85b796acd9812a6``
   * - Pin location
     - ``.github/workflows/stilt-r.yml`` (env ``STILT_R_SHA``)
   * - Last verified
     - 2026-11-08

When the fidelity tests pass, PYSTILT matches STILT-R at this commit. It
says nothing about STILT-R's current ``main`` branch.

Both sides run the same ``hycs_std``: STILT-R's ``bin/linux_x64/hycs_std``
at the pin, HYSPLIT 5.1.0. PYSTILT includes no HYSPLIT, so CI puts that
file on ``PATH`` for PYSTILT's runs, and for the integration tests and the
docs build too (``.github/scripts/install_hysplit.sh``). The fidelity tests check that
the ``hycs_std`` PYSTILT finds and STILT-R's are the same file.

What matches
------------

PYSTILT's footprints match STILT-R's for the 21 fidelity scenarios in
`tests/fixtures/r_stilt_reference.py <https://github.com/jmineau/PYSTILT/blob/main/tests/fixtures/r_stilt_reference.py>`_,
within these tolerances:

.. list-table::
   :header-rows: 1

   * - Quantity
     - Tolerance
   * - Footprint, per cell
     - ``rtol=1e-7, atol=1e-8``
   * - Footprint total
     - ``rtol=1e-6``
   * - Footprint peak
     - ``rtol=1e-7``
   * - Number of nonzero cells
     - identical
   * - Intermediate tables (interpolation, rtime, gridding)
     - ``rtol=1e-12``
   * - Trajectory positions and ``flux_sensitivity`` after the HNF correction
     - ``rtol=1e-7``
   * - Grid coordinates, longitude/latitude
     - ``atol=1e-12`` degrees
   * - Grid coordinates, projected
     - ``atol=1e-3`` m

The scenarios cover:

- point, column, and three-location multipoint releases
- 6 h and 24 h backward runs, and a 6 h forward run
- the hyper-near-field (HNF) plume correction on (every scenario but one) and
  off, with ``veght`` at its default of 0.5 (a fraction of the mixed-layer
  height) and at 100 (meters above ground)
- ``smooth_factor`` of 0, 0.5, 1, and 2
- 0.01° and 0.05° longitude/latitude grids and an unsmoothed UTM grid
- a 2° box, a release in the domain's corner, a release at the edge of
  the met grid, and a small 0.1° domain that particles leave early
- release heights above ground, above sea level (``kmsl=1``), and at 0.5 m
- winter (stable) and summer (convective) HRRR
- hourly footprints, and STILT-R's ``time_integrate=TRUE`` against one
  PYSTILT layer as long as the run
- a wind-error run (``siguverr=1`` m/s)
- cells with ``xres`` different from ``yres``, in both orders (synthetic particles)

The synthetic tests in
`tests/r_stilt/test_footprint_synth.py <https://github.com/jmineau/PYSTILT/blob/main/tests/r_stilt/test_footprint_synth.py>`_
feed hand-made particle tables to both implementations to test single code
paths: one Gaussian particle, cells on the grid boundary, the dateline, a
global grid, and the latitude scaling of the kernel width. They need R but
no meteorology or HYSPLIT, so they run anywhere R is installed:

.. code-block:: bash

   STILT_R_DIR=$PWD/stilt-r-src uv run pytest tests/r_stilt -m r_only

One STILT-R footprint is saved in the repository, so the unit suite checks
the gridding without R: ``tests/footprint/test_stilt_r_reference.py`` grids
30 synthetic particles over six hours
(``tests/fixtures/footprint_reference/particles.csv``) and compares every
cell with STILT-R's footprint of them (``stilt_r_foot.nc`` beside it) at
``rtol=1e-7``. A wrong kernel width fails it. The ``r_only`` test
``test_committed_reference_matches_stilt_r`` checks that the saved file is
still what STILT-R makes.

The same marker holds the settings test in
`tests/r_stilt/test_config_parity.py <https://github.com/jmineau/PYSTILT/blob/main/tests/r_stilt/test_config_parity.py>`_.
PYSTILT's HYSPLIT block has HYSPLIT's own defaults, and a new project's
config carries STILT-R's values where they differ
(:doc:`/guides/migration/stilt_r`). The test has STILT-R's ``write_setup()``
write ``SETUP.CFG`` from the values in its ``run_stilt.r`` and compares it,
entry by entry, with the one PYSTILT writes from the starter config. It runs
no HYSPLIT. The fidelity scenarios give their configs the same values.

What does not match
-------------------

- **The NetCDF layout.** STILT-R writes dimensions ``(x, y, time)`` with a
  fill value of ``-1``. PYSTILT writes CF-1.8 NetCDF with dimensions
  ``(time, lat, lon)``. Read PYSTILT files as ordinary CF NetCDF. Tools that
  expect STILT-R's layout will not read them.
- **The bounds of a projected grid.** STILT-R takes them in degrees,
  projects the two corners (``xmin``, ``ymin``) and (``xmax``, ``ymax``),
  and lays the cells out between them. PYSTILT takes them in the grid's
  own units, so the projected corners of a STILT-R grid give PYSTILT the
  same cells. A longitude/latitude box has curved edges in most
  projections, so STILT-R's rectangle leaves part of the box out (2 % of
  the UTM box -113° to -110.5°, 40° to 42°, three quarters of the cap north
  of 60° on a polar stereographic grid); in PYSTILT you choose the
  rectangle. The fidelity and ``r_only`` tests on a projected grid give
  STILT-R the longitude/latitude of PYSTILT's corners. Longitude/latitude
  grids are not affected.
- **The layer of a forward run's last row.** A particle row at ``age``
  minutes holds the step that ends there. STILT-R puts it in layer
  ``floor(age / tres)``, which is right backward (the row at -60 closes the
  first hour back) and one layer late forward: the row at +60 closes the
  first hour but lands in the second. A forward footprint then has a layer
  past the end of the run (three layers for a two-hour run in hourly layers,
  the last holding one minute), and 1/60 of each hour's footprint meets the
  next hour's flux. PYSTILT uses ``ceil(age / tres) - 1`` for a forward run,
  so a two-hour run has two layers. Backward runs are not affected.
  The ``forward`` scenario gives STILT-R its times a
  microsecond earlier so the two agree, and
  ``test_forward_layers_intentionally_differ_from_r`` guards the difference.
- **Smoothing on a projected grid.** The kernel width,
  ``0.06 * (var(x) + var(y))**0.25 * sqrt(|rtime| / 1440)``, is made for
  coordinates in degrees. STILT-R applies it to the projected coordinates,
  so on a grid in meters the kernel is a few meters wide and the footprint
  is hardly smoothed. On a 24 h run on 1 km UTM cells, STILT-R's footprint
  has a third of the nonzero cells of the same run on a 0.01° grid (9,771
  and 28,706), and PYSTILT's has 26,385. PYSTILT works the width out in
  degrees from the particles' longitudes and latitudes, as on a
  longitude/latitude grid, then multiplies it by the length of one degree
  of longitude at the particles' mean position, measured in the grid's
  projection and units. Each step's longitudes are first taken within 180°
  of that step's circular mean, so a cloud is measured as one wherever it
  is, on both sides of 180° included.
  The kernel is then as wide from east to west, on the ground, as on a
  longitude/latitude grid. On the projected grid it is round. On a
  longitude/latitude grid it is ``1 / cos(lat)`` times wider from north to
  south, because it has one width in degrees on both axes.
  The fidelity suite's UTM scenario compares unsmoothed footprints, and
  ``test_projected_smoothing_intentionally_differs_from_r`` guards the
  difference. Longitude/latitude grids are not affected.
- **The early-time interpolation on a projected grid.** In the first 100
  minutes, when the particles' median step is longer than a cell along
  either axis, both add positions between the output steps. STILT-R
  measures the step in degrees and compares it with ``xres`` and ``yres``
  in the grid's units, so on a grid in meters it never interpolates. On a
  24 h run on 100 m UTM cells, unsmoothed, STILT-R's rule gives a
  footprint with 12,341 nonzero cells, against 15,139 for the same run on
  a 0.001° grid, which does interpolate. PYSTILT measures the step on the
  projected grid, in its units and along its axes, and its footprint has
  14,563. It then
  interpolates as STILT-R does on longitude/latitude cells of the same
  size. The positions added are interpolated in degrees on any grid.
  ``test_utm_early_interpolation_intentionally_differs_from_r`` guards the
  difference. Longitude/latitude grids are not affected.
- **Smoothing a cloud near 180° on a global grid.** On a grid that goes
  all the way around (``xmin=-180``, ``xmax=180``), STILT-R leaves the
  particles' longitudes as HYSPLIT writes them, from -180 to 180. A cloud
  on both sides of 180° then has a variance of thousands of square degrees
  and gets a kernel many times too wide, and what the kernel spreads past
  ±180° is lost. For a cloud of 300 particles (standard deviation 0.3°, a
  day after release) on a 0.25° grid, a cloud at 175° covers 36 cells and
  keeps its whole footprint in both programs; at 179.9° STILT-R covers 1,242
  cells and loses 42 % of the footprint, and PYSTILT covers 34 cells and
  keeps all of it. PYSTILT takes the longitudes of each time step within
  180° of that step's mean longitude (the circular mean, so the seam is on
  the far side of the globe from the cloud) before it measures the spread.
  The cloud is measured as one wherever it is, and a real spread of 10° stays
  10°. PYSTILT also adds the smoothing that passes one edge of such a grid
  to the cells at the other edge, so the footprint of a cloud near 180° is
  the footprint of the same cloud anywhere else, shifted. The longitudes
  are unwrapped this way on every longitude/latitude grid, which also fixes
  a cloud around 0° on a wide grid that crosses 180°, where STILT-R's shift to 0° to 360° cuts the
  cloud in two. A grid whose cells do not fit 360° (0.7° cells leave 0.2°)
  has an edge, and smoothing is cut there as before. A cloud that is not
  cut by the seam is measured as before, bit for bit.
  ``test_global_grid_across_180_intentionally_differs_from_r`` guards the
  difference.
- **Particles across 180° from the edge of a regional grid.** Both programs
  pad the grid by the reach of the largest kernel, so particles just outside
  an edge smooth onto it. On a grid that ends at or near 180° (from -180° to
  -170°, or from 170° to 180°) STILT-R leaves the longitudes as written, so
  a particle at 179.9° is 360° from a grid that starts at -180° and is
  dropped. A cloud only on that side gives no footprint, and a cloud on both
  sides loses what was written on the far side. PYSTILT moves a longitude
  by a whole turn when that puts it on the padded grid, so the footprint is
  that of the same cloud and grid anywhere else. Particles already on the
  padded grid are not moved, so a grid whose padding does not reach 180°
  gets the footprint it got before, bit for bit.
  ``test_grid_edge_at_180_intentionally_differs_from_r`` guards the
  difference.
- **The longitudes of a global grid not written from -180°.** STILT-R
  labels the cells of any grid a whole turn wide from -180° to 180°. PYSTILT
  keeps the longitudes the grid is written with, as on any other grid: 0° to
  360° for a grid from 0° to 360°. The values are the same, a turn apart. A
  grid across 180° (``170`` to ``190``, or ``170`` to ``-170``) has STILT-R's
  longitudes, 170° to 190°: STILT-R shifts it to 0° to 360°, and PYSTILT moves
  the particles onto it by whole turns instead.
- **Grids written past ±180°.** A grid that passes 0° as well as 180° has no
  cells in STILT-R (``-10`` to ``190`` becomes ``350`` to ``190``), and a
  grid west of -180° (``-190`` to ``-170``) is not shifted, so its particles
  are dropped. PYSTILT makes a footprint on these as on any other. A grid
  wider than 360° is refused when it is made.
- **The early-time interpolation across 180°.** HYSPLIT writes longitudes
  from -180° to 180°, and STILT-R interpolates them as written, so a step
  from 179.99° to -179.97° is interpolated through 0°, and the positions
  added put part of that step's ``flux_sensitivity`` on the far side of the earth. On a
  global grid that is a misplaced footprint (0.5 % of it for 40 particles
  crossing 180° at 0.03° a minute on 0.01° cells); on a regional grid at
  180° the part is lost. On a grid STILT-R shifts to 0° to 360° the same
  happens to a particle that crosses 0°, and lands near 180°. PYSTILT interpolates
  each step the short way round and measures it that way when it decides
  whether to interpolate. A particle that takes no step across the seam is
  interpolated as before, bit for bit.
  ``test_early_interpolation_across_180_intentionally_differs_from_r``
  guards the difference.
- **The HNF correction of a release above sea level.** PYSTILT grows the
  plume from the release height above ground, so it needs ``zsfc`` in
  ``varsiwant`` for an MSL release. STILT-R grows it from the
  release height as given, which with ``kmsl=1`` is above sea level, so
  over high terrain its correction does nothing. The ``msl_altitude``
  scenario compares the uncorrected ``foot_no_hnf_dilution``, and
  ``test_msl_hnf_foot_intentionally_differs_from_r`` guards the difference.
- **The release heights of a column's particles.** HYSPLIT releases a
  column in slabs of equal depth, one per particle of a time step, and
  puts each particle at a random height in its slab; a release of a
  minute or less with ``numpar = 1000`` is one step of 1001 particles,
  the last cut by ``MAXPAR``. runtraj gives particle ``k`` the middle of
  slab ``k`` of those 1001, where HYSPLIT released it. STILT-R's ``xhgt``
  cuts the column into ``numpar`` slabs, so for the 0–1000 m ``column``
  scenario its heights are higher by ``(k - 0.5) / 1001`` m, up to 1 m at
  the top. The near-field correction grows the plume from these heights,
  so the corrected ``flux_sensitivity`` differs by up to 9e-4 (relative) in the 227
  rows it changes, all from the lowest 64 particles. The ``column``
  scenario compares the uncorrected ``foot_no_hnf_dilution``, which
  matches.
- **Untested inputs.** Runs longer than 24 h backward, latitudes above 80°,
  and grids finer than 0.001° have not been compared.
- **Other STILT-R commits.** The fidelity tests run only against the pinned
  commit. Once a month a workflow looks for newer upstream commits and opens
  a pull request that moves the pin (below).

Large-scale comparison
----------------------

Outside CI, PYSTILT was compared with STILT-R on 200 releases at the WBB
tower in the Salt Lake Valley, 2016 to 2024 (35 m above ground, 1000
particles, 24 h backward, HRRR, ``krand=2`` and ``seed=42``, the same v5.1.0
``hycs_std`` on both sides). For each release, the PYSTILT trajectory was
compared with a separate STILT-R ``calc_trajectory`` run, and the PYSTILT
footprint with STILT-R's ``calc_footprint`` of the same particles, at 0.01°,
0.05°, and 0.1°. All 200 releases matched. The comparison ran in June 2026,
on PYSTILT 0.1.0a4 and STILT-R ``0e290a6``.

.. list-table::
   :header-rows: 1

   * - Quantity
     - Agreement (worst of 200 releases)
   * - Trajectory, per particle
     - absolute ``1.0e-17``, relative ``5.6e-16`` (float64 round-off)
   * - Footprint, per-cell relative difference
     - median ``~2e-8``, max ``~6e-8``
   * - Footprint nonzero cells
     - identical (for example 250,644 cells at 0.01°)
   * - Footprint total
     - relative ``~2e-8``

The trajectories are identical, so the footprint differences come only from
the order in which floating-point sums are added. The relative difference is
the same for small cells (under 0.01 % of the peak) as for large ones.
Footprints are stored as ``float32``, whose precision is about ``1.2e-7``, so
the two outputs agree to the precision the file can hold. The mass-weighted
relative difference, which is what an inversion sums over, is also about
``2e-8``.

Reading the same met files on both sides over the full date range needs the
``find_met_files`` fix in the pinned STILT-R commit. HRRR archives can hold
the same file both at the top level (as a symlink) and in a ``YYYY/MM/``
subdirectory, and older STILT-R listed it twice. The pinned commit also
lists the next met file for a run that ends partway through a file
(`uataq/stilt#149 <https://github.com/uataq/stilt/pull/149>`_), as PYSTILT does.

The releases are in ``tests/r_stilt/wbb/releases.csv``, and
``tests/r_stilt/wbb/compare.py`` reruns the comparison with the current code
and the pinned STILT-R commit. It needs what the fidelity tests need, and
HRRR ARL files for 2016 to 2024 named as NOAA's archive names them. Each
call compares one release, so a scheduler can run them at once; from the
repository root:

.. code-block:: bash

   python -m tests.r_stilt.wbb.compare 0 --met-dir /data/hrrr --out results
   python -m tests.r_stilt.wbb.compare --summary results   # the worst of each quantity

Rerun in December 2026 on three of the releases (rows 0, 100 and 150),
against STILT-R ``278b1ef6``, it gave particles that differ by round-off
(relative ``4.7e-16``), the same nonzero cells, cells within ``6.0e-8`` and
totals within ``1.3e-7``.

Moving to a newer STILT-R commit
--------------------------------

On the 2nd of each month the Upgrade STILT-R workflow
(``.github/workflows/stilt-r-upgrade.yml``) looks for ``uataq/stilt`` commits
after the pin. When one touches a file the comparison runs (anything in
``r/src/``, which the R helpers source whole, ``bin/linux_x64/hycs_std``, or
``exe/``), it opens the ``chore/stilt-r-upgrade`` pull request, which moves
the pin to the newest commit, sets "Last verified", lists the upstream
commits, and starts the STILT-R parity workflow on its branch. Commits that touch
only other files open nothing. Merge the pull request when STILT-R passes;
when a fidelity test fails, work through the steps below on its branch.

To move the pin by hand:

#. Change ``STILT_R_SHA`` in ``.github/workflows/stilt-r.yml``.
#. Run the fidelity tests locally:

   .. code-block:: bash

      git clone https://github.com/uataq/stilt stilt-r-src
      git -C stilt-r-src checkout NEW_SHA   # the commit to pin
      STILT_R_DIR=$PWD/stilt-r-src STILT_TEST_MET_DIR=tests/met_cache \
        uv run pytest tests/r_stilt/ -v -m fidelity

#. If every scenario passes at the current tolerances, commit the change and
   update "Last verified" above. If only ``test_committed_reference_matches_stilt_r``
   fails, STILT-R's footprint changed: rerun
   ``tests/fixtures/footprint_reference/make_reference.py`` with ``STILT_R_DIR``
   set and commit the new ``stilt_r_foot.nc`` with the pin.
#. If a scenario fails, diff ``calc_footprint.r``, ``permute.f90``, and
   ``calc_trajectory.r`` between the two commits to find the upstream change.
   Then do one of the following:

   - make the same change in PYSTILT,
   - loosen that scenario's tolerance, with a comment saying why, or
   - stay on the old commit.

Files to diff on every bump
---------------------------

These STILT-R files determine the numbers PYSTILT is compared against:

- ``r/src/calc_footprint.r``: footprint kernel and gridding
- ``r/src/calc_trajectory.r``: the HYSPLIT wrapper, random seed, and ``krand``
- ``r/src/calc_plume_dilution.r``: the near-field plume correction (``hnf_plume``)
- ``r/src/permute.f90``: the Fortran loop that adds each particle's kernel to
  the grid

The R helper scripts in ``tests/fixtures/r_helpers/`` call these files for
the synthetic tests. They may need updating if a function signature changes
upstream.
