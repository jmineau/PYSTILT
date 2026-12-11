Checking A Run
==============

A batch of thousands of runs is quick to start and slow to find wrong. We
run ``stilt check`` before every batch, because it finds the common mistakes
in the inputs in seconds, and ``stilt status`` after, because it says which
simulations need another look and why. When a footprint finishes but looks
wrong, the last section lists what to check, in order.

.. This page runs when the docs are built, on the sample project of
   docs/_ext/docs_examples.py (four releases, all complete).

.. ipython:: python
   :suppress:

   import os

   import docs_examples

   docs_cwd = docs_examples.temp_workdir(sample=True)

Before a run
------------

Most failures of a new project come from its inputs: a met folder with a
typo, met files that miss some release's hours, a release off the grid.
``stilt check`` reads the project's files and the headers of the met files,
and runs and downloads nothing:

.. code-block:: text

   $ stilt check ./my_project
   Project: /data/my_project  releases=3
   Variants: hrrr (met hrrr, footprint), hrrr-err (met hrrr, particles only)

   check      variant         release                         message
   met_files  hrrr, hrrr-err  202107150600_-111.848_40.766_10  no met file for 2021-07-14 12:00
   met_files  hrrr, hrrr-err  202107150700_-111.848_40.766_10  no met file for 2021-07-14 12:00
   met_files  hrrr, hrrr-err  202107150600_-114.2_40.766_10    no met file for 2021-07-14 12:00
   grid       hrrr            202107150600_-114.2_40.766_10    longitude -114.2 and latitude 40.766 are outside the footprint grid (-113 to -110.5 longitude, 40 to 42 latitude)

   Found 4 problems: met_files 3, grid 1

Here three releases need a met file from 12:00 on 14 July that is not in
the met folder, and one release lies west of the footprint grid. Variants
that share what a check looks at share its rows. The command exits with 0
when it finds nothing and 1 when it lists anything, so a batch script can
stop on it.

.. list-table::
   :header-rows: 1
   :widths: 18 42 40

   * - Check
     - What it found
     - What to do
   * - ``releases``
     - The project has no releases: ``releases.csv`` is missing or holds
       only its header, as ``stilt init`` writes it.
     - Add releases (:doc:`releases`).
   * - ``model``
     - No ``exec/hycs_std`` in ``directory``, or one that is not
       executable; without ``directory``, no ``hycs_std`` on ``PATH``.
     - Get HYSPLIT and set ``directory`` or ``PATH``
       (:doc:`../getting_started/installation`).
   * - ``release_refused``
     - The transport model cannot run a release. HYSPLIT cannot run a
       ``MultiPointRelease`` whose points share a latitude and longitude: it
       takes them for one vertical line source. The message says why for
       each release.
     - Use a ``ColumnRelease`` for a vertical column, or one
       ``PointRelease`` per height (:doc:`releases`).
   * - ``setting_refused``
     - The transport model would ignore or change a setting without a
       word, such as ``krand`` 10 to 13 before HYSPLIT 5.1.0, or a
       ``varsiwant`` that asks for ``dswf`` before 5.2.0. One row, with no
       release, since the setting refuses every release.
     - Change the setting, or use a newer HYSPLIT.
   * - ``met_directory``
     - A met's ``directory`` does not exist or holds no ARL file.
     - Correct ``directory`` under ``mets:``. A met with ``download`` makes
       its folder when a run needs it, so it is not checked.
   * - ``met_files``
     - A release's run needs a met file that is not there, or files of two
       products hold one of its times. The message names the hours or the
       two files.
     - Add the files, or keep each product in its own folder
       (:doc:`meteorology`).
   * - ``met_count``
     - A release's run needs more met files than HYSPLIT reads at once
       (128).
     - Use files that each hold more hours, or shorten the run.
   * - ``met_domain``
     - With the crop off, a release lies outside the grid of the met files
       its run starts in, where HYSPLIT cannot start particles ("source
       point off grid"). The grid is read from a file's header.
     - Use met files whose domain holds the release, or move the release.
   * - ``met_crop``
     - With ``subgrid_enable`` on, a release lies outside
       ``subgrid_bounds``, where HYSPLIT cannot start particles.
     - Widen ``subgrid_bounds`` to hold the whole run, not only the
       footprint grid.
   * - ``met_periods``
     - A file the releases need holds one time period, which HYSPLIT
       cannot read.
     - Use files that each hold at least two time periods.
   * - ``met_cut``
     - A file the releases need ends partway through a time step, so it
       is damaged.
     - Download or crop the file again.
   * - ``grid``
     - A release lies outside the variant's footprint grid, so only
       particles that travel into the grid add to its footprint.
     - Widen the grid. A release meant to lie outside it, such as one far
       downwind, is still listed.
   * - ``kernel_table``, ``kernel_missing``, ``kernel_unused``
     - The ``averaging_kernel`` table is missing, lacks a column, has no
       kernel for a release, or has one for an id that is no release.
     - Make the table with ``project.add_table("kernels", table)``
       (:func:`~stilt.averaging_kernel_table`). Ids that differ
       from the releases' in a digit were made from other coordinates.
   * - ``oxidant_file``
     - The ``oxidation`` transform's ``oxidant`` file does not exist, cannot
       be read, or lacks the variable it names.
     - Correct the path (relative to the project folder) or ``variable``.
   * - ``terrain_height``
     - The transport model is not asked for ``terrain_height`` (HYSPLIT's
       ``zsfc``), and a release given above sea level
       (``altitude_ref="msl"``) needs it for the near-field correction or
       pressure weighting (one row, from the footprint), or for the release
       heights of a multipoint release (one row, from runtraj). Each row
       says why.
     - Add ``zsfc`` to ``varsiwant`` before the runs. It is a run setting,
       so adding it later makes the particles again in a new folder.

A transform of your own can add rows of its own (:doc:`transforms`,
"Writing your own transform"). ``stilt check`` reads the headers of the met
files, not every record, so a file damaged in the middle passes and fails
the run that opens it.

In Python, ``project.check()`` returns the same table, one row for each
thing found. It is empty for the sample project, which has everything its
runs need:

.. ipython:: python

   import stilt

   project = stilt.Project("./my_project")
   project.check()

The table is a pandas DataFrame, so ``problems[problems.check ==
"met_files"]`` selects the releases that lack met files.

Where each simulation stands
----------------------------

``stilt status`` counts the simulations of a project by state and the
failed ones by reason:

.. code-block:: text

   $ stilt status ./my_project
   Project: /data/my_project  total=1200  complete=1150  failed=42  interrupted=0  pending=8
   failed: MET_COVERAGE 34, TIMEOUT 8  (why: each one's .failure.yaml, under /data/output/logs)
   Output: /data/output
     particles  settings=hrrr-5d01e7  1,150 files  hrrr
     footprint  settings=hrrr-93278c  1,150 files  hrrr

In Python, ``project.status()`` has one row per simulation, so you can
select the failures and read why:

.. ipython:: python

   status = project.status()
   status.state.value_counts()
   status[status.state == "failed"][["release", "variant", "reason", "message"]]

Every simulation of the sample project is complete, so there are no
failures to list. The state comes from the files in the output directory,
so it is the same whoever asks:

.. list-table::
   :header-rows: 1
   :widths: 15 45 40

   * - State
     - What it means
     - What to do
   * - ``complete``
     - Its result files exist: the particles, and the footprint when the
       variant has a grid.
     - Nothing. A rerun skips it.
   * - ``failed``
     - The last run failed, and a failure record says why (below).
     - Fix the cause and run again. Only the unfinished simulations run.
   * - ``interrupted``
     - The run started and was stopped before it finished: a time limit,
       preemption, Ctrl-C, or a lost connection.
     - Run again. A Slurm task that gets its two-minute warning is put
       back in the queue.
   * - ``pending``
     - It has not run yet, or its particles exist and its footprint does
       not.
     - Run the project.

``stilt run`` exits with 0 when all its simulations are complete, 1 when
some failed and 3 when some were interrupted, so a script or a scheduler
can rerun on 3 and stop to look on 1 (:ref:`exit-codes` lists every code).

Why a simulation failed
-----------------------

A failed simulation does not stop the others. The worker writes a failure
record beside the run's log and goes on, and ``sim.failure`` reads it:

.. code-block:: pycon

   >>> sim = project.simulation(release_id, "hrrr")
   >>> sim.failure
   {'stage': 'particles', 'reason': 'MET_COVERAGE',
    'message': 'HYSPLIT: start point not within (x,y,t) any data file',
    'time': '2026-10-03T21:14:05+00:00'}

``stage`` says whether the transport model failed (``particles``, which fails
every variant that shares those particles) or only this variant's footprint
(``footprint``). ``message`` is the line of the log that says what went
wrong. Three reasons cover most failures:

``MET_COVERAGE``
   The meteorology does not cover the run: a file is missing or damaged, or
   the met ran out partway. The message names the file or the hours.
   Download or crop the file again, or add the missing hours. A release
   outside the met's grid fails this way too, and the message says so
   (check the sign of its longitude).

``EXIT_STATUS``
   HYSPLIT was killed or exited with an error. A ``SIGKILL`` that nothing
   in PYSTILT sent is often the out-of-memory killer, so ask for more
   memory per task or run fewer releases at once.

``TIMEOUT``
   The run took longer than ``timeout`` under ``execution:``. Raise it, or
   look for a slow node or a met file read over a slow filesystem.

Every reason, with what to do, is in runtraj's
:doc:`HYSPLIT reference <runtraj:reference/hysplit>` ("Failure reasons"). An error that is not a known reason is recorded by its class,
such as ``ValueError``, with its traceback. That is usually a bug, and worth
reporting.

``sim.log`` is the transport model's log. A failed run's workdir, the folder
HYSPLIT ran in, is kept under ``scratch/`` in the output directory, and
``sim.kept_workdir`` says where. For HYSPLIT it holds ``CONTROL``,
``SETUP.CFG`` and ``MESSAGE``, enough to rerun ``hycs_std`` by hand. Set
``keep_workdir: true`` under ``execution:`` to keep every run's workdir.

Empty footprints
----------------

Sometimes a run succeeds but no particle reaches the footprint grid. The
footprint is then empty, and the simulation is complete, so reruns skip it:

.. code-block:: python

   sim.has_footprint            # True
   sim.footprint is None        # True: no particle reached the grid

An empty footprint is not a footprint of zeros. The transport never
connected the release to your grid, so treat it as missing in a comparison
or an inversion. ``project.footprints()`` lists the empty ones in
``attrs["empty"]``, and a Jacobian in ``H.empty``. If there are many, the
grid is too small or not upwind: plot the particles (below) and widen it.

My footprint looks wrong
------------------------

Start from the particles, because a map of them shows where the air came
from whatever the footprint grid:

.. ipython:: python

   sim = project.simulation("202101150800_-111.848_40.766_10", "hrrr")

   @savefig checking_particles.png width=6in
   sim.particles.stilt.plot.map();

   @savefig checking_footprint.png width=6in
   sim.footprint.stilt.plot.map();

.. ipython:: python
   :suppress:

   os.chdir(docs_cwd)

The particles of this run went north-northwest up the valley until they
reached the northern edge of the cropped met files, where they stopped, and
the footprint covers the hours before that. Then check, in order:

The time
   Release times are UTC. A time in local time shifts the release, and
   with it every trajectory.

The release height
   Altitudes are above ground unless the release says
   ``altitude_ref="msl"``. A tower inlet given above sea level as if above
   ground starts the particles high above the boundary layer, so the
   footprint is weak and far away.

The grid
   Particles that leave the grid add nothing, so a footprint cut off at an
   edge needs a wider grid.

The length of the run
   ``n_hours`` sets how far back the particles go. Particles also stop
   early when they all leave the met's domain or its crop, and the run is
   still complete. ``sim.particles["age"].abs().max() / 3600`` is how many
   hours they went. If that is short and the footprint needs more, widen
   ``subgrid_bounds``.

The number of particles
   Few particles give a patchy footprint, so raise ``numpar``. We use 1000
   for a tower.

The near-field correction
   ``hnf_plume`` (on by default) corrects the footprint close to the
   release, where particles have not yet mixed through the boundary
   layer. It is a footprint setting, so a variant with ``hnf_plume: false``
   shares your variant's particles and runs no transport model; its
   footprint shows how much of yours is near the release.

The units
   Footprints are in ppm per (µmol m⁻² s⁻¹), per time layer (an hour unless
   ``tres`` says otherwise; :ref:`time-layers`).

PYSTILT's footprints match STILT-R's to a relative 10⁻⁷ per cell
(:doc:`../development/stilt_r_parity`). If yours differ from a STILT-R run
of the same release, compare the settings first: :doc:`migration/stilt_r`
has STILT-R's names.
