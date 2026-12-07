Architecture
============

How PYSTILT is put together on top of `runtraj
<https://github.com/jmineau/runtraj>`_, and the implementation details of
what STILT adds to the particles that are easy to break. A PYSTILT project is
a runtraj project whose ``stages`` block names the footprint, so the
project, its config, the releases, the output directory, the settings
records, how a run goes, how finished work is tracked, and the notes on
met that ran out, HYSPLIT's seed and pressure weighting are on
:doc:`runtraj's architecture page <runtraj:development/architecture>`;
line sources and release heights are in its :doc:`HYSPLIT
<runtraj:reference/hysplit>` and :doc:`particle table
<runtraj:reference/particles>` references. This page is for contributors and for
anyone building on PYSTILT. ``AGENTS.md`` at the repository root has the
short version and the rules a change must keep.

The design in brief
-------------------

The classes a STILT user holds, ``stilt.Project`` and ``stilt.Simulation``,
are the particle part's ``runtraj.project.Project`` and
``runtraj.simulation.Simulation`` with STILT's reads added
(``stilt.project``, ``stilt.simulation``): ``footprints``,
``jacobian`` and ``transport_error`` on the project; ``footprint``,
``has_footprint``, ``calc_footprint``, ``background``, ``transport_error``
and ``plot`` on a simulation. They change nothing they inherit, which a test
holds, with two exceptions, both on the project and neither a read:
``stilt.Project.simulation`` returns a ``stilt.Simulation`` (the particle
part's, with the reads; the two compare equal), and ``stilt.Project.init``
writes STILT-R's HYSPLIT values into a new project. The particle part has
no hook for a subclass.
The workers and the stages use the particle part, and nothing on disk names
the subclasses, so ``runtraj.project.Project(path)`` opens the same project.

``stilt.__all__``, plus the ``__all__`` of each subpackage, is the public
surface. Everything else is internal and can change.

Module map
----------

The particle runs are `runtraj <https://github.com/jmineau/runtraj>`_'s:
the project, its config, the releases, the output directory, the settings
records, the stage protocol, the worker and the runner, the transport
models, and the particle table. Its ``AGENTS.md`` has its module map. What
this page says about them describes a PYSTILT project, which is a runtraj
project whose ``stages`` block names the footprint.

.. code-block:: text

   src/stilt/
     cli.py             the stilt command: stilt init, which writes the
                        starter config, and runtraj's commands
     project.py         stilt.Project: runtraj's Project with a selection's
                        footprints, Jacobian and transport error; init
                        writes STILT-R's values
     simulation.py      stilt.Simulation: runtraj's Simulation with the
                        footprint, calc_footprint, the background, the
                        transport error, and plot
     particles.py       the .stilt pandas accessor, registered: runtraj's
                        methods and enhancement
     visualization.py   the plots of a footprint and of a simulation
     migration.py       read_stilt_r: STILT-R and X-STILT by-id output as
                        releases, particle tables, and footprints;
                        import_stilt_r writes it into an output directory
                        with the settings its files record; StiltRModel,
                        the stilt-r model of those runs, named by its
                        import path, which runs nothing
     background.py      background: the mole fraction at a release from a
                        field sampled where the particles end (sim.background)
     transport_error.py transport_error: the transport error of the
                        enhancement, one release or a selection in threads
     footprint/         the footprint (a DataArray)
       config.py        FootprintConfig and the geometry specs; the record
                        of a footprint's settings
       stage.py         FootprintStage, the stage a stages: block names:
                        reads the geometry, grids the particles, and writes
                        the footprint file
       gridding.py      calc_footprint, as STILT-R's (fidelity-guarded)
       aggregation.py   aggregate and jacobian: footprints summed onto other
                        geometries, with time binning and target weights
       io.py            footprint files and CF-1.8 NetCDF; open_footprints;
                        store_footprint (one made elsewhere, as an import)
       foot.py          add_foot (flux_sensitivity for a model that writes none, or
                        with pbl_height) and the near-field plume correction,
                        which the stage applies before gridding;
                        footprint_particles, which flux_sensitivity a
                        footprint uses
       targets.py       the geometries footprints are summed onto (Mesh,
                        Zones), the overlap weights, and to_grid
       accessor.py      the .stilt xarray accessor
       grid.py          Grid, the raster a footprint is made on: bounds,
                        cell size and CRS
       maps.py          MapStage, a stage that draws each footprint as an
                        image for a web map
       _paris.py        footprints in openghg's PARIS format
                        (foot.stilt.to_paris)
     exceptions.py      EmptyFootprint, the exception PYSTILT adds to runtraj's
     _paths.py,         copies of the few path and map helpers runtraj
     _plotting.py       keeps private
     _optional.py       import_optional: imports an extra's package, or
                        raises naming the extra
     observations/      the X-STILT port: product readers and SOUNDING_SCHEMA,
                        overpass grouping and sounding selection, slant
                        geometry and releases_from_soundings, modeled_column,
                        plume backgrounds; releases_from_track for the
                        track of a moving platform; arrays in, plain
                        values out

   tests/               pytest; folders follow src/stilt (footprint/,
                        observations/); integration/ holds the end-to-end
                        runs, r_stilt/ the STILT-R comparisons, and fixtures/
                        the factories and helpers tests share

How a run goes
--------------

A run goes as runtraj's does. The footprint is the one stage PYSTILT has
(``stilt.footprint.FootprintStage``): the worker runs it after the
particles, and it writes one footprint file per release, which the worker
moves into place.

The observation-driven path sits above this. A reader yields a DataFrame of
soundings, ``stilt.observations`` helpers thin and group it, and each row
becomes a release (``releases_from_soundings``, which also gives the kernel
table, kept with ``project.add_table``). Then ``add_releases`` and a run go
as usual. Observation logic stays out of ``project.py``.

.. _finished-work:

How PYSTILT tracks finished work
--------------------------------

As runtraj does, by the result files. For a variant with a footprint a
simulation is complete when its particle file and its footprint file
exist (:attr:`stilt.Simulation.is_complete`). A footprint that no particle
reached is a file with no rows, marked ``stilt:empty: true`` in its
metadata, and it counts. The footprint's settings record holds the
footprint config, its grid, and the hash of the geometry the grid was
derived for; hashed with the particles' hash, it names the folder in the
``footprint/`` tree.

Import layers
-------------

The import contract in ``pyproject.toml``, checked by ``lint-imports`` in CI
(``just imports``), holds this shape. One ``layers`` contract lists every
top-level module from the CLI down to ``exceptions``. A module imports only
the layers below it. The contract is exhaustive, so a new top-level module
fails until it is placed. ``stilt.migration`` sits above the footprint,
because ``import_stilt_r`` writes footprints into an output directory.

The line between the particle runs and what STILT adds on top of the
particles is the line between two packages: runtraj imports nothing of
``stilt``, and reaches the footprint stage and the ``stilt-r`` model by the
import path ``config.yaml`` names.

Configuration
-------------

``config.yaml`` is runtraj's (its architecture page, "Configuration"). What
PYSTILT adds:

- HYSPLIT's settings default to HYSPLIT's own values in runtraj. STILT-R's
  values are PYSTILT's side: :data:`stilt.project.STILT_R_HYSPLIT`, which
  ``stilt init`` (the starter config) and ``stilt.Project.init`` write into
  the ``hysplit`` block where it gives none, so what a project runs is in
  its file. ``run_trajectories`` and a hand-written config get HYSPLIT's. A
  run records the resolved values, so a config that gives STILT-R's values
  names the same settings folder as the old defaults did, while an unset
  setting is recorded as ``null``.
- A ``stages`` block names what is made from each simulation's particles
  by its ``class``. The footprint, ``stilt.footprint.FootprintStage``, is
  the one stage, and its block holds the ``FootprintConfig`` fields. A stage
  runs for every variant; a variant changes its settings under its own
  ``stages`` key (``grid`` merges field by field) or sets it to null for
  particles only. A footprint left with neither a grid nor a geometry is an
  error.
- A stored particle file holds what the model wrote. The footprint's own
  fields say what is done with it afterwards: ``hnf_plume`` (the near-field
  correction, applied when a footprint is made), and ``footprint_depth``,
  ``pbl_height`` and ``pbl_height_min``, with which the footprint stage
  computes ``flux_sensitivity`` when it needs one (``pbl_height`` set, or particles
  without ``flux_sensitivity``) and stores it nowhere. On the model's own ``flux_sensitivity`` the
  stage's ``resolve`` takes the run's ``veght`` as ``footprint_depth``, for
  the near-field correction and the record, and refuses a different one
  written in the config. So variants that differ only in how ``flux_sensitivity`` is
  computed share one run, and no stage sets a model setting.
- ``FootprintConfig`` is in ``stilt.footprint.config``. Particle transforms
  are runtraj's (``runtraj.transforms``), declared as a footprint setting,
  a default or per variant. Each multiplies the particles' ``weight``, and
  the footprint, background and transport error multiply ``flux_sensitivity`` by it
  (``stilt.footprint.foot._weighted``).

Implementation notes
--------------------

Results are plain data
^^^^^^^^^^^^^^^^^^^^^^

``sim.footprint`` is an xarray DataArray, as ``sim.particles`` is runtraj's
DataFrame, and PYSTILT's methods on both live in ``.stilt`` accessors. A
footprint carries its release id as a scalar coordinate (kept through
arithmetic) and the full release and settings as attributes
(``stilt_release``, ``stilt_footprint``), which the accessor reads. It is a
``cached_property`` of a frozen value, as the particles are: a missing file
raises ``FileNotFoundError`` and is never cached, ``None`` is only for final
states (no grid, an empty footprint), and ``has_footprint`` tests presence.
``footprints``, ``jacobian`` and ``transport_error`` on ``Project`` work
from a selection as runtraj's bulk methods do, and open a file per row
because the file's contents are the answer.

Empty footprints
^^^^^^^^^^^^^^^^

When no particle reaches the grid, ``calc_footprint`` raises
``EmptyFootprint`` and the footprint stage writes a footprint file
with no rows, marked ``stilt:empty`` in its metadata. ``sim.is_complete`` and
``sim.has_footprint`` are true, ``sim.footprint`` is ``None``, and
``project.footprints()`` gives it no row and lists it in ``attrs["empty"]``.
PYSTILT never synthesizes a zero-valued footprint for it: a zero enhancement
would flow into a comparison or an inversion unnoticed.

The seed in the fidelity tests
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

runtraj writes ``seed`` to ``SETUP.CFG`` mapped, not as given (its
architecture page, "The HYSPLIT seed"). Realization 0, and a single
wind-error variant, use the default seed, as STILT-R's error run does. The
``winderr`` fidelity scenario (an ``hrrr-err`` variant) relies on this, and
the R fidelity fixture applies the same seed mapping.
