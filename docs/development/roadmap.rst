Roadmap
=======

.. note::

   PYSTILT is alpha software (the ``0.1.0a`` series). The public API may
   change between releases until v1.0.

What works
----------

These parts are covered by the test suite:

- Footprints from HYSPLIT's particles that match `uataq/stilt
  <https://github.com/uataq/stilt>`_ (STILT-R) at ``rtol=1e-7`` per cell
  (:doc:`stilt_r_parity`)
- ``flux_sensitivity`` computed from the met files for a model that writes only
  positions, so its particles make footprints
  (:func:`stilt.footprint.add_foot`). Such a footprint has no near-field
  correction, and :doc:`validation` says how far it moves.
- The mixed-layer height of a computed ``flux_sensitivity``: the met's ``PBLH``,
  HYSPLIT's Richardson-number method (``kmixd: 3``), or a fixed depth, with
  a minimum (``pbl_height``, ``pbl_height_min``). HYSPLIT's ``kmixd: 1`` and
  ``2`` are not ported.
- A web-map image of each footprint, as a second stage
  (:class:`stilt.footprint.MapStage`), for longitude/latitude footprints
- Reading the ``by-id`` output of STILT-R and X-STILT as releases, particles,
  and footprints (:func:`stilt.migration.read_stilt_r`), and importing it
  into an output directory, where a ``stilt-r`` variant reads it
  (:func:`stilt.migration.import_stilt_r`)
- Exports to other tools: the particles as CF-1.10 trajectories for trajan
  and cf-xarray (``particles.stilt.to_cf_trajectories``), and a footprint in
  openghg's PARIS format (``foot.stilt.to_paris``)

Footprints can also be summed onto other geometries. A footprint is computed
on a rectangular grid and then summed onto a :class:`stilt.Grid`, a
:class:`stilt.Mesh` (from shapefiles, H3 hexagons, or windows around points),
or :class:`stilt.Zones` (groups of cells), using cached overlap weights.
``Mesh.to_grid`` picks a grid for a geometry, the ``geometry``
footprint setting names one in YAML, and ``sim.calc_footprint`` makes
new footprints from saved particles. A footprint's time layers are an hour
long by default, and ``tres`` sets another length, such as ``15min``
for EM27/SUN data or a day for a coarse inversion.

The particle runs are `runtraj <https://jmineau.github.io/runtraj/>`_'s:
projects and variants, reruns that skip finished simulations, running on
this machine, as a Slurm or PBS job array or a Kubernetes Job, every hour
for a ``sites.csv``, outputs on object stores, the met files, and transport
models other than HYSPLIT, named by import path.

Most new work is on column and slant-column workflows for satellite and
ground-based instruments (see *Future plans* below).

Column and satellite science (from X-STILT)
--------------------------------------------

`X-STILT <https://github.com/uataq/X-STILT>`_ extends STILT for column and
slant-path satellite retrievals. PYSTILT ports X-STILT's ideas for handling
observations and weighting columns. It does not try to match every X-STILT
feature.

.. list-table::
   :header-rows: 1
   :widths: 60 20

   * - Feature
     - Status
   * - ``stilt.observations`` helpers (overpass grouping, sounding selection, jitter, slant geometry)
     - Implemented
   * - Column release support
     - Implemented
   * - Averaging-kernel and pressure-weighting particle transforms
     - Implemented
   * - First-order lifetime decay transform
     - Implemented
   * - Dry deposition transform (``dry_deposition``)
     - Implemented
   * - Oxidation transform (``oxidation``) and ``survival`` for any loss rate
     - Implemented
   * - Declarative transforms in config YAML (default or per variant)
     - Implemented
   * - Slant-column release support
     - Implemented (see the *Slant Columns* guide)
   * - Slant altitudes from a retrieval's pressure levels (``pressure_altitudes``)
     - Implemented
   * - User-defined transforms via ``class: my.module.Class``
     - Implemented
   * - Per-sounding averaging kernels in batch runs (``averaging_kernel`` with ``table:``)
     - Implemented
   * - A release and a kernel for each sounding (``releases_from_soundings``, ``project.add_table``)
     - Implemented
   * - Product readers (OCO-2/3, TROPOMI, TCCON, EM27/SUN from GGG or PROFFAST)
     - Implemented (see *Reading Retrieval Products*); other instruments as one module each
   * - Transport error on the modeled enhancement (``sim.transport_error``)
     - Implemented
   * - Transport error over a selection, averaging every realization that has run (``project.transport_error``)
     - Implemented
   * - Modeled enhancement from a flux field (``foot.stilt.enhancement``)
     - Implemented
   * - Background from a mole-fraction field at the trajectory endpoints (``sim.background``)
     - Implemented
   * - The retrieval's prior term in a modeled column (``modeled_column``)
     - Implemented
   * - Satellite-derived plume background (forward trajectories)
     - Implemented (see :ref:`plume-background`)
   * - Forward runs (positive ``n_hours``) for plume and dispersion studies
     - Implemented (see :ref:`plume-background`)
   * - Emission-error propagation to the modeled enhancement
     - A recipe on ``foot.stilt.enhancement`` (see the *Transport Error* guide); the
       correlated case is fips's ``prior_obs_error``
   * - Inventory readers
     - Out of scope; a flux field is an xarray array

Mobile measurements
-------------------

.. list-table::
   :header-rows: 1
   :widths: 60 20

   * - Feature
     - Status
   * - Releases along the track of a car, train, aircraft, or ship, and each measurement's release (``releases_from_track``)
     - Implemented (see the *Mobile Measurements* guide)

Future plans
------------

In priority order:

1. Readers for the instruments people bring, such as MethaneAIR/MethaneSAT. Which ones come first depends on who is using
   column releases.
2. A YAML form for :class:`stilt.Zones`, so the ``geometry`` footprint
   setting can name groups of cells.
