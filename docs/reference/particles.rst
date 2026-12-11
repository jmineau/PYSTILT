The Particle Table
==================

.. currentmodule:: runtraj.particles

A transport model run gives one table: a row per particle per output step.
Everything after the run reads it: the footprint, the near-field
correction, the transforms, the plots, and the particle files in the output
directory. ``sim.particles`` and :func:`stilt.run_trajectories` return it as
a pandas DataFrame. :doc:`layout` says how a particle file stores it.

Every table has five columns, :data:`PARTICLE_SCHEMA`:

.. list-table::
   :header-rows: 1
   :widths: 14 22 64

   * - Column
     - Units
     - Meaning
   * - ``particle``
     - none
     - Particle number, from 1 to ``numpar``. A particle keeps its number
       for the whole run. HYSPLIT and STILT-R call it ``indx``. Stored as
       int32 and read back as float64.
   * - ``age``
     - seconds
     - Time since release. Negative for a backward run, positive for a
       forward one. HYSPLIT and STILT-R call it ``time`` and write it in
       minutes. Stored as whole seconds, int32, and read back as float64.
   * - ``lon``
     - degrees east
     - Longitude of the particle (HYSPLIT's ``long``).
   * - ``lat``
     - degrees north
     - Latitude of the particle (HYSPLIT's ``lati``).
   * - ``zagl``
     - m
     - Height of the particle above ground.

A footprint also needs ``flux_sensitivity``:

``flux_sensitivity``
   The particle's sensitivity to surface fluxes accumulated over the output
   step, in ppm per (µmol m⁻² s⁻¹): the time the particle spent in the
   surface layer, divided by the depth the flux is mixed through times the
   mean air density below it (Lin et al., 2003). The surface layer is a
   fraction of the mixed layer, or that many meters when the number is more
   than 1: HYSPLIT's ``veght`` for HYSPLIT's own ``flux_sensitivity``, the footprint's
   ``footprint_depth`` for one PYSTILT computes. Above it ``flux_sensitivity`` is zero.
   :func:`stilt.calc_footprint` adds each particle's ``flux_sensitivity`` into its grid
   cell and divides by the number of particles.

Where ``flux_sensitivity`` comes from:

- **HYSPLIT** computes it in STILT mode, as STILT-R's runs do, when
  ``varsiwant`` has ``foot`` (the default), with its ``veght``. PYSTILT
  keeps it as written.
- **Particles with no** ``flux_sensitivity``, such as those of a model that writes only
  positions, get it from the footprint stage when it makes the footprint
  (:func:`stilt.footprint.footprint_particles`, which calls
  :func:`stilt.footprint.add_foot`), from ``zagl``, ``mixed_layer_height``, the output step, and the
  pressure drop from the ground to the surface layer's top in the met files
  the run read. PYSTILT's log says so. A particle counts for the whole step
  when it ends the step inside the layer, where HYSPLIT counts the time
  it spent there. When the model wrote no ``mixed_layer_height``, the met's
  boundary-layer height (``PBLH``) is used, unless ``pbl_height`` says
  otherwise. :doc:`/development/validation` says how far this moves a
  footprint.

A ``flux_sensitivity`` PYSTILT computes is stored nowhere: the particle file keeps what
the model wrote, and each footprint computes it again. It reads the met
files at the paths the particle file records (``runtraj:met_files``), so
they must still be there when the footprint is made, and when
``sim.calc_footprint`` or the transport error makes one later. Keep the
met files where the run read them for as long as you may remake a
footprint from those particles. A footprint made from HYSPLIT's own
``flux_sensitivity`` needs no met files.

So ``sim.particles`` has the model's ``flux_sensitivity``, not the one the footprint
used, whenever PYSTILT computed one:

- From a model that writes only positions, ``sim.particles`` has no
  ``flux_sensitivity``, and ``sim.particles.stilt.enhancement(flux)`` says so.
- With ``pbl_height`` set on a HYSPLIT run,
  ``sim.particles.stilt.enhancement(flux)`` uses HYSPLIT's ``flux_sensitivity`` and
  differs from the enhancement of ``sim.footprint``.

For the ``flux_sensitivity`` the footprint used, pass the particles through
:func:`stilt.footprint.footprint_particles` with the variant's footprint
settings and the met files the run read:

.. code-block:: python

   from stilt.footprint import footprint_particles
   from runtraj.particles import particles_metadata

   meta = particles_metadata(sim.particles_path)
   particles = footprint_particles(
       sim.particles,
       sim.variant.stages["footprint"],
       meta.met_files,
       z_top=sim.variant.transport.z_top,  # HYSPLIT's, for pbl_height: richardson
   )
   particles.stilt.enhancement(flux)

.. _mixed-layer-height:

The mixed-layer height
~~~~~~~~~~~~~~~~~~~~~~

``flux_sensitivity`` depends on the mixed-layer height, the ``mixed_layer_height`` column, through the
depth surface fluxes are mixed through (``footprint_depth`` of it). The
``pbl_height`` setting says where PYSTILT takes that height from when it
computes ``flux_sensitivity``; ``pbl_height`` and ``mixed_layer_height`` name the same quantity. The
three are settings of the footprint stage, so variants that differ only in
them share one transport model run:

.. code-block:: yaml

   stages:
     footprint:
       class: stilt.footprint.FootprintStage
       grid: {xmin: -113.0, xmax: -110.5, ymin: 40.0, ymax: 42.0, xres: 0.01, yres: 0.01}
       pbl_height: richardson   # or met, or a height in meters
       pbl_height_min: 150      # the lowest height, in meters
       footprint_depth: 0.5     # the default

- **Unset** (the default), PYSTILT stays as close to the model as its
  output allows: it keeps the model's ``flux_sensitivity`` (HYSPLIT's, which STILT-R
  parity covers); for a model that writes no ``flux_sensitivity`` it uses the model's
  ``mixed_layer_height``, or the met's ``PBLH`` when the model wrote none.
- **Set**, PYSTILT computes ``flux_sensitivity`` itself, with that height and
  ``footprint_depth``, for any model's particles, HYSPLIT's included, and
  makes the footprint from it in place of the model's ``flux_sensitivity`` and ``mixed_layer_height``.
  PYSTILT's log says which height it used. ``met`` is the
  met's ``PBLH``; ``richardson`` finds the height from the met's profile
  with a bulk Richardson number, as HYSPLIT's default ``kmixd: 3`` does
  (:func:`runtraj.sampling.calc_pbl_height`), on HYSPLIT's internal levels for
  a HYSPLIT run's own ``z_top`` (for another model, HYSPLIT's default top);
  a number is a fixed height in meters above ground.

``pbl_height_min`` keeps a height PYSTILT finds at least that many meters,
as ``kmix0`` (150 m by default) does for HYSPLIT. It does not change a
model's own ``mixed_layer_height``.

The mixed layer used for ``flux_sensitivity`` can differ from the one the model moved
its particles in: HYSPLIT mixes them through the layer ``kmixd`` and
``kmix0`` choose. To compare two transport models with the same footprint
layer, so that only their transport differs, set both settings:
``pbl_height: richardson`` with ``pbl_height_min: 150`` matches HYSPLIT's
defaults, and ``pbl_height: met`` with the same minimum matches a HYSPLIT
run with ``kmixd: 0``. :doc:`/development/validation` gives how far each
choice moves a footprint.

.. _release-heights:

The release row
---------------

A model should write each particle's release as a row at ``age = 0``, with
``flux_sensitivity = 0``: a positive ``flux_sensitivity`` there would add a layer at hour 0 to the
footprint. That row is where the particle started, so it says which release point of a
multipoint release the particle left from, and which slab of a column
release (:func:`add_release_heights`). HYSPLIT 5.1.0, STILT-R's build,
writes no such row: its first row is one time step after release, by which
time the wind has moved the particle a few hundred meters, which can be
more than the spacing between the points of a slant column. For a
multipoint or slant release, PYSTILT recovers each particle's release
point in this order:

1. If the model writes rows at release time (``age = 0``), it uses them.
   The result is exact.
2. If the release altitudes are all different, as they are in a slant
   column, it matches particles by height. Height changes much less than
   horizontal position over one timestep, so this is accurate to about
   20 m. For a release above sea level the height is ``zagl + terrain_height``,
   so ``zsfc`` must be in ``varsiwant``.
3. Otherwise it matches by horizontal position. It warns when the release
   points are closer than 1 km, because the match cannot be trusted there.

A column's particles are taken to be released bottom to top in
``particle`` order. A HYSPLIT build patched to write the release rows
(``directory``) makes the matching exact (:doc:`/guides/hysplit_build`).

Columns the model adds
----------------------

HYSPLIT writes the variables in ``varsiwant``, which takes HYSPLIT's
lowercase four-letter names, and runtraj gives each column a readable name:
``indx``, ``time``, ``long``, and ``lati`` become the columns above,
``foot`` becomes ``flux_sensitivity``, and the others are below. The allowed names are listed under ``varsiwant`` in
:doc:`configuration`; the config refuses any other name when it is read.
Some that PYSTILT reads:

.. list-table::
   :header-rows: 1
   :widths: 14 22 64

   * - Column
     - Units
     - Meaning
   * - ``mixed_layer_height`` (``mlht``)
     - m
     - Mixed-layer height above ground.
   * - ``density`` (``dens``)
     - kg m⁻³
     - Air density.
   * - ``surface_layer_time`` (``samt``)
     - seconds
     - Time the particle spent in the surface layer during the step.
   * - ``vertical_wind_std`` (``sigw``)
     - m s⁻¹
     - Standard deviation of the vertical wind.
   * - ``lagrangian_timescale`` (``tlgr``)
     - s
     - Lagrangian time scale.
   * - ``pressure`` (``pres``)
     - hPa
     - Pressure, for pressure weighting.
   * - ``terrain_height`` (``zsfc``)
     - m
     - Terrain height above sea level. It is not in the ``varsiwant``
       that ``stilt init`` writes; a release given above sea level needs it
       (`When the particles need terrain_height`_).
   * - ``convective_displacement`` (``zcfx``)
     - m
     - Vertical displacement by convective flux along the trajectory,
       summed over the steps (the Grell scheme, ``capemin: -2``). HYSPLIT
       reads this name only: ``zfx1`` stops it, and the config refuses it.

The near-field correction reads ``density``, ``surface_layer_time``, ``vertical_wind_std``, ``lagrangian_timescale``,
``flux_sensitivity``, and ``mixed_layer_height`` (:data:`stilt.footprint.HNF_PLUME_COLUMNS`). The plume it models
grows from the release height above ground, so for a release above sea
level it also reads ``terrain_height``. Without it the run's log says the correction
was skipped.

For a model that writes only positions, :func:`runtraj.sampling.sample_met`
reads ``mixed_layer_height``, ``density``, ``pressure`` and ``terrain_height`` from the met files at each
particle's position and time. Give it the files the run read and the top of
its domain, which a stored run records (for met that is not in ARL files,
:meth:`runtraj.models.MetConfig.open` opens it as the transport model reads it):

.. code-block:: python

   from runtraj.particles import particles_metadata
   from runtraj.sampling import sample_met

   meta = particles_metadata(sim.particles_path)
   sampled = sample_met(
       sim.particles.drop(columns=["mixed_layer_height", "density"]),
       meta.met_files,
       columns=["mixed_layer_height", "density"],
       z_top=meta.settings["z_top"],
   )

The sampled values differ a little from HYSPLIT's own columns;
:doc:`/development/validation` says by how much.

.. _terrain-height:

When the particles need terrain_height
--------------------------------------

The particles' heights are above ground (``zagl``). A release given above
sea level (``altitude_ref="msl"``) is compared with them as
``zagl + terrain_height``, so these need ``zsfc`` in ``varsiwant``:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - What
     - Without ``terrain_height``
   * - The near-field correction
     - The footprint is made without it, and the run's log says so.
   * - Pressure weighting
     - The transform raises, so the footprint fails.
   * - The release heights of a multipoint or slant release
       (`The release row`_)
     - PYSTILT matches particles to release points by horizontal position,
       which cannot be trusted for points closer than 1 km.

A release above ground needs none of these. ``zsfc`` is not in the starter
``config.yaml`` (a ``hysplit`` block written by hand without ``varsiwant``
has it, because HYSPLIT's own list does), and it is a run setting, so adding
it after the runs makes the particles again in a new settings folder. Add it
before the first run; ``stilt check`` lists it when a release needs it
(:doc:`/guides/checking`).

Columns PYSTILT adds
--------------------

``release_height``
   Release height of each particle, in meters in the release's own
   vertical reference, for column and multipoint releases
   (:func:`add_release_heights`). For a column it is the center of the
   particle's slab, the part of the column the particle stands for. STILT-R and
   X-STILT call it ``xhgt``.

``flux_sensitivity``
   When the model wrote none, or ``pbl_height`` is set (:func:`stilt.footprint.add_foot`),
   as above: only to the particles a footprint is made from, never to a
   stored particle file.

``foot_no_hnf_dilution``
   ``flux_sensitivity`` before the near-field correction, added by
   :func:`stilt.footprint.correct_near_field`. A stored particle file has none: it holds
   ``flux_sensitivity`` uncorrected, and the footprint applies the correction.

``time``
   The time of each row, in UTC: the release time plus ``age``. It is
   not stored; reading a particle file adds it, and so does
   :func:`stilt.run_trajectories`. STILT-R's ``time`` is ``age`` here.

Checking a table
----------------

.. autosummary::
   :toctree: _api
   :nosignatures:

   PARTICLE_SCHEMA
   check_particles

After a run
-----------

After a run PYSTILT adds the release heights to any model's particles.
That, with the columns the model wrote, is what a particle file stores and
``sim.particles`` returns: a model that writes no ``flux_sensitivity`` has none there.

The near-field correction is not stored. :func:`stilt.calc_footprint`
applies it when ``hnf_plume`` is set (the default), with the footprint's
``footprint_depth``, which for HYSPLIT's own ``flux_sensitivity`` is the run's
``veght``. The transport error does the same, with the same ``flux_sensitivity``, so
its enhancement is the footprint's. Anything else that reads ``flux_sensitivity`` from the
stored particles, such as ``particles.stilt.enhancement``, reads it
uncorrected: call :func:`stilt.footprint.correct_near_field` first to match the footprint.
The correction reads ``surface_layer_time``, ``vertical_wind_std`` and ``lagrangian_timescale``, which only HYSPLIT
writes, so particles that lack them, including those whose ``flux_sensitivity`` came
from PYSTILT, are not corrected, and a warning says so.

.. autosummary::
   :toctree: _api
   :nosignatures:

   add_release_heights

What the footprint stage computes from the particles before gridding them,
``flux_sensitivity`` when it needs one and the near-field correction, is STILT's, in
:mod:`stilt.footprint.foot`.

.. currentmodule:: stilt.footprint

.. autosummary::
   :toctree: _api
   :nosignatures:

   add_foot
   correct_near_field
   HNF_PLUME_COLUMNS

.. currentmodule:: runtraj.particles
