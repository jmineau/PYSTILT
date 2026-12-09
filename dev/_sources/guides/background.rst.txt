Background
==========

A footprint gives the enhancement, the amount the fluxes inside the domain
add to a measurement. The measurement is that enhancement on top of the
background, the mole fraction of the air before it entered the domain. To
compare a modeled value with an observed one, or to subtract the
background from observations for an inversion, you need both.

Each back-trajectory ends where its air came from. Sample a mole-fraction
field at every particle's endpoint, average over the particles, and you
have the background the release saw. ``sim.background(field)`` does this
with any field you give it (:func:`stilt.background` without a
project). X-STILT does the same with
CarbonTracker in ``endpts.trajfoot``. For a satellite swath you can also
take the background from the soundings that a city's plume did not reach
(:ref:`plume-background`).

The field
---------

The field is an :class:`xarray.DataArray` with ``lat`` and ``lon``
dimensions, and optionally ``time`` and one vertical dimension. Name the
vertical dimension after the particle column it should be matched against.
Use ``pressure`` for pressure levels in hPa or ``zagl`` for height above ground
in meters. Both are in the particle table by default. You can also add a
column of your own, such as height above sea level from ``zagl + terrain_height``
(add ``zsfc`` to ``varsiwant`` to get it).

.. code-block:: python

   import xarray as xr

   cams = xr.open_dataset("cams_ch4_2023-07.nc")["ch4"]     # (time, level, lat, lon), ppb
   field = cams.rename(level="pressure")                        # levels are in hPa

For each endpoint PYSTILT uses the nearest level, the nearest time, and the
nearest grid cell. An endpoint above the top level takes the top level. An
endpoint outside the field's grid gets no value and is left out of the
average. Longitudes from 0 to 360, as in many global models, are handled.

PYSTILT does not read a global model's files. If its levels vary in space,
as CarbonTracker's do, sample it yourself and pass one value per particle
instead of a field, as a Series indexed by particle number (``particle``).
``sim.particles.stilt.endpoints()`` gives the endpoints as a table for this:
one row per particle, with every column of the particle table.

The background at a release
----------------------------

.. code-block:: python

   rows = []
   for rid in project.releases.release:
       sim = project.simulation(rid, "hrrr")
       bg = sim.background(field)
       enhancement = float(sim.footprint.stilt.enhancement(flux).sum())
       rows.append({"release": sim.release.id, "background": bg.value,
                    "enhancement": enhancement, "modeled": bg.value + enhancement})

The background is weighted the way the footprint is, with the variant's
transforms: the averaging kernel (including one from a per-release
table), pressure weighting, and any loss on the way (lifetime, deposition,
oxidation). So the background and the enhancement add. For a tower release there are no transforms, and the
value is the plain mean over the particles.

``bg.per_particle`` is the field at each endpoint, and ``bg.weights`` is
each particle's share of the average. Both are indexed by particle. The
spread of ``per_particle`` shows how uniform the background was over the
air the release sampled.

What a column's weights cover
-----------------------------

With pressure weighting, the weights sum to the fraction of the column's
air mass that the particles cover, ``(p_sfc - p_top) / p_sfc``. The
enhancement covers the same fraction, which is why the two add. It also
means ``bg.value`` is the background over the release's levels only. The
air above the release top saw no fluxes, so its share is the field alone.
Take it from the same model with the same pressure weights and averaging
kernel, and add it in your own code.

At the edge of the footprint grid
---------------------------------

A footprint is zero outside its grid, so the air that entered the grid
carried its background with it. ``particles.stilt.grid_exits(grid)`` gives
where each particle first crossed the grid's edge, to sample a field there
instead of at the endpoint, or to count the particles that came in by each
side. The example is 200 particles that drift out of a 2 by 2 degree grid
in a random walk:

.. ipython:: python

   import numpy as np
   import pandas as pd
   import stilt

   rng = np.random.default_rng(0)
   n_particles, n_steps = 200, 20
   steps = rng.normal([-0.05, 0.02], 0.15, size=(n_steps, n_particles, 2))
   path = np.cumsum(steps, axis=0)
   particles = pd.DataFrame(
       {
           "particle": np.tile(np.arange(1, n_particles + 1), n_steps),
           "age": np.repeat(-60.0 * np.arange(1, n_steps + 1), n_particles),
           "lon": -111.0 + path[:, :, 0].ravel(),
           "lat": 41.0 + path[:, :, 1].ravel(),
           "zagl": 100.0,
       }
   )
   grid = stilt.Grid(xmin=-112, xmax=-110, ymin=40, ymax=42, xres=0.1, yres=0.1)
   exits = particles.stilt.grid_exits(grid)
   exits.head()
   exits.edge.value_counts()

There is one row per particle that left, and none for a particle that
stayed inside. The ``edge`` is ``n``, ``e``, ``s`` or ``w``. The position,
height and age are on the edge, interpolated in a straight line between the
particle's last row inside the grid and its first row outside. ``time`` is
there too when the table has it.

- The exit is the first time the particle crossed the edge. A particle that
  came back in, or ended long after at the edge of the meteorology, has the
  same exit; :meth:`~runtraj.particles.ParticlesAccessor.endpoints` gives
  where it ended.
- The edge is the outer edge of the grid's cells. A projected grid is a
  rectangle in its projection, and a grid across the dateline is read
  modulo 360.
- A particle whose first row is already outside the grid has no row inside
  to interpolate from. It is reported at that row, on the edge it is
  farthest beyond. HYSPLIT 5.1.0, STILT-R's build, writes no row at
  the release, so a release next to the edge can give such a particle.

With transport error
--------------------

Wind errors move the endpoints as well as the path near the surface. Where
the background field has gradients, this adds to the transport error. Pass
the field to ``sim.transport_error``, and it works with each particle's
modeled mole fraction, enhancement plus background:

.. code-block:: python

   err = project.simulation(sim.release.id, "hrrr-err")
   result = sim.transport_error(err, flux, background=field)
   result.enhancement - result.background   # the enhancement alone

Choices made here
-----------------

- The endpoint is each particle's row farthest in time from its release.
  A particle that left the domain early ends where it left, which is where
  the background should be sampled.
- Values come from the nearest cell in every dimension, without
  interpolation. Before the first or after the last time or level, the end
  value is used. Outside the grid there is no value.
- A loss transform (lifetime, deposition, oxidation) scales the background
  by the fraction that survives from the endpoint to the release, as it
  scales the enhancement along the trajectory.
- Particles without a value are left out, and the others carry their
  weight. This assumes the missing particles have the same mean as the
  rest. Check ``bg.per_particle`` when a regional field might not cover
  every endpoint.
