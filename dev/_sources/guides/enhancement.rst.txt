Enhancement
===========

``foot.stilt.enhancement(flux)`` multiplies a footprint by a flux and
gives the enhancement, the rise in concentration at the release that the
flux explains, for each hour of the footprint. Sum it over the hours for
the release's total. The flux is an :class:`xarray.DataArray` in
µmol m⁻² s⁻¹ with ``lat`` and ``lon`` dimensions.
:doc:`../tutorials/footprints_to_concentrations` uses it step by step. Two things decide
whether the numbers are right: which flux step each footprint hour takes,
and how the two grids line up.

``sim.enhancement(flux)`` gives the same enhancement per particle, with
the flux taken at each particle position instead of on the grid: it uses
the ``flux_sensitivity``, near-field correction and transforms the footprint uses.
``sim.particles.stilt.enhancement(flux)`` uses the particle table's
``flux_sensitivity`` as it is, the transport model's. With ``pbl_height`` set the
footprint computes its own ``flux_sensitivity`` and the two differ.

Time steps
----------

PYSTILT reads a flux's ``time`` labels as the start of each step, as CF
time bounds do, and each footprint hour takes the last step that starts at
or before it. A monthly inventory labeled on the 1st gives 20 July the July
flux, and a 3-hourly inventory labeled 09:00 gives 09:00 to 11:59 its 09:00
step. ``foot.stilt.aggregate`` and ``project.jacobian`` use the same rule,
so an enhancement and a Jacobian built on one inventory agree. An hour
before the first label gets zero flux, and an hour after the last takes the
last step, because the labels do not say where it ends. Add a step of zeros
after the last to end it.

A footprint layer takes the flux of the one step where it starts, so make
the layers (``tres``) no longer than the flux's steps:

- **Layers longer than the steps are refused.** A 1-day layer over an
  hourly flux would take the flux of its first hour for the whole day, so
  ``foot.stilt.enhancement`` raises, and so do ``foot.stilt.aggregate`` and
  ``project.jacobian`` for a time bin shorter than the layers. Make the
  footprints with a shorter ``tres``, or average the flux onto the layers
  first.
- **Layers as long as the steps or shorter pass**, and so does a static
  flux with one time. A layer that crosses a step boundary still takes only
  the step where it starts.
- **Layers are counted back from the release time**, not from the clock.
  Releases on the hour line up with hourly or longer flux steps. A
  release at 18:30 does not: its hourly layers run from :30 to :30, so
  each takes the flux of the step that starts half an hour before it.

The steps of a flux with CF time bounds are the bounds; without them, the
gaps between the labels.

.. _flux-step-labels:

When the labels are not the starts
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If your file has CF time bounds (a ``time_bnds`` variable), use them, so
that every step has an exact start and end. Make ``time`` an interval index
of the bounds. ``foot.stilt.enhancement`` and ``particles.stilt.enhancement``
then give each hour the step whose bounds hold it, and zero outside every
step:

.. code-block:: python

   import pandas as pd

   bounds = inventory["time_bnds"].to_numpy()  # (n_steps, 2): start, end
   inventory = inventory.assign_coords(
       time=pd.IntervalIndex.from_arrays(bounds[:, 0], bounds[:, 1], closed="left")
   )

``project.jacobian`` takes its time bins as an argument, so give it the
same intervals as ``time_bins``.

Without bounds, shift the labels to the starts yourself. A mean labeled at
the middle of its step (a monthly mean dated the 15th, a 3-hourly mean
dated 10:30) would be read half a step late, and an accumulation labeled at
its end (as ERA5's accumulated fields are) a full step late:

.. code-block:: python

   step = inventory.time[1] - inventory.time[0]   # for equal steps
   inventory = inventory.assign_coords(time=inventory.time - step / 2)   # or - step

For steps of unequal length, such as calendar months, set the starts
directly with ``inventory.assign_coords(time=month_starts)``. The labels
must strictly increase, so the overlap of two concatenated files is an
error.

Grids
-----

Each footprint cell takes the flux of the inventory cell nearest its
center, which is right when the inventory's cells are as large as the
footprint's or larger. So make the footprint grid as fine as the finest
inventory you will use. For a coarser inventory, or to solve for fluxes on
coarse cells, sum the footprints onto its cells with ``project.jacobian``
or ``foot.stilt.aggregate`` (:doc:`aggregation`). For a finer inventory, average it onto
the footprint grid with a conservative regridder such as
`xESMF <https://xesmf.readthedocs.io>`_, or make the footprints on the
inventory's grid with ``sim.calc_footprint(grid=...)``.
``foot.stilt.enhancement`` refuses an inventory with finer cells than the
footprint's, and warns when grids of one cell size are offset by more than
a tenth of a cell.

A flux is averaged onto larger cells because it is per unit area, and a
footprint is summed because each value belongs to its whole cell. A
conservative (averaging) regridder would make a footprint too small by the
ratio of the cell areas.
