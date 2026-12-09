Choosing Settings
=================

Four settings decide most of a study's results: which meteorology, how
long the particles run (``n_hours``), how many there are (``numpar``), and
the footprint grid. Each has a default that gets a project started, but the
right value depends on your site and your question. Here is how we choose
each one, and a quick check that tells you whether the choice was good
enough.

.. This page runs when the docs are built, on the sample project of
   docs/_ext/docs_examples.py (four releases on 15 January 2021).

.. ipython:: python
   :suppress:

   import os

   import docs_examples

   docs_cwd = docs_examples.temp_workdir(sample=True)

Meteorology
-----------

Use the finest product that covers your place and years, because the
valleys, coastlines and mixed-layer depth that steer air near a city are
smoothed away on a coarse grid. In the contiguous US since mid-2015 that is
HRRR at 3 km. :doc:`meteorology` has a table of the products and when to use
each. To see how much the choice matters for your site, run the same
releases with a second met as a second variant and compare the footprints.

How long to run
---------------

``n_hours`` should be long enough for the air to leave the region whose
fluxes you care about, because a flux the particles never reached is
missing from the modeled enhancement. We start with 24 hours for a tower in
a city and 72 hours or more for a regional network or a remote site. The
check is the particles themselves: how long they ran, and how many are
still inside the footprint grid at the end.

.. ipython:: python

   import stilt

   project = stilt.Project("./my_project")
   sim = project.simulation("202101150800_-111.848_40.766_10", "hrrr")
   ends = sim.particles.stilt.endpoints()
   print(f"the longest particle ran {ends['age'].abs().max() / 3600:.1f} of 24 hours")

These particles stopped after 13.5 of the 24 hours, because they left the
small crop of met files these pages run on. The met's domain, not
``n_hours``, limited this footprint, so a study would widen the crop
(:doc:`meteorology`). When the particles do run the whole time and many of
them end inside the grid, a longer run would add footprint, so raise
``n_hours``.

How many particles
------------------

More particles give a smoother footprint, and the far part of a footprint,
where few particles reach, needs the most. 200 shows the shape of a
footprint and is enough to try a project. For results we use 1000,
STILT-R's value and the one ``stilt init`` writes. To check
a value for your site, run a few releases with three times as many
particles as a second variant and compare:

.. code-block:: yaml

   variants:
     hrrr: {}
     hrrr-np3k: {numpar: 3000}

If the enhancements you model from the two differ by much less than the
other errors in your study, such as the transport error
(:doc:`transport_error`), the lower count is enough.

.. _particle-noise:

How much the random numbers change a footprint
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The particles are one draw of the turbulence, so two runs with different
random numbers give different footprints, and with more particles the
difference is smaller. We measured it at the WBB tower in Salt Lake City
(35 m above ground): eight releases from 2016 to 2023, 24 h backward on
HRRR, a 0.01° grid 3° on a side, each run with ten seeds (``krand: 2``,
seeds 42 to 51). The table gives the spread between the seeds (the standard
deviation over the mean) of the footprint's total and of its sum over a
0.4° box over the city that holds the tower, the median and the largest of
the eight releases:

.. list-table::
   :header-rows: 1

   * - ``numpar``
     - Total, median
     - Total, largest
     - City box, median
     - City box, largest
   * - 100
     - 14 %
     - 30 %
     - 6.6 %
     - 27 %
   * - 300
     - 7.3 %
     - 14 %
     - 4.0 %
     - 14 %
   * - 1000
     - 4.7 %
     - 9.8 %
     - 2.2 %
     - 8.9 %
   * - 3000
     - 2.7 %
     - 5.7 %
     - 1.1 %
     - 8.0 %

The spread falls about as one over the square root of ``numpar``. It is
larger for the whole footprint than near the tower, because few particles
reach its far part. Another site, met or ``n_hours`` gives other numbers,
so measure your own. With ``krand: 2`` and a ``seed`` under
``models: hysplit:``, a variant with ``realizations`` runs each release
with the seeds ``seed``, ``seed + 1``, and so on:

.. code-block:: yaml

   variants:
     hrrr: {}
     hrrr-seeds: {realizations: 10}

.. code-block:: python

   import xarray as xr

   sims = project.simulations
   seeds = sims[sims.variant == "hrrr-seeds"]
   totals = xr.concat(
       [
           project.footprints(seeds[seeds.realization == k]).foot.sum(["hour", "lat", "lon"])
           for k in range(10)
       ],
       "realization",
   )
   spread = totals.std("realization", ddof=1) / totals.mean("realization")

Sum the footprint over the cells that matter to your study instead, or
multiply it by your flux first (:doc:`aggregation`) to get the spread of
the enhancement. In a paper, report ``numpar`` and this spread for the
quantity you use (:doc:`../getting_started/citing`).

The footprint grid
------------------

The grid must cover where the air comes from over the whole run, because
particles outside it add nothing to the footprint. Plot the particles of a
few releases from different seasons and times of day, and draw the grid
around all of them.

Make the cells as fine as the finest flux inventory you will multiply the
footprints by, so that every inventory is as coarse as the footprint or
coarser (:doc:`aggregation`, "Footprints times a flux"). We use 0.01°
(about 1 km) for a city and 0.1° for a region.

.. ipython:: python
   :suppress:

   os.chdir(docs_cwd)

How flux_sensitivity is computed
--------------------------------

A particle's ``flux_sensitivity`` is how much a surface flux under it
changes the measurement. It counts the time the particle spends below the
depth surface fluxes are mixed through, ``footprint_depth`` of the
mixed-layer height (half of it by default).

For a HYSPLIT run, leave these settings unset. The footprint then uses
HYSPLIT's own ``flux_sensitivity``, which HYSPLIT computes with its
``veght`` setting, and which the STILT-R parity tests cover. To change the
depth for HYSPLIT's own, set ``veght`` under ``models: hysplit:``; a
``footprint_depth`` that differs from it is refused.

Set ``pbl_height`` when you want PYSTILT to compute ``flux_sensitivity``
itself from the met files the run read: to compare two transport models
with the same mixed layer, so that only their transport differs, or to test
how much the mixed-layer height matters. ``pbl_height: richardson`` with
``pbl_height_min: 150`` matches HYSPLIT's defaults; ``met`` takes the met's
``PBLH``; a number is a fixed height in meters. These are footprint
settings, so a variant that changes only them shares your particles and
runs no transport model. :ref:`mixed-layer-height` gives the details, and
:doc:`../development/validation` how far each choice moves a footprint.

What else to set
----------------

Most projects leave the other settings at the values ``stilt init`` writes,
which follow STILT-R (:ref:`the list <stilt-r-hysplit-values>`). Three are
worth knowing:

- ``krand: 2`` with a ``seed`` makes the particles the same on every run, so
  a rerun or a colleague's run gives the same footprint
  (:doc:`../getting_started/quickstart`).
- ``hnf_plume``, the near-field correction, is on by default and matters for
  a release near strong sources (:doc:`checking`).
- A transport-error variant estimates how much the wind errors of the
  meteorology change the modeled enhancement (:doc:`transport_error`).
