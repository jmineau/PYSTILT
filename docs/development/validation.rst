Validation
==========

How closely PYSTILT's results match a reference, and how fast its slow
steps are, as measured. The user guides give the setting to use; this page
gives the numbers behind it, each with the test or study that measured it,
so you can judge how far to trust a result and rerun the check yourself.

Footprints against STILT-R
--------------------------

Every footprint cell matches STILT-R to a relative tolerance of 1e-7, for
the same particles, on a pinned STILT-R commit. The ``fidelity`` tests run
both on the same HYSPLIT output in CI. What is compared, and the few
settings that do not match on purpose, are in :doc:`stilt_r_parity`.

Met stops that pass as domain exits
-----------------------------------

A run whose met runs out partway fails as ``MET_COVERAGE`` when a particle
at the last step is more than 5 grid cells from every side of the met's
grid (:doc:`/guides/checking`). Particles that leave the domain end at most
2.0 cells inside it, on HRRR (3 km), NAM (12 km) and NARR (32 km) grids and
their crops.

On domains a hundred cells across or more, every met stop tested was caught:
the particle furthest inside was 34 cells in or more. On crops 45 to 120
cells across, 3 to 9 % of the met stops tested passed as domain exits. None
of them was in the first 6 hours of a run, at most one particle in six was
still in the air, and under 3 % of the footprint was lost. So on a small
crop, a run cut short late by the met can look complete. The rule and its
reasons are in :doc:`runtraj's architecture page <runtraj:development/architecture>`
("Met that ran out").

Met sampled at particle positions
---------------------------------

:func:`runtraj.sampling.sample_met` reads ``mixed_layer_height``, ``density``, ``pressure`` and
``terrain_height`` from the met files at each particle's position. On two 6-hour HRRR
runs from Salt Lake City (``tests/integration/test_sample_met.py`` in
runtraj), against HYSPLIT's own columns:

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Column
     - Difference from HYSPLIT
   * - ``terrain_height``
     - A few meters.
   * - ``mixed_layer_height``
     - A median of 16 to 30 m against a HYSPLIT run with ``kmixd: 0``
       (floored at ``kmix0``). With the default ``kmixd: 3`` HYSPLIT finds
       its own mixed layer from the profile, so the two are not comparable.
   * - ``pressure``
     - A median of 0.02 hPa, 0.23 to 0.30 hPa at the 95th percentile, and
       1.4 to 4.6 hPa at worst.
   * - ``density``
     - 0.17 to 0.57 % higher.

On one of those runs with a 10 km top, ``z_top=10000`` gives a median
``pressure`` difference of 0.024 hPa against 0.032 for the default 25 km, and
about 0.29 hPa at the 95th percentile with either.

``flux_sensitivity`` for a model that writes only positions
-----------------------------------------------------------

The footprint stage computes ``flux_sensitivity`` for particles that have none
(:func:`stilt.footprint.add_foot`): the time below ``footprint_depth`` of the mixed
layer over the air below that depth, which it takes from the drop in
pressure between the ground and the depth in the met files. HYSPLIT
computes its own the same way in its turbulence steps, adding up the dry
air over its levels, with 28.84 g/mol where PYSTILT has 28.97. Three
6-hour HRRR runs from Salt Lake City, a winter afternoon and night and a
summer evening, compare the two, with HYSPLIT's footprint as the reference
(``tests/integration/test_foot.py``; runs of 200 and 1,000 particles gave
the ranges below). "Cells" is the sum of the absolute cell differences over
the reference's total.

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - ``flux_sensitivity`` from
     - Footprint total
     - Cells
   * - HYSPLIT's ``surface_layer_time`` and ``mixed_layer_height``
     - within 0.4 %
     - 0.2 to 0.4 %
   * - The whole step below the layer, in place of ``surface_layer_time``
     - within 0.6 %
     - 0.6 to 1.3 %
   * - Then the met's ``mixed_layer_height``, against HYSPLIT's default ``kmixd: 3``
     - 0.3 to 25 % higher
     - 9 to 61 %
   * - The same, against a HYSPLIT run with ``kmixd: 0`` (the met's ``PBLH``)
     - 0.3 % lower to 10 % higher
     - 1.5 to 20 %
   * - The same, with the met's ``mixed_layer_height`` kept at least ``kmix0``, as HYSPLIT keeps its own
     - within 1.5 %
     - 1.5 to 6.0 %

Row by row, with HYSPLIT's ``surface_layer_time`` and ``mixed_layer_height``, ``flux_sensitivity`` agrees to a
median of 0.4 % and within 0.8 % on nine rows in ten. Counting the whole
step changes little because HYSPLIT's ``surface_layer_time`` is almost always 0 or the
whole minute.

What is left comes from the mixed-layer height. HYSPLIT's default finds
the mixed layer from the met's profile, by a bulk Richardson number, and
keeps it at least ``kmix0`` (150 m), while the met's ``mixed_layer_height`` is the met
model's ``PBLH``: at night it was 1.5 to 1.8 times HYSPLIT's, and in the
afternoon 0.84 times. Against a HYSPLIT run that reads the met's ``PBLH``
(``kmixd: 0``) the two heights match to a few percent, and what still moves
the night footprints is the ``kmix0`` floor: below 150 m HYSPLIT mixes the
flux through more air than the met's boundary layer holds. A transport
model that writes only positions has no such floor unless
``pbl_height_min`` sets one, so by default its footprint follows the met's
own boundary layer.

Choosing the mixed layer
~~~~~~~~~~~~~~~~~~~~~~~~

The ``pbl_height`` setting chooses the mixed-layer height PYSTILT computes
``flux_sensitivity`` with (:doc:`/reference/particles`). On the same three runs, the
footprint of the particles' positions alone moves this far from HYSPLIT's
with its default mixed layer (``kmixd: 3``, ``kmix0: 150``), for 200
particles (``tests/integration/test_foot.py``):

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - ``pbl_height``
     - Footprint total
     - Cells
   * - ``met`` (the default for such a model)
     - 0.5 to 25 % higher
     - 11 to 61 %
   * - ``met``, ``pbl_height_min: 150``
     - 8 % lower to 13 % higher
     - 11 to 43 %
   * - ``richardson``, ``pbl_height_min: 150``
     - within 1.0 %
     - 1.7 to 2.4 %
   * - ``1000`` (a fixed height in meters)
     - 48 % lower to 2 % higher
     - 14 to 106 %

``richardson`` is HYSPLIT's own method ported
(:func:`runtraj.sampling.calc_pbl_height`): the height it finds, kept at
least 150 m, has a median ratio of 0.999 to 1.000 to the ``mixed_layer_height`` HYSPLIT
wrote, and 73 to 94 % of rows are within 2 %; the lowest 5 % of ratios
are 0.77 to 0.94, for reasons not yet looked into. With it, what is left of the
difference is the whole-step counting above. The same setting applied to
HYSPLIT's own particles replaces HYSPLIT's ``flux_sensitivity`` and gives the same
footprint, since PYSTILT then ignores ``surface_layer_time``.

Pressure weighting
------------------

The pressure-weighting transform (:doc:`/guides/transforms`) weights each
particle of a column by the air mass of its release layer, from a fit of
``ln p`` against height. On a winter column at WBB in Salt Lake City, the
least isothermal case in the test data, the fit explains more than 99 % of
the variance in pressure. Its scale height is 6.5 to 9 km, and its surface
pressure is 800 to 900 hPa, as the site's 1,480 m elevation needs. Between
runs of 100 and 1,000 particles, the weights' total agrees to 2 % and the
weighted footprint's ratio to the unweighted one to 5 %
(runtraj's pressure-weighting integration tests).

Reading a large met archive
---------------------------

The first time PYSTILT reads a folder of met files it reads each file's
header into a table. With 16 threads, 16,600 HRRR files on a network
filesystem took about two minutes; one thread took 35. Later runs read the
table.

.. _validation-slv-winds:

Wind errors over the Salt Lake Valley
-------------------------------------

Radiosondes from Salt Lake City and 20 surface stations in the valley,
compared with the 3 km HRRR analysis, gave:

.. list-table::
   :header-rows: 1

   * - Component
     - σ [m/s]
     - l_z [m]
     - l_x [km]
   * - u
     - 2.37
     - 365
     - 12.1
   * - v
     - 2.87
     - 548
     - 16.5

These became the values in the example of :doc:`/guides/transport_error`:
``siguverr: 2.6``, ``zcoruverr: 450``, ``horcoruverr: 14`` and
``tluverr: 260``. The hourly stations gave time scales of 207 min for u
and 221 min for v, and the sondes, extrapolated, 212 to 312 min. The
recipe of :doc:`/guides/wind_error_statistics` gives 2.5 m/s, 480 m,
214 min and 14 km. For comparison, Lin and Gerbig found about 120 km,
4 hours and 900 m for an 80 km analysis over the eastern United States.

.. _validation-noisy-winds:

Correlation scales fitted to noisy winds
----------------------------------------

The variogram fit of :doc:`/guides/wind_error_statistics` has no nugget, so
noise in the observed winds shortens the fitted scale. In a test with a
true scale of 450 m, noise that was 20 % of the variance gave a fitted
scale of about 330 m, and noise of 40 % gave about 260 m.

.. _validation-mean-median:

Transport error over many releases
----------------------------------

The per-particle enhancement is skewed, so the transport-error estimate is
too (:doc:`/guides/transport_error`). In a test with skewed enhancements at
a point release, the median over releases was 17 to 35 % low, and the mean
was within 4 %.
