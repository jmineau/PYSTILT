Transport Error
===============

A footprint says where a measurement's air came from, according to one
meteorological analysis. The analysis has wind errors, so the modeled
enhancement has an error too. PYSTILT estimates it with the method of
`Lin and Gerbig (2005) <https://doi.org/10.1029/2004GL021127>`_. You run
the particles a second time with a random wind error added, one that has
the statistics of the meteorology's errors. The perturbed particles spread
further. The extra spread of the modeled enhancement across the particles
is the transport-error variance. An inversion uses it as the transport part
of each observation's model-data mismatch.

.. _wind-error-variant:

Run with wind errors
--------------------

The wind-error simulations are a :doc:`variant <projects>` of their own, with
the same releases and meteorology and four wind-error settings added.
The names are the same as in STILT-R.

.. code-block:: yaml

   variants:
     hrrr: {}                 # without wind errors
     hrrr-err:                # the wind-error simulations
       siguverr: 2.6          # wind error standard deviation, m/s
       tluverr: 260           # its correlation time, min
       zcoruverr: 450         # its vertical correlation length, m
       horcoruverr: 14        # its horizontal correlation length, km
       stages: {footprint: null}   # particles only

These values are for HRRR over the Salt Lake Valley. They show the syntax;
`Choosing the settings`_ and :ref:`wind-error-statistics` say how to get
values for your own met and region.

Every release then has a second simulation,
``project.simulation(rid, "hrrr-err")``, whose particles saw the perturbed
winds. You can add the error variant to a finished project, and only the
new simulations run. A wind-error simulation costs as much as the original.
``stages: {footprint: null}`` skips the footprint, which the error
calculation does not need. Leave the line out if you want to plot a
perturbed footprint.

.. _transport-error-settings:

Choosing the settings
~~~~~~~~~~~~~~~~~~~~~

The correlation scales matter as much as the standard deviation. HYSPLIT
decorrelates the wind error over time (``tluverr``) and over the distance
a particle travels (``horcoruverr``). If the scales are too short, the
error turns into noise that averages out along each trajectory. The
perturbed particles then spread no further than the unperturbed ones, and
there is nothing to measure. At 10 m/s, for example, a particle crosses a
5 km correlation length in eight minutes.

Derive the four values from wind observations for your meteorology and
region, as Lin and Gerbig did (:ref:`wind-error-statistics`). Do not copy them from
another analysis, and do not pick small scales to be safe. The values above
are for HRRR over the Salt Lake Valley (:ref:`validation-slv-winds`).

HYSPLIT also has mixed-layer height errors (``sigzierr``, ``tlzierr``,
``horcorzierr``), set the same way. They have little effect. HYSPLIT
multiplies each particle's footprint by its own random factor and leaves
the path alone. Because the factors are independent between particles,
they average out over a few thousand particles. For a mixed-layer error
that every particle shares, use ``ziscale`` instead
(`Mixed-layer height`_).

Several realizations
~~~~~~~~~~~~~~~~~~~~

One wind-error simulation is one random draw of the wind error. To average over
several draws, set ``realizations`` on the error variant:

.. code-block:: yaml

   variants:
     hrrr-err:
       siguverr: 2.6
       # ...
       realizations: 4        # realizations 0 to 3

The variant then runs four times per release, as realizations ``0`` to
``3`` of ``hrrr-err``: the ``realization`` column of
``project.simulations``. The ``hrrr`` simulations are not repeated.
Each realization needs a different random draw, and there are two ways to
get one:

- ``krand: 4``, STILT-R's value, which ``stilt init`` writes into a new
  project's config. HYSPLIT seeds each run from the clock. The realizations
  differ, but a rerun gives different ones.
- ``krand: 2`` with a ``seed``. Realization ``k`` runs with ``seed + k``,
  and a rerun reproduces every realization exactly.

PYSTILT rejects any other setting when it reads the config, because every
realization would get the same draw. Each realization is its own
simulation, so a rerun only does the missing ones. You can raise
``realizations`` later and only the new realizations run. If the variant
also has a grid, :ref:`jacobian-per-realization` shows a Jacobian for each
realization.

Pass all the realizations to ``sim.transport_error`` as a list. It averages
them before taking the difference:

.. code-block:: python

   sim = project.simulation(rid, "hrrr")
   ensemble = [project.simulation(rid, "hrrr-err", k) for k in range(4)]
   err = sim.transport_error(ensemble, flux)
   err.realizations  # 4

More realizations help less than you might expect. They reduce the noise
of the wind-error simulations, but every realization is compared with the
same simulation without wind errors, whose noise stays. When the two spread
about alike,
the noise of the estimate falls by at most a factor of √2 (see `Notes`_).
Realizations are worth their cost when a single realization's
``variance`` is within a factor of two of its ``noise``. When ``variance``
is far below ``noise``, check the wind-error scales instead.

The modeled enhancement
------------------------

The enhancement a footprint predicts for a surface flux field is the
footprint times the flux, summed over the grid. ``flux`` is an
:class:`xarray.DataArray` on ``lat`` and ``lon``, with an optional ``time``
dimension. Footprint cells outside the flux field add nothing. Which flux
step each footprint hour takes, and what to do with a flux on finer cells
or shorter steps than the footprint's, is in :doc:`aggregation` ("Footprints
times a flux").

.. code-block:: python

   flux = xr.open_dataarray("ch4_flux.nc")          # µmol m⁻² s⁻¹ on lat/lon
   foot = project.simulation(rid, "hrrr").footprint
   enhancement = foot.stilt.enhancement(flux)             # ppm per footprint time step
   total = float(enhancement.sum())

A flux in µmol m⁻² s⁻¹ times a footprint in ppm per (µmol m⁻² s⁻¹) gives
ppm.

The emission error
------------------

The flux field's own uncertainty gives another error on the enhancement.
Take ``sigma``, a field of one standard deviation per cell in the flux's
units. Put it on the footprint grid and compute two limits:

.. code-block:: python

   import numpy as np

   f = foot.sum("time")
   s = sigma.reindex(lat=f["lat"], lon=f["lon"], method="nearest")
   err_correlated = float((f * s).sum())                   # every cell errs the same way
   err_independent = float(np.sqrt(((f * s) ** 2).sum()))  # each cell on its own

The first assumes the errors in all cells move together, so it is an upper
bound. ``sigma`` can come from the spread of several inventories. The
second assumes the cells are independent. Real inventory errors are
correlated over some distance, so the true value lies between the two, with
two conditions. Both values sum the footprint over time first, so they take
each cell's flux error to be the same at every hour. And the second is a
lower bound only if no errors are negatively correlated: errors that vary
independently from hour to hour, or in opposite directions in neighboring
cells, can give a smaller value.

The value between the limits needs the covariance of the flux errors, which
is the prior error covariance of an inversion. If
you set up the inversion with fips, ``InverseProblem.prior_obs_error`` is
that covariance carried to every observation (the footprint matrix times
the prior covariance times its transpose). The square root of its diagonal
is each observation's emission error. Add it in quadrature to the transport
and retrieval errors to get the total error of a modeled value.

The transport error
-------------------

``project.transport_error`` takes a selection of the simulations without
wind errors, the
name of the wind-error variant, and the flux field:

.. code-block:: python

   sims = project.simulations
   tower = sims[(sims.variant == "hrrr") & (sims.site == "tower_a")]
   errors = project.transport_error(tower, "hrrr-err", flux)
   errors.groupby(errors.time.dt.month).variance.mean()

``errors`` is ``tower`` with six more columns. ``variance`` is the
transport-error variance of the modeled enhancement, in the enhancement's
units squared, and ``noise`` is its standard error
(`Is the estimate meaningful?`_).
``enhancement`` and ``enhancement_perturbed`` are the modeled enhancement
without and with the perturbation, and ``background`` is 0 unless you pass
a background field (:doc:`background`). ``realizations`` is how many
realizations of the error variant went into the estimate: every one that
has run. A release without particles in either variant gets NaN and
``realizations`` 0.

``errors`` has a row for every release in the selection. A Jacobian built
from the same selection leaves out the releases with an empty footprint, so
match the two by ``H.releases`` (:ref:`the rows of H <jacobian-rows>`).

Each release's particles are read whole. A table of 1.4 million rows
takes about a second to read, so a selection of hundreds of releases takes
minutes. For a whole large project, make the call in a Slurm job.
``workers`` sets how many releases are read at once (up to 8 by
default).

``sim.transport_error`` gives the same estimate for one release, and
keeps the per-level table described below:

.. code-block:: python

   sim = project.simulation(rid, "hrrr")
   result = sim.transport_error(project.simulation(rid, "hrrr-err"), flux)
   result.variance, result.noise

``result.sd`` is the square root of ``result.variance``. In both calls the
particles are weighted the way the unperturbed variant's footprint weights
them, with its transforms: the averaging kernel (including one from a
per-release table), pressure weighting, and any loss on the way.
:func:`stilt.transport_error` does the same for particle tables
you have without a project.

Is the estimate meaningful?
---------------------------

``variance`` is the difference of two sample variances, each from a few
thousand particles. It is noisy and is sometimes negative. Two checks tell
you whether a value means anything:

- ``result.noise`` is the standard error of ``variance``, from the
  particles of both runs. A ``variance`` within two or three times ``noise``
  is not resolved.
- Over many releases, take the mean of the signed ``variance``, by hour,
  season, or site. Its uncertainty is the standard deviation of the
  releases' values divided by the square root of their number. Do not clip
  each value at zero first, because that turns noise into a positive error.
  ``result.sd`` treats a negative variance as zero, so use it only once the
  variance is resolved.

Take the mean and not the median. Most particles miss the sources and a few
cross them, so the per-particle enhancement is skewed, and so is the
estimate. The median of a skewed estimate is below its mean
(:ref:`validation-mean-median`).

Near a strong source a few particles carry most of the enhancement. One
release's ``variance`` then depends on those few particles and is rarely
resolved. Combine releases.

For a column release the levels are added so that the noise in each level
averages out over releases, as it does for a point release
(`What the numbers mean`_). Where the error changes sharply with height,
the column variance comes out high, by up to about 20 %.

The signal is largest when turbulence spreads the particles least, at night
and in winter. On a convective afternoon the unperturbed particles already
fill the boundary layer. The wind error adds little, and the estimate is
usually within its noise.

One variance per release
-------------------------

An inversion that uses ``variance`` as the transport part of the
model-data mismatch gets a diagonal matrix, because PYSTILT gives one
variance per release. That treats the transport errors of different
observations as independent, and they are not. A wind error with
``tluverr: 260`` stays correlated for about four hours, so hourly
observations at one tower share most of their transport error with their
neighbors, and nearby sites share it too. PYSTILT does not estimate that
covariance. Used as it is, the diagonal counts correlated observations as
independent information, so the posterior uncertainty tends to come out too
small. Averaging the observations over the correlation time before the
inversion, or adding off-diagonal terms from your own estimate, reduces
the effect.

What the numbers mean
---------------------

``result.levels`` shows the calculation for each release level. A point
release has one level.

- ``height`` is the level's mean release height in meters, and ``n`` its
  number of particles.
- ``weight`` is the level's share of the particles.
- ``mean_orig`` and ``mean_err`` are the mean enhancement per particle
  without and with the perturbation. Their weighted sums are
  ``result.enhancement`` and ``result.enhancement_perturbed``.
- ``var_orig`` and ``var_err`` are the variances of the per-particle
  enhancement, and ``dvar`` is their difference. This is Lin and Gerbig's
  equation 4 for the level.
- ``noise`` is the standard error of ``dvar``.
- ``factor`` is what the level's ``dvar`` is multiplied by in the column.
  ``result.variance`` is ``(factor * dvar).sum()``.

``result.enhancement`` is close to what the footprint gives. The two differ
a little because the footprint smooths the particles onto its grid.

A column release's particles are grouped into ``levels`` release-height
bins of equal width, 20 by default. A multipoint or slant release with no
more than ``levels`` release heights gets one level per height. The levels
are then added with an exponential error correlation in the vertical:

.. math::

   \sigma^2 = \sum_i \mathrm{factor}_i\, \mathrm{dvar}_i,
   \qquad
   \mathrm{factor}_i = w_i \sum_j w_j R_{ij}

Here ``w`` is ``weight``. ``R`` is the correlation between two levels: the
mean of :math:`e^{-|h_p - h_q| / L}` over the particles ``p`` of one level
and ``q`` of the other, where ``h`` is a particle's release height. ``L`` is
``length_scale``, 356 m by default (X-STILT's value). With
``length_scale=None`` the levels are independent, and ``factor`` is
``weight`` squared. For a point release ``factor`` is 1.

Written over pairs of levels, the sum is

.. math::

   \sigma^2 = \sum_{i,j} w_i w_j R_{ij}\,
              \frac{\mathrm{dvar}_i + \mathrm{dvar}_j}{2}

so a pair of levels counts with the mean of its two ``dvar``. ``R`` is
taken between the particles, not between the levels' mean heights, so
``levels`` only sets how finely ``dvar`` is resolved in height.

By default every particle counts, as in Lin and Gerbig. ``percentile=0.99``
reproduces X-STILT's trimming
(`Wu et al., 2018 <https://doi.org/10.5194/gmd-11-4843-2018>`_). It drops
the top 1 % of particles in each level before taking the variance, which
damps the few particles that pass over a point source at the cost of a
small bias. The :doc:`X-STILT migration page <migration/x_stilt>` lists
where the rest of the calculation differs.

PYSTILT uses each level's ``dvar`` as it is, with its sign, and the column
sum is linear in it. The noise in ``dvar`` therefore averages out over many
releases, for a column as for a point release.

A pair of levels could instead count with the product of its two standard
deviations, :math:`\sqrt{\mathrm{dvar}_i\, \mathrm{dvar}_j}`. The two
forms agree when both levels have the same error. Where the error changes
with height within a correlation length, the mean is the larger: by 2 % for
an error that falls by a factor of e in 1000 m, 7 % in 500 m, and 20 % in
250 m. PYSTILT takes the mean because the square root of a noisy ``dvar`` is
too small on average, by the same amount at every release, so an average
over releases stays too small.

Fitting a line through only the levels where ``dvar`` is positive would
bias the result upward: it keeps the levels whose variance happened to
rise, so under pure sampling noise it reports a positive error at every
level.

The method measures how much the wind error moves particles between flux
cells. It says little when the flux field is uniform, and it is only as
good as the wind statistics you gave the run. It covers transport only.
Emission and retrieval errors are separate terms. Wind errors also move
the trajectory endpoints, and with them the background. Pass a background
field to include that part (:doc:`background`).

Mixed-layer height
------------------

A real error in the mixed-layer height is shared. Every particle in the
valley sees the same layer, too shallow or too deep. ``ziscale`` models
this. It multiplies HYSPLIT's mixed-layer height by one factor for every
particle. Runs with factors above and below 1.0 show how sensitive the
enhancement is to the mixed layer. Declare them as variants of the same
project:

.. code-block:: yaml

   variants:
     hrrr: {}
     hrrr-zi06: {ziscale: 0.6}   # every hour of the run; a list gives one factor per hour
     hrrr-zi14: {ziscale: 1.4}

Before you run them:

- Set ``krand: 2`` and a ``seed`` under ``models: hysplit:``. Every variant
  then draws
  the same turbulence, and the difference between variants is the mixed
  layer alone. Without a seed each run adds its own sampling noise.
- HYSPLIT applies the minimum mixing depth ``kmix0`` (150 m by default)
  after the factor. A mixed layer already at that floor is not lowered
  further.
- HYSPLIT holds at most 150 hourly factors. A single ``ziscale`` value is
  repeated for every hour, so it needs ``abs(n_hours) <= 150``. For a
  longer run, give a list. Hours past the end of the list are unscaled.

How much it matters depends on the release. A column spans the mixed
layer, so a change in its depth mostly moves influence around inside the
column, and the column enhancement changes little. A surface release has
no such averaging and can change by tens of percent. Test it for your own
releases.

The spread between these runs is a sensitivity. To turn it into an error
you need to know how far the meteorology's mixed-layer height is from the
real one. One way is to compare it with radiosonde profiles, analyzed with
the bulk Richardson method HYSPLIT uses by default (``kmixd: 3``).

Notes
-----

- Lin and Gerbig derived their scales from variograms of analyzed minus
  radiosonde winds, and got about 120 km, 4 hours, and 900 m for an 80 km
  analysis. For a 3 km model such as HRRR the horizontal scale is much
  shorter (:ref:`wind-error-statistics`).
- With ``krand: 4`` the clock gives only about 5000 distinct seeds, so two
  realizations can be identical. With a few realizations this is very
  unlikely. With a hundred it is more likely than not.
- With ``krand: 2``, realization 0 uses ``seed`` itself, as STILT-R's error
  run does.
- ``noise`` is a standard error. The variance of ``n`` values has the
  sampling variance ``(m4 - var²) / n``, where ``m4`` is their fourth
  central moment. A level's ``noise`` adds this for the simulation without wind
  errors and for the wind-error simulation, the second divided by the number of realizations
  ``N``, and ``result.noise`` is ``sqrt(((factor * noise) ** 2).sum())``.
  For two that spread alike, the noise with ``N`` realizations is
  ``sqrt((1 + 1/N) / 2)`` times that of a single realization, which never falls
  below ``1/sqrt(2)``. With ``percentile`` below 1 the moments are those of
  the particles kept.
