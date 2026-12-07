Particle Weighting (Transforms)
===============================

A footprint is the mean surface influence of a simulation's particles. A
*transform* changes how much each particle counts in that mean. It
multiplies the particle table's ``weight`` column, and the footprint is made
from ``flux_sensitivity`` times ``weight``. You need one in two cases:

- **A column measurement** (satellite, TCCON, EM27/SUN). List
  ``averaging_kernel`` and then ``pressure_weighting``, so the footprint
  weights the air the way the retrieval does.
- **A species lost on the way**, which decays, deposits to the ground, or
  reacts with OH. A transform scales each particle by the fraction of the
  tracer that survives to the release.

A tower measurement of CO2 or methane needs none: with no transforms every
particle counts equally, which is the standard STILT footprint.

List transforms in ``config.yaml`` as the footprint's ``transforms`` (in its
block under ``stages:`` as the default, or under a variant's ``stages``), or
pass them to :meth:`stilt.Simulation.calc_footprint`. They run once, in order,
starting from the unweighted particles. The transforms are runtraj's
(:mod:`runtraj.transforms`), the package that makes PYSTILT's particle
runs, so the same ones work on particles with no footprint. In a PYSTILT
project they are footprint settings, so a
variant that adds one shares the particles of the variant without it, and
no transport model runs again. Each footprint file records the transforms it
was made with.

Built-in transforms
-------------------

.. code-block:: yaml

   stages:
     footprint:
       class: stilt.footprint.FootprintStage
       grid: {xmin: -113.0, xmax: -110.5, ymin: 40.0, ymax: 42.0, xres: 0.01, yres: 0.01}
       transforms:
         - kind: averaging_kernel
           levels: [0, 500, 1000, 2000]
           values: [1.0, 0.95, 0.8, 0.5]
         - kind: pressure_weighting
         - kind: first_order_lifetime
           lifetime_hours: 4.0
         - kind: dry_deposition
           velocity: 0.01
         - kind: oxidation
           a: 2.45e-12
           e_over_r: 1775
           oxidant: oh.nc

``averaging_kernel`` (:class:`runtraj.transforms.AveragingKernel`)
   Multiplies each particle's weight by the kernel, interpolated to the
   particle's release height (``release_height``). The ``levels`` are in
   meters in the release's vertical reference: above ground, or above sea level for a
   release built with ``altitude_ref="msl"``. For a kernel on pressure
   levels (hPa), set ``coordinate: pressure``. Outside ``levels`` the kernel
   keeps its end values. Fold any instrument-specific factor, such as
   TCCON's wet-air scaling, into ``values``. Adds an ``ak_weight`` column.

``pressure_weighting`` (:class:`runtraj.transforms.PressureWeighting`)
   Weights each particle by the share of the column's air mass it stands
   for. A column instrument averages over air mass. HYSPLIT releases
   column particles evenly in height, so an unweighted mean gives too much
   weight to the thin air near the column top.

   The weights come from the particles themselves, as in X-STILT. PYSTILT
   fits a hypsometric curve, :math:`\ln p = b + a z`, to the particles'
   heights and pressures at their first output step. It evaluates the curve
   at each release height to get the release pressure. Each release height
   then stands for the slab of air centered on it, with the ground closing
   the lowest slab. HYSPLIT places each particle at random inside its own
   slab of the column, so the slab around the release height is the air the
   particle stands for. The :doc:`X-STILT migration page
   <migration/x_stilt>` lists how this differs from X-STILT's weights.

   A multipoint release releases several particles from each point. They
   share one release height, so the point's slab is split evenly among
   them. The weighted footprint does not depend on how many particles each
   point released.

   You do not need to supply anything. Pass ``surface_pressure`` (hPa) to
   use the retrieval's surface pressure in place of the fitted one. The
   transform needs ``pres`` and ``zagl`` in ``varsiwant``, and both are
   there by default. A release with ``altitude_ref="msl"`` also needs
   ``zsfc``, the terrain height, so the fit can be made against height
   above sea level. It adds ``xpres`` (release pressure, hPa) and ``pwf``
   columns.

   The weights add up to the fraction of the atmosphere's mass the column
   covers, about 0.3 for a 0 to 3 km column. The rest of the atmosphere is
   above the column top. Surface fluxes do not reach it within the
   back-trajectory, and it belongs with the prior profile. The weighted
   footprint does not change size with ``numpar``.

   The lowest particle's slab reaches down to the surface. A column that
   starts above the ground still measures the air below it, so that
   particle carries the whole sub-column. Start the release at or near
   the surface unless that is what you want.

``first_order_lifetime`` (:class:`runtraj.transforms.FirstOrderLifetime`)
   Multiplies the weight by :math:`\exp(-\text{age} / \tau)`, where
   :math:`\tau` is ``lifetime_hours``. The age is the particle's time since
   release, its ``age`` column.

``dry_deposition`` (:class:`runtraj.transforms.DryDeposition`)
   Multiplies the weight by the fraction of a depositing tracer that survives
   from the particle's position to the release. Use it for a soluble gas
   or a fine aerosol. While a particle is below ``surface_layer_depth``,
   the tracer is lost at the rate ``velocity`` (m/s) divided by that depth,
   HYSPLIT's own dry deposition rule. HYSPLIT does not deposit in a STILT
   run, so one run serves every species.

   The depth is the one number to choose, and we recommend leaving it
   unset. Unset, it is HYSPLIT's: the highest internal level at or below
   75 m of the grid the run's particles record, which is 50 m on HRRR. With
   50 m the transform came within 0.5 % of HYSPLIT's own mass loss in a
   forward and two backward runs. Particles that record no internal grid,
   such as those of another transport model, need the depth set. The choice matters most
   at night near the ground: with particles released at 10 m on a stable
   night, 30 m gave a surviving fraction of 0.53 after 6 h and 75 m gave
   0.62.

   The transform needs ``zagl`` at every one-minute time step, so keep
   ``outdt: 0``, the default. It refuses hourly particles, which do not say
   how long a particle stayed near the ground. Wet removal and
   gravitational settling are not included.
   :func:`~runtraj.transforms.dry_deposition_survival` gives the surviving
   fraction for each row of the particle table, if you want the particles
   rather than a footprint.

``oxidation`` (:class:`runtraj.transforms.Oxidation`)
   Multiplies the weight by the fraction of the tracer that survives a reaction
   with an oxidant on its way from the particle's position to the
   release. Use it for a species lost mainly to OH, such as CO or ethane.
   At each row the loss rate is :math:`k(T) [X]`: the rate constant
   :math:`k = a \exp(-E/R \, / \, T)`, with ``a`` and ``e_over_r`` as the
   JPL and IUPAC tables give them, times the oxidant's number density
   ``oxidant`` in molecules cm⁻³. Give the oxidant as one number or as a
   netCDF file of a gridded field (an OH climatology or a chemistry model's
   output) on ``lat``/``lon``, with pressure levels in hPa and ``time`` if
   it has them. Each row takes the value of the cell it is in; a row
   outside the field has no loss there. ``stilt check`` reports a missing
   file or variable before the run.

   The temperature is the particles' ``temperature`` when ``varsiwant`` has
   ``temz``.
   Otherwise it comes from ``pressure`` and ``density``, which are there by
   default, through the ideal gas law. That is within about 1 K of
   HYSPLIT's ``temperature`` in dry air, about 2 % in the rate for methane and OH.

   For methane at regional scales you do not need it: its lifetime
   against OH is about nine years, and over a few days of trajectory the
   footprint changes by less than 0.1 %.

Other losses
~~~~~~~~~~~~

Any loss whose rate you can compute at every row works the same way, as
long as the rate does not depend on how much tracer the particle carries.
:func:`~runtraj.transforms.survival` takes a rate per row, in s⁻¹, and
returns the fraction that reaches the release; the built-in lifetime,
deposition and oxidation transforms are special cases of it. Use it in your
own transform for rain-out, photolysis, or a lifetime from a chemistry
model. A loss that depends on the tracer itself, as NOx's lifetime depends
on NOx, has no footprint: it needs the emissions and a chemistry model
along each trajectory.

One kernel per release
-----------------------

A satellite product gives each sounding its own averaging kernel, and an
EM27/SUN kernel changes with the solar zenith angle. For these, name a
table in the project in place of inline ``levels`` and ``values``. In the
footprint's block:

.. code-block:: yaml

   transforms:
     - kind: averaging_kernel
       table: kernels
       coordinate: pressure
     - kind: pressure_weighting

The table has a ``release`` column with the release id, and one row per
kernel point with its ``level`` and ``value``. Build it with
:func:`~runtraj.transforms.averaging_kernel_table` from the releases you
added and the kernels in your product, and add it to the project:

.. code-block:: python

   from runtraj.transforms import averaging_kernel_table

   table = averaging_kernel_table(releases, levels=df.ak_pressure, values=df.ak)
   project.add_table("kernels", table)     # tables/kernels.parquet

:func:`~stilt.observations.releases_from_soundings` returns this table
for you. Pass ``levels`` as one array per release, or as a single array
when all kernels share one grid. When the footprint is made, the
transform looks up the release's id in the table. The table is part of
the project, so this works the same in a notebook, with ``stilt run``, and
on Slurm workers. A release with no rows in the table raises an error, and
``stilt check`` lists those releases before a run, with the table's ids that
match no release (:doc:`checking`). ``table`` also takes the path of a
Parquet or CSV file, relative to the project root.

In Python
---------

The same classes work directly on a simulation:

.. code-block:: python

   from runtraj.transforms import AveragingKernel, PressureWeighting

   foot = sim.calc_footprint(
       transforms=[
           AveragingKernel(levels=[0, 1000, 2000, 3000], values=[1.0, 0.95, 0.85, 0.7]),
           PressureWeighting(),
       ],
   )

``transforms=`` takes the place of the variant's own transforms for this
footprint, and the footprint records them. ``grid``, ``smooth_factor`` and
``tres`` work the same way. The footprint is returned, not written, so
nothing in the project changes. Without a simulation,
:func:`stilt.calc_footprint` takes the same ``transforms``.

To see what a transform did, apply it to the particle table yourself:

.. code-block:: python

   weighted = PressureWeighting().apply(sim.particles)
   weighted.drop_duplicates("particle")[["release_height", "xpres", "pwf"]]

Writing your own transform
--------------------------

A transform is any object with an ``apply`` method::

   def apply(self, particles, release=None, directory=None) -> pd.DataFrame

It takes the particle table, the release the particles were released
from, and the project directory, and returns a new table. To name it in
``config.yaml``, write it as a pydantic model: its fields are the keys you
set in YAML. Return a new table and leave the one you are given unchanged.

.. code-block:: python

   # mypkg/transforms.py
   import numpy as np
   import pandas as pd
   from pydantic import BaseModel

   from runtraj.transforms import release_coordinate, weigh


   class BoundaryLayerOnly(BaseModel):
       """Drop influence from particles released above ``max_height`` m AGL."""

       max_height: float = 1500.0

       def apply(self, particles, release=None, directory=None):
           z = release_coordinate(particles, "release_height") # one value per particle
           keep = z.reindex(particles["particle"].to_numpy()) <= self.max_height
           return weigh(particles, np.where(keep.to_numpy(), 1.0, 0.0))

In the footprint's block of ``config.yaml``, set ``class`` to the class's
import path. The other keys are the model's fields:

.. code-block:: yaml

   transforms:
     - class: mypkg.transforms.BoundaryLayerOnly
       max_height: 1200

What a transform may do
~~~~~~~~~~~~~~~~~~~~~~~

The footprint is gridded from ``flux_sensitivity`` times ``weight``, so a transform
changes the footprint by multiplying ``weight``, with
:func:`runtraj.transforms.weigh`. It may add columns as well, such as a
chemistry step's per-particle concentrations. ``sim.background`` reads
each particle's weight at its endpoint, and ``sim.transport_error``
weights its enhancements the same way as the footprint, so a transform that
changes ``flux_sensitivity`` itself, rather than ``weight``, changes the footprint but
not the background's weights.

A few rules keep custom transforms working everywhere:

- **Return a copy.** ``sim.particles`` must still hold the unweighted
  particles after a footprint is made. :func:`~runtraj.transforms.weigh`
  returns one.
- **Make it importable wherever it runs.** Workers open the project from
  ``config.yaml``, so ``mypkg`` must be installed on the Slurm nodes or in
  the container. A project config that names a transform PYSTILT cannot
  import fails to load, with the import error. A stored footprint that
  names one can still be read, with a warning. That entry of
  ``foot.stilt.config.transforms`` is left as its settings mapping.
- **Get anything outside the table from the release or the directory.**
  ``release.id`` is the key for any per-release input file, and
  ``release.altitude_ref`` says whether heights are above ground or sea
  level. ``directory`` is the project directory. Read a file named in your
  transform's settings relative to it, as the ``averaging_kernel`` table
  is read. Both can be ``None`` when a transform is applied to particles
  alone, so raise a clear error if yours needs them.

- **Let** ``stilt check`` **see its inputs** (optional). A ``check(self,
  releases, directory)`` method gets the project's release ids and
  directory and returns what is wrong, as ``(check, release id or None,
  message)`` tuples, so a missing input file shows up before any run. The
  ``averaging_kernel`` checks its table this way. Set ``reads_zsfc = True``
  on the class if it reads ``terrain_height`` for a release above sea level, as
  ``pressure_weighting`` does, and ``stilt check`` says when ``varsiwant``
  lacks it.

A transform named in ``config.yaml`` must be a pydantic model, because
PYSTILT writes it back out to the footprint folder's ``_settings.yaml``
and to each footprint file. A config that names a plain class fails to
load. The Python ``transforms=`` argument takes any object with ``apply``.

The functions the built-ins use are public in :mod:`runtraj.transforms`:
:func:`~runtraj.transforms.weigh`,
:func:`~runtraj.transforms.release_coordinate`,
:func:`~runtraj.transforms.particle_pwf`,
:func:`~runtraj.transforms.ak_weights`, and
:func:`~runtraj.transforms.survival`. Build on them before writing your own
weighting from scratch.
