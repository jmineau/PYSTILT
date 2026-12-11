Results In Other Tools
======================

A footprint can be drawn on a web map, written as a CF NetCDF file or in the
PARIS format that openghg reads, and the particles written as CF
trajectories. This page is about those, and :doc:`outputs` about reading the
results in Python.

.. This page runs when the docs are built, on the sample project of
   docs/_ext/docs_examples.py (four releases, all complete).

.. ipython:: python
   :suppress:

   import os

   import docs_examples

   docs_cwd = docs_examples.temp_workdir(sample=True)

.. ipython:: python
   :suppress:

   import stilt

   project = stilt.Project("./my_project")
   sim = project.simulation("202101150800_-111.848_40.766_10", "hrrr")
   foot = sim.footprint

.. _footprint-maps:

Footprints on a web map
-----------------------

To show each footprint on a web map, add a block for the map stage after
the footprint's in ``config.yaml`` (:class:`~stilt.footprint.MapStage`,
which needs the ``visualization`` extra). Its keys are the color scale, the same for every
image so that two hours compare by eye. The defaults, 1e-5 to 1e-1, suit a
tower's footprint. A column release's footprint is mostly below 1e-5 and
draws nearly blank, so lower ``vmin`` and ``vmax`` for a column:

.. code-block:: yaml

   stages:
     footprint:
       class: stilt.footprint.FootprintStage
       grid: {xmin: -113.0, xmax: -110.5, ymin: 40.0, ymax: 42.0, xres: 0.01, yres: 0.01}
     map:
       class: stilt.footprint.MapStage
       vmin: 1.0e-5
       vmax: 0.1

Each release gets ``<release id>.json`` in the map's folder of the output
directory, written after its footprint. It holds the footprint summed over
time as a PNG data URL (``image``), the image's corners as
``[[south, west], [north, east]]`` (``bounds``), the release, its time in
UTC, the color scale and the footprint's units. The image's rows are spaced
as on a web map, so Leaflet places it with
``L.imageOverlay(entry.image, entry.bounds)``. An empty footprint gets a
file with ``image`` and ``bounds`` null. A footprint grid across 180° is
drawn as any other: its ``bounds`` run east past 180 (``[[-5, 170], [5, 190]]``
for a grid from 170 to -170), which Leaflet draws in the right place. The map
stage draws longitude/latitude footprints only: on a projected grid (``crs``
in the footprint's ``grid``) its map fails with an error saying so.

:doc:`../reference/configuration` lists the map's keys.

A footprint can be written as a CF NetCDF file, the particles as CF
trajectories, and a footprint in the PARIS format that openghg reads.

Footprints as NetCDF
--------------------

.. ipython:: python

   foot.stilt.to_netcdf("footprint_2021-01-15_08.nc")
   foot = stilt.read_footprint("footprint_2021-01-15_08.nc")

The file follows the CF-1.8 conventions and records the release and the
settings used to make it, so ``stilt.read_footprint`` reads it back whole.

Particles in trajan and other CF tools
--------------------------------------

``sim.particles.stilt.to_cf_trajectories()`` returns the particles as an
:class:`xarray.Dataset` that follows the CF-1.10 conventions for
trajectories, which `trajan <https://opendrift.github.io/trajan/>`_,
cf-xarray, and other tools that read CF trajectory files open:

.. ipython:: python

   ds = sim.particles.stilt.to_cf_trajectories()
   ds

Write it with :meth:`xarray.Dataset.to_netcdf`. A particle table from
:func:`stilt.run_trajectories` converts the same way.

Each particle is one trajectory. The coordinates are:

``trajectory``
   The particle number, marked ``cf_role: trajectory_id``.
``time``
   The particle table's ``time``, in UTC.
``lon``, ``lat``
   Longitude and latitude in degrees.
``zagl``
   Height above ground in meters (``standard_name: height``).

``age``, the seconds since release, is a data variable, and so is every other
numeric column of the table (``flux_sensitivity``, ``mixed_layer_height``, ...). The columns PYSTILT
and HYSPLIT write have units and long names; another column is kept without
units. A table with several realizations is refused: select one first,
``particles[particles.realization == k]``.

Every variable has dimensions ``(trajectory, obs)``, CF's incomplete
multidimensional array (CF-1.10, appendix H.4). ``obs`` counts output steps
from the release, so in a backward run ``time`` decreases along it. A
particle that leaves the meteorology domain stops early, and the rest of its
row is missing values.

trajan reads the file through its ``traj`` accessor:

.. code-block:: python

   import trajan  # registers ds.traj
   import xarray as xr

   ds.to_netcdf("trajectories.nc")
   ds = xr.open_dataset("trajectories.nc", decode_timedelta=False)
   ds.traj.plot()

``decode_timedelta=False`` keeps ``age`` in seconds rather than reading it
as a duration.

Footprints for openghg
----------------------

``sim.footprint.stilt.to_paris(sim.particles)`` returns the footprint in the
PARIS format, the NetCDF layout openghg reads with ``source_format="paris"``.
openghg can then combine it with its fluxes and boundary conditions as it
does footprints from NAME and FLEXPART. The footprint must have hourly layers
(``tres: 1h``, the default) on a longitude and latitude grid and be backward.

.. ipython:: python

   paris = sim.footprint.stilt.to_paris(sim.particles)
   paris

openghg stores a time-resolved footprint along ``H_back``, hours back from
the footprint's time, and pairs ``H_back = k`` with the flux hour that
*starts* ``k`` hours before it. The footprint's time is the release time.
The first layer of a backward run, layer -1, covers the hour before the
release time, so it goes to ``H_back = 1``. With the release at 18:00:

.. list-table::
   :header-rows: 1

   * - ``H_back``
     - Flux hour openghg pairs it with
     - PYSTILT layer
   * - 0
     - 18:00 to 19:00
     - none, after the observation; always zero
   * - 1
     - 17:00 to 18:00
     - -1
   * - 2
     - 16:00 to 17:00
     - -2
   * - 23
     - 19:00 to 20:00 the day before
     - -23

Layers -24 and earlier are summed into ``srr_residual``, which openghg
multiplies by a monthly mean flux, and ``srr`` is the sum of all layers.
openghg resolves hours within one day, so 23 layers are kept by hour, not
24. The values are PYSTILT's unchanged: ppm per (µmol m⁻² s⁻¹) is the same
quantity as the PARIS units, (mol/mol)/(mol/m2/s).

.. ipython:: python

   per_hour = paris.srr_time_resolved.sum(["latitude", "longitude"])
   per_hour.isel(time=0).values[:4]      # H_back 0 is empty; 1 is layer -1
   float(paris.srr.sum() - paris.srr_time_resolved.sum() - paris.srr_residual.sum())

One release of ``project.footprints().foot``,
``footprints.foot.sel(release=rid)``, converts as ``sim.footprint`` does.

Pass the particles, as above: openghg also expects ``particle_locations_n``,
``_e``, ``_s`` and ``_w``, the fraction of particles that first left the
footprint grid through each edge, by cell along the edge and by 1 km height
layer up to 20 km (:meth:`~runtraj.particles.ParticlesAccessor.grid_exits`).
Without the particles these are left out, and openghg refuses the file
unless told not to expect them. A particle that never left the grid counts
nowhere, so the four add up to the share that left:

.. ipython:: python

   float(sum(paris[f"particle_locations_{e}"].sum() for e in "nesw"))

A PARIS file holds one site, with one entry along ``time`` for each release
time. Convert each release, concatenate along ``time``, write the file, and
add it to openghg's object store:

.. code-block:: python

   import xarray as xr

   site = [project.simulation(r, v) for r, v in morning[["release", "variant"]].itertuples(index=False)]
   ds = xr.concat(
       [s.footprint.stilt.to_paris(s.particles) for s in site],
       dim="time",
       combine_attrs="drop_conflicts",
   )
   ds.to_netcdf("WBB-10magl_STILT_HRRR_SLV_co2_202401.nc")

   from openghg.standardise import standardise_footprint

   standardise_footprint(
       filepath="WBB-10magl_STILT_HRRR_SLV_co2_202401.nc",
       source_format="paris",
       site="wbb",
       domain="slv",
       model="STILT",
       inlet="10m",
       met_model="hrrr",
       species="co2",
       time_resolved=True,
   )

The file name, ``site`` and ``domain`` are this example's: WBB is a tower
in Salt Lake City and ``slv`` names the Salt Lake Valley domain. Use your
site code and a domain name of your own.

openghg is not a dependency of PYSTILT, and the versions of Python, pandas
and numpy it supports can differ from PYSTILT's. Write the files with
PYSTILT and add them from an environment of their own
(``pip install openghg``).

.. ipython:: python
   :suppress:

   os.chdir(docs_cwd)
