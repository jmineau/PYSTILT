API Reference
=============

Every public class and function, grouped by what it is for. To find out how
to do something, start with the :doc:`../guides/index` instead.

:doc:`core`
   ``Project``, releases, simulations, particles, footprints and their
   plots, the Jacobian, the background and transport error, spatial
   geometries, sampling, and exceptions.

:doc:`particles`
   The particle table a transport model run gives: its columns and units.

:doc:`layout`
   The files of an output directory, for reading them without PYSTILT.

:doc:`configuration`
   Every ``config.yaml`` option.

:doc:`observations`
   Column, satellite and mobile measurements: product readers and their
   columns, sounding selection, releases from soundings and from tracks,
   slant geometry, the modeled column, and plume backgrounds.

`runtraj's API reference <https://jmineau.github.io/runtraj/stable/reference/index.html>`_
   The particle runs are runtraj's, and so are the classes and functions
   behind them: the output directory, running locally or on a scheduler,
   HYSPLIT, meteorology, particle transforms, and the exceptions.

.. toctree::
   :maxdepth: 2

   core
   particles
   layout
   configuration
   observations
