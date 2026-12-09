Observations
============

Functions for column and satellite workflows, and for mobile measurements
(below). They group soundings into overpasses, choose which soundings to
run, spread releases across a pixel, lay out slant lines of sight, and
turn a retrieval's pressure levels into altitudes (:doc:`/tutorials/satellite_column`,
:doc:`/guides/slant_columns`). They take plain arrays and tables and return
the inputs for :class:`~stilt.Release` objects. :func:`~stilt.averaging_kernel_table`
builds the per-release averaging-kernel table a satellite column's
``averaging_kernel`` transform reads; the other particle weights are in
runtraj's :doc:`transforms reference <runtraj:reference/transforms>`.

.. autosummary::
   :toctree: _api
   :nosignatures:

   stilt.observations.releases_from_soundings
   stilt.observations.group_by_overpass
   stilt.observations.select_observations_spatial
   stilt.observations.jitter_points
   stilt.observations.slant_points
   stilt.observations.pressure_altitudes
   stilt.averaging_kernel_table

Product readers
---------------

Each reader returns a table of soundings with the columns in
``SOUNDING_SCHEMA``, which :doc:`/guides/readers` describes.

.. autodata:: stilt.observations.SOUNDING_SCHEMA
   :no-value:

.. autosummary::
   :toctree: _api
   :nosignatures:

   stilt.observations.check_soundings

   stilt.observations.read_tropomi_ch4
   stilt.observations.read_oco2
   stilt.observations.read_tccon
   stilt.observations.read_ggg_oof
   stilt.observations.read_ggg_netcdf
   stilt.observations.read_coccon
   stilt.observations.read_proffast

Tracks
------

Releases along the track of a moving platform, and the link from each
measurement to its release (:doc:`/guides/tracks`). A track has the columns
in ``TRACK_SCHEMA``.

.. autosummary::
   :toctree: _api
   :nosignatures:

   stilt.observations.releases_from_track
   stilt.observations.check_track

.. autodata:: stilt.observations.TRACK_SCHEMA
   :no-value:

Plume background
----------------

The outline of a forward-run plume over a satellite swath, and the
background from the soundings beside it (:ref:`plume-background`).

.. autosummary::
   :toctree: _api
   :nosignatures:

   stilt.observations.plume_polygon
   stilt.observations.Plume
   stilt.observations.plume_background
   stilt.observations.PlumeBackground
   stilt.observations.plumes.kernel_density
   stilt.observations.plumes.density_polygon

The modeled column
-------------------

The column a retrieval would report for the modeled air: the enhancement,
the background, and the retrieval's prior where it is not sensitive.

.. autosummary::
   :toctree: _api
   :nosignatures:

   stilt.observations.modeled_column
