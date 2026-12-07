Tutorials
=========

Each tutorial answers a question from start to finish. They assume
:doc:`../getting_started/quickstart` and nothing else. The first two run
when these pages are built, so their numbers and figures are real output.

:doc:`tower_day`
   Run a footprint for every hour of a winter day at a rooftop tower, and
   compare where the air comes from in the afternoon and at night.

:doc:`footprints_to_concentrations`
   Multiply footprints by an emissions map and a few point sources to model
   the enhancements a tower should have seen.

:doc:`satellite_column`
   Turn a TROPOMI methane orbit into releases with their own averaging
   kernels, run them, and compare modeled and observed enhancements.

`Your first footprint on Colab <https://colab.research.google.com/github/jmineau/PYSTILT/blob/main/docs/tutorials/colab.ipynb>`_
   Make one footprint in Google Colab, with nothing installed on your own
   computer: PYSTILT, HYSPLIT from NOAA, and a day of sample meteorology.

.. toctree::
   :maxdepth: 1
   :hidden:

   tower_day
   footprints_to_concentrations
   satellite_column
