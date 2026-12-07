Citing PYSTILT
==============

A footprint depends on the PYSTILT release that made it, the HYSPLIT build
that made its particles, and the settings. This page says what to cite and
what to report in a paper, and which releases give different footprints
for the same settings.

What to cite
------------

- **STILT**, the method: Lin et al. (2003) and Fasoli et al. (2018), and
  Wu et al. (2018) for column measurements (:doc:`../getting_started/what_is_stilt`
  has the links).
- **PYSTILT**, the code: the Zenodo DOI of the release you ran. Zenodo
  archives every release with a DOI of its own. The DOI
  `10.5281/zenodo.22211796 <https://doi.org/10.5281/zenodo.22211796>`_,
  which the README and GitHub's "Cite this repository" give, always opens
  the newest release, and its page lists the DOIs of the others.
- **HYSPLIT**, which makes the particles: Stein et al. (2015),
  `doi:10.1175/BAMS-D-14-00110.1 <https://doi.org/10.1175/BAMS-D-14-00110.1>`_,
  as NOAA's terms of use ask.

What to report
--------------

Report what someone needs to make the same footprints:

- The PYSTILT version, and from 0.1.0a30 the runtraj version and the
  HYSPLIT build. A settings folder's ``_settings.yaml`` records the
  versions that wrote it and the build (``model_version``, and the SHA-256
  of ``hycs_std`` in its settings), and every footprint file records the
  PYSTILT version that wrote it (``stilt:pystilt``;
  :doc:`../reference/layout`).
- The met: its source, resolution and any crop.
- ``numpar``, ``n_hours``, ``krand`` and ``seed``, and any setting you
  changed from the values ``stilt init`` writes.
- The footprint grid, ``smooth_factor`` and ``hnf_plume``.
- How much the footprints vary with the particles' random numbers, and
  for which ``numpar`` (:ref:`particle-noise`).

Releases that change footprints
-------------------------------

A settings folder is named from the settings, not from the code, so two
releases can write different numbers into folders of the same name. The
table lists every release whose footprints differ, for the same settings and
met, from those of the release before it, and which footprints. A release
not listed gives the same footprints as the one before it. Releases that
only rename a setting or a settings folder, or that refuse particles that
gave a wrong footprint, are not listed. The release's section of the
`changelog <https://github.com/jmineau/PYSTILT/blob/main/CHANGELOG.md>`_
says more.

For the most common run, a backward point release given in meters above
ground, with no transforms and the default ``veght``, on a
longitude/latitude grid with whole-degree edges, whose particles stay away
from 180 degrees, footprints changed only at 0.1.0a20 (seeded runs, and
variants that raise ``numpar``), 0.1.0a27 (fine grids) and 0.1.0a30 (the
HYSPLIT you install).

.. list-table::
   :header-rows: 1
   :widths: 12 30 58

   * - Release
     - Footprints that change
     - What changed
   * - 0.1.0a7
     - Weighted by a coarse profile (``apply_vertical_operator``)
     - The profile's values are layer weights shared among a level's
       particles, so the weighted footprint no longer scales with
       ``numpar``.
   * - 0.1.0a8
     - Weighted by pressure (``coordinate="pressure"``)
     - Each particle's weight comes from its release row, not from each
       row along its path.
   * - 0.1.0a12
     - Multipoint and slant releases
     - Particles get the height they were released at, which the
       near-field correction and the weighting use. It was matched by
       position, off by 190 to 700 m.
   * - 0.1.0a13
     - Grids whose edges are not exact in binary (``ymin=40.45``,
       ``ymax=40.93``)
     - The last row or column of cells, which was lost, is there.
   * - 0.1.0a18
     - Forward runs with ``hnf_plume``
     - The near-field correction grows the plume from the release
       outward. Backward runs do not change.
   * - 0.1.0a20
     - Runs with ``krand: 2`` and a ``seed``; variants that raise
       ``numpar`` above the defaults'
     - HYSPLIT gets the seed as ``-(|seed| + 1)``, so the seed takes
       effect: before, every seed gave the same particles as none. A
       variant's ``numpar`` is no longer capped at the defaults' ``maxpar``.
   * - 0.1.0a21
     - Pressure weighting of multipoint, slant and above-sea-level releases
     - Each release height gets its pressure slab, and a release above sea
       level is fitted against its height above sea level.
   * - 0.1.0a22
     - Made with ``Footprint.calculate`` or ``Trajectories.footprint`` from
       settings with transforms
     - These apply the transforms; before, only a project's run did.
   * - 0.1.0a23
     - ``hnf_plume`` with ``veght`` above 1
     - The near-field correction reads such a ``veght`` as meters above
       ground, as HYSPLIT does, not as a fraction of the mixed layer.
   * - 0.1.0a25
     - Multipoint releases with ``maxpar`` unset
     - Every location gets its particles; the last locations got fewer or
       none.
   * - 0.1.0a27
     - Projected grids; fine grids; ``hnf_plume`` above sea level; grids
       around the globe
     - On a projected grid the smoothing kernel is as wide as on a
       longitude/latitude grid of the same cells (it was a few meters).
       Particle steps in the first 100 minutes are interpolated when they
       move more than a cell per step, as STILT-R does; this never ran
       before, so a fine grid (0.002 degrees at a tower) changes and a
       0.01 degree grid seldom does. The near-field plume of a release
       above sea level starts at the ground. A particle cloud across 180
       degrees is smoothed as one cloud, and on a grid around the globe the
       smoothing past one edge is added at the other.
   * - 0.1.0a28
     - Grids at or across 180 degrees
     - Particles just across 180 degrees are smoothed onto a grid with an
       edge at or near it, and a step across 180 degrees in the first 100
       minutes is interpolated the short way.
   * - 0.1.0a30
     - All, through HYSPLIT
     - PYSTILT includes no HYSPLIT: the footprints are those of the HYSPLIT
       you install, and STILT-R's v5.1.0 build gives the particles of the
       releases before. Settings left out take HYSPLIT's defaults, not
       STILT-R's; ``stilt init`` writes STILT-R's values. The particles are
       runtraj's from here on, so a footprint also changes when the runtraj
       a release installs changes its particles (runtraj's changelog says
       when). 0.1.0a30 accepts any runtraj 0.1, so its particles depend on
       the runtraj installed with it; later releases each require one
       runtraj pre-release.
   * - 0.1.0a32
     - Forward runs, by layer; column releases longer than one time step;
       the ``oxidation`` transform
     - In a forward run, the particle row at the end of a layer stays in
       that layer. With runtraj 0.1.0a8, a column's particles get their
       release heights by time step (with a release longer than one step
       they were up to the column's height too high), and ``oxidation``
       reads its oxidant's levels in their own units.

0.1.0a1 to 0.1.0a29 include the same ``hycs_std``, HYSPLIT v5.1.0 as
STILT-R ships it.
