Coming From stiltctl
====================

This page is for stiltctl users who run STILT on cloud infrastructure.
PYSTILT does not run a service: there is no work queue and no long-lived
worker. It runs a project's unfinished releases on the backend the project
names (this machine, a Slurm or PBS job array, or a Kubernetes indexed Job),
and decides what is finished from the output files.

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - stiltctl concept
     - stiltctl pattern
     - PYSTILT equivalent
   * - Work submission
     - service-oriented submit API
     - ``stilt run``, ``project.run()``, or ``project.submit()`` (:doc:`../running`)
   * - Batch worker
     - queue worker job
     - one task of a Slurm job array or a Kubernetes indexed Job,
       ``stilt run --task I/N`` (:doc:`../containers`)
   * - Long-lived worker
     - service deployment
     - none. Run ``stilt run`` again when releases are added; finished
       ones are skipped.
   * - Tracking what has run
     - PostgreSQL queue tables
     - the output files (:ref:`finished-work`)

To build a queue-backed deployment of your own, the unit of work is a
command line: ``stilt run <project> --releases ids.txt`` or ``--task I/N``,
which any worker with the project's filesystem can run. Its exit code says
whether every simulation finished (:ref:`exit-codes`).
