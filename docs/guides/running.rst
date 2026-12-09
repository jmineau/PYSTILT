Running
=======

The same project runs on your computer or on an HPC cluster, and only the
``execution`` section of ``config.yaml`` changes. We start every project on
a laptop or one node with a few releases, because a mistake shows up in
minutes there, and move it to Slurm once the footprints look right.

.. list-table::
   :header-rows: 1
   :widths: 18 52 30

   * - Where
     - Use it when
     - Setup
   * - Your computer
     - You're working in a notebook or script, or have up to a few hundred
       simulations. This is the default.
     - Nothing
   * - :doc:`slurm`
     - You have thousands of simulations and access to an HPC cluster that
       uses Slurm.
     - An ``execution`` section with your account and partition
   * - :doc:`containers`
     - You run many containers at once, such as a Kubernetes Job.
     - A volume the containers share, and ``stilt run --task``
   * - :ref:`other-schedulers`
     - Your cluster uses PBS, or another scheduler.
     - An ``execution`` section for PBS; otherwise ``stilt run --task``

Run a project
-------------

From the command line:

.. code-block:: bash

   stilt run ./my_project

From Python or a notebook:

.. code-block:: python

   import stilt

   project = stilt.Project("./my_project")
   project.run()

Both run every simulation that isn't finished yet and return when they are
done. ``project.run()`` returns the status table of the simulations it ran,
one row per simulation with a ``state`` column. Both read and write the
same project folder, so you can mix them: run with ``stilt run`` and
analyze in a notebook with ``stilt.Project("./my_project")``.

A finished simulation is skipped, so running again only runs what is left.
``--no-skip`` (``project.run(skip_existing=False)``) runs every simulation
again.

Use several CPU cores
---------------------

To run several releases at once, set ``cpus`` in the ``local`` block of
``execution``, which holds the settings of a run on this machine:

.. code-block:: yaml

   execution:
     backend: local
     local:
       cpus: 4

or, for one run, ``stilt run ./my_project --cpus 4``. Each of the ``cpus``
processes runs one release at a time, with all of that release's
variants. Set it to the number of CPU cores you can spare, because each
HYSPLIT run uses one core. A Slurm run has its own ``cpus``, per array task,
in the ``slurm`` block (:doc:`slurm`).

A Python script that calls ``project.run()`` with ``cpus`` above 1 needs its
code under ``if __name__ == "__main__":``. Python 3.14, macOS, and Windows
start each worker by importing the script again, so anything at the top of the
script runs again in every worker. ``Project.init`` there stops with a
``FileExistsError`` because ``config.yaml`` exists. Put the run under the guard:

.. code-block:: python

   import stilt

   if __name__ == "__main__":
       project = stilt.Project("./my_project")
       project.run()

``stilt run --cpus 4`` and a ``cpus`` of 1 need no guard.

You can stop a run at any time with Ctrl-C (or ``SIGTERM`` from ``kill``,
Slurm or Kubernetes). Releases that finished stay finished, and running
again starts the ones that were cut off from the beginning.

If a worker process is killed outright, most often by the kernel's
out-of-memory killer, the run stops with an error
(:class:`~runtraj.exceptions.WorkerDiedError`) and ``stilt run`` exits with 3. The pool
cannot say which release the worker held, so the error names every release
that was in progress. Nothing is marked failed and what finished stays
finished: run it again and only what is missing runs, with a lower ``cpus`` or
more memory per task if memory was the cause. The killed worker's directory in
the compute root is not removed; clear it by hand.

Save now, run later
-------------------

``Project.init`` and ``project.add_releases()`` save settings and
releases to the project folder without running anything.
``add_releases`` returns the ids of the releases it added:

.. code-block:: python

   project = stilt.Project("./my_project")
   release_ids = project.add_releases(releases)

Any machine that can see the folder can then run the project. To run only
the new releases, every variant of each, give their ids:

.. code-block:: python

   project.run(releases=release_ids)

``stilt run --releases ids.txt`` does the same from a file with one id
per line.

.. _object-store:

The output directory on an object store
---------------------------------------

The output directory can be on an object store such as Amazon S3 or Google
Cloud Storage. Write it as a URL:

.. code-block:: yaml

   output: s3://my-bucket/slv-2023

PYSTILT reads and writes it through `fsspec
<https://filesystem-spec.readthedocs.io>`_, so install the extra for your
store: ``pip install "pystilt[s3]"`` for ``s3://``, ``"pystilt[gcs]"`` for ``gs://``.
Credentials come from where those packages look for them, such as
``~/.aws/credentials`` or ``AWS_ACCESS_KEY_ID``. For another store that
speaks the S3 protocol, set ``AWS_ENDPOINT_URL``.

To use another output directory than ``config.yaml`` names, without
editing it, give ``--output`` to ``stilt run``, ``stilt submit``, or
``stilt status``, or open the project with ``stilt.Project(path,
output="s3://my-bucket/slv-2023")``.

Everything else is the same: the folder layout, reruns that skip finished
simulations, ``stilt status``, and loading results. Runs write each result
straight to the store, while HYSPLIT itself still runs in a workdir on local
disk (``--compute-root`` or ``RUNTRAJ_COMPUTE_ROOT``). Listing an object
store takes longer than listing a disk, so ``stilt status`` on a large
project is slower.

Commands
--------

``stilt init <project>``
   Create a project folder with a starter ``config.yaml`` and
   ``releases.csv``.

``stilt check <project>``
   List what would stop the project's runs, before any run starts, such as
   met files a release's run needs that are not there, a release outside
   the met's crop or the footprint grid, or a transform's input that is
   missing. Nothing is run or downloaded. It exits with 0 when it finds
   nothing and 1 when it lists anything (:doc:`checking` lists every
   check).

``stilt fetch <project>``
   Get the met files the unfinished simulations need, then exit. A met with
   ``download`` downloads what is missing, cropped to its subgrid, so the
   runs that follow download nothing; a met without it is only checked for
   missing files. ``--releases FILE`` and ``--output DIR`` are as for
   ``stilt run``. It exits with 0 when every file is there, 1 when the
   archive lacks some, and 3 when it was stopped (Ctrl-C or SIGTERM) or the
   archive was busy or unreachable (:ref:`exit-codes`).

   ``stilt submit`` and ``stilt run`` fetch first on their own
   (:ref:`fetch-once`). Run ``stilt fetch`` yourself to see whether the
   archive has every file before you submit, or before you start tasks with
   ``stilt run --task`` from another scheduler (:doc:`containers`).

``stilt run <project>``
   Run every unfinished simulation and wait until they are done, here or
   as a Slurm job array. Its options:

   - ``--backend`` and ``--n-workers`` override ``config.yaml`` for this run.
   - ``--cpus N`` runs ``N`` releases at once. Ctrl-C or ``SIGTERM`` stops
     them all and exits with 3, as does a worker killed for memory.
   - ``--no-skip`` reruns every simulation, finished or not.
   - ``--releases FILE`` runs only the releases listed in ``FILE``, one
     id per line.
   - ``--output DIR`` uses another output directory than ``config.yaml``
     names.
   - ``--compute-root DIR`` is the compute root: each run gets a new
     workdir in ``DIR``, removed after it succeeds. Projects can share
     one.
   - ``--task I/N`` runs task ``I`` of ``N`` here, as one task of a job
     array (:doc:`containers`).

``stilt submit <project>``
   Submit the unfinished simulations as a Slurm or PBS job array, or a
   Kubernetes indexed Job, and return as soon as it is submitted
   (:doc:`slurm`, :ref:`other-schedulers`, :doc:`containers`).

``stilt schedule <project>``
   Run the project every hour on Kubernetes, for the sites in its
   ``sites.csv``, one row each with a longitude, latitude and altitude
   (:ref:`runtraj:kubernetes-schedule`).

``stilt tick <project>``
   What each hour of ``stilt schedule`` runs: add a release at each site
   for the hours now due, then run them here, with ``stilt run``'s exit
   codes.

``stilt status <project>``
   Count finished and remaining simulations, and the failed ones by reason.
   List the settings folders in the output directory and which variants
   use them. ``--json`` prints the same as JSON, for a program to read.

.. _fetch-once:

Fetching the meteorology once
-----------------------------

With ``download`` set, a run downloads the met files its hours need into
the met ``directory``. Tasks whose releases fall on the same days would
download, and crop, the same files, at the same time on a shared volume
and once each on separate disks. A task (``stilt run --task``) never
fetches for the others, so ``stilt fetch`` gets the files once, first.
``stilt submit`` does this on Slurm in a job the array waits for
(:ref:`slurm-fetch`), and ``stilt run`` does it locally before the workers
start when ``cpus`` is above 1. On another scheduler, or on Kubernetes
when the pods have their own disks, run it yourself before the tasks start,
with the met ``directory`` where the tasks will read it:

.. code-block:: bash

   stilt fetch /project

For each met it gets the files that cover the time of every simulation that
has yet to run, cropped to the met's subgrid. They are the files ``stilt
run`` would ask for, so a run that follows finds them all and downloads
nothing. Finished simulations need no met and are left out. It prints the
times of the runs whose files the archive does not have.

Run it again to get the missing files or to finish after a stop: the files
it got are kept. A stop removes the file being downloaded. A process killed
with SIGKILL, which cannot be caught, leaves a hidden
``.<name>.<random>.partial`` file in the met directory; delete it.

Fetches can overlap. Several ``stilt fetch`` processes, or a fetch beside
runs, can share one met directory: each file is written under a temporary
name and renamed into place when it is whole, so no one reads half a file.
Two that start the same file both download it, and the second to finish
replaces the first with the same contents.

In Python, ``project.fetch()`` does the same and returns the files, one row
each, with the times it could not get files for.

.. _exit-codes:

Exit codes
----------

``stilt run`` exits with:

.. list-table::
   :header-rows: 1
   :widths: 10 90

   * - Code
     - Meaning
   * - 0
     - Every simulation it ran is complete.
   * - 1
     - Some simulations failed. ``stilt status`` counts them by reason. A
       retry runs them again, which helps only when the cause is fixed.
   * - 2
     - The command line was wrong: an unknown option, a bad value, or a
       directory that is not a project. Or the project's files are invalid:
       ``config.yaml`` is not valid YAML or has a misspelled setting, or a
       row of ``releases.csv`` is bad. Or a met directory does not exist
       or holds no ARL file (``stilt check`` lists it; ``stilt status`` exits
       with 2 for it only when the output may hold results). Nothing ran. Do
       not retry.
   * - 3
     - Retry it. Some simulations did not finish, because the run was
       stopped (Ctrl-C, or a stop signal from Kubernetes or Slurm), a worker
       process was killed (``--cpus`` above 1; the error names the releases
       that were in progress, and it is usually the out-of-memory killer, so a
       retry may need fewer ``--cpus``), or a connection or I/O error, such as
       an output bucket that could not be reached, stopped an unfinished
       simulation or ended the run. A retry continues where it stopped.
   * - 4
     - A bug: any other error the command did not expect. Its traceback is
       printed. Do not retry; a retry meets the same error.

An unexpected error ends with 3, not 4, when a retry may get past it:

- a refused, reset or timed-out connection, or a name that did not resolve,
  including the cloud libraries' own errors for these (botocore's
  ``EndpointConnectionError`` and ``ReadTimeoutError``)
- a busy or briefly unavailable service: HTTP 408, 429, 500, 502, 503 or
  504, an FTP 4xx reply such as "421 too many users", or an FTP server that
  closed the connection
- input/output trouble that goes away: ``EIO``, a stale NFS handle, a busy
  or interrupted call

Anything else is 4: another HTTP status (a bucket in another region, a
403, a 404), an FTP 5xx reply, a file that is not there or may not be used,
or a full disk. PYSTILT decides from the error and what caused it, not from
its type, because s3fs and fsspec's HTTP filesystem report many permanent
answers as a plain ``OSError`` or ``FileNotFoundError``. Every ``stilt``
command follows this table, except that a closed standard output
(``stilt status | head``) ends quietly with 1, and ``stilt fetch`` gives 1
for a file the archive does not have.

The same rule applies to an error inside one simulation, such as a worker
that cannot write its result to the output bucket. An error a retry may get
past is not a failure of the simulation: no failure record is written (an
earlier attempt's is removed), the simulation stays ``pending``, or
``interrupted`` once its run had started, the other simulations go on, and
the run ends with 3. Any other error, a ``SimulationError`` such as a failed
HYSPLIT run included, is a failure record and exit 1. When both happen in
one run it exits 3, and the retry, which runs only what did not finish,
ends with 1 if the failure remains. A bucket that stays down keeps every
try at 3, so the program that drives the retries sets how many to make.

.. _other-schedulers:

PBS and other schedulers
------------------------

The particle runs are runtraj's, so a project runs wherever runtraj runs
one. On a PBS Pro or OpenPBS cluster, ``backend: pbs`` with a ``pbs``
block under ``execution`` makes ``stilt submit`` split the releases among
the subjobs of one job array and submit it with ``qsub``, as on Slurm.
runtraj's guide `On a PBS cluster
<https://jmineau.github.io/runtraj/stable/guides/pbs.html>`_ has the
settings, and :doc:`../reference/configuration` lists the ``pbs`` keys.
PBS has no job that fetches the met files first, so run ``stilt fetch``
before ``stilt submit`` when tasks share them (:ref:`fetch-once`).

Any other scheduler that starts one command many times, each with its own
number, runs a project with ``stilt run --task I/N`` (:doc:`containers`):
LSF, HTCondor, a cloud batch service, or GNU parallel on one large
machine. runtraj's guide `On any scheduler
<https://jmineau.github.io/runtraj/stable/guides/any_scheduler.html>`_
says what each task relies on.

When a simulation fails
-----------------------

A failed simulation doesn't stop the others. The worker records why it
failed and goes on, and the next ``stilt run`` tries it again.
``stilt status`` counts the failures by reason, and :doc:`checking` says
what each reason means and where to look.
