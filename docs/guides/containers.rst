Containers And Kubernetes
=========================

A project can run in many containers at once, such as the pods of a
Kubernetes Job, without Slurm. ``stilt submit`` makes that Job for you
(:ref:`kubernetes-submit`). Each container runs one share of the
releases:

.. code-block:: bash

   stilt run /project --task 3/20

``--task I/N`` runs task ``I`` of ``N`` in this process: every ``N``-th
release of the project, starting at ``I`` (0 to ``N - 1``). Every task
splits the releases the same way, whenever it starts. Releases whose
results exist are skipped, so running a task again only fills in what is
missing.

``--releases ids.txt`` runs only the releases listed in a file, one id per
line. With ``--task`` too, the task takes its share of that list.

What every container needs
--------------------------

- PYSTILT installed (``pip install pystilt``), and HYSPLIT's ``hycs_std``
  on ``PATH`` or in the HYSPLIT folder ``directory`` names
  (:doc:`../getting_started/installation`). Every container needs the same
  ``hycs_std``: its checksum is part of each run's settings, so another
  build writes to another settings folder. A container that only reports
  status needs none.
- The project folder (``config.yaml`` and ``releases.csv``), the
  meteorology, and the output directory, on a volume all the containers
  share. Results are written there, one file per simulation, so the
  containers do not need to talk to each other. The output directory can
  instead be on an object store (``output: s3://bucket/...``, see
  :ref:`object-store`), with the containers given its credentials.
  ``stilt run --output s3://bucket/...`` uses another output directory
  than ``config.yaml`` names, without editing it.
- A compute root, where each run gets its workdir. Set
  ``RUNTRAJ_COMPUTE_ROOT`` to a folder on fast local disk, such as an
  ``emptyDir``.

The image
---------

PYSTILT's repository has a ``Dockerfile`` for an image with PYSTILT, every
extra, and the libraries for ``s3://`` and ``gs://`` buckets. Use the same
image to run a project on your own machine and in the pods of a Kubernetes
Job. Build it from a clone of the repository:

.. code-block:: bash

   git clone https://github.com/jmineau/PYSTILT
   cd PYSTILT
   docker build -t pystilt .

The image has no HYSPLIT, as PYSTILT includes none. Download
HYSPLIT from NOAA's Air Resources Laboratory
(:doc:`../getting_started/installation`) and mount its folder at
``/opt/hysplit``, whose ``exec/`` is on the image's ``PATH``. Mount the
met files and the project folder too, and run ``stilt`` as you would
outside the container:

.. code-block:: bash

   docker run --rm \
     -v /path/to/hysplit:/opt/hysplit:ro \
     -v /path/to/met:/met:ro \
     -v "$PWD/my_project:/project" \
     pystilt stilt run /project

The met folder in ``config.yaml`` is the path inside the container
(``hrrr: /met``). The output directory is ``output/`` in the project unless
``config.yaml`` names another. The container runs as user 10001, so that
user must be able to read the HYSPLIT and met folders and write to the
project folder (``chmod 777``), or run it as yourself with
``docker run --user "$(id -u)"``. ``stilt check`` says "No hycs_std on
PATH" when the HYSPLIT folder cannot be read.

For pods, where mounting a HYSPLIT folder into each is awkward, build an
image of your own with your HYSPLIT inside it, and keep it in a private
registry:

.. code-block:: docker

   FROM pystilt
   COPY --chown=10001 hysplit /opt/hysplit

The image runs ``tini`` as its first process, which passes ``docker stop``
and Kubernetes' stop signal on to ``stilt``.

.. _kubernetes-submit:

Submitting to Kubernetes
------------------------

With ``backend: kubernetes`` in ``config.yaml``, ``stilt submit`` makes one
Kubernetes indexed Job and creates it with ``kubectl``, on the cluster
``kubectl`` points at. The commands that run a project are runtraj's, which
runs PYSTILT's particles, so the settings and the Job are runtraj's: its
guide to `running in containers
<https://jmineau.github.io/runtraj/stable/guides/containers.html>`_ has
every one. Name the image with your HYSPLIT in it (`The image`_):

.. code-block:: yaml

   output: s3://bucket/output
   execution:
     backend: kubernetes
     kubernetes:
       image: registry.example.org/pystilt-hysplit:1
       completions: 20           # tasks
       cpus: 4                   # releases each pod runs at once
       memory: 8Gi               # Kubernetes units: 8Gi, not 8G
       inputs: s3://bucket/projects/my_project
       secrets: [bucket-creds]   # a Secret holding the bucket's credentials
       volumes:
         - {claim_name: hrrr-arl, mount_path: /met, read_only: true}

.. code-block:: bash

   stilt submit /project
   stilt status /project

``stilt submit`` copies ``config.yaml``, ``releases.csv`` and ``tables/`` to
``inputs``, and each pod copies them to its own disk and runs ``runtraj run
--task I/N``, which the image has with PYSTILT. The pods' volumes are given
to the image's user, 10001, so they can write a new one. Kubernetes retries
a pod by its exit code (`Exit codes`_): 3 up to three times per task, 1 and
4 fail that task, 2 fails the Job. ``stilt status`` counts the simulations
and lists the project's Jobs. ``stilt schedule`` runs the project every
hour instead, for the sites in a ``sites.csv`` (one row each with a longitude, latitude
and altitude; :ref:`runtraj:kubernetes-schedule`), which suits towers. Run
``stilt fetch`` before a Job whose pods share a met volume with
``download`` (`Fetching before the Job starts`_).

Fetching before the Job starts
------------------------------

Pods on one shared volume find the files the first pod fetched; pods with
their own disks do not (:ref:`fetch-once`). Run
``stilt fetch`` before the Job starts:

.. code-block:: bash

   stilt fetch /project

For each met it gets the files that cover the time of every simulation that
has yet to run, cropped to the met's subgrid. They are the files ``stilt
run`` would ask for, so a run that follows finds them all and downloads
nothing. Run it on one pod, with the met ``directory`` on the volume the
Job's pods then mount. Simulations that are finished need no met and are
left out; ``--output`` is as for ``stilt run``, so it reads the same
results.

A met without ``download`` is only checked: ``stilt fetch`` reports the
files it lacks, as ``stilt check`` does, and does not make them.

It exits as ``stilt run`` does (:ref:`exit-codes`), and with 1 when the
archive does not have some files; it prints the times of the runs that
need them.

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

A Kubernetes indexed Job you write yourself
-------------------------------------------

``stilt submit`` writes this Job for you (`Submitting to Kubernetes`_).
Written by hand, or for another scheduler, an indexed Job gives each pod
its index in ``JOB_COMPLETION_INDEX``, which is the task number:

.. code-block:: yaml

   apiVersion: batch/v1
   kind: Job
   metadata:
     name: stilt-my-project
   spec:
     completionMode: Indexed
     completions: 20          # N, the number of tasks
     parallelism: 20          # pods running at once
     backoffLimit: 6
     template:
       spec:
         restartPolicy: Never
         containers:
           - name: stilt
             image: my-registry/pystilt-hysplit:latest   # the image above, with your HYSPLIT
             command: ["sh", "-c"]
             args: ["exec stilt run /project --task $JOB_COMPLETION_INDEX/20 --cpus 4"]
             env:
               - name: RUNTRAJ_COMPUTE_ROOT
                 value: /scratch
             resources:
               requests:
                 cpu: "4"
                 memory: 8Gi
             volumeMounts:
               - {name: project, mountPath: /project}
               - {name: met, mountPath: /met, readOnly: true}
               - {name: scratch, mountPath: /scratch}
         volumes:
           - name: project
             persistentVolumeClaim: {claimName: stilt-project}
           - name: met
             persistentVolumeClaim: {claimName: hrrr-arl}
           - name: scratch
             emptyDir: {}

The met ``directory`` in ``config.yaml`` must be the path inside the
container (``/met`` here). ``completions`` and the ``N`` in ``--task`` must
match. ``--cpus 4`` runs four releases at once in each pod. ``exec`` makes
``stilt`` the process that receives Kubernetes' stop signal, so a stopped
pod stops its runs cleanly and exits with code 3, within a few seconds of
the signal and so inside Kubernetes' default 30 s grace period. That holds
for ``--cpus`` above 1 too: the pod's workers and HYSPLIT runs stop with it.

Exit codes
----------

For a Kubernetes indexed Job, a ``podFailurePolicy`` that retries on 3 and
fails the task on 1 and 4 follows from the :ref:`exit codes <exit-codes>`;
the Job ``stilt submit`` makes has one.

When the Job is done, ``stilt status /project`` counts the finished and
failed simulations of the whole project. ``stilt status /project --json``
gives the same counts, per state and variant, as JSON for the program
that drives the Job.
