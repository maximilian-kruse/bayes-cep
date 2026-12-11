"""Execution of runs: one after the other in this process, or as a job array on SLURM.

The executor knows nothing about studies: it is given `Run` objects and their run directories.
Choosing which runs to execute is up to the caller. The executor is the only owner of the
clean-up of earlier attempts: before a run starts (in process, or in its SLURM job), the files of
any earlier attempt in its run directory are removed (the status record stays, see
`RunDirectory.clear_for_new_attempt`). Before a SLURM job may start, the executor records the run
as `SUBMITTED`.

Classes:
    RunOutcome: What became of a run in an execution request.
    ExecutorSettings: Where and with which resources to run the tasks.
    Executor: Execute runs in their run directories.

Functions:
    jit_cache_setup: Job script lines for a dolfinx JIT cache of one's own per SLURM task.
"""

import os
import shlex
import subprocess
import sys
import traceback
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from pathlib import Path
from typing import Literal

import submitit

from bayes_cep.run.directories import REPOSITORY_ROOT, RunState
from bayes_cep.run.provenance import Environment
from bayes_cep.run.template import Run

DIVIDER_WIDTH = 100

# FFCx compiles a form once per distinct form and lets other processes wait for the result, 10
# seconds by default; a busy node needs longer. Every SLURM task also gets its own cache, see
# `jit_cache_setup`.
JIT_COMPILATION_TIMEOUT_SECONDS = 600


# ==================================================================================================
class RunOutcome(StrEnum):
    """What became of one run in an execution request.

    `SKIPPED` (already done) and `ACTIVE` (submitted or running) are decided by the caller; the
    executor only produces `DONE`, `FAILED` and `SUBMITTED`.
    """

    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"
    ACTIVE = "active"
    SUBMITTED = "submitted"


# ==================================================================================================
def jit_cache_setup() -> list[str]:
    """Shell lines for the job script that give a SLURM task its own dolfinx JIT cache.

    The compiled forms of the Bilaplacian prior differ for every pair of kappa and tau, so the tasks
    of a job array compile the same forms at the same time. With one shared cache, the tasks that
    find a module being compiled wait for it and fail with a timeout if it takes longer than the
    compilation timeout, or if the compiling job died, which leaves the module unfinished for good.
    A cache per task (in the node-local `$TMPDIR`) shares nothing and starts empty. The lines also
    raise the compilation timeout, by a dolfinx options file in the task's own configuration
    directory. They must run before Python starts: dolfinx reads both locations when imported.

    Returns:
        list[str]: The lines of the `slurm_setup` of the job.
    """
    directory = '"${TMPDIR:-/tmp}/bayes-cep-jit-${SLURM_JOB_ID}"'
    return [
        f"export XDG_CACHE_HOME={directory}/cache",
        f"export XDG_CONFIG_HOME={directory}/config",
        'mkdir -p "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME/dolfinx"',
        f"echo '{{\"timeout\": {JIT_COMPILATION_TIMEOUT_SECONDS}}}' "
        '> "$XDG_CONFIG_HOME/dolfinx/dolfinx_jit_options.json"',
    ]


# ==================================================================================================
@dataclass(frozen=True)
class ExecutorSettings:
    """Where and with which resources the tasks run.

    Attributes:
        cluster (Literal["local", "slurm"]): `"local"` runs the tasks one after the other in this
            process, with console output; the resource settings below do not apply. `"slurm"`
            submits the tasks to the SLURM cluster as a job array.
        time_min (int): Wall-clock limit per run, in minutes (SLURM only).
        cpus_per_task (int): Cores per run (SLURM only). They are for jax; numpy and BLAS use
            `blas_threads`, not these.
        mem_gb (int | None): Memory per run in GB; the cluster default if `None` (SLURM only).
        partition (str | None): SLURM partition; the cluster default if `None`.
        gpus_per_task (int): GPUs per run (SLURM only); `0` requests none. With GPUs the job also
            sets `XLA_PYTHON_CLIENT_PREALLOCATE=false`, so that jax allocates device memory as it
            needs it and does not claim most of it up front. The GPU is only used if the jax
            installed in the environment is a CUDA build.
        pixi_environment (str | None): Name of the pixi environment the tasks run in (SLURM only),
            e.g. `"gpu"` for the CUDA build of jax. The executor installs it from the lock file
            before submitting (`pixi install --locked`), and the tasks start through `pixi run`
            in it. `None` runs them with the interpreter of the submitting process.
        max_parallel (int | None): Maximum number of runs executing at once; unlimited if `None`
            (SLURM only).
        blas_threads (int): Thread count of numpy's BLAS and OpenMP (SLURM only). One by default:
            the dense linear algebra of the runs is small, and the spin barrier of a multithreaded
            BLAS call can stall for hours on a node whose cores other jobs overuse, at full CPU
            load. Defaults to `1`.
        exclude_nodes (tuple[str, ...]): Nodes the runs must not use, e.g. one on which jobs hang
            (SLURM only). Defaults to none.
    """

    cluster: Literal["local", "slurm"] = "local"
    time_min: int = 240
    cpus_per_task: int = 4
    mem_gb: int | None = None
    partition: str | None = None
    gpus_per_task: int = 0
    pixi_environment: str | None = None
    max_parallel: int | None = None
    blas_threads: int = 1
    exclude_nodes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.cluster not in ("local", "slurm"):
            raise ValueError(f"cluster must be 'local' or 'slurm', got {self.cluster!r}.")
        if self.blas_threads < 1:
            raise ValueError(f"blas_threads must be positive, got {self.blas_threads}.")
        if self.gpus_per_task < 0:
            raise ValueError(f"gpus_per_task must not be negative, got {self.gpus_per_task}.")


# ==================================================================================================
class Executor:
    """Executes runs one after the other in this process, or as a SLURM job array via `submitit`.

    SLURM tasks run the Python interpreter of the submitting process, so the pixi environment must
    be reachable from the compute nodes (shared file system).

    Attributes:
        settings (ExecutorSettings): Where and with which resources the runs execute.
    """

    def __init__(self, settings: ExecutorSettings, job_dir: Path, job_name: str) -> None:
        """Create an executor.

        Args:
            settings (ExecutorSettings): Where and with which resources the runs execute.
            job_dir (Path): Where submitit writes its job folders and logs (SLURM only).
            job_name (str): Name of the jobs on the cluster.
        """
        self.settings = settings
        self._job_dir = job_dir
        self._job_name = job_name

    # ----------------------------------------------------------------------------------------------
    def _python_command(self) -> str | None:
        """The command that starts Python in the tasks: installs the pixi environment, if any.

        The environment is installed here, where the network is, and not in the tasks, which would
        install it concurrently and, on most clusters, without internet access. A machine without
        a GPU (the login node) cannot see the CUDA driver that the `cuda` system requirement of
        the environment asks for, so `CONDA_OVERRIDE_CUDA` stands in for it if it is not set;
        this only lets the installation proceed.

        Returns:
            str | None: The command, or `None` to use the interpreter of this process.
        """
        name = self.settings.pixi_environment
        if name is None:
            return None
        manifest = str(REPOSITORY_ROOT / "pyproject.toml")
        install_environment = {"CONDA_OVERRIDE_CUDA": "12.9", **os.environ}
        subprocess.run(
            ["pixi", "install", "--locked", "--manifest-path", manifest, "--environment", name],
            check=True,
            env=install_environment,
        )
        return shlex.join(
            [
                "pixi",
                "run",
                "--frozen",
                "--manifest-path",
                manifest,
                "--environment",
                name,
                "python",
            ]
        )

    # ----------------------------------------------------------------------------------------------
    def run(
        self,
        runs: Sequence[Run],
        run_dirs: Sequence[Path],
        environment: Environment,
        wait: bool = True,
    ) -> list[RunOutcome]:
        """Execute the runs, each in its run directory.

        Args:
            runs (Sequence[Run]): The runs to execute.
            run_dirs (Sequence[Path]): The run directory of each run; the files of an earlier
                attempt are removed.
            environment (Environment): The environment recorded by every run, collected once by
                the caller.
            wait (bool): Whether to wait for the runs to finish. `False` queues the runs and
                returns, which is only possible on `"slurm"`, where the scheduler owns the jobs.
                Defaults to `True`.

        Returns:
            list[RunOutcome]: The outcome of each run: `DONE` or `FAILED`, or `SUBMITTED` if not
                waiting.

        Raises:
            ValueError: If `runs` and `run_dirs` differ in length, or if not waiting on a cluster
                other than `"slurm"`.
        """
        if len(runs) != len(run_dirs):
            raise ValueError(f"Got {len(runs)} runs but {len(run_dirs)} run directories.")
        if not wait and self.settings.cluster != "slurm":
            raise ValueError(
                f"Not waiting requires the slurm cluster, got {self.settings.cluster!r}."
            )
        if not runs:
            return []
        if self.settings.cluster == "local":
            return self._run_locally(runs, run_dirs, environment)
        return self._run_on_slurm(runs, run_dirs, environment, wait)

    # ----------------------------------------------------------------------------------------------
    @staticmethod
    def _execute_run(run: Run, run_dir: Path, environment: Environment) -> RunOutcome:
        """Execute one run in its run directory, after removing the files of an earlier attempt.

        This is the function of every task, in process and on SLURM. A failure is recorded in the
        status record of the run and reported, not raised.
        """
        run.run_directory(run_dir).clear_for_new_attempt()
        if run.execute(run_dir, environment) == RunState.DONE:
            return RunOutcome.DONE
        print(
            f"Run {run.config.run_id} failed, see its status record in {run_dir}", file=sys.stderr
        )
        return RunOutcome.FAILED

    # ----------------------------------------------------------------------------------------------
    def _run_locally(
        self, runs: Sequence[Run], run_dirs: Sequence[Path], environment: Environment
    ) -> list[RunOutcome]:
        """Execute the runs one after the other in this process, a divider line before each."""
        outcomes: list[RunOutcome] = []
        for number, (run, run_dir) in enumerate(zip(runs, run_dirs, strict=True), start=1):
            title = f" Run {number}/{len(runs)}: {run.config.run_id} "
            print(f"\n{title:=^{DIVIDER_WIDTH}}\n")
            outcomes.append(self._execute_run(run, run_dir, environment))
        return outcomes

    # ----------------------------------------------------------------------------------------------
    def _run_on_slurm(
        self,
        runs: Sequence[Run],
        run_dirs: Sequence[Path],
        environment: Environment,
        wait: bool,
    ) -> list[RunOutcome]:
        """Submit the runs as one SLURM job array; wait for the jobs if `wait`."""
        directories = [
            run.run_directory(run_dir) for run, run_dir in zip(runs, run_dirs, strict=True)
        ]
        for directory in directories:
            directory.record_submitted()
        settings = self.settings
        # The command that starts Python is an argument of the constructor, not a job parameter.
        python_command = self._python_command()
        executor_arguments = {} if python_command is None else {"slurm_python": python_command}
        executor = submitit.AutoExecutor(
            folder=self._job_dir, cluster="slurm", **executor_arguments
        )
        parameters: dict[str, object] = {
            "name": self._job_name,
            "timeout_min": settings.time_min,
            "cpus_per_task": settings.cpus_per_task,
            "mem_gb": settings.mem_gb,
            "slurm_partition": settings.partition,
            "slurm_gres": f"gpu:{settings.gpus_per_task}" if settings.gpus_per_task else None,
            "slurm_array_parallelism": settings.max_parallel,
            "slurm_exclude": ",".join(settings.exclude_nodes) or None,
            "slurm_setup": [
                f"export OMP_NUM_THREADS={settings.blas_threads}",
                f"export OPENBLAS_NUM_THREADS={settings.blas_threads}",
                f"export MKL_NUM_THREADS={settings.blas_threads}",
                f"export BLIS_NUM_THREADS={settings.blas_threads}",
                *(["export XLA_PYTHON_CLIENT_PREALLOCATE=false"] if settings.gpus_per_task else []),
                *jit_cache_setup(),
            ],
        }
        try:
            executor.update_parameters(**{k: v for k, v in parameters.items() if v is not None})
            jobs = executor.map_array(
                partial(self._execute_run, environment=environment), list(runs), list(run_dirs)
            )
        except BaseException as error:
            # No job exists, so the runs are not queued: do not leave them looking active.
            for directory in directories:
                directory.record_failure(error, traceback.format_exc())
            raise

        if not wait:
            print(f"Submitted {len(jobs)} runs: {[job.job_id for job in jobs]}")
            return [RunOutcome.SUBMITTED] * len(jobs)
        outcomes = []
        for job in jobs:
            try:
                outcomes.append(job.result())
            except Exception as error:  # the job was lost (killed, timed out), not just failed
                print(f"Job {job.job_id} failed: {str(error)[:500]}", file=sys.stderr)
                outcomes.append(RunOutcome.FAILED)
        return outcomes
