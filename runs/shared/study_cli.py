"""Command line interface of simulation studies: create, run, inspect and summarize.

A study is a Python module defining `STUDY`: a base run configuration plus the sweeps over it, and
the executor settings (local, or SLURM resources). Every command names the study by its module; the
study directory is the `root` set in the module. `create` resolves the module into a fixed list of
runs and writes the study directory; `run` executes the runs one after the other in this process,
or on SLURM, as set in the module.

Example:

    bcep-study show prior_investigation/study_setup.py
    bcep-study create prior_investigation/study_setup.py
    bcep-study run prior_investigation/study_setup.py
    bcep-study status prior_investigation/study_setup.py
    bcep-study collect prior_investigation/study_setup.py
    bcep-study report prior_investigation/study_setup.py

With SLURM settings in the module, `run` sends the unfinished runs to SLURM as one job array via
`submitit` (one task per unfinished run); the tasks use this pixi environment, so it must be
reachable from the compute nodes. With `--no-wait`, the command returns after queueing.

Finished runs are skipped, so running again only repeats failed or unstarted runs. Runs that are
submitted or running are skipped too (a second job would delete the files of the first); after a
crash or an interrupted submission, `--include-active` restarts them. SLURM logs go to
`<study>/jobs/`; `status` shows the progress. To detach a local run, use `nohup` or `tmux`.
"""

import argparse
import json
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

import pandas as pd
from pystuds import RunOutcome, Study, StudySetup
from pystuds.config import format_config_tree

from runs.shared.project import PROJECT


def main(arguments: Sequence[str] | None = None) -> None:
    """Parse the command line and execute the command.

    Args:
        arguments (Sequence[str] | None): The arguments; those of the process if `None`.
    """
    parsed = _build_parser().parse_args(arguments)
    parsed.command_function(parsed)


def _build_parser() -> argparse.ArgumentParser:
    """The parser with one subcommand per command."""
    parser = argparse.ArgumentParser(
        prog="bcep-study",
        description="Create, run, inspect and summarize simulation studies.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="command")

    show = subparsers.add_parser(
        "show", help="Print an overview of a study module or of a config.json file."
    )
    show.add_argument("path", type=Path, help="A study module (.py) or a config.json.")
    show.set_defaults(command_function=_show)

    commands = {
        "create": ("Resolve a study module and write the study directory.", _create),
        "run": ("Execute the unfinished runs, in this process or on SLURM.", _run),
        "status": ("Print the state of every run.", _status),
        "collect": ("Write the cross-run summary table summary/run_table.csv.", _collect),
        "report": ("Render the plots of finished runs.", _report),
    }
    for name, (help_text, function) in commands.items():
        subparser = subparsers.add_parser(name, help=help_text, description=help_text)
        subparser.add_argument("module", type=Path, help="Python file defining STUDY.")
        subparser.set_defaults(command_function=function)
        if name in ("run", "report"):
            subparser.add_argument("--index", type=int, help="Only this run; all runs by default.")
        if name == "run":
            subparser.add_argument("--force", action="store_true", help="Also rerun finished runs.")
            subparser.add_argument(
                "--include-active",
                action="store_true",
                help="Also restart runs that are submitted or running, e.g. after a crash.",
            )
            subparser.add_argument(
                "--no-wait",
                action="store_false",
                dest="wait",
                help="Queue the runs on SLURM and return without waiting for them.",
            )
    return parser


def _describe_counts(labels: Iterable[str]) -> str:
    """Summarize labels as e.g. `9 runs: 7 done, 2 failed`, in order of first appearance."""
    counts = Counter(str(label) for label in labels)
    listed = ", ".join(f"{count} {label}" for label, count in counts.items())
    return f"{counts.total()} runs: {listed}"


def _show(arguments: argparse.Namespace) -> None:
    """Print an overview of a study module or a single run configuration."""
    if arguments.path.suffix == ".py":
        print(StudySetup.load_from_module_file(arguments.path).describe())
    else:
        print(format_config_tree(json.loads(arguments.path.read_text())))


def _create(arguments: argparse.Namespace) -> None:
    """Resolve the study module into its run list and write the study directory."""
    study = Study.create(arguments.module, PROJECT)
    print(f"Created {study.directory.path} with {len(study.runs)} runs.")


def _run(arguments: argparse.Namespace) -> None:
    """Execute the unfinished runs (blocking), or queue them on SLURM and return (`--no-wait`)."""
    indices = None if arguments.index is None else [arguments.index]
    study = Study.load(arguments.module, PROJECT)
    outcomes = study.execute_runs(
        indices, arguments.force, arguments.include_active, arguments.wait
    )
    print(f"\n{_describe_counts(outcomes.values())}")
    if RunOutcome.ACTIVE in outcomes.values():
        print("Skipped runs that are submitted or running; --include-active restarts them.")
    if RunOutcome.FAILED in outcomes.values():
        sys.exit(1)


def _status(arguments: argparse.Namespace) -> None:
    """Print the state (pending/submitted/running/done/failed) of every run."""
    study = Study.load(arguments.module, PROJECT)
    states = study.read_states()
    for run in study.runs:
        print(f"{run.index:>4}  {run.run_id}  {states[run.index].value}")
    print(_describe_counts(state.value for state in states.values()))


def _collect(arguments: argparse.Namespace) -> None:
    """Write the cross-run table and print it."""
    study = Study.load(arguments.module, PROJECT)
    print(f"Wrote {study.write_run_table()}")
    print(pd.DataFrame(study.build_run_table()).to_string(index=False))


def _report(arguments: argparse.Namespace) -> None:
    """Plot the finished runs; unfinished ones are skipped."""
    Study.load(arguments.module, PROJECT).plot_finished_runs(arguments.index)


# ==================================================================================================
if __name__ == "__main__":
    main()
