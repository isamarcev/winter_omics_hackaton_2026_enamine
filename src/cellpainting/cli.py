"""Command line interface.

The CLI parses arguments, loads the configuration and hands over to a workflow.
It holds no pipeline logic, so a new task never requires editing this file.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from cellpainting.config import Config
from cellpainting.data.enamine import write_plate_map
from cellpainting.data.mapping import load_profiles, suggest_mapping
from cellpainting.data.readers import read_tables
from cellpainting.data.synthetic import write_fixture
from cellpainting.exceptions import CellPaintingError, ConfigError
from cellpainting.logging_setup import configure_logging
from cellpainting.preprocessing.qc import quality_report
from cellpainting.reporting.index import write_index
from cellpainting.share.checks import run_checks
from cellpainting.share.comments import format_threads, open_threads, read_comments
from cellpainting.share.server import serve
from cellpainting.share.tasks import format_tasks, read_tasks
from cellpainting.submission.snapshot import DEFAULT_DESTINATION, build_submission
from cellpainting.workflows import WORKFLOWS  # noqa: F401  (registers the workflows)
from cellpainting.workflows.runner import execute

logger = logging.getLogger(__name__)

EXIT_USER_ERROR = 2

COMMAND_TASKS = {"preprocess": "preprocess", "retrieve": "retrieval", "train": "classification"}
#: Commands of the shared dashboard: they read a runs directory, not a workflow config.
SHARE_COMMANDS = ("serve", "comments", "tasks", "checks", "submission")
DEFAULT_RUNS_ROOT = "runs"


def build_parser() -> argparse.ArgumentParser:
    """Define the command line."""
    parser = argparse.ArgumentParser(prog="cellpainting", description=__doc__.splitlines()[0])
    parser.add_argument(
        "command",
        choices=[
            "generate",
            "platemap",
            "inspect",
            "preprocess",
            "retrieve",
            "train",
            "predict",
            "run",
            "report",
            *SHARE_COMMANDS,
        ],
        help=(
            "generate a fixture, write the Enamine plate map, inspect a table, "
            "run a workflow, rebuild the run index, serve the read-only dashboard, "
            "print its comments or tasks, refresh its lint/test status, or freeze the "
            "current results into the submission folder"
        ),
    )
    parser.add_argument("--config", help="YAML workflow configuration")
    _add_share_arguments(parser)
    parser.add_argument("--verbose", action="store_true", help="log DEBUG records")
    return parser


def _add_share_arguments(parser: argparse.ArgumentParser) -> None:
    """Options of the dashboard and submission commands."""
    parser.add_argument(
        "--runs", default=DEFAULT_RUNS_ROOT, help="runs directory for the dashboard commands"
    )
    parser.add_argument("--port", type=int, help="port for serve (default: $SHARE_PORT or 8787)")
    parser.add_argument(
        "--submission",
        default=DEFAULT_DESTINATION,
        help="submission folder: built by the submission command, shown by serve",
    )
    parser.add_argument("--by", help="submission: who approves this snapshot")
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        metavar="PART=SOURCE",
        help="submission: read a part (warmup, main, bonus, bonus/reference) from another source",
    )
    parser.add_argument(
        "--all", action="store_true", help="comments: include resolved threads as well"
    )
    parser.add_argument("--input", help="override config.input")
    parser.add_argument("--model", help="saved bundle for the predict command")
    parser.add_argument(
        "--plate", default="main", choices=["main", "bonus"], help="plate map to write"
    )


def main(argv: list[str] | None = None) -> int:
    """Entry point. Returns a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.verbose)
    if args.command not in SHARE_COMMANDS and not args.config:
        parser.error(f"--config is required for the {args.command} command")
    try:
        if args.command in SHARE_COMMANDS:
            return _share(args)
        config = Config.from_yaml(args.config)
        if args.input:
            config = Config.from_dict({**config.to_dict(), "input": args.input})
        return _dispatch(args, config)
    except CellPaintingError as error:
        logger.error("%s: %s", type(error).__name__, error)
        return EXIT_USER_ERROR


def _dispatch(args: argparse.Namespace, config: Config) -> int:
    """Run the requested command."""
    if args.command == "generate":
        write_fixture(config.input, {"seed": config.seed, **config.generator})
        return 0
    if args.command == "platemap":
        sys.stdout.write(f"{_write_plate_map(config, args.plate)}\n")
        return 0
    if args.command == "inspect":
        _inspect(config)
        return 0
    if args.command == "report":
        sys.stdout.write(f"{write_index(config.output_path)}\n")
        return 0
    task = COMMAND_TASKS.get(args.command, config.task if args.command == "run" else args.command)
    config = Config.from_dict({**config.to_dict(), "task": task})
    path = execute(config, args.model)
    sys.stdout.write(f"{path}\n")
    return 0


def _share(args: argparse.Namespace) -> int:
    """Run a dashboard command; none of them touches a workflow."""
    if args.command == "serve":
        serve(args.runs, args.port, args.submission)
        return 0
    if args.command == "submission":
        if any("=" not in item for item in args.source):
            raise ConfigError("--source expects PART=SOURCE, for example main=enamine-4t1")
        sources = dict(item.split("=", 1) for item in args.source)
        sys.stdout.write(f"{build_submission(args.runs, args.submission, args.by, sources)}\n")
        return 0
    if args.command == "checks":
        summary = run_checks(args.runs)
        sys.stdout.write(json.dumps(summary, indent=2) + "\n")
        return 0 if summary["lint"]["ok"] and summary["tests"]["ok"] else 1
    if args.command == "tasks":
        sys.stdout.write(format_tasks(*read_tasks(args.runs)))
        return 0
    threads = read_comments(args.runs)
    sys.stdout.write(format_threads(threads if args.all else open_threads(threads)))
    return 0


def _write_plate_map(config: Config, plate: str) -> Path:
    """Write the plate map this config expects to join against."""
    destination = config.schema.plate_map
    if not destination:
        raise ConfigError("Set schema.plate_map to the path the map should be written to")
    return write_plate_map(destination, plate)


def _inspect(config: Config) -> None:
    """Report what the input looks like, mapped and unmapped."""
    raw = read_tables(config.input_paths)
    report = {"unmapped": suggest_mapping(raw, tuple(config.schema.prefixes))}
    try:
        mapped = load_profiles(config.input_paths, config.schema)
        report["mapped"] = quality_report(mapped).to_dict()
    except CellPaintingError as error:
        report["mapped_error"] = f"{type(error).__name__}: {error}"
    sys.stdout.write(json.dumps(report, indent=2, default=str) + "\n")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
