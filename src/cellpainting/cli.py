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
from cellpainting.workflows import WORKFLOWS  # noqa: F401  (registers the workflows)
from cellpainting.workflows.runner import execute

logger = logging.getLogger(__name__)

EXIT_USER_ERROR = 2

COMMAND_TASKS = {"preprocess": "preprocess", "retrieve": "retrieval", "train": "classification"}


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
        ],
        help=(
            "generate a fixture, write the Enamine plate map, inspect a table, "
            "run a workflow or rebuild the run index"
        ),
    )
    parser.add_argument("--config", required=True, help="YAML workflow configuration")
    parser.add_argument("--input", help="override config.input")
    parser.add_argument("--model", help="saved bundle for the predict command")
    parser.add_argument(
        "--plate", default="main", choices=["main", "bonus"], help="plate map to write"
    )
    parser.add_argument("--verbose", action="store_true", help="log DEBUG records")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point. Returns a process exit code."""
    args = build_parser().parse_args(argv)
    configure_logging(args.verbose)
    try:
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
