"""The shared part of every run.

Loading, QC, artifact writing and provenance happen here exactly once, so a
workflow module contains only what makes it different from the others.
"""

from __future__ import annotations

import logging
from pathlib import Path

from cellpainting.config import Config
from cellpainting.contracts import QCReport
from cellpainting.data.adapters import dataset_manifest
from cellpainting.data.mapping import load_profiles
from cellpainting.preprocessing.aggregate import aggregate_to_wells, consensus_profiles
from cellpainting.preprocessing.qc import quality_report
from cellpainting.reporting.artifacts import RunDir, digest_sidecars, provenance
from cellpainting.reporting.html import build_html_report
from cellpainting.reporting.index import write_index
from cellpainting.reporting.plots import write_figures
from cellpainting.reporting.report import build_report
from cellpainting.workflows.base import WorkflowContext, WorkflowResult, get_workflow

logger = logging.getLogger(__name__)


def execute(config: Config, model_path: str | None = None) -> Path:
    """Run one workflow end to end and return its run directory.

    Args:
        config: a validated configuration.
        model_path: a saved bundle, required by the ``predict`` task.

    Returns:
        The directory holding every artifact of this run.
    """
    workflow = get_workflow(config.task)
    raw = load_profiles(config.input_paths, config.schema)
    table = aggregate_to_wells(raw, config.preprocessing.aggregation, config.preprocessing.backend)

    run = RunDir.create(config.output_path, config.task, config.source)
    run.json("config", config.to_dict())
    if config.manifest:
        run.json("dataset-manifest", dataset_manifest(config.input_path, config.manifest))

    qc = quality_report(raw)
    run.json("qc", qc.to_dict())
    run.table("feature-stats.csv", qc.feature_stats)

    context = WorkflowContext(config=config, raw=raw, table=table, run=run, model_path=model_path)
    result = workflow(context)

    figures = _write_outputs(context, result)
    run.json("metrics", result.metrics)
    run.json(
        "provenance",
        provenance(
            config.input_paths,
            config.source,
            run.elapsed,
            digest_sidecars({**result.sidecars, "plate_map": config.schema.plate_map}),
        ),
    )
    _write_reports(config, qc, result, figures, run)
    run.mark_latest()
    write_index(config.output_path)
    logger.info("finished %s in %.1fs: %s", config.task, run.elapsed, run.path)
    return run.path


def _write_reports(
    config: Config, qc: QCReport, result: WorkflowResult, figures: list[Path], run: RunDir
) -> None:
    """The two human-readable summaries at the top of the run directory."""
    summary = result.preprocessor.summary()
    # why: listed once every other artifact exists, so the reports link to all of them
    artifacts = run.listing()
    run.text(
        "report.md", build_report(config, qc, result.metrics, summary, result.notes, artifacts)
    )
    run.text(
        "report.html",
        build_html_report(
            config,
            qc,
            result.metrics,
            summary,
            result.notes,
            figures,
            run.name,
            run.elapsed,
            artifacts,
        ),
    )


def _write_outputs(context: WorkflowContext, result: WorkflowResult) -> list[Path]:
    """Artifacts every workflow produces: profiles, feature list, figures."""
    run, table = context.run, context.table
    run.table("processed", table.metadata.join(result.processed))
    if context.config.preprocessing.consensus:
        run.table(
            "consensus",
            consensus_profiles(table, result.processed, context.config.preprocessing.consensus),
        )
    run.json(
        "selection",
        {
            "kept": result.preprocessor.features,
            "dropped": result.preprocessor.selection.dropped,
            "summary": result.preprocessor.selection.summary(),
        },
    )
    run.model("preprocessor", result.preprocessor)
    standard = write_figures(table, result.processed, run, context.config.source, result.metrics)
    return list(result.figures) + standard
