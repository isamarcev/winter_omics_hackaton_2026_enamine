"""Exploratory figures.

Every figure here is for looking at, never for deciding: PCA is fitted on all
displayed rows, and QC plots see the whole dataset including the holdout.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

from cellpainting.contracts import ProfileTable  # noqa: E402
from cellpainting.reporting.artifacts import RunDir  # noqa: E402

logger = logging.getLogger(__name__)

MAX_LEGEND_ENTRIES = 10
POINT_SIZE = 6


def write_figures(
    table: ProfileTable,
    processed: pd.DataFrame,
    run: RunDir,
    title: str,
    metrics: dict,
) -> list[Path]:
    """Write the standard figure set and return the files written."""
    written: list[Path] = []
    written += _quality_figures(table, run, title)
    written += _embedding_figures(table, processed, run, title)
    written += _metric_figures(metrics, run, title)
    logger.info("wrote %d figures", len(written))
    return written


def _save(run: RunDir, title: str, name: str) -> Path:
    """Finish the current figure and write it to the run directory."""
    destination = run.figure_path(name)
    plt.title(f"{title} | {name}")
    plt.tight_layout()
    plt.savefig(destination)
    plt.close()
    return destination


def _quality_figures(table: ProfileTable, run: RunDir, title: str) -> list[Path]:
    """Missingness, one feature distribution and the control balance."""
    written = []
    table.feature_matrix.isna().mean().hist()
    written.append(_save(run, title, "feature missingness"))

    first = table.features[0]
    table.frame[first].hist()
    written.append(_save(run, title, f"{first} distribution"))

    if table.has("control_type"):
        table.frame.control_type.value_counts().plot.bar()
        written.append(_save(run, title, "control counts"))
    return written


def _embedding_figures(
    table: ProfileTable, processed: pd.DataFrame, run: RunDir, title: str
) -> list[Path]:
    """PCA coloured by the annotations that matter."""
    if min(processed.shape) < 2:
        return []
    written = []
    model = PCA(n_components=2, random_state=42)
    coordinates = model.fit_transform(processed)
    for key in ["batch_id", "condition_id", *table.targets]:
        if table.has(key):
            written.append(_scatter_by(coordinates, table.frame[key], run, title, key))
    plt.bar(["PC1", "PC2"], model.explained_variance_ratio_)
    written.append(_save(run, title, "explained variance"))

    return written


def _scatter_by(coordinates, labels: pd.Series, run: RunDir, title: str, key: str) -> Path:
    """One PCA scatter coloured by a single annotation."""
    codes, names = pd.factorize(labels)
    scatter = plt.scatter(*coordinates.T, c=codes, s=POINT_SIZE, cmap="turbo")
    if len(names) <= MAX_LEGEND_ENTRIES:
        plt.colorbar(scatter, ticks=range(len(names))).ax.set_yticklabels(names)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    return _save(run, title, f"exploratory PCA {key}")


def _metric_figures(metrics: dict, run: RunDir, title: str) -> list[Path]:
    """Confusion matrix for classification, mAP bars for retrieval."""
    written = []
    if "confusion" in metrics and metrics.get("classes"):
        labels = metrics["classes"]
        plt.imshow(metrics["confusion"])
        plt.xticks(range(len(labels)), labels)
        plt.yticks(range(len(labels)), labels)
        plt.xlabel("Predicted")
        plt.ylabel("Observed")
        written.append(_save(run, title, "held-out confusion"))
    policies = {
        name: value.get("map")
        for name, value in metrics.items()
        if isinstance(value, dict) and "map" in value
    }
    if policies:
        plt.bar(
            list(policies),
            [value if value is not None else float("nan") for value in policies.values()],
        )
        plt.ylabel("mAP")
        written.append(_save(run, title, "replicate retrieval mAP"))
    return written
