"""Replicate retrieval.

Ranking is done on whole blocks of queries at once rather than row by row: a
real screen has tens of thousands of wells, and a Python loop over queries is
the difference between seconds and an hour.

Ties are broken by sample identifier. That is achieved by sorting candidates by
identifier once, then using a stable sort on distances — equal distances keep
the identifier order.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from cellpainting.config import RetrievalConfig
from cellpainting.exceptions import EvaluationError

logger = logging.getLogger(__name__)

#: Queries scored per block. Memory is block x candidates floats.
BLOCK_SIZE = 256

NEIGHBOR_ANNOTATIONS: tuple[str, ...] = ("sample_id", "compound_id", "condition_id", "dose", "moa")

_SCIPY_METRIC = {"cosine": "cosine", "pearson": "correlation", "euclidean": "euclidean"}


@dataclass(frozen=True)
class RetrievalResult:
    """Scores and ranked neighbours for one candidate policy.

    Attributes:
        metrics: precision@k, recall@k, mAP and how many queries were scored.
        neighbors: the top-k neighbours of every query with their distances.
    """

    metrics: dict[str, float | int | None]
    neighbors: pd.DataFrame


def retrieve(
    features: pd.DataFrame,
    metadata: pd.DataFrame,
    config: RetrievalConfig,
    policy: str = "all",
) -> RetrievalResult:
    """Rank every profile against the others and score replicate recovery.

    Args:
        features: normalized features, one row per profile.
        metadata: identifiers aligned with ``features``.
        config: metric, k, relevance column and candidate restrictions.
        policy: ``all``, ``within_batch``, ``cross_batch`` or ``cross_plate``.

    Returns:
        Metrics and the top-k neighbour table.

    Raises:
        EvaluationError: misaligned inputs, duplicate identifiers, missing
            relevance labels or distances that are undefined.
    """
    _check_inputs(features, metadata, config)
    order = np.argsort(metadata.sample_id.astype(str).to_numpy(), kind="stable")
    values = features.to_numpy(dtype=float)[order]
    ordered = metadata.iloc[order].reset_index(drop=True)
    _check_distances(values, config.metric)

    labels = _codes(ordered[config.relevance])
    restriction = _restriction_codes(ordered, policy, config)
    scores, neighbors = _score_blocks(values, ordered, labels, restriction, config, policy)
    metrics = _summarize(scores, len(values))
    logger.info("retrieval policy=%s scored=%d mAP=%s", policy, len(scores), metrics["map"])
    return RetrievalResult(metrics, _annotate(neighbors, ordered))


def _check_inputs(features: pd.DataFrame, metadata: pd.DataFrame, config: RetrievalConfig) -> None:
    """Validate alignment and labels before any distance is computed."""
    if not features.index.equals(metadata.index):
        raise EvaluationError("Features and metadata are not aligned")
    if "sample_id" not in metadata or metadata.sample_id.duplicated().any():
        raise EvaluationError("Retrieval needs a unique sample_id")
    if config.relevance not in metadata:
        raise EvaluationError(f"Relevance column {config.relevance!r} is missing")
    if metadata[config.relevance].isna().any():
        raise EvaluationError(f"Relevance column {config.relevance!r} has missing values")


def _check_distances(values: np.ndarray, metric: str) -> None:
    """Reject profiles for which the chosen distance is undefined."""
    if not np.isfinite(values).all():
        raise EvaluationError("Profiles contain non-finite values")
    if metric == "cosine" and (np.linalg.norm(values, axis=1) == 0).any():
        raise EvaluationError("Cosine distance is undefined for an all-zero profile")
    if metric == "pearson" and (values.std(axis=1) == 0).any():
        raise EvaluationError("Correlation distance is undefined for a constant profile")


def _codes(column: pd.Series) -> np.ndarray:
    """Integer codes for fast equality comparison."""
    return pd.factorize(column, use_na_sentinel=False)[0]


def _restriction_codes(
    metadata: pd.DataFrame, policy: str, config: RetrievalConfig
) -> dict[str, np.ndarray]:
    """Codes needed to exclude candidates for the requested policy."""
    needed = {"within_batch": "batch_id", "cross_batch": "batch_id", "cross_plate": "plate_id"}
    codes: dict[str, np.ndarray] = {}
    if policy in needed:
        column = needed[policy]
        if column not in metadata or metadata[column].isna().any():
            raise EvaluationError(f"Policy {policy!r} needs a complete {column}")
        codes["policy"] = _codes(metadata[column])
    if config.exclude_same_compound:
        if "compound_id" not in metadata:
            raise EvaluationError("exclude_same_compound needs a compound_id column")
        codes["compound"] = _codes(metadata.compound_id)
    return codes


def _allowed_mask(
    rows: np.ndarray, total: int, policy: str, codes: dict[str, np.ndarray]
) -> np.ndarray:
    """Boolean matrix of candidates each query in this block may retrieve."""
    allowed = np.arange(total)[None, :] != rows[:, None]
    if "policy" in codes:
        same = codes["policy"][rows][:, None] == codes["policy"][None, :]
        allowed &= same if policy == "within_batch" else ~same
    if "compound" in codes:
        allowed &= codes["compound"][rows][:, None] != codes["compound"][None, :]
    return allowed


def _score_blocks(
    values: np.ndarray,
    metadata: pd.DataFrame,
    labels: np.ndarray,
    codes: dict[str, np.ndarray],
    config: RetrievalConfig,
    policy: str,
) -> tuple[list[tuple[float, float, float]], list[pd.DataFrame]]:
    """Rank and score every query, one block of queries at a time."""
    total = len(values)
    identifiers = metadata.sample_id.astype(str).to_numpy()
    scores: list[tuple[float, float, float]] = []
    neighbors: list[pd.DataFrame] = []
    for start in range(0, total, BLOCK_SIZE):
        rows = np.arange(start, min(start + BLOCK_SIZE, total))
        distances = cdist(values[rows], values, metric=_SCIPY_METRIC[config.metric])
        allowed = _allowed_mask(rows, total, policy, codes)
        distances[~allowed] = np.inf
        ranking = np.argsort(distances, axis=1, kind="stable")
        hits = (labels[ranking] == labels[rows][:, None]) & allowed[
            np.arange(len(rows))[:, None], ranking
        ]
        scores.extend(_block_scores(hits, allowed.sum(axis=1), config.k))
        neighbors.append(_block_neighbors(rows, ranking, distances, identifiers, config.k))
    return scores, neighbors


def _block_scores(
    hits: np.ndarray, allowed_counts: np.ndarray, k: int
) -> list[tuple[float, float, float]]:
    """Precision@k, recall@k and average precision for one block of queries."""
    positives = hits.sum(axis=1)
    scored = positives > 0
    if not scored.any():
        return []
    ranks = np.arange(1, hits.shape[1] + 1)
    precision = np.cumsum(hits, axis=1) / ranks
    average_precision = np.where(
        positives > 0, (precision * hits).sum(axis=1) / np.maximum(positives, 1), 0.0
    )
    top = hits[:, :k]
    denominator = np.minimum(k, np.maximum(allowed_counts, 1))
    precision_at_k = top.sum(axis=1) / denominator
    recall_at_k = top.sum(axis=1) / np.maximum(positives, 1)
    return list(
        zip(
            precision_at_k[scored].tolist(),
            recall_at_k[scored].tolist(),
            average_precision[scored].tolist(),
            strict=True,
        )
    )


def _block_neighbors(
    rows: np.ndarray, ranking: np.ndarray, distances: np.ndarray, identifiers: np.ndarray, k: int
) -> pd.DataFrame:
    """The top-k neighbours of each query in this block, as a long table."""
    top = ranking[:, :k]
    finite = np.isfinite(np.take_along_axis(distances, top, axis=1))
    query = np.repeat(identifiers[rows], k).reshape(len(rows), k)
    rank = np.tile(np.arange(1, k + 1), (len(rows), 1))
    return pd.DataFrame(
        {
            "query": query[finite],
            "neighbor": identifiers[top][finite],
            "rank": rank[finite],
            "distance": np.take_along_axis(distances, top, axis=1)[finite],
        }
    )


def _summarize(
    scores: list[tuple[float, float, float]], total: int
) -> dict[str, float | int | None]:
    """Average the per-query scores."""
    if not scores:
        return {
            "precision_at_k": None,
            "recall_at_k": None,
            "map": None,
            "scored": 0,
            "skipped": total,
        }
    means = np.mean(np.array(scores), axis=0)
    return {
        "precision_at_k": float(means[0]),
        "recall_at_k": float(means[1]),
        "map": float(means[2]),
        "scored": len(scores),
        "skipped": total - len(scores),
    }


def _annotate(blocks: list[pd.DataFrame], metadata: pd.DataFrame) -> pd.DataFrame:
    """Attach neighbour annotations so the table is readable on its own."""
    neighbors = (
        pd.concat(blocks, ignore_index=True)
        if blocks
        else pd.DataFrame(columns=["query", "neighbor", "rank", "distance"])
    )
    columns = [column for column in NEIGHBOR_ANNOTATIONS if column in metadata]
    annotated = metadata[columns].copy()
    annotated["sample_id"] = annotated.sample_id.astype(str)
    return neighbors.merge(annotated, left_on="neighbor", right_on="sample_id", how="left")
