"""Replicate retrieval: policies, exact average precision and tie-breaking."""

from __future__ import annotations

import pandas as pd

from cellpainting.config import RetrievalConfig
from cellpainting.evaluation.retrieval import retrieve


def test_cross_batch_policy_scores_only_queries_with_a_candidate():
    metadata = pd.DataFrame(
        {"sample_id": list("abc"), "condition_id": ["x", "x", "y"], "batch_id": [1, 2, 2]}
    )
    features = pd.DataFrame([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    result = retrieve(features, metadata, RetrievalConfig(k=1), policy="cross_batch")
    assert result.metrics == {
        "precision_at_k": 1.0,
        "recall_at_k": 1.0,
        "map": 1.0,
        "scored": 2,
        "skipped": 1,
    }
    assert result.neighbors["query"].ne(result.neighbors["neighbor"]).all()


def test_within_batch_policy_can_leave_nothing_to_score():
    metadata = pd.DataFrame(
        {"sample_id": list("abc"), "condition_id": ["x", "x", "y"], "batch_id": [1, 2, 2]}
    )
    features = pd.DataFrame([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    result = retrieve(features, metadata, RetrievalConfig(k=1), policy="within_batch")
    assert result.metrics["scored"] == 0
    assert result.metrics["map"] is None


def test_average_precision_is_exact_and_ties_break_on_identifier():
    metadata = pd.DataFrame({"sample_id": list("abc"), "condition_id": ["yes", "no", "yes"]})
    features = pd.DataFrame([[1.0, 0.0]] * 3)
    result = retrieve(features, metadata, RetrievalConfig(k=1))
    assert result.metrics["map"] == 0.75
    assert result.metrics["skipped"] == 1
    assert result.neighbors.loc[result.neighbors["query"] == "a", "neighbor"].item() == "b"


def test_blocked_scoring_matches_a_single_block(small_table, monkeypatch):
    from cellpainting.evaluation import retrieval as module

    features = small_table.feature_matrix.fillna(0.0)
    metadata = small_table.frame
    config = RetrievalConfig(k=3)
    reference = retrieve(features, metadata, config)
    monkeypatch.setattr(module, "BLOCK_SIZE", 7)
    blocked = retrieve(features, metadata, config)
    assert blocked.metrics == reference.metrics
    pd.testing.assert_frame_equal(
        blocked.neighbors.sort_values(["query", "rank"]).reset_index(drop=True),
        reference.neighbors.sort_values(["query", "rank"]).reset_index(drop=True),
    )
