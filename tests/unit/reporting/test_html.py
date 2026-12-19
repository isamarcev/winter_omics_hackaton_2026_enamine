"""The HTML report renders whatever a workflow produced."""

from __future__ import annotations

import pandas as pd

from cellpainting.config import Config
from cellpainting.contracts import QCReport
from cellpainting.reporting.html import build_html_report


def report(metrics: dict, figures=(), artifacts=None) -> str:
    """Render a report with a minimal but realistic QC payload."""
    qc = QCReport(
        summary={"rows": 10, "features": 4, "level": "well"},
        feature_stats=pd.DataFrame({"feature": ["Cells_x"], "missing_fraction": [0.0]}),
        failed_rows=[],
        flagged_rows=["a"],
        distributions={"batch_id": {"B0": 10}},
    )
    return build_html_report(
        config=Config.from_dict({"task": "preprocess", "input": "x.parquet"}),
        qc=qc,
        metrics=metrics,
        preprocessing={"kept": 3, "dropped": {"correlated": 1}},
        notes="A note for the team.",
        figures=list(figures),
        run_name="synthetic/preprocess/20261216-120000",
        elapsed=1.5,
        artifacts=artifacts,
    )


def test_a_metric_nobody_has_written_yet_still_renders():
    html = report({"enamine_score": 0.8123, "per_class": {"L0": 0.5}, "matrix": [[1, 2], [3, 4]]})
    assert "enamine_score" in html
    assert "0.8123" in html
    assert "per_class" in html and "L0" in html


def test_the_summary_cards_show_the_data_shape():
    html = report({"score": 1.0})
    assert "Рядків" in html and "Ознак лишилось" in html
    assert "A note for the team." in html


def test_figures_are_embedded_so_the_file_travels_alone(tmp_path):
    figure = tmp_path / "pca.png"
    figure.write_bytes(b"\x89PNG\r\n\x1a\n fake")
    html = report({"score": 1.0}, figures=[figure])
    assert "data:image/png;base64," in html
    assert "<figcaption>pca</figcaption>" in html


def test_a_hyphenated_figure_name_reads_as_words_in_the_caption(tmp_path):
    figure = tmp_path / "dose-response.png"
    figure.write_bytes(b"\x89PNG\r\n\x1a\n fake")
    assert "<figcaption>dose response</figcaption>" in report({"score": 1.0}, figures=[figure])


def test_the_files_of_the_run_are_linked_relative_to_the_report():
    html = report(
        {"score": 1.0},
        artifacts={"tables": ["tables/dose-response.csv"], "figures": [], "meta": ["meta/qc.json"]},
    )
    assert "href='tables/dose-response.csv'" in html
    assert "href='meta/qc.json'" in html
    assert "figures/" not in html


def test_text_from_the_data_cannot_inject_markup():
    html = report({"<script>alert(1)</script>": 1.0})
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html


def test_every_page_carries_the_team_mark():
    html = report({"score": 1.0})
    assert "Creators" in html
    assert 'aria-label="Creators"' in html
    assert "rel='icon'" in html
