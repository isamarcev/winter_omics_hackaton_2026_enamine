"""The submission snapshot and the "approved version" the dashboard shows."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest
from conftest import PASSWORD, get, make_run, post

from cellpainting.share.approved import STALE_NOTE, read_approved
from cellpainting.share.markdown import render_markdown
from cellpainting.submission.readme import REPRODUCE
from cellpainting.submission.snapshot import (
    SubmissionError,
    build_submission,
    read_manifest,
    sha256_of,
)

WARMUP_HEADER = (
    "condition_id,compound_id,dose,wells,mean_count,cv_percent,count_percent_of_control,"
    "effect_rms,reproducibility,has_signal,sd_count"
)
WARMUP_ROWS = (
    "DMSO,DMSO,control,4,3007.0,10.623971745552497,100.0,0.25614360771618133,-0.38,False,319.4",
    "Cmpd 1 EC90,Cmpd 1,EC90,4,1217.5,7.1,40.5,12.858,0.982,True,86.4",
)
PARTS = (
    ("enamine-4t1", "warmup", "20261219-103000", {"conditions": 13, "features_kept": 107}),
    ("enamine-4t1", "compare", "20261219-120000", {"conditions": 13}),
    ("enamine-mdamb231", "moa", "20261219-111500", {"margin_over_second": 0.0}),
    ("lincs-cpg0004-a549", "moa_reference", "20261219-113000", {"expectations": {"agrees": 7}}),
)


def add_real_runs(root: Path) -> None:
    """Runs of all four snapshot parts, with the internal files a real run also writes."""
    for source, task, stamp, metrics in PARTS:
        run = make_run(root, source, task, stamp, metrics)
        (run / "meta" / "config.json").write_text(json.dumps({"task": task}))
        provenance = {"inputs": [{"path": f"data/{task}.csv", "sha256": "a" * 64}]}
        (run / "meta" / "provenance.json").write_text(json.dumps(provenance))
        (run / "meta" / "processed.parquet").write_bytes(b"heavy")
        (run / "meta" / "preprocessor.joblib").write_bytes(b"heavy")
        (run / "meta" / "qc.json").write_text("{}")
        (run / "report.md").write_text("# report")
    table = root / "enamine-4t1" / "warmup" / "20261219-103000" / "tables" / "warmup_metrics.csv"
    table.write_text("\n".join([WARMUP_HEADER, *WARMUP_ROWS]) + "\n")


@pytest.fixture
def snapshot(runs_root: Path) -> Path:
    """A snapshot built from the fixture runs, next to the runs directory."""
    add_real_runs(runs_root)
    return build_submission(runs_root, runs_root.parent / "submission", by="Ігор")


def files_of(root: Path) -> set[str]:
    """Every file of a tree, relative to its root."""
    return {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}


def test_the_snapshot_holds_tables_figures_and_metadata_only(snapshot):
    files = files_of(snapshot)
    assert {"README.md", "MANIFEST.json", "warmup_conditions.csv"} <= files
    for folder in ("warmup", "main", "bonus"):
        assert f"{folder}/tables/effect.csv" in files and f"{folder}/figures/plot.png" in files
        assert {f"{folder}/{name}.json" for name in ("metrics", "config", "provenance")} <= files
    assert "bonus/reference/tables/effect.csv" in files
    assert "bonus/reference/metrics.json" in files
    assert not any(name.startswith("bonus/reference/figures") for name in files)
    assert {name for name in files if name.endswith(".md")} == {"README.md"}
    assert not any(name.endswith((".parquet", ".joblib", ".html", "qc.json")) for name in files)
    assert not any(path.is_symlink() for path in snapshot.rglob("*"))


def test_the_manifest_records_runs_inputs_and_hashes(snapshot):
    manifest = read_manifest(snapshot)
    assert manifest["approved_by"] == "Ігор" and manifest["approved_at"]
    assert "commit" in manifest and isinstance(manifest["uncommitted_changes"], bool)
    assert list(manifest["parts"]) == ["warmup", "main", "bonus", "bonus/reference"]
    main = manifest["parts"]["main"]
    assert (main["source"], main["task"], main["run"]) == (
        "enamine-4t1",
        "compare",
        "20261219-120000",
    )
    assert main["inputs"] == [{"path": "data/compare.csv", "sha256": "a" * 64}]
    listed = [entry for part in manifest["parts"].values() for entry in part["files"]]
    listed += manifest["files"]
    assert {entry["path"] for entry in listed} == files_of(snapshot) - {"MANIFEST.json"}
    for entry in listed:
        content = (snapshot / entry["path"]).read_bytes()
        assert entry["sha256"] == hashlib.sha256(content).hexdigest()
    assert (
        sha256_of(snapshot / "README.md")
        == hashlib.sha256((snapshot / "README.md").read_bytes()).hexdigest()
    )


def test_the_top_level_warmup_table_renames_columns_and_keeps_numbers(snapshot):
    with (snapshot / "warmup_conditions.csv").open(newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == [
        "condition",
        "mean_cell_count",
        "cv_percent",
        "percent_of_dmso",
        "effect_strength",
        "reproducibility",
        "has_signal",
    ]
    assert rows[1] == [
        "DMSO",
        "3007.0",
        "10.623971745552497",
        "100.0",
        "0.25614360771618133",
        "-0.38",
        "False",
    ]
    assert rows[2][0] == "Cmpd 1 EC90" and len(rows) == 3


def add_named_tables(root: Path) -> None:
    """The tables of the fixture runs that the assignment names."""
    warmup = root / "enamine-4t1" / "warmup" / "20261219-103000" / "tables"
    (warmup / "condition_profiles.csv").write_text("condition_id,Nuclei Area wv1\nDMSO,0.1\n")
    main = root / "enamine-4t1" / "compare" / "20261219-120000" / "tables"
    (main / "effect-measures.csv").write_text("condition_id,effect_rms\nDMSO,0.25\n")
    bonus = root / "enamine-mdamb231" / "moa" / "20261219-111500"
    (bonus / "tables" / "moa-observations.csv").write_text(
        "condition_id,observation,label,features,median_z,threshold,state\n"
        "Cmpd X EC80,cell_area,Площа клітини,1,12.1,1.92,up\n"
    )
    (bonus / "tables" / "moa-ranking.csv").write_text(
        "condition_id,class_id,class_label,supporting,contradicting,unavailable,"
        "expectations,score,rank\n"
        "Cmpd X EC80,D,Кінази,0.5,0.0,0,1,0.5,1\n"
        "Cmpd X EC80,E,Синтез білка,0.0,1.0,0,1,-1.0,2\n"
        "Cmpd X EC20,D,Кінази,0.0,0.5,0,1,-0.5,1\n"
    )
    (bonus / "tables" / "moa-evidence.csv").write_text(
        "condition_id,class_id,class_label,observation,expected,observed,verdict,weight,note\n"
        "Cmpd X EC80,D,Кінази,cell_area,up,up,supports,0.5,\n"
        "Cmpd X EC80,E,Синтез білка,cell_area,down,up,contradicts,1.0,менша клітина\n"
        "Cmpd X EC20,D,Кінази,cell_area,up,unchanged,contradicts,0.5,\n"
    )
    (bonus / "meta" / "metrics.json").write_text(json.dumps({"top_dose_condition": "Cmpd X EC80"}))


def test_the_files_the_assignment_names_sit_at_the_top(runs_root, tmp_path):
    add_real_runs(runs_root)
    add_named_tables(runs_root)
    built = build_submission(runs_root, tmp_path / "submission")
    copies = {
        "condition_profiles.csv": "warmup/tables/condition_profiles.csv",
        "main_metrics.csv": "main/tables/effect-measures.csv",
        "bonus_profile.csv": "bonus/tables/moa-observations.csv",
    }
    for name, source in copies.items():
        assert (built / name).read_bytes() == (built / source).read_bytes()
    text = (built / "bonus_exclusion.md").read_text(encoding="utf-8")
    assert "## Cmpd X EC80 — найвища доза" in text and "## Cmpd X EC20\n" in text
    assert "| 2 | E — Синтез білка | -1.0 | 0.0 | 1.0 | 0 |" in text
    assert (
        "- суперечить: **Площа клітини** — очікується «зменшення», спостерігається «зростання» "
        "(вага 1.0); менша клітина" in text
    )
    listed = {entry["path"] for entry in read_manifest(built)["files"]}
    assert listed == {"README.md", "warmup_conditions.csv", "bonus_exclusion.md", *copies}
    readme = (built / "README.md").read_text(encoding="utf-8")
    assert "## Що подається" in readme
    for name in (*copies, "bonus_exclusion.md", "warmup_conditions.csv"):
        assert f"[`{name}`]({name})" in readme


def test_a_run_without_a_named_table_has_no_such_file_at_the_top(snapshot):
    top = {path.name for path in snapshot.iterdir() if path.is_file()}
    assert top == {"README.md", "MANIFEST.json", "warmup_conditions.csv"}
    readme = (snapshot / "README.md").read_text(encoding="utf-8")
    assert "## Що подається" in readme and "main_metrics.csv" not in readme


def test_the_readme_is_built_from_the_copied_numbers(snapshot, runs_root):
    readme = (snapshot / "README.md").read_text(encoding="utf-8")
    assert "лишилось ознак: **107**" in readme and "13 умов" in readme
    assert "`20261219-120000`" in readme and "Ігор" in readme
    assert "[effect.csv](main/tables/effect.csv)" in readme
    assert "[effect.csv](bonus/reference/tables/effect.csv)" in readme
    assert "uv run cellpainting run --config configs/enamine_compare.yaml" in readme
    assert "## Обмеження" in readme and "make submission" in readme
    metrics = runs_root / "enamine-4t1" / "warmup" / "20261219-103000" / "meta" / "metrics.json"
    metrics.write_text(json.dumps({"conditions": 13, "features_kept": 55}))
    build_submission(runs_root, snapshot)
    assert "лишилось ознак: **55**" in (snapshot / "README.md").read_text(encoding="utf-8")


def test_the_reproduce_block_follows_the_order_of_make_reproduce():
    makefile = (Path(__file__).parents[3] / "Makefile").read_text(encoding="utf-8")
    recipe = makefile.split("\nreproduce:", 1)[1].split("\n\n", 1)[0].splitlines()[1:]
    commands = [line.strip().removeprefix("$(UV) run ") for line in recipe]
    assert len(commands) == 6 and all(line.startswith("cellpainting ") for line in commands)
    positions = [REPRODUCE.index(command) for command in commands]
    assert positions == sorted(positions)
    reference = REPRODUCE.index("cellpainting run --config configs/lincs.yaml")
    assert REPRODUCE.index("make lincs") < reference
    assert reference < REPRODUCE.index("cellpainting run --config configs/enamine_bonus.yaml")
    assert reference < REPRODUCE.index("make research") < REPRODUCE.index("make submission")


def add_research(root: Path) -> None:
    """Outputs of the one-off studies, next to things the snapshot must leave behind."""
    folder = root / "research"
    (folder / "notes").mkdir(parents=True)
    (folder / "study.csv").write_text("condition,value\nDMSO,1\n")
    (folder / "study.png").write_bytes(b"\x89PNG fake")
    (folder / "study.html").write_text("<html><body><h1>Дослідження</h1></body></html>")
    (folder / "old_script.py").write_text("raise SystemExit")
    (folder / "notes" / "study.txt").write_text("[[summary]]\n<p>висновок</p>\n")


def test_the_studies_are_copied_listed_and_hashed(runs_root, tmp_path):
    add_real_runs(runs_root)
    add_research(runs_root)
    built = build_submission(runs_root, tmp_path / "submission")
    files = files_of(built)
    copied = {"research/study.csv", "research/study.png", "research/study.html"}
    assert {name for name in files if name.startswith("research/")} == copied
    manifest = read_manifest(built)
    assert list(manifest["parts"]) == ["warmup", "main", "bonus", "bonus/reference"]
    assert manifest["research"]["command"] == "make research"
    entries = manifest["research"]["files"]
    assert {entry["path"] for entry in entries} == copied
    for entry in entries:
        assert entry["sha256"] == sha256_of(built / entry["path"])
    readme = (built / "README.md").read_text(encoding="utf-8")
    assert "## Окремі дослідження" in readme and "[study.html](research/study.html)" in readme
    assert "[study.csv](research/study.csv)" in readme
    assert "[study.png](research/study.png)" in readme
    assert "висновок" not in readme and "пропущено" not in readme
    assert [part.folder for part in read_approved(built, runs_root).parts] == list(
        manifest["parts"]
    )


def test_the_snapshot_builds_without_the_studies_and_says_so(snapshot, runs_root):
    assert read_manifest(snapshot)["research"] is None
    assert not (snapshot / "research").exists()
    readme = (snapshot / "README.md").read_text(encoding="utf-8")
    assert "## Окремі дослідження" in readme and "цю частину пропущено" in readme
    assert "make research" in readme
    (runs_root / "research").mkdir()
    (runs_root / "research" / "only_script.py").write_text("raise SystemExit")
    build_submission(runs_root, snapshot)
    assert read_manifest(snapshot)["research"] is None and not (snapshot / "research").exists()


def test_a_missing_run_is_a_clear_error_and_changes_nothing(runs_root, tmp_path):
    add_real_runs(runs_root)
    target = tmp_path / "submission"
    build_submission(runs_root, target)
    before = {name: sha256_of(target / name) for name in files_of(target)}
    (runs_root / "enamine-mdamb231" / "moa" / "latest").unlink()
    with pytest.raises(SubmissionError, match="configs/enamine_bonus.yaml"):
        build_submission(runs_root, target)
    assert {name: sha256_of(target / name) for name in files_of(target)} == before
    assert [path.name for path in tmp_path.iterdir() if path.name.startswith(".submission")] == []
    with pytest.raises(SubmissionError, match="Unknown snapshot part"):
        build_submission(runs_root, target, sources={"extra": "x"})


def test_a_warmup_run_without_its_table_does_not_leave_a_partial_snapshot(runs_root, tmp_path):
    add_real_runs(runs_root)
    table = (
        runs_root / "enamine-4t1" / "warmup" / "20261219-103000" / "tables" / "warmup_metrics.csv"
    )
    table.write_text("condition_id,mean_count\nDMSO,1\n")
    with pytest.raises(SubmissionError, match="cv_percent"):
        build_submission(runs_root, tmp_path / "submission")
    assert not (tmp_path / "submission").exists()
    assert [path.name for path in tmp_path.iterdir() if path.name.startswith(".")] == []


def test_a_rebuild_replaces_the_previous_snapshot_whole(snapshot, runs_root):
    (snapshot / "stale-leftover.txt").write_text("old")
    make_run(runs_root, "enamine-4t1", "compare", "20261219-150000", {"conditions": 13})
    newer = runs_root / "enamine-4t1" / "compare" / "20261219-150000"
    (newer / "tables" / "effect.csv").unlink()
    (newer / "tables" / "dose-response.csv").write_text("dose,effect\nEC50,1\n")
    build_submission(runs_root, snapshot)
    files = files_of(snapshot)
    assert "stale-leftover.txt" not in files and "main/tables/effect.csv" not in files
    assert "main/tables/dose-response.csv" in files
    manifest = read_manifest(snapshot)
    assert manifest["parts"]["main"]["run"] == "20261219-150000" and manifest["approved_by"] is None


def test_other_sources_can_be_chosen(runs_root, tmp_path):
    add_real_runs(runs_root)
    make_run(runs_root, "elsewhere", "compare", "20261219-090000", {})
    built = build_submission(runs_root, tmp_path / "other", sources={"main": "elsewhere"})
    assert read_manifest(built)["parts"]["main"]["source"] == "elsewhere"


def test_later_runs_do_not_change_the_snapshot_but_mark_it_stale(snapshot, runs_root):
    before = {name: sha256_of(snapshot / name) for name in files_of(snapshot)}
    fresh = read_approved(snapshot, runs_root)
    assert fresh.approved_by == "Ігор" and not any(part.is_stale for part in fresh.parts)
    assert [part.direction for part in fresh.parts] == ["warmup", "main", "bonus", "bonus"]

    make_run(runs_root, "enamine-4t1", "compare", "20261219-160000", {"conditions": 1})
    assert {name: sha256_of(snapshot / name) for name in files_of(snapshot)} == before
    stale = {part.folder: part for part in read_approved(snapshot, runs_root).parts}
    assert stale["main"].is_stale and stale["main"].latest == "20261219-160000"
    assert not stale["warmup"].is_stale and not stale["bonus"].is_stale
    assert read_approved(runs_root.parent / "nowhere", runs_root) is None


def test_home_and_direction_pages_show_the_snapshot_and_its_staleness(app, cookie):
    without = get(app, "/", cookie).body.decode()
    assert "Затвердженого варіанту ще немає" in without and "make submission" in without
    assert "<a href='/approved'>Затверджений варіант</a>" in without
    assert "ще немає" in get(app, "/approved", cookie).body.decode()

    add_real_runs(app.runs_root)
    build_submission(app.runs_root, app.submission_root, by="<b>Ігор</b>")
    home = get(app, "/", cookie).body.decode()
    assert "&lt;b&gt;Ігор&lt;/b&gt;" in home and "<b>Ігор</b>" not in home
    assert "/submission/README.md" in home and "/submission/warmup_conditions.csv" in home
    assert "/submission/main/tables/" in home and "/submission/bonus/reference/tables/" in home
    assert "/submission/bonus/reference/figures/" not in home
    assert "<code>20261219-120000</code>" in home and STALE_NOTE not in home
    main = get(app, "/d/main", cookie).body.decode()
    assert main.count("<span class='badge ok'>затверджено</span>") == 2  # the note and the run

    make_run(app.runs_root, "enamine-4t1", "compare", "20261219-170000", {})
    home = get(app, "/", cookie).body.decode()
    assert home.count(STALE_NOTE) == 2  # the approved block and the direction card
    main = get(app, "/d/main", cookie).body.decode()
    assert STALE_NOTE in main
    approved_row = main.index("<span class='badge ok'>затверджено</span>")
    assert main.index("20261219-170000") < approved_row
    assert STALE_NOTE not in get(app, "/d/warmup", cookie).body.decode()


@pytest.mark.parametrize(
    "target",
    [
        "/submission/../runs/_share/secret.json",
        "/submission/%2e%2e/outside.txt",
        "/submission/main/..%2f..%2f..%2foutside.txt",
        "/submission/.hidden",
        "/submission/escape.txt",
        "/submission/no-such-file.csv",
    ],
)
def test_the_snapshot_needs_the_cookie_and_blocks_traversal(
    app, cookie, snapshot, target, tmp_path
):
    (snapshot / ".hidden").write_text("x")
    (snapshot / "escape.txt").symlink_to(tmp_path / "outside.txt")
    assert get(app, "/submission/README.md").status == 302
    assert get(app, "/submission/main/tables/effect.csv").status == 302
    assert get(app, "/approved").status == 302
    response = get(app, target, cookie)
    assert response.status == 404 and response.file is None
    assert b"secret outside" not in response.body


def test_snapshot_files_are_served_like_run_files(app, cookie, snapshot):
    table = get(app, "/submission/warmup_conditions.csv", cookie).body.decode()
    assert "<th>percent_of_dmso</th>" in table and "window.SHARE_PAGE =" in table
    assert '"page": "/submission/warmup_conditions.csv"' in table
    raw = get(app, "/submission/warmup_conditions.csv?raw=1", cookie)
    assert raw.content_type.startswith("text/csv")
    listing = get(app, "/submission/main/", cookie).body.decode()
    assert "tables/" in listing and "/approved" in listing
    assert get(app, "/submission/main/figures/plot.png", cookie).content_type == "image/png"
    readme = get(app, "/submission/README.md", cookie).body.decode()
    assert "<h1>Подача" in readme and "<a href='main/tables/effect.csv'>effect.csv</a>" in readme
    assert "<pre><code>uv sync --locked" in readme and "<th>Показник</th>" in readme
    assert get(app, "/submission/README.md?raw=1", cookie).content_type.startswith("text/plain")
    comment = {"page": "/submission/README.md", "element": "h:Обмеження", "kind": "question"}
    assert post(app, "/api/comments", {**comment, "text": "чому?"}, cookie).status == 201
    assert post(app, "/login", {"password": PASSWORD}).status == 200


def test_markdown_is_escaped_and_only_safe_links_become_anchors():
    text = "\n".join(
        [
            "# Title <script>alert(1)</script>",
            "",
            "Text with `code <b>` and **bold** and [ok](a/b.csv) and [site](https://x.test/p)",
            "and [bad](javascript:alert(1)) and [worse](//evil.test) <img src=x onerror=y>",
            "",
            "- one",
            "- two",
            "",
            "1. first",
            "",
            "| a | b |",
            "|---|---|",
            "| 1 | <i>2</i> |",
            "",
            "```",
            "<b>raw</b>",
        ]
    )
    page = render_markdown(text)
    assert "<h1>Title &lt;script&gt;alert(1)&lt;/script&gt;</h1>" in page
    assert "<code>code &lt;b&gt;</code>" in page and "<b>bold</b>" in page
    assert "<a href='a/b.csv'>ok</a>" in page and "<a href='https://x.test/p'>site</a>" in page
    assert "[bad](javascript:alert(1))" in page and "[worse](//evil.test)" in page
    assert "href='javascript" not in page and "href='//" not in page
    assert "<img" not in page and "<script" not in page and "<i>" not in page
    assert "<ul><li>one</li><li>two</li></ul>" in page and "<ol><li>first</li></ol>" in page
    assert "<th>a</th>" in page and "<td>&lt;i&gt;2&lt;/i&gt;</td>" in page
    assert "<pre><code>&lt;b&gt;raw&lt;/b&gt;</code></pre>" in page
