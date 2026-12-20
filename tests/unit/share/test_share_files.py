"""What is served from the runs directory, and what never is."""

from __future__ import annotations

import pytest
from conftest import get

from cellpainting.share.files import resolve_path


@pytest.mark.parametrize(
    "target",
    [
        "/files/../outside.txt",
        "/files/%2e%2e/outside.txt",
        "/files/enamine-4t1/..%2f..%2f..%2foutside.txt",
        "/files/enamine-4t1/%2e%2e/%2e%2e/outside.txt",
        "/files//etc/passwd",
        "/files/_archive/old.html",
        "/files/_share/secret.json",
        "/files/_share/",
        "/files/enamine-4t1/warmup/.hidden",
        "/files/no-such-file.html",
    ],
)
def test_private_and_outside_paths_are_not_found(app, cookie, target):
    (app.runs_root / "_share" / "secret.json").write_text("{}")
    (app.runs_root / "enamine-4t1" / "warmup" / ".hidden").write_text("x")
    response = get(app, target, cookie)
    assert response.status == 404 and response.file is None
    assert b"secret outside" not in response.body


def test_symlinks_out_of_the_root_or_into_private_folders_are_not_followed(app, cookie, tmp_path):
    (app.runs_root / "escape.txt").symlink_to(tmp_path / "outside.txt")
    (app.runs_root / "innocent").symlink_to(app.runs_root / "_archive")
    assert get(app, "/files/escape.txt", cookie).status == 404
    assert get(app, "/files/innocent/old.html", cookie).status == 404
    assert resolve_path(app.runs_root, "escape.txt") is None


def test_the_latest_link_keeps_working(app, cookie):
    response = get(app, "/files/enamine-4t1/compare/latest/figures/plot.png", cookie)
    assert response.status == 200 and response.content_type == "image/png"
    assert response.file.parent.parent.name == "20261219-110000"


def test_a_csv_is_shown_as_an_escaped_table_with_a_download_link(app, cookie):
    target = "/files/enamine-4t1/warmup/latest/tables/effect.csv"
    page = get(app, target, cookie)
    text = page.body.decode()
    assert page.content_type.startswith("text/html")
    assert "<th>condition</th>" in text and "<td>DMSO</td>" in text
    assert "&lt;b&gt;X&lt;/b&gt;" in text and "<b>X</b>" not in text
    assert "effect.csv?raw=1" in text
    raw = get(app, target + "?raw=1", cookie)
    assert raw.content_type.startswith("text/csv") and raw.file.name == "effect.csv"


def test_a_directory_is_listed_without_private_entries(app, cookie):
    assert get(app, "/files/enamine-4t1/warmup/latest", cookie).status == 302
    text = get(app, "/files/", cookie).body.decode()
    assert "enamine-4t1/" in text and "report-biologists.html" in text
    assert "_archive" not in text and "_share" not in text


def test_a_directory_shows_its_images_on_the_page(app, cookie):
    figures = get(app, "/files/enamine-4t1/warmup/latest/figures/", cookie).body.decode()
    assert "<img src='/files/enamine-4t1/warmup/latest/figures/plot.png'" in figures
    tables = get(app, "/files/enamine-4t1/warmup/latest/tables/", cookie).body.decode()
    assert "<img" not in tables


def test_unknown_file_types_are_downloads(app, cookie):
    (app.runs_root / "enamine-4t1" / "warmup" / "latest" / "meta" / "model.joblib").write_bytes(
        b"x"
    )
    response = get(app, "/files/enamine-4t1/warmup/latest/meta/model.joblib", cookie)
    assert response.content_type == "application/octet-stream"
    assert response.headers["Content-Disposition"] == "attachment"
