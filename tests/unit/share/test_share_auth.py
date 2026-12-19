"""Who gets in: the password, the cookie and the login counter."""

from __future__ import annotations

import json

from conftest import PASSWORD, body_json, get, post

from cellpainting.share.auth import (
    COOKIE_MAX_AGE_SECONDS,
    COOKIE_NAME,
    MAX_FAILURES_PER_CLIENT,
    LoginThrottle,
    Secret,
    issue_token,
    load_secret,
    token_is_valid,
)


def test_without_a_cookie_pages_redirect_to_login_and_the_api_answers_401(app):
    page = get(app, "/d/main?x=1")
    assert page.status == 302
    assert page.headers["Location"] == "/login?next=%2Fd%2Fmain%3Fx%3D1"
    assert get(app, "/files/report-biologists.html").status == 302
    assert get(app, "/api/comments?page=/").status == 401
    assert post(app, "/api/comments", {"text": "x"}).status == 401


def test_the_login_page_is_public(app):
    response = get(app, "/login")
    assert response.status == 200 and b"password" in response.body


def test_a_wrong_password_is_rejected_and_sets_no_cookie(app):
    response = post(app, "/login", {"password": "guess"})
    assert response.status == 403
    assert "Set-Cookie" not in response.headers


def test_the_right_password_gives_a_long_lived_http_only_cookie(app):
    response = post(app, "/login", {"password": PASSWORD})
    assert response.status == 200 and body_json(response) == {"ok": True}
    cookie = response.headers["Set-Cookie"]
    assert f"Max-Age={COOKIE_MAX_AGE_SECONDS}" in cookie
    assert "HttpOnly" in cookie and "SameSite=Lax" in cookie
    assert get(app, "/", cookie.split(";")[0]).status == 200


def test_a_good_cookie_is_accepted(app, cookie):
    assert get(app, "/", cookie).status == 200


def test_a_tampered_or_expired_cookie_is_rejected(app, cookie):
    expiry, signature = cookie.split("=", 1)[1].split(".")
    later = f"{COOKIE_NAME}={int(expiry) + 1}.{signature}"
    flipped = f"{COOKIE_NAME}={expiry}.{'0' * len(signature)}"
    assert get(app, "/", later).status == 302
    assert get(app, "/", flipped).status == 302
    assert get(app, "/", f"{COOKIE_NAME}=garbage").status == 302
    old = issue_token(app.secret, now=0)
    assert not token_is_valid(app.secret, old)


def test_a_new_password_voids_old_cookies(app):
    token = issue_token(app.secret)
    changed = Secret("another", app.secret.signing_key, generated=False)
    assert token_is_valid(app.secret, token) and not token_is_valid(changed, token)


def test_repeated_failures_block_further_attempts(app):
    for _ in range(MAX_FAILURES_PER_CLIENT):
        assert post(app, "/login", {"password": "guess"}).status == 403
    assert post(app, "/login", {"password": PASSWORD}).status == 429


def test_the_throttle_forgets_old_failures():
    throttle = LoginThrottle(delay=0)
    for _ in range(MAX_FAILURES_PER_CLIENT):
        throttle.record_failure("client", now=0)
    assert throttle.is_blocked("client", now=1)
    assert not throttle.is_blocked("someone else", now=1)
    assert not throttle.is_blocked("client", now=10_000)


def test_a_post_from_another_origin_is_refused(app, cookie):
    payload = {"page": "/", "element": "h:x", "kind": "question", "text": "hi"}
    assert post(app, "/api/comments", payload, cookie, origin="http://evil.test").status == 403
    assert post(app, "/api/comments", payload, cookie, origin=None).status == 403
    assert post(app, "/login", {"password": PASSWORD}, origin="http://evil.test").status == 403


def test_the_secret_is_generated_once_and_the_environment_wins(tmp_path):
    first = load_secret(tmp_path, environ={})
    again = load_secret(tmp_path, environ={})
    assert first.generated and first == again and len(first.password) >= 10
    stored = json.loads((tmp_path / "_share" / "secret.json").read_text())
    assert stored["password"] == first.password
    assert (tmp_path / "_share" / "secret.json").stat().st_mode & 0o077 == 0
    overridden = load_secret(tmp_path, environ={"SHARE_PASSWORD": "from env"})
    assert overridden.password == "from env" and not overridden.generated
    assert overridden.signing_key == first.signing_key
