"""Registry sign-in must work when the browser drops the session cookie."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from admin_auth import issue_token, revoke_token, token_is_valid
from app import admin_password, app
from constants import ADMIN_USERNAME, AUTH_HEADER, AUTH_SCHEME, HttpStatus


def _bearer(token):
    return {AUTH_HEADER: f"{AUTH_SCHEME} {token}"}


def test_students_accept_a_bearer_token_without_a_cookie():
    login = app.test_client().post(
        "/api/admin/login",
        json={"username": ADMIN_USERNAME, "password": admin_password()},
    )
    assert login.status_code == HttpStatus.OK
    token = login.get_json()["token"]
    fresh = app.test_client()
    denied = fresh.get("/api/students")
    assert denied.status_code == HttpStatus.UNAUTHORIZED
    allowed = fresh.get("/api/students", headers=_bearer(token))
    assert allowed.status_code == HttpStatus.OK
    assert isinstance(allowed.get_json(), list)


def test_logout_revokes_the_bearer_token():
    token = issue_token()
    assert token_is_valid(token)
    response = app.test_client().post("/api/admin/logout", headers=_bearer(token))
    assert response.status_code == HttpStatus.OK
    assert not token_is_valid(token)


def test_revoke_token_drops_access():
    token = issue_token()
    revoke_token(token)
    response = app.test_client().get("/api/students", headers=_bearer(token))
    assert response.status_code == HttpStatus.UNAUTHORIZED
