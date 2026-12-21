"""Sign-up is by invitation: closed without SIGNUP_INVITE_CODE, and the code must match."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pytest
from fastapi import HTTPException

import api_server as api


def req(code=None):
    return api.RegisterRequest(email="a@example.com", password="longenough", invite_code=code)


@pytest.fixture
def db_touched(monkeypatch):
    calls = []

    def fake_conn():
        calls.append(1)
        raise RuntimeError("database must not be reached")

    monkeypatch.setattr(api, "_db_conn", fake_conn)
    return calls


def status(r):
    with pytest.raises(HTTPException) as e:
        api.register(r)
    return e.value.status_code, e.value.detail


def test_closed_when_no_code_configured(monkeypatch, db_touched):
    monkeypatch.delenv("SIGNUP_INVITE_CODE", raising=False)
    assert status(req("anything")) == (403, "Sign-up is by invitation only")
    assert db_touched == []


@pytest.mark.parametrize("code", [None, "", "wrong-code"])
def test_rejects_missing_or_wrong_code(monkeypatch, db_touched, code):
    monkeypatch.setenv("SIGNUP_INVITE_CODE", "right-code-123")
    assert status(req(code)) == (403, "Invalid invite code")
    assert db_touched == []


def test_right_code_reaches_the_database(monkeypatch, db_touched):
    monkeypatch.setenv("SIGNUP_INVITE_CODE", "right-code-123")
    # Past the invite check, the fake database raises; register maps that to 503.
    assert status(req(" right-code-123 "))[0] == 503
    assert db_touched == [1]


def test_login_body_unchanged():
    # Login keeps its own model, so existing clients need no invite code.
    api.AuthRequest(email="a@example.com", password="longenough")
