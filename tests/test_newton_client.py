"""Offline tests for the Omega calls: `python -m pytest`. The Archetype client is faked."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import newton_client as nc  # noqa: E402
from archetypeai import ApiError  # noqa: E402

WINDOW = [[0.0] * nc.EMBED_WINDOW for _ in nc.FEATURE_COLUMNS]
EMBEDDING = {"response": {"success": True, "response": [[0.5] * 768 * len(WINDOW)]}}


class FakeClient:
    api_endpoint = "https://x.test/api"

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def requests_post(self, url, data_payload=None, additional_headers=None, idempotent=False):
        self.calls.append((url.removeprefix(self.api_endpoint), json.loads(data_payload or b"null"), idempotent))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def fake(monkeypatch):
    def install(*replies):
        client = FakeClient(*replies)
        monkeypatch.setattr(nc, "_client", client)
        monkeypatch.setattr(nc, "_session_id", None)
        monkeypatch.setattr(nc.time, "sleep", lambda _s: None)
        return client
    return install


def test_client_names_agent_skills(monkeypatch):
    monkeypatch.setattr(nc, "_client", None)
    monkeypatch.setenv("ATAI_API_KEY", "test-key")
    monkeypatch.setenv("ATAI_API_ENDPOINT", "https://x.test")
    client = nc._get_client()
    monkeypatch.setattr(nc, "_client", None)
    assert client.api_endpoint == "https://x.test/api"
    assert client.auth_headers["X-Atai-Client"] == "agent_skills"


def test_one_query_carries_every_channel(fake):
    client = fake({"id": "s1"}, EMBEDDING)
    assert len(nc._embed_window(WINDOW)) == 768 * len(WINDOW)
    (open_path, open_body, open_retry), (query_path, query_body, query_retry) = client.calls
    assert (open_path, query_path) == ("/inference/sessions", "/inference/sessions/s1/query")
    assert open_body["values"] == {"window_size": nc.EMBED_WINDOW, "step_size": nc.EMBED_WINDOW}
    assert len(query_body["events"][0]["event_data"]["contents"]) == len(WINDOW)
    assert query_retry and not open_retry


def test_ended_session_is_reopened(fake):
    ended = ApiError.__new__(ApiError)
    ended.errors = [{"code": "session_not_running"}]
    client = fake({"id": "s1"}, ended, {"id": "s2"}, EMBEDDING)
    nc._embed_window(WINDOW)
    assert client.calls[-1][0] == "/inference/sessions/s2/query"


def test_success_false_is_an_error(fake):
    fake({"id": "s1"}, *[{"response": {"success": False, "response": []}}] * nc.OMEGA_RETRIES)
    with pytest.raises(RuntimeError):
        nc._embed_window(WINDOW)


def test_committed_library_matches_the_code():
    blob = json.loads(Path(nc.LIBRARY_PATH).read_text())
    assert blob["fingerprint"] == nc._library_fingerprint()
    assert {len(item["vec"]) for item in blob["library"]} == {768 * len(WINDOW)}
