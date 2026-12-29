"""Offline tests for the fault briefs: `python -m pytest`. Neither service is called."""
import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import nemotron_client as nemo  # noqa: E402
import newton_client as nc  # noqa: E402

BRIEF = {"observation": "WT01 0 kW vs WT09 188 kW", "likely_cause": "suggests a trip", "checks": ["pitch", "converter"]}


def test_newton_brief_uses_the_inference_api(monkeypatch):
    sent = {}

    class Client:
        api_endpoint = "https://x.test/api"

        def requests_post(self, url, data_payload, additional_headers, idempotent):
            sent.update(url=url, body=json.loads(data_payload))
            return {"response": {"response": [json.dumps(BRIEF)]}}

    monkeypatch.setattr(nc, "_client", Client())
    assert nemo._parse(nemo._newton_chat("system", "user")) == BRIEF
    assert sent["url"] == "https://x.test/api/inference/query"
    assert sent["body"]["model"] == "newton-c-2.6" and sent["body"]["instruction_prompt"] == "system"


def test_nemotron_call_carries_only_the_nvidia_key(monkeypatch):
    sent = {}

    def urlopen(request, timeout):
        sent.update(url=request.full_url, headers=dict(request.header_items()), body=json.loads(request.data))
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(BRIEF)}}]}).encode())

    monkeypatch.setenv("NVIDIA_API_KEY", "nv-key")
    for name in ("NVIDIA_API_ENDPOINT", "NEMOTRON_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(nemo.urllib.request, "urlopen", urlopen)
    assert nemo._parse(nemo._chat("system", "user")) == BRIEF
    assert sent["url"].startswith("https://integrate.api.nvidia.com/")
    assert sent["headers"]["Authorization"] == "Bearer nv-key" and "X-atai-client" not in sent["headers"]
    assert sent["body"]["chat_template_kwargs"] == {"enable_thinking": False}


def test_incomplete_brief_is_refused():
    with pytest.raises(ValueError):
        nemo._parse(json.dumps({**BRIEF, "checks": []}))
