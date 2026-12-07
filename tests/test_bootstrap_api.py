"""Unit tests for remote OpenAI-compatible extractor completion fallback in CLI."""

import httpx

from cli.chronicle_bootstrap import _chat_completions_url, call_extractor_completion


def test_chat_completions_url_normalization():
    assert _chat_completions_url("https://api.example.com/v1") == "https://api.example.com/v1/chat/completions"
    assert _chat_completions_url("https://api.example.com/v1/") == "https://api.example.com/v1/chat/completions"
    assert _chat_completions_url("http://127.0.0.1:1234") == "http://127.0.0.1:1234/v1/chat/completions"


def test_call_extractor_completion_cascade_and_ttl_strip(monkeypatch):
    seen_calls = []

    class FakeResponse:
        def __init__(self, status_code: int, body: dict):
            self.status_code = status_code
            self._body = body
            self.text = str(body)

        def json(self):
            return self._body

        def raise_for_status(self):
            if self.status_code >= 400:
                req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
                resp = httpx.Response(self.status_code, request=req)
                raise httpx.HTTPStatusError("err", request=req, response=resp)

    def fake_post(url, headers=None, json=None, timeout=None):
        seen_calls.append({"url": url, "headers": headers, "json": dict(json)})
        rf = json.get("response_format")
        if rf and rf.get("type") == "json_schema":
            return FakeResponse(400, {"error": "json_schema unsupported"})
        if rf and rf.get("type") == "json_object":
            return FakeResponse(400, {"error": "json_object unsupported"})
        return FakeResponse(
            200,
            {
                "choices": [{"message": {"content": '{"ops": []}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    monkeypatch.setattr(httpx, "post", fake_post)

    lm_req = {
        "model": "test-model",
        "temperature": 0.1,
        "ttl": 120,
        "response_format": {"type": "json_schema", "json_schema": {"name": "test", "schema": {}}},
        "messages": [{"role": "user", "content": "hi"}],
    }
    raw, mode, usage = call_extractor_completion(
        "https://api.example.com/v1",
        "sk-test-key",
        lm_req,
        json_mode="auto",
    )

    assert raw == '{"ops": []}'
    assert mode == "plain"
    assert usage["prompt_tokens"] == 10
    assert len(seen_calls) == 3
    # Every remote call must carry Bearer token and strip LM Studio 'ttl'
    for c in seen_calls:
        assert c["url"] == "https://api.example.com/v1/chat/completions"
        assert c["headers"]["Authorization"] == "Bearer sk-test-key"
        assert "ttl" not in c["json"]
