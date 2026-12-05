"""Tests the real app/llm.py code paths with a fake Gemini client (no network)."""
import importlib.util
import pathlib
from types import SimpleNamespace as NS
import pytest
from google.genai import types


@pytest.fixture()
def real_llm():
    path = pathlib.Path(__file__).parents[1] / "app" / "llm.py"
    spec = importlib.util.spec_from_file_location("app.llm_real", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeModels:
    def __init__(self, script):
        self.script, self.calls = list(script), []

    def generate_content(self, model, contents, config):
        self.calls.append((model, contents, config))
        return self.script.pop(0)

    def embed_content(self, model, contents, config):
        self.calls.append((model, contents, config))
        return NS(embeddings=[NS(values=[0.1, 0.2]) for _ in contents])


def _resp(text=None, calls=None):
    content = types.Content(role="model", parts=[types.Part.from_text(text=text or "call")])
    return NS(text=text, function_calls=calls, candidates=[NS(content=content)])


def test_json_chat_embed_and_tools(real_llm, monkeypatch):
    tools = [{"type": "function", "function": {"name": "calculate", "description": "calc",
              "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}}]
    fm = FakeModels([
        _resp('{"a": 1}'),
        _resp(calls=[NS(name="calculate", args={"expression": "growth(100,120)"})]),
        _resp("Growth is 20 [f, p.1]"),
    ])
    monkeypatch.setattr(real_llm, "client", lambda: NS(models=fm))

    assert real_llm.chat_json("sys", "usr") == {"a": 1}
    assert fm.calls[0][2].response_mime_type == "application/json"

    seen = []
    out = real_llm.chat_tools("sys", "q", tools, lambda n, a: (seen.append((n, a)), {"result": 20})[1])
    assert out == "Growth is 20 [f, p.1]" and seen == [("calculate", {"expression": "growth(100,120)"})]
    last_contents = fm.calls[-1][1]
    assert last_contents[-1].parts[0].function_response.name == "calculate"      # tool result sent back
    assert fm.calls[1][2].automatic_function_calling.disable is True

    real_llm.embed_dense(["x", "y"], query=True)
    real_llm.embed_dense(["x"])
    assert fm.calls[-2][2].task_type == "RETRIEVAL_QUERY" and fm.calls[-1][2].task_type == "RETRIEVAL_DOCUMENT"
    assert fm.calls[-1][2].output_dimensionality == real_llm.settings.embed_dim


def test_tool_error_is_returned_to_model(real_llm, monkeypatch):
    tools = [{"type": "function", "function": {"name": "t", "description": "d",
              "parameters": {"type": "object", "properties": {}}}}]
    fm = FakeModels([_resp(calls=[NS(name="t", args=None)]), _resp("done")])
    monkeypatch.setattr(real_llm, "client", lambda: NS(models=fm))

    def boom(n, a):
        raise ValueError("bad sql")
    assert real_llm.chat_tools("s", "u", tools, boom) == "done"
    fr = fm.calls[-1][1][-1].parts[0].function_response
    assert "bad sql" in str(fr.response)
