"""All LLM / embedding / vision calls live here (Gemini via the google-genai SDK).
Everything else in the app imports only these functions, so this is the only provider-specific file."""
import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Callable
from google import genai
from google.genai import types
from .config import settings

# NOTE: temperature/top_p/top_k are deprecated for the Gemini 3.x models, so we do not send them.


@lru_cache(maxsize=1)
def client() -> genai.Client:
    return genai.Client(api_key=settings.gemini_api_key or None)


def _retry(fn, attempts: int = 4):
    """Gemini free/low tiers return 429/503 under load: back off and retry."""
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:
            code = getattr(e, "code", None)
            if i == attempts - 1 or code not in (429, 500, 503, 504):
                raise
            time.sleep(2 ** i)


def _generate(model: str, contents, **cfg) -> types.GenerateContentResponse:
    return _retry(lambda: client().models.generate_content(
        model=model, contents=contents, config=types.GenerateContentConfig(**cfg)))


def chat(system: str, user: str, temperature: float = 0.3) -> str:
    r = _generate(settings.llm_model, user, system_instruction=system)
    return (r.text or "").strip()


def chat_json(system: str, user: str) -> dict:
    r = _generate(settings.llm_model, user, system_instruction=system + "\nReturn ONLY valid JSON.",
                  response_mime_type="application/json")
    return json.loads(r.text or "{}")


def embed_dense(texts: list[str], query: bool = False) -> list[list[float]]:
    """query=True for search queries, False for documents: Gemini embeds them differently."""
    task = "RETRIEVAL_QUERY" if query else "RETRIEVAL_DOCUMENT"
    out: list[list[float]] = []
    for i in range(0, len(texts), 50):
        batch = texts[i:i + 50]
        r = _retry(lambda: client().models.embed_content(
            model=settings.embed_model, contents=batch,
            config=types.EmbedContentConfig(task_type=task, output_dimensionality=settings.embed_dim)))
        out.extend(list(e.values) for e in r.embeddings)
    return out


def _image_part(path: str) -> types.Part:
    mime = "image/png" if path.lower().endswith(".png") else "image/jpeg"
    return types.Part.from_bytes(data=Path(path).read_bytes(), mime_type=mime)


def vision_text(prompt: str, image_path: str) -> str:
    r = _generate(settings.vision_model, [_image_part(image_path), prompt])
    return (r.text or "").strip()


def vision_json(prompt: str, image_path: str) -> dict:
    r = _generate(settings.vision_model, [_image_part(image_path), prompt + "\nReturn ONLY valid JSON."],
                  response_mime_type="application/json")
    return json.loads(r.text or "{}")


def _to_gemini_tools(tools: list[dict]) -> list[types.Tool]:
    """Our tool list is written in the common {'type':'function','function':{...}} shape; convert it."""
    decls = [types.FunctionDeclaration(name=t["function"]["name"], description=t["function"]["description"],
                                       parameters_json_schema=t["function"]["parameters"]) for t in tools]
    return [types.Tool(function_declarations=decls)]


def chat_tools(system: str, user: str, tools: list[dict],
               run_tool: Callable[[str, dict], dict], max_steps: int = 6) -> str:
    """Manual function-calling loop: the model may call sql_query / calculate / inspect_figure first."""
    cfg = dict(system_instruction=system, tools=_to_gemini_tools(tools),
               automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
    contents: list = [types.Content(role="user", parts=[types.Part.from_text(text=user)])]
    for _ in range(max_steps):
        r = _generate(settings.llm_model, contents, **cfg)
        calls = r.function_calls or []
        if not calls:
            return (r.text or "").strip()
        contents.append(r.candidates[0].content)      # keep as-is (Gemini 3 needs its thought signatures back)
        parts = []
        for fc in calls:
            try:
                result = run_tool(fc.name, dict(fc.args or {}))
            except Exception as e:                    # let the model see the error and fix its call
                result = {"error": str(e)}
            parts.append(types.Part.from_function_response(
                name=fc.name, response={"result": json.loads(json.dumps(result, default=str))}))
        contents.append(types.Content(role="user", parts=parts))
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text="Give your final answer now.")]))
    r = _generate(settings.llm_model, contents, system_instruction=system)
    return (r.text or "").strip()
