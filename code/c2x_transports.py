"""C2X provider configurations, payload builders, transports, and decoders (2026-12-12). Not frozen.

Every configuration sends the original system and user messages of the gpt-4.1-mini request
byte for byte. Only the provider envelope differs:
  anthropic : system message -> top-level `system`; user message -> messages[0]. No sampling fields.
  openai    : Chat Completions, messages unchanged. No temperature (provider default sampling).
  gemini    : system message -> systemInstruction; user message -> contents[0]. Provider default sampling.
  ollama    : /api/chat, messages unchanged, temperature 0 and a fixed seed (local open-weight model).
Answer text excludes thinking/reasoning content: Anthropic text blocks only, Gemini parts not
marked thought, OpenAI message.content, Ollama message.content.
Usage is normalized to in/out tokens, where out includes billed thinking/reasoning tokens.
"""
from __future__ import annotations
import json
import os
import socket
import urllib.error
import urllib.request
from pathlib import Path

ENV = Path(__file__).resolve().parents[1] / ".env"  # optional; keys are read from the environment

CONFIGS = {
    "sonnet55_think": dict(provider="anthropic", model="claude-sonnet-5-5", thinking={"type": "adaptive"},
                           effort="high", max_out=16000, price=(2.00, 10.00), reasoning="on (adaptive, effort high = default)"),
    "sonnet55_off": dict(provider="anthropic", model="claude-sonnet-5-5", thinking={"type": "between_tools"},
                         effort="high", max_out=2048, price=(2.00, 10.00), reasoning="off (between_tools, no tools)"),
    "haiku55_off": dict(provider="anthropic", model="claude-haiku-5-5", thinking={"type": "disabled"},
                        effort="medium", max_out=2048, price=(0.10, 0.50), reasoning="off (disabled)"),
    "luna_none": dict(provider="openai", model="gpt-6-luna", reasoning_effort="none", max_out=2048,
                      price=(0.10, 0.50), reasoning="off (reasoning_effort none)"),
    "luna_medium": dict(provider="openai", model="gpt-6-luna", reasoning_effort="medium", max_out=16000,
                        price=(0.10, 0.50), reasoning="on (reasoning_effort medium = default)"),
    "sol62_medium": dict(provider="openai", model="gpt-6.2-sol", reasoning_effort="medium", max_out=16000,
                         price=(2.00, 10.00), reasoning="on (reasoning_effort medium; none is rejected by this model)"),
    "astra62_medium": dict(provider="openai", model="gpt-6.2-astra", reasoning_effort="medium", max_out=16000,
                           price=(8.00, 40.00), reasoning="on (reasoning_effort medium)"),
    "gemini38flash": dict(provider="gemini", model="gemini-3.8-flash", thinking_level="medium", max_out=16000,
                          price=(0.75, 3.75), reasoning="on (thinkingLevel medium = default)"),
    "qwen25_7b": dict(provider="ollama", model="qwen2.5:7b", max_out=2048, price=(0.0, 0.0),
                      reasoning="none (non-reasoning model), temperature 0, seed 0"),
}
UNBILLED_HTTP = {400, 401, 403, 404, 429, 529}
FATAL_HTTP = {400, 401, 403, 404}


class TransportError(Exception):
    def __init__(self, msg, http_status=None, raw=None):
        super().__init__(msg)
        self.http_status, self.raw = http_status, raw


def split_messages(req: dict):
    m = req["messages"]
    assert len(m) == 2 and m[0]["role"] == "system" and m[1]["role"] == "user"
    return m[0]["content"], m[1]["content"]


def payload(cfg_name: str, entry: dict) -> dict:
    c = CONFIGS[cfg_name]
    sys_txt, user_txt = split_messages(entry["request"])
    if c["provider"] == "anthropic":
        return {"model": c["model"], "max_tokens": c["max_out"], "system": sys_txt,
                "messages": [{"role": "user", "content": user_txt}],
                "thinking": c["thinking"], "output_config": {"effort": c["effort"]}}
    if c["provider"] == "openai":
        return {"model": c["model"], "messages": entry["request"]["messages"],
                "max_completion_tokens": c["max_out"], "reasoning_effort": c["reasoning_effort"]}
    if c["provider"] == "gemini":
        return {"systemInstruction": {"parts": [{"text": sys_txt}]},
                "contents": [{"role": "user", "parts": [{"text": user_txt}]}],
                "generationConfig": {"maxOutputTokens": c["max_out"],
                                     "thinkingConfig": {"thinkingLevel": c["thinking_level"]}}}
    if c["provider"] == "ollama":
        return {"model": c["model"], "messages": entry["request"]["messages"], "stream": False,
                "options": {"temperature": 0, "seed": 0, "num_predict": c["max_out"], "num_ctx": 4096}}
    raise ValueError(c["provider"])


def payload_bytes(p: dict) -> bytes:
    return json.dumps(p, sort_keys=True, ensure_ascii=False).encode()


# ---------- decoders: provider body text -> normalized result ----------

def _bad(raw, ex):
    return TransportError(f"unreadable 200 body: {type(ex).__name__}: {ex}", 200, raw[:4000])


def decode_anthropic(raw: str) -> dict:
    try:
        d = json.loads(raw)
        blocks = d["content"]
        text = "".join(b["text"] for b in blocks if b.get("type") == "text")
        u = d["usage"]
        usage = {"in": u["input_tokens"], "out": u["output_tokens"]}
        kinds = [b.get("type") for b in blocks]
    except Exception as ex:
        raise _bad(raw, ex) from None
    return dict(text=text, model=d.get("model"), finish_reason=d.get("stop_reason"), usage=usage,
                response_id=d.get("id"), block_types=kinds, raw=raw)


def decode_openai(raw: str) -> dict:
    try:
        d = json.loads(raw)
        ch = d["choices"][0]
        text = ch["message"].get("content") or ""
        u = d["usage"]
        usage = {"in": u["prompt_tokens"], "out": u["completion_tokens"],
                 "reasoning": (u.get("completion_tokens_details") or {}).get("reasoning_tokens")}
    except Exception as ex:
        raise _bad(raw, ex) from None
    return dict(text=text, model=d.get("model"), finish_reason=ch.get("finish_reason"), usage=usage,
                response_id=d.get("id"), system_fingerprint=d.get("system_fingerprint"), raw=raw)


def decode_gemini(raw: str) -> dict:
    try:
        d = json.loads(raw)
        cand = d["candidates"][0]
        parts = (cand.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        u = d["usageMetadata"]
        usage = {"in": u["promptTokenCount"], "out": u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0),
                 "reasoning": u.get("thoughtsTokenCount", 0)}
    except Exception as ex:
        raise _bad(raw, ex) from None
    return dict(text=text, model=d.get("modelVersion"), finish_reason=cand.get("finishReason"), usage=usage,
                response_id=d.get("responseId"), raw=raw)


def decode_ollama(raw: str) -> dict:
    try:
        d = json.loads(raw)
        text = d["message"]["content"]
        usage = {"in": d["prompt_eval_count"], "out": d["eval_count"]}
    except Exception as ex:
        raise _bad(raw, ex) from None
    return dict(text=text, model=d.get("model"), finish_reason=d.get("done_reason"), usage=usage,
                response_id=None, raw=raw)


DECODE = {"anthropic": decode_anthropic, "openai": decode_openai, "gemini": decode_gemini, "ollama": decode_ollama}


# ---------- live transports ----------

def _key(name):
    v = os.environ.get(name, "")
    if not v and ENV.exists():
        for line in ENV.read_text().splitlines():
            if line.strip().startswith(name + "="):
                v = line.split("=", 1)[1].strip()
    if not v:
        raise SystemExit(f"No {name} available")
    return v


def _post(url, body, headers, timeout):
    req = urllib.request.Request(url, data=body, method="POST", headers={**headers, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read().decode(errors="replace")
    except urllib.error.HTTPError as ex:
        detail = ""
        try:
            detail = ex.read().decode(errors="replace")[:600]
        except Exception:
            pass
        raise TransportError(f"HTTP {ex.code}: {detail}", ex.code) from None
    except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError, OSError) as ex:
        raise TransportError(f"{type(ex).__name__}: {ex}") from None


class AnthropicTransport:
    """Official SDK. Retries are owned by the run loop (max_retries=0). Raw body kept via with_raw_response."""

    def __init__(self):
        import anthropic
        self.anthropic = anthropic
        self.client = anthropic.Anthropic(api_key=_key("ANTHROPIC_API_KEY"), max_retries=0, timeout=600)

    def send(self, body: bytes) -> dict:
        a = self.anthropic
        p = json.loads(body)
        try:
            r = self.client.messages.with_raw_response.create(**p)
            raw = r.http_response.text
        except a.APIStatusError as ex:
            raise TransportError(f"HTTP {ex.status_code}: {str(ex)[:600]}", ex.status_code) from None
        except (a.APIConnectionError, a.APITimeoutError) as ex:
            raise TransportError(f"{type(ex).__name__}: {ex}") from None
        return decode_anthropic(raw)


class OpenAITransport:
    URL = "https://api.openai.com/v1/chat/completions"

    def __init__(self):
        self._k = _key("OPENAI_API_KEY")

    def send(self, body: bytes) -> dict:
        return decode_openai(_post(self.URL, body, {"Authorization": f"Bearer {self._k}"}, 600))


class GeminiTransport:
    def __init__(self, model):
        self._k = _key("GEMINI_API_KEY")
        self.url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def send(self, body: bytes) -> dict:
        return decode_gemini(_post(self.url, body, {"x-goog-api-key": self._k}, 600))


class OllamaTransport:
    URL = "http://localhost:11434/api/chat"

    def send(self, body: bytes) -> dict:
        return decode_ollama(_post(self.URL, body, {}, 900))


def live_transport(cfg_name: str):
    c = CONFIGS[cfg_name]
    return {"anthropic": AnthropicTransport, "openai": OpenAITransport,
            "gemini": lambda: GeminiTransport(c["model"]), "ollama": OllamaTransport}[c["provider"]]()
