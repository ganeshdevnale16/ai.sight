"""One interface over every AI connection the app can use.

Built-in connections
  * claude        — Anthropic Claude
  * azure_openai  — Azure OpenAI (classic deployment + api-version)
  * foundry       — Microsoft Foundry. One endpoint fronts OpenAI models and third-party models deployed in the
                    Foundry resource (Llama, DeepSeek, Mistral, Grok, Phi, Cohere …). Uses the OpenAI v1 route
                    (https://<resource>.openai.azure.com/openai/v1/ or .services.ai.azure.com/openai/v1/), or the
                    older model-inference route (.../models?api-version=...) when the endpoint ends in /models.
Third-party connections ("custom:<id>")
  * any OpenAI-compatible chat-completions API: OpenAI, Groq, Mistral, DeepSeek, Together, OpenRouter, xAI,
    Google Gemini (OpenAI endpoint), Fireworks, a local Ollama / vLLM / LM Studio server, …

Keys are read from the encrypted settings store (Settings tab) and fall back to environment variables.
They are never sent to the browser.
"""
from __future__ import annotations

import json
import os
import re
from urllib.parse import urlparse

from . import storage
from .config import (DEFAULT_AZURE_API_VERSION, DEFAULT_AZURE_DEPLOYMENT, DEFAULT_AZURE_ENDPOINT,
                     DEFAULT_CLAUDE_MODEL, DEFAULT_FOUNDRY_API_VERSION, DEFAULT_FOUNDRY_DEPLOYMENT,
                     DEFAULT_FOUNDRY_ENDPOINT)

BUILTIN = ("claude", "azure_openai", "foundry")
PROVIDERS = BUILTIN  # kept for older imports
CUSTOM_PREFIX = "custom:"
LABELS = {"claude": "Claude (Anthropic)", "azure_openai": "Azure OpenAI", "foundry": "Microsoft Foundry"}

# Shown in Settings when adding a third-party model. Base URLs only — the user supplies key + model name.
PRESETS = [
    {"name": "OpenAI", "base_url": "https://api.openai.com/v1", "model": "gpt-4.1"},
    {"name": "Google Gemini", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/", "model": "gemini-2.5-flash"},
    {"name": "Mistral", "base_url": "https://api.mistral.ai/v1", "model": "mistral-large-latest"},
    {"name": "DeepSeek", "base_url": "https://api.deepseek.com/v1", "model": "deepseek-chat"},
    {"name": "Groq", "base_url": "https://api.groq.com/openai/v1", "model": "llama-3.3-70b-versatile"},
    {"name": "Together AI", "base_url": "https://api.together.xyz/v1", "model": "meta-llama/Llama-3.3-70B-Instruct-Turbo"},
    {"name": "OpenRouter", "base_url": "https://openrouter.ai/api/v1", "model": "openai/gpt-4.1"},
    {"name": "xAI Grok", "base_url": "https://api.x.ai/v1", "model": "grok-3"},
    {"name": "Fireworks", "base_url": "https://api.fireworks.ai/inference/v1", "model": "accounts/fireworks/models/llama-v3p3-70b-instruct"},
    {"name": "Ollama (local)", "base_url": "http://localhost:11434/v1", "model": "llama3.1"},
]


class LLMError(RuntimeError):
    pass


# ------------------------------------------------------------------ configuration
def _settings():
    return storage.get_settings(include_secrets=True)


def _env_custom() -> list:
    """One third-party model can also come from environment variables (handy on Render)."""
    base, model = os.getenv("THIRD_PARTY_BASE_URL", ""), os.getenv("THIRD_PARTY_MODEL", "")
    if not (base and model):
        return []
    return [{"id": "env", "name": os.getenv("THIRD_PARTY_NAME", "Third-party model"), "base_url": base,
             "model": model, "from_env": True}]


def custom_models(s: dict | None = None) -> list:
    s = s if s is not None else _settings()
    saved = s.get("custom_models") if isinstance(s.get("custom_models"), list) else []
    ids = {m.get("id") for m in saved}
    return [m for m in saved if isinstance(m, dict) and m.get("id")] + [m for m in _env_custom() if m["id"] not in ids]


def _custom_key(cid: str, s: dict) -> str:
    if cid == "env" and not s.get(f"custom_key_{cid}"):
        return os.getenv("THIRD_PARTY_API_KEY", "")
    return s.get(f"custom_key_{cid}", "")


def _foundry_cfg(s: dict) -> dict:
    return {"endpoint": s.get("foundry_endpoint") or DEFAULT_FOUNDRY_ENDPOINT,
            "deployment": s.get("foundry_deployment") or DEFAULT_FOUNDRY_DEPLOYMENT,
            "api_style": s.get("foundry_api_style") or "auto",
            "api_version": s.get("foundry_api_version") or DEFAULT_FOUNDRY_API_VERSION,
            "api_key": s.get("foundry_api_key") or os.getenv("FOUNDRY_API_KEY", "")}


def connections() -> list:
    """Every connection the UI can offer, configured or not. No secrets."""
    s = _settings()
    claude_key = s.get("anthropic_api_key") or os.getenv("ANTHROPIC_API_KEY", "")
    az_key = s.get("azure_openai_api_key") or os.getenv("AZURE_OPENAI_API_KEY", "")
    az_ep = s.get("azure_openai_endpoint") or DEFAULT_AZURE_ENDPOINT
    f = _foundry_cfg(s)
    out = [
        {"id": "claude", "name": LABELS["claude"], "kind": "claude", "configured": bool(claude_key),
         "model": s.get("anthropic_model") or DEFAULT_CLAUDE_MODEL},
        {"id": "azure_openai", "name": LABELS["azure_openai"], "kind": "azure_openai", "configured": bool(az_key and az_ep),
         "model": s.get("azure_openai_deployment") or DEFAULT_AZURE_DEPLOYMENT},
        {"id": "foundry", "name": LABELS["foundry"], "kind": "foundry",
         "configured": bool(f["api_key"] and f["endpoint"] and f["deployment"]), "model": f["deployment"]},
    ]
    for m in custom_models(s):
        out.append({"id": CUSTOM_PREFIX + m["id"], "name": m.get("name") or m["id"], "kind": "custom",
                    "configured": bool(m.get("base_url") and m.get("model") and
                                       (_custom_key(m["id"], s) or _is_local(m.get("base_url", "")))),
                    "model": m.get("model", ""), "base_url": m.get("base_url", ""), "from_env": bool(m.get("from_env"))})
    return out


def _is_local(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in ("localhost", "127.0.0.1", "0.0.0.0", "host.docker.internal") or host.endswith(".local")


def provider_status() -> dict:
    return {c["id"]: c["configured"] for c in connections()}


def label(pid: str) -> str:
    return next((c["name"] for c in connections() if c["id"] == pid), pid)


def is_known(pid: str | None) -> bool:
    return bool(pid) and any(c["id"] == pid for c in connections())


def default_provider() -> str:
    s = storage.get_settings()
    st = provider_status()
    p = s.get("default_provider")
    if p and st.get(p):
        return p
    return next((k for k, v in st.items() if v), "claude")


def get_provider(name: str | None = None, draft: dict | None = None, quick: bool = False) -> "BaseProvider":
    """Build a client. `draft` (from Settings → Test connection) overrides saved values; an empty key keeps the saved one."""
    name = name or default_provider()
    s = _settings()
    d = {k: v for k, v in (draft or {}).items() if v not in (None, "")}
    for k in ("api_key", "endpoint", "base_url", "model", "deployment"):
        if isinstance(d.get(k), str):
            d[k] = d[k].strip()
    tk = {"timeout": 45, "max_retries": 0} if quick else {}
    if name == "claude":
        key = d.get("api_key") or s.get("anthropic_api_key") or os.getenv("ANTHROPIC_API_KEY", "")
        if not key:
            raise LLMError("Claude is not set up. Add the Anthropic API key in Settings.")
        return ClaudeProvider(key, d.get("model") or s.get("anthropic_model") or DEFAULT_CLAUDE_MODEL, **tk)
    if name == "azure_openai":
        key = d.get("api_key") or s.get("azure_openai_api_key") or os.getenv("AZURE_OPENAI_API_KEY", "")
        ep = d.get("endpoint") or s.get("azure_openai_endpoint") or DEFAULT_AZURE_ENDPOINT
        if not (key and ep):
            raise LLMError("Azure OpenAI is not set up. Add the endpoint and API key in Settings.")
        return AzureProvider(key, ep, d.get("deployment") or s.get("azure_openai_deployment") or DEFAULT_AZURE_DEPLOYMENT,
                             d.get("api_version") or s.get("azure_openai_api_version") or DEFAULT_AZURE_API_VERSION, **tk)
    if name == "foundry":
        f = {**_foundry_cfg(s), **d}
        if not (f["api_key"] and f["endpoint"] and f["deployment"]):
            raise LLMError("Microsoft Foundry is not set up. Add the endpoint, model deployment name and key in Settings.")
        return FoundryProvider(f["api_key"], f["endpoint"], f["deployment"], f["api_style"], f["api_version"], **tk)
    if name.startswith(CUSTOM_PREFIX):
        cid = name[len(CUSTOM_PREFIX):]
        m = next((x for x in custom_models(s) if x["id"] == cid), None)
        if m is None and not d:
            raise LLMError(f"The model connection '{cid}' no longer exists. Pick another one in Settings.")
        m = {**(m or {}), **d}
        key = d.get("api_key") or _custom_key(cid, s)
        if not (m.get("base_url") and m.get("model")):
            raise LLMError(f"{m.get('name') or cid} needs a base URL and a model name.")
        if not key and not _is_local(m["base_url"]):
            raise LLMError(f"{m.get('name') or cid} needs an API key. Add it in Settings.")
        return OpenAICompatProvider(name, m.get("name") or cid, m["base_url"], key or "not-needed", m["model"],
                                    m.get("headers") if isinstance(m.get("headers"), dict) else None, **tk)
    raise LLMError(f"Unknown AI connection '{name}'")


def foundry_base_url(endpoint: str, style: str = "auto") -> tuple[str, str]:
    """Accepts any Foundry / Azure endpoint the portal shows and returns (base_url, style).

    https://res.openai.azure.com/                      -> https://res.openai.azure.com/openai/v1/          (v1)
    https://res.services.ai.azure.com/api/projects/p   -> https://res.services.ai.azure.com/openai/v1/     (v1)
    https://res.services.ai.azure.com/models           -> https://res.services.ai.azure.com/models         (inference)
    https://res.cognitiveservices.azure.com/           -> https://res.cognitiveservices.azure.com/openai/v1/
    """
    ep = (endpoint or "").strip()
    if not re.match(r"^https?://", ep):
        ep = "https://" + ep
    u = urlparse(ep)
    host = f"{u.scheme}://{u.netloc}"
    path = u.path.rstrip("/")
    if style == "inference" or (style == "auto" and path.endswith("/models")):
        return host + "/models", "inference"
    return host + "/openai/v1/", "v1"


def parse_json(text: str):
    t = strip_reasoning(text or "").strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    try:
        return json.loads(t)
    except ValueError:
        i, j = t.find("{"), t.rfind("}")
        if i >= 0 and j > i:
            try:
                return json.loads(t[i:j + 1])
            except ValueError:
                pass
    raise LLMError("The model did not return valid JSON.")


def strip_reasoning(text: str) -> str:
    """Reasoning models (DeepSeek-R1, QwQ, …) may prepend <think>…</think>."""
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


# ------------------------------------------------------------------ base
class BaseProvider:
    name = "base"
    label = "AI"
    model = ""

    def complete(self, system: str, parts: list, max_tokens: int = 4000, json_mode: bool = False) -> str:
        raise NotImplementedError

    def complete_json(self, system: str, parts: list, max_tokens: int = 8000):
        text = self.complete(system, parts, max_tokens=max_tokens, json_mode=True)
        try:
            return parse_json(text)
        except LLMError:
            retry = parts + [{"type": "text", "text": "Your previous reply was not valid JSON. "
                              "Reply again with ONLY the JSON object, no prose, no code fences."}]
            return parse_json(self.complete(system, retry, max_tokens=max_tokens, json_mode=True))

    def tool_loop(self, system, history, question, tools, executor, max_rounds=8):
        return self.text_tool_loop(system, history, question, tools, executor, max_rounds)

    def text_tool_loop(self, system, history, question, tools, executor, max_rounds=8):
        """Tool use for models without native function calling: the model replies with JSON actions."""
        spec = [{"name": t["name"], "description": t["description"], "parameters": t["parameters"]} for t in tools]
        sys2 = (system + "\n\nTOOLS (call them to get data):\n" + json.dumps(spec)
                + "\n\nReply with exactly ONE JSON object and nothing else:\n"
                  '- to call a tool: {"tool": "<name>", "args": {...}}\n'
                  '- when you have the final answer: {"answer": "<markdown answer for the user>"}\n'
                  "Call tools before answering; never invent figures.")
        convo = "".join(f"\n{m['role'].upper()}: {m['content']}" for m in history[-8:] if isinstance(m.get("content"), str))
        convo += f"\nUSER: {question}\n"
        trace = []
        for _ in range(max_rounds):
            text = self.complete(sys2, [{"type": "text", "text": convo}], max_tokens=3000)
            try:
                obj = parse_json(text)
            except LLMError:
                return strip_reasoning(text), trace
            if isinstance(obj, dict) and obj.get("tool"):
                args = obj.get("args") if isinstance(obj.get("args"), dict) else {}
                out = executor(str(obj["tool"]), args)
                trace.append({"tool": obj["tool"], "args": args, "result": out})
                convo += (f"\nASSISTANT: {json.dumps(obj)}\nTOOL RESULT ({obj['tool']}): "
                          f"{json.dumps(out, default=str)[:12000]}\n")
                continue
            if isinstance(obj, dict) and "answer" in obj:
                return str(obj["answer"]), trace
            return strip_reasoning(text), trace
        return "I ran out of analysis steps before finishing. Try a narrower question.", trace

    def ping(self) -> str:
        return self.complete("You are a connectivity check.", [{"type": "text", "text": "Reply with the word OK."}],
                             max_tokens=400)  # reasoning models spend tokens before answering


# ------------------------------------------------------------------ Claude
class ClaudeProvider(BaseProvider):
    name = "claude"
    label = LABELS["claude"]

    def __init__(self, key, model, timeout=600, max_retries=3):
        try:
            import anthropic
        except ImportError as e:
            raise LLMError("The 'anthropic' package is not installed.") from e
        self.client = anthropic.Anthropic(api_key=key, timeout=timeout, max_retries=max_retries)
        self.base_url = "https://api.anthropic.com/v1/messages"
        self.model = model

    @staticmethod
    def _parts(parts):
        out = []
        for p in parts:
            if p["type"] == "text":
                out.append({"type": "text", "text": p["text"]})
            elif p["type"] == "image":
                out.append({"type": "image", "source": {"type": "base64", "media_type": p["media_type"],
                                                         "data": p["data"]}})
        return out

    def _call(self, **kw):
        try:
            return self.client.messages.create(model=self.model, **kw)
        except Exception as e:  # surface a readable message
            raise LLMError(f"Claude request failed: {e}") from e

    def complete(self, system, parts, max_tokens=4000, json_mode=False):
        if json_mode:
            system = system + "\nRespond with a single valid JSON object only."
        resp = self._call(max_tokens=max_tokens, system=system,
                          messages=[{"role": "user", "content": self._parts(parts)}])
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")

    def tool_loop(self, system, history, question, tools, executor, max_rounds=8):
        tdefs = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in tools]
        msgs = [{"role": m["role"], "content": m["content"]} for m in history] + [{"role": "user", "content": question}]
        trace = []
        for _ in range(max_rounds):
            resp = self._call(max_tokens=4000, system=system, tools=tdefs, messages=msgs)
            blocks, calls = [], []
            for b in resp.content:
                if b.type == "text":
                    blocks.append({"type": "text", "text": b.text})
                elif b.type == "tool_use":
                    blocks.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
                    calls.append(b)
            msgs.append({"role": "assistant", "content": blocks})
            if resp.stop_reason != "tool_use" or not calls:
                return "".join(b["text"] for b in blocks if b["type"] == "text"), trace
            results = []
            for c in calls:
                out = executor(c.name, c.input or {})
                trace.append({"tool": c.name, "args": c.input, "result": out})
                results.append({"type": "tool_result", "tool_use_id": c.id,
                                "content": json.dumps(out, default=str)[:30000]})
            msgs.append({"role": "user", "content": results})
        return "I ran out of analysis steps before finishing. Try a narrower question.", trace


# ------------------------------------------------------------------ OpenAI-style chat completions
_NO_TOOLS = re.compile(r"(tool|function).{0,40}(not supported|unsupported|not enabled|does not support|invalid)|"
                       r"(does not support|doesn't support|not support).{0,40}(tool|function)", re.I | re.S)


class ChatCompletionsProvider(BaseProvider):
    """Shared code for Azure OpenAI, Microsoft Foundry and any OpenAI-compatible API."""
    vendor = "OpenAI-compatible"

    def __init__(self):
        self.client = None
        self._drop: set = set()  # parameters this model rejected once (remembered for this client)

    @staticmethod
    def _parts(parts):
        if all(p["type"] == "text" for p in parts):
            return "\n\n".join(p["text"] for p in parts)  # plain string: accepted by every compatible server
        out = []
        for p in parts:
            if p["type"] == "text":
                out.append({"type": "text", "text": p["text"]})
            elif p["type"] == "image":
                out.append({"type": "image_url", "image_url": {"url": f"data:{p['media_type']};base64,{p['data']}"}})
        return out

    def _call(self, max_tokens, **kw):
        """Create a completion, adapting once per rejected parameter (max_tokens name, temperature,
        response_format) — reasoning and third-party models differ on these."""
        kw = {k: v for k, v in kw.items() if k not in self._drop}
        tok_key = "max_completion_tokens" if "max_tokens" in self._drop else "max_tokens"
        last = None
        for _ in range(4):
            try:
                return self.client.chat.completions.create(model=self.model, **{tok_key: max_tokens}, **kw)
            except Exception as e:  # noqa
                last, msg = e, str(e)
                if "max_tokens" in msg and "max_completion_tokens" in msg and tok_key == "max_tokens":
                    self._drop.add("max_tokens")
                    tok_key = "max_completion_tokens"
                    continue
                fixed = False
                for p in ("temperature", "response_format"):
                    if p in kw and p in msg:
                        kw.pop(p)
                        self._drop.add(p)
                        fixed = True
                if fixed:
                    continue
                raise LLMError(f"{self.label} request failed: {e}") from e
        raise LLMError(f"{self.label} request failed: {last}")

    def complete(self, system, parts, max_tokens=4000, json_mode=False):
        kw = {"response_format": {"type": "json_object"}} if json_mode else {}
        if json_mode:
            system = system + "\nRespond with a single valid JSON object only."
        resp = self._call(max_tokens, messages=[{"role": "system", "content": system},
                                                {"role": "user", "content": self._parts(parts)}],
                          temperature=0.2, **kw)
        return strip_reasoning(resp.choices[0].message.content or "")

    def tool_loop(self, system, history, question, tools, executor, max_rounds=8):
        if "tools" in self._drop:
            return self.text_tool_loop(system, history, question, tools, executor, max_rounds)
        tdefs = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                   "parameters": t["parameters"]}} for t in tools]
        msgs = [{"role": "system", "content": system}] + \
               [{"role": m["role"], "content": m["content"]} for m in history] + \
               [{"role": "user", "content": question}]
        trace = []
        for rnd in range(max_rounds):
            try:
                resp = self._call(4000, messages=msgs, tools=tdefs, temperature=0.1)
            except LLMError as e:
                if rnd == 0 and _NO_TOOLS.search(str(e)):
                    self._drop.add("tools")  # this model has no function calling: use the JSON protocol instead
                    return self.text_tool_loop(system, history, question, tools, executor, max_rounds)
                raise
            m = resp.choices[0].message
            if not m.tool_calls:
                return strip_reasoning(m.content or ""), trace
            msgs.append({"role": "assistant", "content": m.content or "",
                         "tool_calls": [{"id": tc.id, "type": "function",
                                         "function": {"name": tc.function.name,
                                                      "arguments": tc.function.arguments}} for tc in m.tool_calls]})
            for tc in m.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except ValueError:
                    args = {}
                out = executor(tc.function.name, args)
                trace.append({"tool": tc.function.name, "args": args, "result": out})
                msgs.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(out, default=str)[:30000]})
        return "I ran out of analysis steps before finishing. Try a narrower question.", trace


def _omit():
    """Header value that makes the OpenAI client drop the header (used to send only the api-key header)."""
    try:
        from openai._types import Omit
        return Omit()
    except Exception:  # very old client: fall back to an empty value
        return ""


def _openai():
    try:
        import openai
    except ImportError as e:
        raise LLMError("The 'openai' package is not installed.") from e
    return openai


class AzureProvider(ChatCompletionsProvider):
    name = "azure_openai"
    label = LABELS["azure_openai"]

    def __init__(self, key, endpoint, deployment, api_version, timeout=600, max_retries=3):
        super().__init__()
        endpoint = endpoint.strip()
        if not re.match(r"^https?://", endpoint):
            endpoint = "https://" + endpoint
        u = urlparse(endpoint)
        endpoint = f"{u.scheme}://{u.netloc}/"  # the client adds /openai/deployments/... itself
        self.client = _openai().AzureOpenAI(api_key=key, azure_endpoint=endpoint, api_version=api_version,
                                            timeout=timeout, max_retries=max_retries)
        self.model = deployment
        self.base_url = f"{endpoint}openai/deployments/{deployment}/chat/completions?api-version={api_version}"


FOUNDRY_STYLES = ("v1", "v1-key", "deployments", "inference")


class FoundryProvider(ChatCompletionsProvider):
    """style: v1          = /openai/v1/ with the key as a Bearer token (+ api-key header)
              v1-key      = /openai/v1/ with only the api-key header
              deployments = classic /openai/deployments/<name>/chat/completions?api-version=…
              inference   = /models/chat/completions?api-version=… (older Foundry model-inference API)
       auto picks from the endpoint; Test connection tries all and remembers the one that works."""
    name = "foundry"
    label = LABELS["foundry"]

    def __init__(self, key, endpoint, deployment, api_style="auto", api_version=DEFAULT_FOUNDRY_API_VERSION,
                 timeout=600, max_retries=3):
        super().__init__()
        oa = _openai()
        host_base, auto_style = foundry_base_url(endpoint, "auto")
        style = api_style if api_style in FOUNDRY_STYLES else auto_style
        host = re.sub(r"/(openai/v1/?|models)$", "", host_base.rstrip("/"))
        common = {"timeout": timeout, "max_retries": max_retries}
        if style == "deployments":
            ver = api_version if (api_version or "").startswith("20") and "2024-05-01" not in api_version else "2024-10-21"
            self.client = oa.AzureOpenAI(api_key=key, azure_endpoint=host, api_version=ver, **common)
            self.base_url = f"{host}/openai/deployments/{deployment}/chat/completions?api-version={ver}"
        elif style == "inference":
            ver = api_version or "2024-05-01-preview"
            self.client = oa.OpenAI(base_url=host + "/models", api_key=key, default_headers={"api-key": key},
                                    default_query={"api-version": ver}, **common)
            self.base_url = f"{host}/models/chat/completions?api-version={ver}"
        else:
            headers = {"api-key": key}
            if style == "v1-key":
                headers["Authorization"] = _omit()
            self.client = oa.OpenAI(base_url=host + "/openai/v1/", api_key=key, default_headers=headers, **common)
            self.base_url = host + "/openai/v1/chat/completions"
        self.model = deployment
        self.style = style


class OpenAICompatProvider(ChatCompletionsProvider):
    def __init__(self, pid, label, base_url, key, model, headers=None, timeout=600, max_retries=2):
        super().__init__()
        self.name, self.label, self.model = pid, label, model
        base = base_url.strip().rstrip("/")
        base = re.sub(r"/chat/completions$", "", base)  # people often paste the full URL
        self.client = _openai().OpenAI(base_url=base + "/", api_key=key,
                                       default_headers=headers or None, timeout=timeout, max_retries=max_retries)
        self.base_url = base + "/chat/completions"


# ------------------------------------------------------------------ connection test with plain-language diagnosis
def explain_error(err: Exception, p=None) -> str:
    """Turn an SDK / HTTP error into what the user should change."""
    raw = str(getattr(err, "__cause__", None) or err)
    status = getattr(getattr(err, "__cause__", None), "status_code", None) or getattr(err, "status_code", None)
    low = raw.lower()
    where = f" ({p.base_url})" if p is not None and getattr(p, "base_url", None) else ""
    if "not installed" in low:
        return raw
    if status in (401, 403) or "unauthorized" in low or "access denied" in low or "invalid api key" in low \
            or "incorrect api key" in low or "permissiondenied" in low:
        return ("The key was rejected" + where + ". Copy the key again (for Azure/Foundry: Keys and Endpoint of the "
                "SAME resource as the endpoint) and make sure it has no spaces. Detail: " + raw[:300])
    if status == 404 or "deploymentnotfound" in low or "not found" in low or "resource not found" in low:
        return ("Nothing answered at this address" + where + ". Use the exact DEPLOYMENT name from the portal "
                "(Deployments list — not the model's family name), and check the endpoint. Detail: " + raw[:300])
    if status == 429 or "rate limit" in low or "quota" in low:
        return "The service is reachable but out of quota / rate-limited right now. Detail: " + raw[:300]
    if "connection" in low or "name or service not known" in low or "getaddrinfo" in low or "timed out" in low \
            or "timeout" in low or "ssl" in low:
        return ("Could not reach the server" + where + ". Check the endpoint spelling (https://…), that the resource "
                "allows public network access, and for a local model that the server is running. Detail: " + raw[:300])
    if status == 400:
        return "The service answered but refused the request" + where + ". Detail: " + raw[:400]
    return raw[:500]


def test_connection(name: str, draft: dict | None = None) -> dict:
    """Ping a connection quickly. For Foundry on 'auto', try every route and report the one that works."""
    import time
    if name == "foundry":
        s = _settings()
        d = {k: v for k, v in (draft or {}).items() if v not in (None, "")}
        style = d.get("api_style") or s.get("foundry_api_style") or "auto"
        if style == "auto":
            _, guess = foundry_base_url(d.get("endpoint") or s.get("foundry_endpoint") or DEFAULT_FOUNDRY_ENDPOINT)
            order = ["inference", "v1", "v1-key", "deployments"] if guess == "inference" else \
                    ["v1", "v1-key", "deployments", "inference"]
            tried = []
            for st in order:
                p = None
                try:
                    p = get_provider("foundry", {**d, "api_style": st}, quick=True)
                    t0 = time.time()
                    out = p.ping()
                    return {"ok": True, "reply": out.strip()[:40], "seconds": round(time.time() - t0, 2),
                            "model": p.model, "base_url": p.base_url, "api_style": st, "tried": tried}
                except Exception as e:  # noqa
                    msg = explain_error(e, p)
                    tried.append({"api_style": st, "url": getattr(p, "base_url", None), "error": msg})
                    if "not installed" in msg or "is not set up" in msg:
                        break
            raise LLMError("No Foundry route worked. " + " | ".join(
                f"[{t['api_style']}] {t['error']}" for t in tried))
    p = None
    try:
        p = get_provider(name, draft, quick=True)
        t0 = time.time()
        out = p.ping()
    except LLMError as e:
        raise LLMError(explain_error(e, p)) from e
    except Exception as e:  # noqa
        raise LLMError(explain_error(e, p)) from e
    return {"ok": True, "reply": out.strip()[:40], "seconds": round(time.time() - t0, 2), "model": p.model,
            "base_url": getattr(p, "base_url", None)}
