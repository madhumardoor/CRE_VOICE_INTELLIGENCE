"""The LLM 'conversation brain': given a system prompt and the dialogue so far, return a
structured turn (reply + what was understood). The SDK is isolated here so the rest of the
system, and the tests, never depend on a network call."""
from abc import ABC, abstractmethod

from app.intelligence.conversation_prompt import RESPOND_TOOL, json_contract


class ConversationBrain(ABC):
    name = "base"

    @abstractmethod
    def respond(self, system: str, messages: list[dict]) -> dict:
        """Return the arguments of the `respond` tool. May raise; the orchestrator then falls back."""


class AnthropicBrain(ConversationBrain):
    name = "anthropic"

    def __init__(self, api_key: str, model: str, timeout: float = 20.0, max_tokens: int = 700,
                 temperature: float | None = 0.4):
        import anthropic  # imported lazily so the offline rules engine works without the package

        self._client = anthropic.Anthropic(api_key=api_key, timeout=timeout, max_retries=1)
        self.model, self.max_tokens, self.temperature = model, max_tokens, temperature

    def respond(self, system: str, messages: list[dict]) -> dict:
        kwargs = dict(model=self.model, max_tokens=self.max_tokens, system=system, messages=messages,
                      tools=[RESPOND_TOOL], tool_choice={"type": "tool", "name": "respond"})
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        resp = self._client.messages.create(**kwargs)
        for block in resp.content:
            if getattr(block, "type", "") == "tool_use" and getattr(block, "name", "") == "respond":
                return dict(block.input)
        raise ValueError("model returned no respond tool call")


class OpenAIBrain(ConversationBrain):
    """GPT, or any OpenAI-compatible host (Groq, Together, OpenRouter, a local vLLM...) via Chat Completions.

    Structured output uses a forced function call. Some compatible hosts reject a forced `tool_choice` (HTTP 400)
    or ignore `tools` and answer in plain text; the brain then switches, once, to JSON mode and stays there.
    Real failures (401, timeouts, 5xx) are NOT swallowed: they propagate so the rules fallback answers the turn."""
    name = "openai"

    def __init__(self, api_key: str, model: str, timeout: float = 20.0, max_tokens: int = 700,
                 temperature: float | None = 0.4, base_url: str = "", reasoning_effort: str = ""):
        from openai import OpenAI  # lazy import: the rules engine works without the package

        self._client = OpenAI(api_key=api_key, base_url=base_url or None, timeout=timeout, max_retries=1)
        self.model, self.max_tokens, self.temperature = model, max_tokens, temperature
        # Reasoning models (gpt-oss, o-series) think before answering; "low" keeps a phone reply fast. Empty = not sent.
        self.reasoning_effort = reasoning_effort.strip().lower()
        if self.reasoning_effort:
            self.max_tokens = max(self.max_tokens, 1500)  # thinking tokens count against the limit
        self._json_mode = False  # becomes True once the host proves it cannot do forced tool calls

    def _create(self, **kwargs):
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.reasoning_effort:
            kwargs["extra_body"] = {"reasoning_effort": self.reasoning_effort}
        try:
            return self._client.chat.completions.create(model=self.model, max_completion_tokens=self.max_tokens, **kwargs)
        except Exception as exc:
            if self.reasoning_effort and getattr(exc, "status_code", None) in (400, 422) and "reasoning" in str(exc).lower():
                self.reasoning_effort = ""  # this model does not take the option: drop it, once, and retry
                kwargs.pop("extra_body", None)
                return self._client.chat.completions.create(model=self.model, max_completion_tokens=self.max_tokens, **kwargs)
            raise

    def _respond_json_mode(self, system: str, messages: list[dict]) -> dict:
        resp = self._create(messages=[{"role": "system", "content": system + json_contract()}, *messages],
                            response_format={"type": "json_object"})
        return parse_json_object(resp.choices[0].message.content or "")

    def respond(self, system: str, messages: list[dict]) -> dict:
        import json

        if self._json_mode:
            return self._respond_json_mode(system, messages)
        tool = {"type": "function", "function": {
            "name": RESPOND_TOOL["name"], "description": RESPOND_TOOL["description"],
            "parameters": RESPOND_TOOL["input_schema"]}}
        try:
            resp = self._create(messages=[{"role": "system", "content": system}, *messages], tools=[tool],
                                tool_choice={"type": "function", "function": {"name": "respond"}})
        except Exception as exc:
            if getattr(exc, "status_code", None) in (400, 422):  # host does not support forced tool calls
                self._json_mode = True
                return self._respond_json_mode(system, messages)
            raise
        message = resp.choices[0].message
        for call in message.tool_calls or []:
            if call.function.name == "respond":
                return json.loads(call.function.arguments)
        if (getattr(message, "content", None) or "").strip():  # host ignored `tools` and answered in text: use JSON mode from now on
            self._json_mode = True
            return parse_json_object(message.content)
        raise ValueError("model returned no respond tool call")


class FallbackBrain(ConversationBrain):
    """Primary model with a backup, e.g. local Ollama first and Groq when Ollama is slow or down.

    A failure of the primary (timeout, connection, error) is answered by the backup in the same turn. After a
    failure the primary is skipped for `cooldown` seconds so callers are not made to wait on it every turn.
    If the backup fails too, the error propagates and the rules engine answers, as without a backup."""

    def __init__(self, primary: ConversationBrain, backup: ConversationBrain, cooldown: float = 60.0):
        self.primary, self.backup, self.cooldown = primary, backup, cooldown
        self._skip_primary_until = 0.0
        self.last_used = primary.name  # which brain answered the latest turn

    @property
    def name(self) -> str:
        return self.primary.name

    @property
    def model(self) -> str:
        return self.primary.model

    @property
    def timeout(self):
        return getattr(self.primary, "timeout", None)

    @timeout.setter
    def timeout(self, value) -> None:  # the speed test lifts the cut-off on both so it measures real time
        for b in (self.primary, self.backup):
            b.timeout = value

    def __getattr__(self, item):  # warm_up / prime and any other extras belong to the primary
        if item in ("primary", "backup"):
            raise AttributeError(item)
        return getattr(self.primary, item)

    def respond(self, system: str, messages: list[dict]) -> dict:
        import logging
        import time

        log = logging.getLogger(__name__)
        if time.monotonic() >= self._skip_primary_until:
            try:
                out = self.primary.respond(system, messages)
                self.last_used = self.primary.name
                return out
            except Exception as exc:  # noqa: BLE001  timeout, connection, auth, malformed output...
                self._skip_primary_until = time.monotonic() + self.cooldown
                log.warning("primary model %s failed (%s: %s); using backup %s for %.0fs",
                            self.primary.name, type(exc).__name__, exc, self.backup.name, self.cooldown)
        out = self.backup.respond(system, messages)
        self.last_used = self.backup.name
        return out


def parse_json_object(text: str) -> dict:
    """Local models sometimes wrap JSON in prose or code fences; take the first balanced object."""
    import json
    text = (text or "").strip()
    try:
        out = json.loads(text)
        if isinstance(out, dict):
            return out
    except ValueError:
        pass
    start = text.find("{")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)) if start >= 0 else []:
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                out = json.loads(text[start:i + 1])
                if isinstance(out, dict):
                    return out
                break
    raise ValueError("model output contained no JSON object")


class OllamaBrain(ConversationBrain):
    """A local model through Ollama's native /api/chat (free, offline). Uses structured JSON output and
    an explicit context window, because Ollama's default window is smaller than our prompt."""
    name = "ollama"

    def __init__(self, base_url: str, model: str, timeout: float = 90.0, num_ctx: int = 8192,
                 temperature: float | None = 0.4):
        self.url = base_url.rstrip("/") + "/api/chat"
        self.model, self.timeout, self.num_ctx, self.temperature = model, timeout, num_ctx, temperature
        self._schema_ok = True  # older Ollama versions reject a JSON-schema `format`; we then use plain "json"

    def _post(self, payload: dict) -> dict:
        import httpx

        r = httpx.post(self.url, json=payload, timeout=self.timeout)
        if r.status_code >= 400:
            raise httpx.HTTPStatusError(f"{r.status_code}: {r.text[:200]}", request=r.request, response=r)
        return r.json()

    PREFERRED = ("qwen2.5", "llama3.1", "llama3.2", "llama3.3", "gemma", "mistral", "phi")

    def installed_models(self) -> list[str]:
        """Names of the models Ollama actually has (empty if it cannot be reached)."""
        import httpx

        try:
            r = httpx.get(self.url.rsplit("/api", 1)[0] + "/api/tags", timeout=5)
            return [m.get("name", "") for m in r.json().get("models", []) if m.get("name")]
        except Exception:
            return []

    def _use_installed_model(self) -> bool:
        """Configured model is missing: switch to one that IS installed instead of failing every turn."""
        import logging

        have = self.installed_models()
        if not have:
            return False
        pick = next((m for p in self.PREFERRED for m in have if m.startswith(p)), have[0])
        logging.getLogger(__name__).warning("Model '%s' is not installed; using installed model '%s'", self.model, pick)
        self.model = pick
        return True

    def warm_up(self) -> tuple[bool, str]:
        """Load the model into memory now (the first real turn is otherwise very slow) and report problems early."""
        import httpx

        wanted = self.model
        for attempt in (1, 2):
            try:
                r = httpx.post(self.url, json={"model": self.model, "messages": [], "keep_alive": "30m",
                                                  "options": {"num_ctx": self.num_ctx}}, timeout=300)  # same ctx as real turns: no reload
            except httpx.ConnectError:
                return False, "Cannot reach Ollama at " + self.url.rsplit("/api", 1)[0] + ". Start the Ollama app (or `ollama serve`)."
            except httpx.HTTPError as exc:
                return False, f"Ollama did not respond ({type(exc).__name__})."
            if r.status_code == 404:
                if attempt == 1 and self._use_installed_model():
                    continue  # retry once with the installed model
                return False, f"Model '{wanted}' is not installed. Run: ollama pull {wanted}"
            ok = r.status_code < 400
            msg = "ready" if ok else f"Ollama error {r.status_code}: {r.text[:150]}"
            if ok and attempt == 2:
                msg = f"'{wanted}' was not installed, so using '{self.model}' instead"
            return ok, msg
        return False, "model unavailable"

    def prime(self, system: str, messages: list[dict]) -> None:
        """One 1-token request with the real prompt so Ollama caches it. Never raises."""
        import httpx

        try:
            httpx.post(self.url, json={"model": self.model, "stream": False, "keep_alive": "30m",
                                       "options": {"num_ctx": self.num_ctx, "num_predict": 1},
                                       "messages": [{"role": "system", "content": system + json_contract()}, *messages]},
                       timeout=300)
        except Exception:
            pass

    def respond(self, system: str, messages: list[dict]) -> dict:
        import httpx

        options = {"num_ctx": self.num_ctx, "num_predict": 300}  # replies are short: cap runaway output
        if self.temperature is not None:
            options["temperature"] = self.temperature
        payload = {"model": self.model, "stream": False, "options": options, "keep_alive": "30m",
                   "messages": [{"role": "system", "content": system + json_contract()}, *messages],
                   "format": RESPOND_TOOL["input_schema"] if self._schema_ok else "json"}
        try:
            data = self._post(payload)
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            if self._schema_ok and code == 400:
                self._schema_ok, payload["format"] = False, "json"
                data = self._post(payload)
            elif code == 404 and self._use_installed_model():
                payload["model"] = self.model
                data = self._post(payload)
            else:
                raise
        return parse_json_object((data.get("message") or {}).get("content", ""))