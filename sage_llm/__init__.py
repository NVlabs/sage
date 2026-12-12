# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One LLM interface for SAGE: Claude (Anthropic SDK) or any OpenAI-compatible endpoint
(OpenAI, Gemini, OpenRouter, vLLM, Ollama, ...).

Two entry points:

``complete(role, messages, max_tokens, ...)``
    A single request. ``messages`` use the Claude content format (text and base64
    ``image`` blocks), which is what the SAGE server builds. Returns a ``Completion``
    whose ``.content[0].text`` holds the answer, like the old Claude responses.

``chat(role, history, tools, max_tokens)``
    One turn of a tool-using agent. ``history`` is a list of OpenAI chat-format
    messages (``user`` / ``assistant`` with ``tool_calls`` / ``tool``); append the
    returned ``AssistantTurn.message`` and one ``tool`` message per tool call.

Which model a role uses is configured in ``configs/models.json`` (see ``config.py``).
"""
import base64
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .config import RoleConfig, get_role, load_config

__all__ = ["complete", "chat", "Completion", "AssistantTurn", "ToolCall", "LLMError",
           "LLMRefusal", "get_role", "load_config", "claude_to_openai_messages"]


class LLMError(RuntimeError):
    """Any provider error (after the SDK's own retries)."""


class LLMRefusal(LLMError):
    """The model declined the request (Claude ``stop_reason == "refusal"``)."""


@dataclass
class TextItem:
    text: str
    type: str = "text"


@dataclass
class Completion:
    text: str
    model: str
    role: str
    stop_reason: Optional[str] = None
    usage: Dict[str, int] = field(default_factory=dict)

    @property
    def content(self) -> List[TextItem]:  # compatibility with code written for Claude responses
        return [TextItem(self.text)]


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: Optional[dict]  # None if the arguments could not be used (see ``error``)
    error: Optional[str] = None


@dataclass
class AssistantTurn:
    text: str
    tool_calls: List[ToolCall]
    message: dict  # append to the history as-is
    reasoning: Optional[str] = None
    stop_reason: Optional[str] = None
    usage: Dict[str, int] = field(default_factory=dict)


# ---------------------------------------------------------------- format helpers

def claude_to_openai_messages(messages: List[dict]) -> List[dict]:
    """Claude content blocks -> OpenAI chat content parts (text, image_url, video_url)."""
    out = []
    for m in messages:
        content = m["content"]
        if isinstance(content, list):
            parts = []
            for c in content:
                if c["type"] == "text":
                    parts.append({"type": "text", "text": c["text"]})
                elif c["type"] in ("image", "video"):
                    src = c["source"]
                    url = src["url"] if src["type"] == "url" else f"data:{src['media_type']};base64,{src['data']}"
                    key = "image_url" if c["type"] == "image" else "video_url"
                    parts.append({"type": key, key: {"url": url}})
            content = parts
        out.append({"role": m["role"], "content": content})
    return out


def _openai_content_to_claude(content):
    if not isinstance(content, list):
        return content if content else ""
    blocks = []
    for c in content:
        if c.get("type") == "text":
            blocks.append({"type": "text", "text": c["text"]})
        elif c.get("type") == "image_url":
            url = c["image_url"]["url"]
            m = re.match(r"data:([^;]+);base64,(.*)", url, re.S)
            if m:
                blocks.append({"type": "image", "source": {"type": "base64", "media_type": m.group(1),
                                                           "data": m.group(2)}})
            else:
                blocks.append({"type": "image", "source": {"type": "url", "url": url}})
    return blocks


def _history_to_claude(history: List[dict]):
    """OpenAI chat history -> (system, Claude messages). Assistant turns produced by
    Claude carry their original content blocks (thinking included) and are replayed unchanged."""
    system, messages = None, []
    for m in history:
        role = m["role"]
        if role == "system":
            system = m["content"] if system is None else f"{system}\n\n{m['content']}"
        elif role == "user":
            messages.append({"role": "user", "content": _openai_content_to_claude(m.get("content_for_api", m["content"]))})
        elif role == "assistant":
            if m.get("_claude_content") is not None:
                messages.append({"role": "assistant", "content": m["_claude_content"]})
                continue
            blocks = [{"type": "text", "text": m["content"]}] if m.get("content") else []
            for tc in m.get("tool_calls") or []:
                try:
                    args = json.loads(tc["function"]["arguments"] or "{}")
                except json.JSONDecodeError:
                    args = {}
                blocks.append({"type": "tool_use", "id": tc["id"], "name": tc["function"]["name"], "input": args})
            messages.append({"role": "assistant", "content": blocks or [{"type": "text", "text": "(no output)"}]})
        elif role == "tool":
            result = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": str(m["content"])}
            if m.get("error"):
                result["is_error"] = True
            prev = messages[-1] if messages else None
            if prev and prev["role"] == "user" and isinstance(prev["content"], list) and prev["content"] \
                    and prev["content"][0].get("type") == "tool_result":
                prev["content"].append(result)
            else:
                messages.append({"role": "user", "content": [result]})
    return system, messages


_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}


def _validate(args, schema) -> Optional[str]:
    """Minimal JSON-schema check for tool inputs (required keys and top-level types)."""
    if not isinstance(args, dict):
        return "arguments must be a JSON object"
    for key in schema.get("required", []):
        if key not in args:
            return f"missing required argument '{key}'"
    for key, value in args.items():
        expected = (schema.get("properties", {}).get(key) or {}).get("type")
        types = expected if isinstance(expected, list) else [expected]
        py = tuple(t for name in types if name in _TYPES for t in
                   (_TYPES[name] if isinstance(_TYPES[name], tuple) else (_TYPES[name],)))
        if py and value is not None and (not isinstance(value, py)
                                         or (isinstance(value, bool) and "boolean" not in types)):
            return f"argument '{key}' should be {expected}"
    return None


# ---------------------------------------------------------------- clients

_clients: Dict[tuple, Any] = {}


def _client(rc: RoleConfig):
    p = rc.provider
    key = (p.name, p.type, p.base_url, p.api_key_env)
    if key not in _clients:
        if p.type == "anthropic":
            import anthropic

            kwargs = {"max_retries": 4}
            if p.api_key():
                kwargs["api_key"] = p.api_key()  # otherwise the SDK resolves credentials itself
            if p.base_url:
                kwargs["base_url"] = p.base_url
            if p.extra_headers:
                kwargs["default_headers"] = p.extra_headers
            _clients[key] = anthropic.Anthropic(**kwargs)
        else:
            import openai

            api_key = p.api_key()
            if not api_key:
                raise LLMError(f"Set {p.api_key_env} to use provider '{p.name}'.")
            _clients[key] = openai.OpenAI(api_key=api_key, base_url=p.base_url, max_retries=4,
                                          default_headers=p.extra_headers or None)
    return _clients[key]


# Models whose refusals the Claude API can re-run server-side (fallbacks: "default").
# Claude Haiku 5.5 has no server-side fallback; its refusals raise LLMRefusal.
_FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-2",
                    "claude-fable-5-1", "claude-fable-5"}


def _fallbacks(rc: RoleConfig):
    if rc.fallbacks is not None:  # explicit config: "default", a list, or false to turn off
        return rc.fallbacks or None
    if rc.provider.base_url is None and rc.model in _FALLBACK_MODELS:  # first-party API only
        return "default"
    return None


def _claude_request(rc: RoleConfig, max_tokens: int, messages, system=None, tools=None,
                    cache: bool = False) -> Any:
    import anthropic

    params = {"model": rc.model, "max_tokens": max(max_tokens, rc.min_max_tokens), "messages": messages}
    if cache:  # automatic caching of the growing conversation (agent loops)
        params["cache_control"] = {"type": "ephemeral"}
    if system:
        params["system"] = system
    if rc.effort:
        params["output_config"] = {"effort": rc.effort}
    if tools:
        params["tools"] = tools
    params.update(rc.extra_body)
    client = _client(rc)
    try:
        fallbacks = _fallbacks(rc)
        if fallbacks:
            stream = client.beta.messages.stream(betas=["server-side-fallback-2026-07-01"],
                                                 fallbacks=fallbacks, **params)
        else:
            stream = client.messages.stream(**params)
        with stream as s:
            msg = s.get_final_message()
    except anthropic.APIError as e:
        raise LLMError(f"{rc.label}: {type(e).__name__}: {e}") from e
    if msg.stop_reason == "refusal":
        category = getattr(getattr(msg, "stop_details", None), "category", None)
        raise LLMRefusal(f"{rc.label} declined the request (category: {category})")
    return msg


def _usage_claude(msg) -> Dict[str, int]:
    u = msg.usage
    return {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
            "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", None) or 0,
            "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", None) or 0}


def _usage_openai(resp) -> Dict[str, int]:
    u = getattr(resp, "usage", None)
    if not u:
        return {}
    return {"input_tokens": u.prompt_tokens or 0, "output_tokens": u.completion_tokens or 0}


def _openai_params(rc: RoleConfig, max_tokens: int, temperature: Optional[float]) -> dict:
    params = {"model": rc.model, rc.provider.max_tokens_param: max(max_tokens, rc.min_max_tokens)}
    temp = rc.temperature if rc.temperature is not None else temperature
    if rc.send_temperature and temp is not None:
        params["temperature"] = temp
    if rc.extra_body:
        params["extra_body"] = rc.extra_body
    return params


def _openai_create(rc: RoleConfig, **params):
    import openai

    try:
        return _client(rc).chat.completions.create(**params)
    except openai.APIError as e:
        raise LLMError(f"{rc.label}: {type(e).__name__}: {e}") from e


# ---------------------------------------------------------------- public API

def complete(role: str, messages: List[dict], max_tokens: int = 8000, temperature: Optional[float] = None,
             system: Optional[str] = None) -> Completion:
    """Single request. ``messages`` in Claude content format."""
    rc = get_role(role)
    if rc.provider.type in ("claude_cli", "codex_cli"):
        from . import cli

        text, usage = getattr(cli, rc.provider.type)(rc, messages, system)
        return Completion(text, rc.model, rc.role, "end_turn", usage)
    if rc.provider.type == "anthropic":
        msg = _claude_request(rc, max_tokens, messages, system=system)
        text = "".join(b.text for b in msg.content if b.type == "text")
        if not text and msg.stop_reason == "max_tokens":
            raise LLMError(f"{rc.label}: max_tokens={max_tokens} was used up before any answer "
                           "(thinking counts toward it); raise min_max_tokens or lower effort for this role.")
        return Completion(text, msg.model, rc.role, msg.stop_reason, _usage_claude(msg))
    oa_messages = claude_to_openai_messages(messages)
    if system:
        oa_messages.insert(0, {"role": "system", "content": system})
    resp = _openai_create(rc, messages=oa_messages, **_openai_params(rc, max_tokens, temperature))
    choice = resp.choices[0]
    return Completion(choice.message.content or "", resp.model, rc.role, choice.finish_reason, _usage_openai(resp))


def _parse_qwen_tags(content: str) -> List[ToolCall]:
    calls = []
    for i, m in enumerate(re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>", content or "", re.S)):
        try:
            data = json.loads(m.group(1))
            calls.append(ToolCall(f"call_{int(time.time() * 1000)}_{i}", data.get("name", ""),
                                  data.get("arguments", {})))
        except json.JSONDecodeError as e:
            calls.append(ToolCall(f"call_{int(time.time() * 1000)}_{i}", "", None, f"invalid tool call JSON: {e}"))
    return calls


def chat(role: str, history: List[dict], tools: List[dict], max_tokens: int = 32000,
         temperature: Optional[float] = None) -> AssistantTurn:
    """One agent turn. ``tools``: [{"name", "description", "input_schema"}] (MCP tool format)."""
    rc = get_role(role)
    if rc.provider.type in ("claude_cli", "codex_cli"):
        raise LLMError(f"{rc.label}: CLI providers serve one-shot roles (text, vision, judge). To use "
                       "Claude Code or Codex as the generation agent, run it on the SAGE MCP server "
                       "(client/generate.py --agent claude|codex, or see .agents/skills/sage-generate).")
    schemas = {t["name"]: t.get("input_schema") or {} for t in tools}

    if rc.provider.type == "anthropic":
        system, messages = _history_to_claude(history)
        claude_tools = [{"name": t["name"], "description": t.get("description", ""),
                         "input_schema": t.get("input_schema") or {"type": "object", "properties": {}}}
                        for t in tools]
        if rc.provider.base_url is None:  # proxies/gateways may reject the field (claude-api docs)
            for t in claude_tools:
                t["eager_input_streaming"] = True
        if claude_tools:  # tools never change within a run: cache them explicitly
            claude_tools[-1]["cache_control"] = {"type": "ephemeral"}
        for attempt in range(3):
            try:
                msg = _claude_request(rc, max_tokens, messages, system=system, tools=claude_tools or None,
                                      cache=True)
                break
            except ValueError:  # tool input JSON the SDK could not parse at all: re-issue the turn
                if attempt == 2:
                    raise LLMError(f"{rc.label}: tool input could not be parsed after 3 attempts")
        text = "".join(b.text for b in msg.content if b.type == "text")
        truncated = msg.stop_reason == "max_tokens"
        calls = []
        for b in msg.content:
            if b.type != "tool_use":
                continue
            err = ("tool input was cut off by max_tokens; call the tool again" if truncated
                   else _validate(b.input, schemas.get(b.name, {})))
            if err:
                err = f"{err}; received input: {json.dumps(b.input)[:2000]}"
            calls.append(ToolCall(b.id, b.name, None if err else dict(b.input), err))
        blocks = [b.model_dump(mode="json", exclude_none=True) for b in msg.content]
        message = {"role": "assistant", "content": text, "_claude_content": blocks}
        if calls:
            message["tool_calls"] = [{"id": c.id, "type": "function", "function": {
                "name": c.name, "arguments": json.dumps(c.arguments if c.arguments is not None else {})}}
                for c in calls]
        return AssistantTurn(text, calls, message, None, msg.stop_reason, _usage_claude(msg))

    # OpenAI-compatible
    keep = ("role", "content", "tool_calls", "tool_call_id", "name")
    messages = []
    for m in history:
        mm = {k: v for k, v in m.items() if k in keep}
        if "content_for_api" in m:
            mm["content"] = m["content_for_api"]
        messages.append(mm)
    params = _openai_params(rc, max_tokens, temperature)
    if tools:
        params["tools"] = [{"type": "function", "function": {
            "name": t["name"], "description": t.get("description", ""),
            "parameters": t.get("input_schema") or {"type": "object", "properties": {}}}} for t in tools]
        params["tool_choice"] = "none" if rc.tool_call_format == "qwen_tags" else "auto"
    resp = _openai_create(rc, messages=messages, **params)
    choice = resp.choices[0]
    m = choice.message
    reasoning = getattr(m, "reasoning", None) or getattr(m, "reasoning_content", None)
    if rc.tool_call_format == "qwen_tags":
        calls = _parse_qwen_tags(m.content)
    else:
        calls = []
        for tc in m.tool_calls or []:
            try:
                args, err = json.loads(tc.function.arguments or "{}"), None
            except json.JSONDecodeError as e:
                args, err = None, f"invalid JSON arguments: {e}"
            err = err or _validate(args, schemas.get(tc.function.name, {}))
            calls.append(ToolCall(tc.id, tc.function.name, None if err else args, err))
    message = {"role": "assistant", "content": m.content or ""}
    if calls:
        message["tool_calls"] = [{"id": c.id, "type": "function", "function": {
            "name": c.name, "arguments": json.dumps(c.arguments if c.arguments is not None else {})}}
            for c in calls]
    if reasoning:
        message["reasoning"] = reasoning
    return AssistantTurn(m.content or "", calls, message, reasoning, choice.finish_reason, _usage_openai(resp))


def image_block(path: str) -> dict:
    """Claude-format base64 image block for a file."""
    import mimetypes

    media_type = mimetypes.guess_type(path)[0] or "image/png"
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}}
