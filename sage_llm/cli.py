# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Providers that run a coding-agent CLI headless instead of calling an API.

``claude_cli`` runs ``claude -p`` (Claude Code) and ``codex_cli`` runs ``codex exec``. Each uses
the CLI's own sign-in (a Claude or ChatGPT subscription), so the server's ``text`` / ``vision``
roles work without an API key. One-shot requests only (``complete``); the generation agent
itself is the CLI session when you use Claude Code / Codex as the agent.

Each call starts a fresh, isolated session: no tools, no MCP servers, no user settings, nothing
saved. Expect a few seconds of start-up per call on top of the model time.
"""
import base64
import json
import os
import subprocess
import tempfile
from typing import List, Optional, Tuple

_MEDIA_EXT = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp", "image/gif": ".gif"}


def _blocks(content) -> List[dict]:
    """Message content (string, Claude blocks or OpenAI parts) -> Claude text/image blocks."""
    from . import _openai_content_to_claude

    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    out = []
    for b in _openai_content_to_claude(content) if any(c.get("type") == "image_url" for c in content) else content:
        if b.get("type") == "text" and b.get("text"):
            out.append({"type": "text", "text": b["text"]})
        elif b.get("type") == "image":
            if b.get("source", {}).get("type") != "base64":
                raise ValueError("CLI providers need base64 images, not image URLs")
            out.append({"type": "image", "source": b["source"]})
    return out


def _single_turn(messages: List[dict]) -> List[dict]:
    """Fold a conversation into one user turn (the CLIs take one prompt per call)."""
    if len(messages) == 1 and messages[0]["role"] == "user":
        return _blocks(messages[0]["content"])
    blocks = []
    for m in messages:
        blocks.append({"type": "text", "text": f"[{m['role']}]"})
        blocks.extend(_blocks(m["content"]))
    return blocks


def _run(cmd: List[str], stdin: str, timeout: float, cwd: str, label: str) -> str:
    from . import LLMError

    try:
        proc = subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=timeout, cwd=cwd)
    except FileNotFoundError as e:
        raise LLMError(f"{label}: '{cmd[0]}' not found; install it or set the provider's 'command'") from e
    except subprocess.TimeoutExpired as e:
        raise LLMError(f"{label}: no answer within {timeout:.0f} s") from e
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-5:]
        raise LLMError(f"{label}: exit code {proc.returncode}: " + " | ".join(tail))
    return proc.stdout


def claude_cli(rc, messages: List[dict], system: Optional[str]) -> Tuple[str, dict]:
    """``claude -p`` with the request as one stream-json user message (images included)."""
    from . import LLMError, LLMRefusal

    cmd = [rc.provider.command or "claude", "-p", "--input-format", "stream-json",
           "--output-format", "stream-json", "--verbose", "--tools", "", "--strict-mcp-config",
           "--setting-sources", "", "--no-session-persistence"]
    if rc.model and rc.model != "default":
        cmd += ["--model", rc.model]
    if rc.effort:
        cmd += ["--effort", rc.effort]
    if system:
        cmd += ["--system-prompt", system]
    line = json.dumps({"type": "user", "message": {"role": "user", "content": _single_turn(messages)}})
    with tempfile.TemporaryDirectory(prefix="sage_claude_") as cwd:
        out = _run(cmd, line + "\n", rc.provider.timeout, cwd, rc.label)
    result = None
    for raw in out.splitlines():
        try:
            event = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "result":
            result = event
    if result is None:
        raise LLMError(f"{rc.label}: no result event in claude output")
    if result.get("is_error") or result.get("subtype") != "success":
        raise LLMError(f"{rc.label}: {result.get('subtype')}: {result.get('result')}")
    if result.get("stop_reason") == "refusal":
        raise LLMRefusal(f"{rc.label} declined the request")
    usage = result.get("usage") or {}
    return result.get("result") or "", {"input_tokens": usage.get("input_tokens", 0),
                                        "output_tokens": usage.get("output_tokens", 0)}


def codex_cli(rc, messages: List[dict], system: Optional[str]) -> Tuple[str, dict]:
    """``codex exec`` in a read-only sandbox; images are passed as files with ``-i``."""
    blocks = _single_turn(messages)
    with tempfile.TemporaryDirectory(prefix="sage_codex_") as cwd:
        cmd = [rc.provider.command or "codex", "exec", "--ignore-user-config", "--skip-git-repo-check",
               "--ephemeral", "--ignore-rules", "-s", "read-only", "-o", os.path.join(cwd, "answer.txt")]
        if rc.model and rc.model != "default":
            cmd += ["-m", rc.model]
        if rc.effort:
            cmd += ["-c", f'model_reasoning_effort="{rc.effort}"']
        texts, images, n = [], [], 0
        for b in blocks:
            if b["type"] == "text":
                texts.append(b["text"])
            else:
                n += 1
                path = os.path.join(cwd, f"image_{n}{_MEDIA_EXT.get(b['source']['media_type'], '.png')}")
                with open(path, "wb") as f:
                    f.write(base64.b64decode(b["source"]["data"]))
                images += ["-i", path]
                texts.append(f"[image {n} attached]")
        prompt = "\n\n".join(([system] if system else []) + texts +
                             ["Answer directly from the text and attached images; do not run commands."])
        # images right after "exec": -i takes several values and would swallow a later "-"
        _run(cmd[:2] + images + cmd[2:] + ["-"], prompt, rc.provider.timeout, cwd, rc.label)
        with open(os.path.join(cwd, "answer.txt")) as f:
            return f.read(), {}
