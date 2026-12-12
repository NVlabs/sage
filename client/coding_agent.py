# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run Claude Code or Codex headless as the SAGE generation agent.

``generate.py ... --agent claude`` / ``--agent codex`` call :func:`run`. The CLI gets one MCP
server, ``sage`` (``server/mcp_stdio.py <layout script>``), and the rendered task prompt, and
uses its own sign-in, so no API key is needed for the agent. (The server's own LLM calls
still use the ``text`` / ``vision`` roles; set them to the ``claude_code`` or ``codex``
provider to run with no API key at all; see .agents/skills/sage-llm-providers.)

Each run is a fresh, non-interactive session that can only use the SAGE tools. The JSONL event
stream is saved to ``logs/<run>.jsonl``.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
from typing import List, Optional

from sage_agent import SERVER_DIR, encode_image_to_base64, get_image_mime_type

MCP_LAUNCHER = os.path.join(SERVER_DIR, "mcp_stdio.py")
SERVER_NAME = "sage"
TOOL_TIMEOUT_S = 3600  # placing objects + physics checks can take many minutes per tool call
STARTUP_TIMEOUT_S = 300  # the server imports heavy libraries before it answers

PREFACE = ("You are the SAGE scene-generation agent. Use only the tools of the `sage` MCP server; "
           "do not edit files or run shell commands. Work through the task below until the scene "
           "is complete, then reply with a short summary that includes the layout_id.\n\n")

# Environment variables the server process needs (Codex passes only the ones it is told to).
FORWARD_ENV_PREFIXES = ("SAGE_", "ISAAC")
FORWARD_ENV = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY",
               "VLLM_API_KEY", "LOCAL_API_KEY", "TRELLIS_SERVER_URL", "FLUX_SERVER_URL", "HF_TOKEN",
               "SLURM_JOB_ID", "PHYSICS_CRITIC_ENABLED", "SEMANTIC_CRITIC_ENABLED",
               "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH", "PYTHONPATH")

_LAYOUT_ID = re.compile(r'layout_id\\*"\s*:\s*\\*"([A-Za-z0-9_\-]+)')


def forwarded_env_names() -> List[str]:
    return sorted(k for k in os.environ if k in FORWARD_ENV or k.startswith(FORWARD_ENV_PREFIXES))


def claude_command(server_script: str, python: str, model: Optional[str], config_path: str) -> List[str]:
    """``claude -p`` with only the SAGE MCP server and no built-in tools."""
    with open(config_path, "w") as f:  # no secrets here: the server inherits claude's environment
        json.dump({"mcpServers": {SERVER_NAME: {"command": python, "args": [MCP_LAUNCHER, server_script]}}}, f)
    cmd = ["claude", "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
           "--mcp-config", config_path, "--strict-mcp-config", "--tools", "",
           "--allowedTools", f"mcp__{SERVER_NAME}", "--no-session-persistence"]
    return cmd + (["--model", model] if model else [])


def codex_command(server_script: str, python: str, model: Optional[str], images: List[str],
                  last_message_path: str) -> List[str]:
    """``codex exec`` with the SAGE MCP server added through ``-c`` overrides (TOML values)."""
    s = f"mcp_servers.{SERVER_NAME}"
    overrides = {
        f"{s}.command": json.dumps(python),
        f"{s}.args": json.dumps([MCP_LAUNCHER, server_script]),
        f"{s}.env_vars": json.dumps(forwarded_env_names()),  # names only: values never hit the command line
        f"{s}.startup_timeout_sec": str(STARTUP_TIMEOUT_S),
        f"{s}.tool_timeout_sec": str(TOOL_TIMEOUT_S),
        # exec mode cannot ask for approval: pre-approve the SAGE tools (this server only)
        f"{s}.default_tools_approval_mode": '"approve"',
    }
    cmd = ["codex", "exec"]
    for path in images:  # right after "exec": -i takes several values and would swallow a later "-"
        cmd += ["-i", path]
    for key, value in overrides.items():
        cmd += ["-c", f"{key}={value}"]
    cmd += ["--skip-git-repo-check", "-s", "read-only", "--json", "-o", last_message_path]
    return cmd + (["-m", model] if model else []) + ["-"]


def claude_input(instruction: str, images: List[str]) -> str:
    content = [{"type": "text", "text": PREFACE + instruction}]
    for path in images:
        content.append({"type": "image", "source": {"type": "base64", "media_type": get_image_mime_type(path),
                                                    "data": encode_image_to_base64(path)}})
    return json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n"


def run(agent: str, instruction: str, server_script: str, images: Optional[List[str]] = None,
        model: Optional[str] = None, server_python: Optional[str] = None, log_path: str = "run.jsonl") -> dict:
    """Run one generation with ``agent`` ("claude" or "codex"); returns layout_id and final message."""
    images = [os.path.abspath(p) for p in images or []]
    python = server_python or os.environ.get("SAGE_SERVER_PYTHON") or sys.executable
    env = dict(os.environ)
    env.setdefault("MCP_TOOL_TIMEOUT", str(TOOL_TIMEOUT_S * 1000))  # Claude Code, milliseconds
    env.setdefault("MCP_TIMEOUT", str(STARTUP_TIMEOUT_S * 1000))
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"sage_{agent}_") as tmp:
        if agent == "claude":
            cmd = claude_command(server_script, python, model, os.path.join(tmp, "mcp.json"))
            stdin = claude_input(instruction, images)
        elif agent == "codex":
            last = os.path.join(tmp, "last_message.txt")
            cmd = codex_command(server_script, python, model, images, last)
            stdin = PREFACE + instruction
        else:
            raise ValueError(f"unknown agent '{agent}' (claude or codex)")

        print(f"🤖 Running {agent} headless with the SAGE MCP server ({os.path.basename(server_script)})")
        layout_id, final, tool_calls = None, "", 0
        with open(log_path, "w") as log, subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, cwd=tmp) as proc:
            proc.stdin.write(stdin)
            proc.stdin.close()
            for line in proc.stdout:
                log.write(line)
                log.flush()
                for found in _LAYOUT_ID.findall(line):
                    layout_id = found
                tool_calls += _report(agent, line)
                if agent == "claude":
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if event.get("type") == "result":
                        final = event.get("result") or ""
                        if event.get("is_error"):
                            print(f"❌ {event.get('subtype')}: {final}")
        if agent == "codex" and os.path.exists(last):
            with open(last) as f:
                final = f.read()
    return {"returncode": proc.returncode, "layout_id": layout_id, "final_message": final,
            "tool_calls": tool_calls, "log": os.path.abspath(log_path)}


def _report(agent: str, line: str) -> int:
    """Print tool calls as they happen; return how many this event started."""
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        return 0
    if agent == "claude" and event.get("type") == "assistant":
        n = 0
        for block in event.get("message", {}).get("content", []):
            if block.get("type") == "tool_use":
                n += 1
                print(f"🔧 {block.get('name')}({json.dumps(block.get('input'))[:200]})")
            elif block.get("type") == "text" and block.get("text"):
                print(f"🤖 {block['text'][:500]}")
        return n
    if agent == "codex":
        item = event.get("item") or {}
        if event.get("type") == "item.started" and item.get("type") == "mcp_tool_call":
            print(f"🔧 {item.get('tool')}({json.dumps(item.get('arguments'))[:200]})")
            return 1
        if event.get("type") == "item.completed" and item.get("type") == "agent_message":
            print(f"🤖 {item.get('text', '')[:500]}")
    return 0
