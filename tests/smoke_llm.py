# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Smoke test for the configured LLM roles (real API calls, a few cents at most).

    python tests/smoke_llm.py                 # roles: text vision agent
    SAGE_MODEL_AGENT=openai:gpt-5.1 python tests/smoke_llm.py agent

Checks per role: a plain request, and for ``agent`` a full tool round trip
(tool call -> tool result -> final answer), which exercises history replay.
"""
import base64
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sage_llm import chat, complete, get_role  # noqa: E402


def red_square_png() -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (220, 20, 20)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def check_complete(role):
    r = complete(role, [{"role": "user", "content": "Reply with exactly: OK"}], max_tokens=200)
    assert "OK" in r.text, r.text
    print(f"[{role}] {get_role(role).label}: complete -> {r.text.strip()!r} ({r.usage})")


def check_vision(role):
    msg = [{"role": "user", "content": [
        {"type": "text", "text": "What is the dominant color of this image? One word."},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": red_square_png()}}]}]
    r = complete(role, msg, max_tokens=200)
    assert "red" in r.text.lower(), r.text
    print(f"[{role}] image -> {r.text.strip()!r}")


def check_agent(role):
    tools = [{"name": "get_room_size", "description": "Return the floor size of a room in meters.",
              "input_schema": {"type": "object", "properties": {"room": {"type": "string"}}, "required": ["room"]}}]
    history = [{"role": "user", "content": "Use the tool to get the size of the 'kitchen', then tell me its area in m^2."}]
    turn = chat(role, history, tools, max_tokens=4000)
    assert turn.tool_calls and turn.tool_calls[0].name == "get_room_size", turn
    history.append(turn.message)
    for call in turn.tool_calls:
        history.append({"role": "tool", "tool_call_id": call.id, "content": '{"width": 4, "length": 5}'})
    final = chat(role, history, tools, max_tokens=4000)
    assert not final.tool_calls and "20" in final.text, final.text
    print(f"[{role}] {get_role(role).label}: tool round trip -> {final.text.strip()[:80]!r}")


if __name__ == "__main__":
    roles = sys.argv[1:] or ["text", "vision", "agent"]
    for role in roles:
        check_complete(role)
        if role == "vision":
            check_vision(role)
        if role == "agent":
            check_agent(role)
    print("smoke test passed")
