# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run a SAGE MCP server over stdio with a clean protocol channel.

    python server/mcp_stdio.py [layout_wo_robot.py | layout.py | layout_wo_robot_multiroom.py |
                                layout_wo_robot_scene_aug.py]

Over stdio, stdout *is* the MCP channel, but the server code and the libraries it uses print
progress to stdout. This launcher keeps the real stdout for MCP messages only and sends
everything else (Python prints and C-level writes) to stderr. Use it from any MCP client:
Claude Code (.mcp.json), Codex (.codex/config.toml) or client/sage_agent.py.

It can be started from any directory. It runs the server from ``server/``, which the server's
relative paths need.
"""
import importlib.util
import io
import os
import sys

SERVER_DIR = os.path.dirname(os.path.abspath(__file__))
SERVERS = ("layout_wo_robot.py", "layout.py", "layout_wo_robot_multiroom.py", "layout_wo_robot_scene_aug.py")


def main():
    script = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("SAGE_MCP_SERVER", "layout_wo_robot.py")
    if os.path.basename(script) not in SERVERS:
        sys.exit(f"unknown SAGE MCP server '{script}'; choose one of {SERVERS}")

    # Keep the real stdout for MCP; point fd 1 and sys.stdout at stderr for everything else.
    mcp_out = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    os.chdir(SERVER_DIR)
    sys.path.insert(0, SERVER_DIR)
    name = os.path.splitext(os.path.basename(script))[0]
    spec = importlib.util.spec_from_file_location(name, os.path.join(SERVER_DIR, os.path.basename(script)))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)  # defines the tools on module.mcp; its __main__ block does not run

    import anyio
    from mcp.server.stdio import stdio_server

    server = module.mcp._mcp_server

    async def serve():
        stdout = anyio.wrap_file(io.TextIOWrapper(mcp_out, encoding="utf-8", write_through=True))
        async with stdio_server(stdout=stdout) as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())

    anyio.run(serve)


if __name__ == "__main__":
    main()
