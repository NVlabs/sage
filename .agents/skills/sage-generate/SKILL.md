---
name: sage-generate
description: Generate SAGE scenes with a coding agent (Claude Code or Codex) as the generation agent, interactively through the project's `sage` MCP server or headless with `client/generate.py --agent claude|codex`, including several scenes in parallel with sub-agents. Use it when asked to generate rooms, robot-task scenes, multi-room layouts or scene augmentations, or to set up generation without an API key.
---

# Generate SAGE scenes with Claude Code or Codex

SAGE's generation agent is any MCP client that can call the tools of the SAGE
server (`server/layout*.py`, started through `server/mcp_stdio.py`) and follow a
task prompt from `client/prompts/`. You have three ways to run it:

| Way | Agent | Command |
|---|---|---|
| A. Interactive | this Claude Code / Codex session | the `sage` server from `.mcp.json` / `.codex/config.toml` |
| B. Headless | a fresh `claude -p` / `codex exec` process | `python client/generate.py <mode> ... --agent claude` (or `codex`) |
| C. API | `sage_llm` role `agent` (configs/models.json) | `python client/generate.py <mode> ...` |

B and C run each scene in its own server process, so they are the ones to use for
batches and parallel runs.

## Before generating (all ways)

1. **Isaac Sim with the MCP extension is running:** `client/scripts/start_isaac_sim.sh`
   (set `ISAACSIM_PATH`). TRELLIS is reachable at `TRELLIS_SERVER_URL`.
2. **The server's own model calls are configured.** The `text` and `vision` roles
   of `configs/models.json` run inside the tools. Pick one:
   - an API key in `.env` (see `.agents/skills/sage-llm-providers`), or
   - **no API key:** the CLI's own sign-in, through the `claude_code` or `codex` provider:
     ```bash
     export SAGE_MODEL_TEXT=claude_code:sonnet SAGE_MODEL_VISION=claude_code:sonnet
     # or: SAGE_MODEL_TEXT=codex:default SAGE_MODEL_VISION=codex:default
     ```
     Each call starts a short `claude -p` / `codex exec` session (a few seconds of
     overhead), and a room takes hundreds of calls, so it counts against the
     subscription's usage limits.
3. **The `python` that starts the server is the SAGE server environment.** Set
   `SAGE_SERVER_PYTHON=/path/to/env/bin/python` (used by `.mcp.json` and
   `generate.py`), or activate the environment before starting `codex`.

## Modes

| Mode | Server script (`SAGE_MCP_SERVER`) | Prompt |
|---|---|---|
| `room` | `layout_wo_robot.py` (default) | `client/prompts/room_desc.md` |
| `robot-task` | `layout.py` | `client/prompts/robot_task.md` |
| `prompt-file` (multi-room) | `layout_wo_robot_multiroom.py` | a file in `client/prompts/multi_room/` |
| `scene-aug` | `layout_wo_robot_scene_aug.py` | `client/prompts/scene_aug.md` (needs a base layout) |

## A. Interactive: this session is the agent

1. The project's `sage` server must be loaded.
   - **Claude Code:** `.mcp.json`. Approve the server when asked, or check with
     `/mcp`. For a mode other than `room`, start Claude Code with
     `SAGE_MCP_SERVER=layout.py claude` (or the script for that mode).
   - **Codex:** `.codex/config.toml`, read only when the project is trusted. To
     switch mode, change the second `args` entry to the script.
2. Get the exact task prompt. Do not paraphrase it. It contains the required steps
   and checks:
   ```bash
   python client/generate.py room --room_desc "A cozy reading nook." --print_prompt
   ```
   For `scene-aug` this also writes the `scene_aug_info.json` the tools need.
3. Follow the prompt step by step with the `sage` tools only (`mcp__sage__*` in
   Claude Code). Do not edit repository files or call the server's Python code
   directly; the tools own the layout state.
4. Tool calls such as placing objects can take many minutes, because they include
   physics checks. Wait for them. `.mcp.json` users who hit a timeout should set
   `MCP_TOOL_TIMEOUT=3600000` (ms) before starting `claude`.
5. Finish by reporting the `layout_id`. The scene is in
   `server/results/<layout_id>/` (`<layout_id>.json` plus meshes).

**One scene at a time per session.** The server keeps the current layout in a
module global, and sub-agents share their parent's MCP server. Never let two
sub-agents drive the session's `sage` server at the same time.

## B. Headless: one process per scene

```bash
cd client
python generate.py room --room_desc "A medium-sized kitchen." --agent claude --agent_model sonnet
python generate.py robot-task --room_type bedroom --robot_type "mobile franka" \
    --task_description "pick up the water bottle from the nightstand and place it on the desk" --agent codex
```

The command:
- starts the CLI non-interactively with only the `sage` server;
- gives it the rendered prompt (and `--input_images`, if any);
- prints its tool calls;
- writes the event stream to `client/logs/<run>.jsonl` and a record (layout id,
  final message) to `client/runs/<run>.json`.

Details:
- Claude Code gets no built-in tools. Codex runs in a read-only sandbox, with the
  SAGE tools pre-approved.
- Without `--agent_model`, the CLI's default model is used. If your Codex default
  is not available to your account, pass `--agent_model`.

## Several scenes in parallel (sub-agents)

Give each sub-agent **one scene**. The sub-agent runs it as a separate headless
process (way B or C) and checks the result:

1. Each run starts its own server, so the server state never collides.
2. Each run in flight needs **its own Isaac Sim instance**. Set a distinct
   `SAGE_ISAAC_PORT` for the run, and start its Isaac Sim with the same value:
   ```bash
   SAGE_ISAAC_PORT=9101 client/scripts/start_isaac_sim.sh &   # one per parallel slot
   SAGE_ISAAC_PORT=9101 python client/generate.py room --room_desc "..." --agent claude
   ```
   With only one Isaac Sim, run the scenes one after another.
3. The sub-agent then reads `client/runs/<run>.json`. It checks that `finished` is
   true and `layout_id` is set, and that `server/results/<layout_id>/<layout_id>.json`
   exists. It reports the layout id, or the tail of the log on failure.

Suggested brief for each sub-agent: *"Run `cd client && SAGE_ISAAC_PORT=<port> python
generate.py room --room_desc '<desc>' --agent claude --agent_model sonnet` in the
background, wait for it to exit, then report finished / layout_id from the run record,
or the last 30 lines of the log on failure. Do not edit any files."*

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `sage` server fails to start | wrong Python. Set `SAGE_SERVER_PYTHON` (Claude Code) or activate the env (Codex); stderr of `server/mcp_stdio.py` shows the import error |
| Tool calls time out | raise `MCP_TOOL_TIMEOUT` (Claude Code, ms) or `tool_timeout_sec` (Codex) |
| "approval is unavailable" (Codex exec) | `default_tools_approval_mode = "approve"` missing for the `sage` server |
| Connection refused to Isaac | Isaac Sim not running, or `SAGE_ISAAC_PORT` / `SLURM_JOB_ID` differs between Isaac Sim and the server |
| Server-side model errors | the `text` / `vision` roles; see `.agents/skills/sage-llm-providers` |
