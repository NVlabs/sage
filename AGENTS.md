# SAGE: notes for coding agents

SAGE generates simulation-ready 3D indoor scenes with an LLM agent. The agent
(`client/`) calls tools on an MCP server (`server/`). The server designs the room,
retrieves or generates objects (TRELLIS), places them, and checks every placement
in a physics simulator (Isaac Sim, or MuJoCo).

## Setup a user must do

1. **API keys.** Run `cp .env.example .env`, then fill in `ANTHROPIC_API_KEY`. The
   default models are in `configs/models.json`: Claude Sonnet 5.5 for generation,
   and `gpt-4.1` for the appearance judge, which needs `OPENAI_API_KEY`. Check
   the keys with `python tests/smoke_llm.py`. Never print, log or commit a key;
   to check one, test only whether the variable is set.
2. **Services.** TRELLIS (`TRELLIS_SERVER_URL`) and Isaac Sim with the MCP
   extension (`client/scripts/start_isaac_sim.sh`; set `ISAACSIM_PATH` first).
3. **Generate.** Run `cd client && python generate.py room --room_desc "..."`.
   The other modes are `robot-task`, `scene-aug` and `prompt-file`. Add
   `--agent claude` or `--agent codex` to let Claude Code / Codex be the agent, or
   drive the `sage` MCP server from this session (skill `sage-generate`).
   No API key? The server's model calls can also use the CLI sign-in
   (`SAGE_MODEL_TEXT=claude_code:sonnet`, `SAGE_MODEL_VISION=claude_code:sonnet`).

## Skills (read before changing these areas)

| Skill | When |
|---|---|
| [`.agents/skills/sage-generate`](.agents/skills/sage-generate/SKILL.md) | generating scenes with Claude Code / Codex as the agent (the `sage` MCP server in `.mcp.json` / `.codex/config.toml`), headless or in parallel |
| [`.agents/skills/sage-llm-providers`](.agents/skills/sage-llm-providers/SKILL.md) | API keys; switching models or providers (Claude, OpenAI, Gemini, vLLM, ...); LLM call errors |
| [`.agents/skills/sage-physics-critic`](.agents/skills/sage-physics-critic/SKILL.md) | stability criteria; physics protocols; adding a critic; evaluating scene stability |

## Layout

| Path | What |
|---|---|
| `sage_llm/` | the only place that talks to LLM APIs (`complete`, `chat`) |
| `configs/models.json` | the model for each role (`agent`, `text`, `vision`, `judge`) |
| `client/generate.py`, `client/sage_agent.py`, `client/coding_agent.py`, `client/prompts/` | generation CLI, API agent loop, Claude Code / Codex runner, task prompts |
| `server/mcp_stdio.py` | starts a SAGE MCP server over stdio (used by every client) |
| `.mcp.json`, `.codex/config.toml` | the `sage` MCP server for Claude Code / Codex |
| `server/layout_core.py` | shared code and state of the layout MCP servers (tools, placement, critics) |
| `server/layout*.py` | MCP servers, each holding only what differs: `layout_wo_robot.py` (rooms), `layout.py` (robot tasks), `_multiroom`, `_scene_aug` |
| `server/physics_critics/` | pluggable physics critics (`SAGE_PHYSICS_CRITIC`) |
| `server/isaacsim/` | Isaac Sim MCP extension and physics profiles |
| `server/eval/` | evaluation scripts (physics, appearance, ...) |
| `server/augment/`, `server/isaaclab/` | pose and scene augmentation; robot data generation |
| `IsaacLab/.../manager_based/manipulation/` | SAGE's robot task envs: `lift_single_obj_scene` (pick and place, `Isaac-Lift-Single-Obj-Scene-Franka-IK-Abs-v0`, used by `server/isaaclab/datagen_franka_pick_place.py`) and `mobile_manipulation_obj_scene_v3` (mobile manipulation, `Isaac-Mobile-Manipulation-Obj-Scene-Franka-IK-Abs-v3`, used by `datagen_mobile_franka.py` / `replay_mobile_franka.py`); the rest are stock IsaacLab |

## Rules

- Call models only through `sage_llm` (`server/vlm.py:call_vlm` on the server). Do
  not import `anthropic` or `openai` elsewhere, and do not hard-code model names.
- Claude models reject `temperature`, `top_p` and `top_k`, so `sage_llm` drops
  them. Do not add them back for Claude.
- To change a layout tool for every server, edit `layout_core.py`; for one server, redefine
  it in that server file and register it as the file's footer shows (`core.<name> = ...`,
  `core.set_tool(...)`). One server runs per process.
- Physics simulation is heavy (a GPU for Isaac, minutes per scene for uncached
  MuJoCo/CoACD). Ask before you start batch runs.
