# MCP Client: Scene Generation Interface

This repository contains the client-side implementation for controlling the Scene Generation pipeline.

## 1. Installation & Setup

### 1.1 Python Environment
Install the `sage` Python environment using the provided configuration at `./environment.yml`.

### 1.2 Material Generation Engine
1.  **Matfuse:** Follow the installation guidance at `../matfuse-sd`.
2.  **Configuration:** Update the Matfuse directory path in `./constant.py`.
*   *Note:* Flux is also supported. See `./start_flux_server.sh` (Requires `HF_TOKEN`).

### 1.3 Isaac Sim Installation
1.  **Download:** Download **Isaac Sim 4.2.0** from the [NVIDIA Archives](https://docs.isaacsim.omniverse.nvidia.com/4.5.0/installation/download.html).
2.  **Install:** Extract to your preferred directory (e.g., `~/isaacsim`).
3.  **Link Extension:** Symlink the MCP extension to the Isaac Sim extensions directory to enable server connection:
```bash
ln -s $(realpath ../server/isaacsim/isaac.sim.mcp_extension) ~/isaacsim/exts/isaac.sim.mcp_extension
```

### 1.4 API keys and models
The generation agent and the server's LLM/VLM calls use the models in `../configs/models.json`
(default: Claude Sonnet 5.5 for generation). Put the API keys in a `.env` file at the repo root:
```bash
cp ../.env.example ../.env    # then fill in ANTHROPIC_API_KEY=...
python ../tests/smoke_llm.py  # optional: checks the keys and models with a few tiny calls
```
To use OpenAI, Gemini, OpenRouter or a self-hosted vLLM model (e.g. the Qwen3-VL setup from
the paper) instead, see [`.agents/skills/sage-llm-providers/SKILL.md`](../.agents/skills/sage-llm-providers/SKILL.md).

The client starts the MCP server with `$SAGE_SERVER_PYTHON` (default: the current Python).
Set it if the server runs in another environment:
```bash
export SAGE_SERVER_PYTHON=$(conda run -n sage which python)
```

## 2. Scene Generation Usage

### 2.1 Start Isaac Sim (Background Service)
First, start the Isaac Sim server (it restarts Isaac Sim if it crashes):
```bash
export ISAACSIM_PATH=~/isaacsim   # your Isaac Sim 4.2 install
./scripts/start_isaac_sim.sh
```
*   Verify the connection: You should see a connection to `localhost:xxxxx` in the output.

### 2.2 Generation Commands
Once Isaac Sim is running, generate scenes with `generate.py` (one subcommand per kind of input):
```bash
python generate.py room --room_desc "A medium-sized kitchen."
python generate.py robot-task --room_type bedroom --robot_type "mobile franka" \
    --task_description "pick up the water bottle from the nightstand and place it on the desk"
python generate.py prompt-file --prompt prompts/multi_room/craft.txt
python generate.py room --help    # all options
```
Each run writes a record to `runs/` (task, layout id, model, token usage) and a chat log with an
HTML view to `logs/`. The prompts are in `prompts/*.md`.

**Claude Code / Codex as the agent:** add `--agent claude` (or `--agent codex`, plus `--agent_model`
if needed). The CLI runs headless with its own sign-in. You can also drive the `sage` MCP server from an
interactive session (`.mcp.json` / `.codex/config.toml` at the repo root), and run several scenes in
parallel; see [`.agents/skills/sage-generate`](../.agents/skills/sage-generate/SKILL.md). The scripts below run batches of examples.

**I. Generate from Single Room Descriptions**
```bash
./scripts/generate_from_room_desc.sh
```

**II. Generate from Robot Task Descriptions**
```bash
./scripts/generate_from_robot_task.sh
```

**III. Multi-Room Generation**
```bash
./scripts/generate_multi_rooms.sh
```

*   **Image Conditioning:** add `--input_images <img> ...` to any `generate.py` command (the agent model must accept images). Prompts might need revisions.

### 2.3 Exports scenes to GLB, USD, and for Rendering
First, you need to pack up the scenes with 
```
cd ../server
python pack_scene_to_zip.py --layout_id [LAYOUT_ID] --upload_name [LAYOUT_ID]
```

Then unzip and use the kits in `https://huggingface.co/datasets/nvidia/SAGE-10k/tree/main/kits` to export to glb, usd, and rendering.


## 3. Scene Layout-Level Augmentation

For layout-level augmentation (where task-related objects are maintained while the rest of the layout is re-generated):

**Prerequisite:** A base layout is required.

**Run Augmentation:**
```bash
./scripts/generate_scene_augmentation.sh <layout_id>
# or: python generate.py scene-aug --base_layout ../server/results/<layout_id>/<layout_id>.json --from_task_required_objects
```
