# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate SAGE scenes with an LLM agent that calls the SAGE MCP server tools.

    python generate.py room --room_desc "A medium-sized kitchen."
    python generate.py robot-task --room_type "living room" --robot_type "mobile franka" \
        --task_description "pick up the mug from the table and place it on the shelf"
    python generate.py scene-aug --base_layout ../server/results/<layout_id>/<layout_id>.json \
        --from_task_required_objects
    python generate.py prompt-file --prompt prompts/multi_room/craft.txt

The agent model is the ``agent`` role in configs/models.json (``SAGE_MODEL_AGENT=provider:model``
overrides it). With ``--agent claude`` or ``--agent codex``, Claude Code or Codex runs headless as
the agent instead (see coding_agent.py). Each subcommand uses its default server script;
``--server`` replaces it.
"""
import argparse
import asyncio
import json
import os
import sys
from datetime import datetime

from sage_agent import SERVER_DIR, SageAgentClient  # API keys: repo-root .env, read by sage_llm

PROMPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")

DEFAULT_SERVER = {
    "room": "layout_wo_robot.py",
    "robot-task": "layout.py",
    "scene-aug": "layout_wo_robot_scene_aug.py",
    "prompt-file": "layout_wo_robot_multiroom.py",
}


def render(template: str, **values) -> str:
    with open(os.path.join(PROMPTS_DIR, f"{template}.md")) as f:
        text = f.read()
    for key, value in values.items():
        text = text.replace("{" + key + "}", str(value))
    return text


def scene_aug_instruction(base_layout: str, from_task_required_objects: bool, object_ids_to_keep):
    """Pick the objects to keep from a base layout and build the scene-augmentation prompt."""
    with open(base_layout) as f:
        layout = json.load(f)
    room = layout["rooms"][0]
    by_id = {o["id"]: o for o in room["objects"]}

    def keep(obj_id, support_label):
        obj = by_id.get(obj_id)
        if obj is None:
            raise ValueError(f"object {obj_id} not found in {base_layout}")
        if obj["place_id"] in ("floor", "wall"):
            obj["place_object_type"] = obj["place_id"]
        else:
            support = by_id.get(obj["place_id"])
            if support is None:
                raise ValueError(f"support {obj['place_id']} of {obj_id} not found")
            obj["place_object_type"] = support[support_label]
        return obj

    if from_task_required_objects:
        required = layout.get("policy_analysis", {}).get("minimum_required_objects")
        if required is None:
            raise ValueError("base layout has no policy_analysis.minimum_required_objects")
        objects = [keep(i, "type") for r in required for i in r["matched_object_ids"]]
    else:
        if not object_ids_to_keep:
            raise ValueError("give --object_ids_to_keep or --from_task_required_objects")
        objects = [keep(i, "description") for i in object_ids_to_keep]

    info_path = os.path.abspath(os.path.join(os.path.dirname(base_layout), "scene_aug_info.json"))
    with open(info_path, "w") as f:
        json.dump({"id": layout["id"], "selected_objects": objects}, f, indent=4)
    description = "; ".join(f"An object of [{o['description']}] (id: {o['id']}) placed on "
                            f"[{o['place_object_type']}] (id: {o['place_id']})" for o in objects)
    text = render("scene_aug", room_type=room["room_type"], pre_generated_object_info_dict_path=info_path,
                  pre_generated_objects_description=description)
    return text, {"room_type": room["room_type"], "objects_to_keep_description": description,
                  "scene_aug_info_path": info_path}


def build_instruction(args):
    if args.mode == "room":
        return render("room_desc", room_desc=args.room_desc.rstrip(".")), {"room_desc": args.room_desc}
    if args.mode == "robot-task":
        return (render("robot_task", room_type=args.room_type, robot_type=args.robot_type,
                       task_description=args.task_description),
                {"room_type": args.room_type, "robot_type": args.robot_type,
                 "task_description": args.task_description})
    if args.mode == "scene-aug":
        return scene_aug_instruction(args.base_layout, args.from_task_required_objects, args.object_ids_to_keep)
    with open(args.prompt) as f:
        return f.read().strip(), {"prompt_file": os.path.abspath(args.prompt)}


async def run(args):
    instruction, info = build_instruction(args)
    if not instruction:
        sys.exit("empty instruction")
    if args.print_prompt:  # for an interactive coding agent driving the MCP server itself
        print(instruction)
        return
    servers = args.server or [os.path.join(SERVER_DIR, DEFAULT_SERVER[args.mode])]

    os.makedirs(args.runs_dir, exist_ok=True)
    label = info.get("room_desc") or info.get("room_type") or os.path.basename(info.get("prompt_file", "run"))
    slug = "".join(c if c.isalnum() else "_" for c in label)[:30]
    record_path = os.path.join(args.runs_dir, f"{datetime.now():%Y%m%d_%H%M%S}_{args.mode}_{slug}.json")
    record = {"mode": args.mode, **info, "task_definition_text": instruction, "finished": False}
    with open(record_path, "w") as f:
        json.dump(record, f, indent=4)

    if args.agent != "api":
        import coding_agent

        if len(servers) != 1:
            sys.exit("--agent claude/codex takes one --server script")
        result = coding_agent.run(args.agent, instruction, servers[0], images=args.input_images,
                                  model=args.agent_model, server_python=args.server_python,
                                  log_path=os.path.join("logs", os.path.basename(record_path) + "l"))
        record.update(finished=result["returncode"] == 0, agent=args.agent,
                      agent_model=args.agent_model or "CLI default", **result)
        with open(record_path, "w") as f:
            json.dump(record, f, indent=4)
        print(f"\n🔍 Layout ID: {result['layout_id']}\n📝 Run record: {record_path}")
        return

    client = SageAgentClient(max_tool_calls=args.max_tool_calls, max_tokens=args.max_tokens)
    try:
        await client.connect_to_servers(servers, server_python=args.server_python)
        final, _ = await client.process_query(instruction, args.input_images)
        record.update(finished=True, layout_id=client.layout_id, agent_model=client.role.label,
                      final_message=final, tool_calls=client.tool_call_count,
                      tokens={"input": client.total_input_tokens, "output": client.total_output_tokens})
        with open(record_path, "w") as f:
            json.dump(record, f, indent=4)
        print(f"\n🔍 Layout ID: {client.layout_id}\n📝 Run record: {record_path}")
    finally:
        await client.cleanup()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    room = sub.add_parser("room", help="generate a room from a text description")
    room.add_argument("--room_desc", required=True)
    robot = sub.add_parser("robot-task", help="generate a room for a robot task")
    robot.add_argument("--room_type", required=True)
    robot.add_argument("--robot_type", required=True)
    robot.add_argument("--task_description", required=True)
    aug = sub.add_parser("scene-aug", help="regenerate a room around objects kept from a base layout")
    aug.add_argument("--base_layout", required=True, help="path to <layout_id>.json")
    aug.add_argument("--from_task_required_objects", action="store_true")
    aug.add_argument("--object_ids_to_keep", nargs="*")
    pf = sub.add_parser("prompt-file", help="use a text file as the full instruction (e.g. multi-room prompts)")
    pf.add_argument("--prompt", required=True)
    for p in (room, robot, aug, pf):
        p.add_argument("--agent", choices=["api", "claude", "codex"], default="api",
                       help="api: the 'agent' role of configs/models.json (default); claude / codex: run "
                            "Claude Code or Codex headless as the agent, with its own sign-in")
        p.add_argument("--agent_model", help="model for --agent claude/codex (default: the CLI's default)")
        p.add_argument("--server", nargs="+", help="MCP server script(s); default depends on the mode")
        p.add_argument("--server_python", help="python of the server env (default $SAGE_SERVER_PYTHON or this python)")
        p.add_argument("--input_images", nargs="*", help="optional reference images for the agent")
        p.add_argument("--max_tool_calls", type=int, default=15, help="tool-call budget (--agent api)")
        p.add_argument("--max_tokens", type=int, default=32000)
        p.add_argument("--runs_dir", default="runs", help="where run records are written")
        p.add_argument("--print_prompt", action="store_true",
                       help="only print the task prompt (for Claude Code / Codex sessions using .mcp.json)")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
