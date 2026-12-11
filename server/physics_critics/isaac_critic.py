# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Isaac Sim (PhysX) critic. Spec: ``isaac:<protocol>``.

``<protocol>`` is a preset name from ``physics_profiles.py`` (e.g. ``realistic``,
``realistic_strict``, ``sage_legacy_critic``) or a path to a protocol JSON file.
The simulation runs inside the Isaac Sim MCP extension.
"""
import os

from .base import CriticReport, ObjectResult, PhysicsCritic


class IsaacCritic(PhysicsCritic):
    supports_placement_test = True

    def __init__(self, protocol: str = "realistic"):
        self.protocol = protocol or "realistic"
        self.name = f"isaac:{os.path.basename(self.protocol)}"

    def evaluate(self, room_json_path: str, scene_dir: str) -> CriticReport:
        from isaacsim.isaac_mcp import server as isaac

        result = isaac.set_physics_protocol(self.protocol)
        if not isinstance(result, dict) or result.get("status") != "success":
            return CriticReport(self.name, error=f"set_physics_protocol failed: {result}")
        # Skip rebuilding the stage if the planner just built it from this room file.
        if isaac.last_created_room() != os.path.abspath(room_json_path):
            created = isaac.create_single_room_layout_scene_from_room(scene_dir, room_json_path)
            if not isinstance(created, dict) or created.get("status") != "success":
                return CriticReport(self.name, error=f"scene creation failed: {created}")
        sim = isaac.simulate_the_scene()
        if not isinstance(sim, dict) or sim.get("status") != "success":
            return CriticReport(self.name, error=f"simulation failed: {sim}")

        objects = {}
        for obj_id, o in (sim.get("objects") or {}).items():
            objects[obj_id] = ObjectResult(
                stable=bool(o["stable"]), displacement=float(o["displacement"]),
                rotation_deg=float(o["rotation_deg"]), reason=o.get("reason", ""))
        # Older extensions only report the unstable ids.
        for obj_id in sim.get("unstable_objects", []):
            if obj_id not in objects:
                objects[obj_id] = ObjectResult(stable=False, reason=sim.get("unstable_details", {}).get(obj_id, ""))
        return CriticReport(self.name, objects=objects,
                            settled_transforms=sim.get("settled_transforms") or {})
