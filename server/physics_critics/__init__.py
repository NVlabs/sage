# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pluggable physics critics.

Choose the critic(s) with ``SAGE_PHYSICS_CRITIC`` (or ``configure(...)``):

    isaac:realistic                         # default: Isaac Sim, realistic physics protocol
    isaac:/path/to/my_protocol.json         # Isaac Sim with a custom protocol
    mujoco:simnetpp                         # MuJoCo + CoACD, SimNet++-style criterion
    python:my_pkg.my_module:MyCritic        # your own PhysicsCritic subclass
    isaac:realistic,mujoco:simnetpp         # several critics; an object must pass all of them
    /path/to/critics.json                   # {"critics": [...], "require": "all" | "any"}

Planners call ``run_physics_critics(room_json_path, scene_dir)``, which returns the
dict the planners already consume (``unstable_objects``, ``settled_transforms``,
``unstable_details``, ``next_step``). See ``.agents/skills/sage-physics-critic``.
"""
import importlib
import json
import os
from typing import List, Optional

from .base import CriticReport, ObjectResult, PhysicsCritic

ENV_VAR = "SAGE_PHYSICS_CRITIC"
DEFAULT_SPEC = "isaac:realistic"

_BUILTIN = {
    "isaac": ("physics_critics.isaac_critic", "IsaacCritic"),
    "mujoco": ("physics_critics.mujoco_critic", "MujocoCritic"),
}

_configured: Optional[dict] = None


def create_critic(spec: str) -> PhysicsCritic:
    """Instantiate one critic from ``backend:argument``."""
    spec = spec.strip()
    backend, _, arg = spec.partition(":")
    if backend == "python":
        module_name, _, class_name = arg.rpartition(":")
        if not module_name:
            raise ValueError(f"python critic spec must be 'python:module:Class', got '{spec}'")
        cls = getattr(importlib.import_module(module_name), class_name)
        critic = cls()
    elif backend in _BUILTIN:
        module_name, class_name = _BUILTIN[backend]
        cls = getattr(importlib.import_module(module_name), class_name)
        critic = cls(arg) if arg else cls()
    else:
        raise ValueError(f"Unknown physics critic backend '{backend}' in '{spec}'. "
                         f"Use one of {sorted(_BUILTIN)} or python:module:Class.")
    if not isinstance(critic, PhysicsCritic):
        raise TypeError(f"{spec} does not produce a PhysicsCritic")
    return critic


def _parse_config(spec) -> dict:
    if isinstance(spec, dict):
        cfg = dict(spec)
    elif isinstance(spec, str) and spec.endswith(".json") and not spec.startswith("isaac:"):
        with open(spec) as f:
            cfg = json.load(f)
    else:
        cfg = {"critics": [s for s in str(spec).split(",") if s.strip()]}
    cfg.setdefault("require", "all")
    if cfg["require"] not in ("all", "any"):
        raise ValueError("'require' must be 'all' or 'any'")
    if not cfg.get("critics"):
        raise ValueError("no physics critics configured")
    return cfg


def configure(spec=None) -> dict:
    """Set the critics used by ``run_physics_critics``. ``None`` reads ``$SAGE_PHYSICS_CRITIC``."""
    global _configured
    _configured = _parse_config(spec or os.environ.get(ENV_VAR, DEFAULT_SPEC))
    _configured["_instances"] = [create_critic(s) for s in _configured["critics"]]
    return _configured


def get_critics() -> List[PhysicsCritic]:
    if _configured is None:
        configure()
    return _configured["_instances"]


def combine(reports: List[CriticReport], require: str = "all") -> dict:
    """Merge per-critic reports into the dict format used by the planners."""
    errors = [f"{r.critic}: {r.error}" for r in reports if not r.ok]
    if errors:
        return {"status": "error", "message": "; ".join(errors)}
    ids = set().union(*(r.objects for r in reports)) if reports else set()
    unstable, details = [], {}
    for obj_id in sorted(ids):
        verdicts = [(r.critic, r.objects.get(obj_id, ObjectResult(stable=True))) for r in reports]
        failed = [(c, o) for c, o in verdicts if not o.stable]
        is_unstable = bool(failed) if require == "all" else len(failed) == len(verdicts)
        if is_unstable:
            unstable.append(obj_id)
            details[obj_id] = "; ".join(f"[{c}] {o.reason}" if len(reports) > 1 else o.reason for c, o in failed)
    # Settled poses: only from the first critic that settles, and only for stable objects.
    settled = {}
    for r in reports:
        if r.settled_transforms:
            settled = {k: v for k, v in r.settled_transforms.items() if k not in unstable}
            break
    names = ", ".join(r.critic for r in reports)
    if unstable:
        lines = "\n".join(f"- {k}: {v}" for k, v in details.items())
        next_step = (f"The scene is unstable under the physics critic ({names}). Unstable objects:\n{lines}\n"
                     "Suggestions:\n"
                     "1. use move_one_object_with_condition_in_room(room_id, condition) to adjust the placement of "
                     "those unstable objects (fully on a supporting surface, away from edges, not intersecting "
                     "other objects).\n"
                     "2. use place_objects_in_room(room_id, 'remove [object_description]') to remove them.")
    else:
        next_step = "The scene is stable. You can continue to the next step."
    return {
        "status": "success",
        "message": "Scene simulated successfully!",
        "physics_critics": [r.critic for r in reports],
        "unstable_objects": unstable,
        "unstable_details": details,
        "settled_transforms": settled,
        "next_step": next_step,
    }


def run_physics_critics(room_json_path: str, scene_dir: str) -> dict:
    """Run every configured critic on a room and combine their verdicts."""
    if _configured is None:
        configure()
    reports = [critic.evaluate(room_json_path, scene_dir) for critic in get_critics()]
    return combine(reports, _configured["require"])


__all__ = ["PhysicsCritic", "CriticReport", "ObjectResult", "configure", "create_critic",
           "get_critics", "combine", "run_physics_critics"]


def critique_room(room, scene_save_dir: str) -> dict:
    """Save ``room`` (a models.Room), run the configured critics on it, and write the
    settled poses of stable objects back into ``room.objects``. Returns the combined result."""
    from dataclasses import asdict

    from physics_writeback import apply_settled_transforms

    room_json_path = os.path.join(scene_save_dir, f"{room.id}.json")
    with open(room_json_path, "w") as f:
        json.dump(asdict(room), f)
    result = run_physics_critics(room_json_path, scene_save_dir)
    if result.get("status") == "success":
        apply_settled_transforms(room.objects, result.get("settled_transforms") or {})
    return result


__all__.append("critique_room")
