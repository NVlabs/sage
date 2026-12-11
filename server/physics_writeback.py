# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Apply the physics critic's result to a room: drop unstable objects, write back settled poses.

When the active physics protocol has ``settle.write_back`` enabled, the Isaac Sim
critic returns, for every object that settled cleanly, the rigid transform it
moved by while settling (small depenetration / contact adjustments). Writing it
back makes the exported layout start at rest, so downstream simulators (and
other papers' stability evaluations) do not see residual interpenetration.
"""
from typing import Dict, Iterable, List

import numpy as np
from scipy.spatial.transform import Rotation as R


def _object_matrix(obj) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = R.from_euler("xyz", [obj.rotation.x, obj.rotation.y, obj.rotation.z], degrees=True).as_matrix()
    m[:3, 3] = [obj.position.x, obj.position.y, obj.position.z]
    return m


def apply_settled_transforms(objects: Iterable, settled_transforms: Dict[str, List[List[float]]]) -> int:
    """Update ``obj.position`` / ``obj.rotation`` (degrees, XYZ Euler) in place. Returns #objects updated."""
    updated = 0
    for obj in objects:
        rel = settled_transforms.get(obj.id)
        if rel is None:
            continue
        new = np.asarray(rel, dtype=np.float64) @ _object_matrix(obj)
        obj.position.x, obj.position.y, obj.position.z = map(float, new[:3, 3])
        rx, ry, rz = R.from_matrix(new[:3, :3]).as_euler("xyz", degrees=True)
        obj.rotation.x, obj.rotation.y, obj.rotation.z = float(rx), float(ry), float(rz)
        updated += 1
    return updated


def apply_critic_result(room, result_sim: dict, remove_unstable: bool = True) -> List[str]:
    """Write back settled poses and (optionally) remove unstable objects. Returns the unstable ids."""
    if not isinstance(result_sim, dict):
        return []
    unstable = list(result_sim.get("unstable_objects", []))
    apply_settled_transforms(room.objects, result_sim.get("settled_transforms") or {})
    if remove_unstable and unstable:
        room.objects = [obj for obj in room.objects if obj.id not in unstable]
    return unstable
