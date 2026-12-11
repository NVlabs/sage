# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Interface that every physics critic implements.

A physics critic takes a room (saved as JSON by the planner) and tells which
objects are physically unstable. SAGE's planners and the agent-facing tools
only talk to this interface, so you can plug in another simulator or another
stability criterion without touching the generation code.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class ObjectResult:
    stable: bool
    displacement: float = 0.0  # m, during the stability test
    rotation_deg: float = 0.0
    reason: str = ""  # short, agent-readable ("fell 40 cm", "slid 3 cm", ...)


@dataclass
class CriticReport:
    critic: str  # e.g. "isaac:realistic"
    objects: Dict[str, ObjectResult] = field(default_factory=dict)
    # Optional: 4x4 world-frame transforms (row-major lists) that move an object
    # from its layout pose to the pose it settled into. The planner writes them
    # back into the layout. Only critics that settle the scene return these.
    settled_transforms: Dict[str, List[List[float]]] = field(default_factory=dict)
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def unstable(self) -> List[str]:
        return [k for k, v in self.objects.items() if not v.stable]


class PhysicsCritic:
    """Base class. Subclasses implement ``evaluate``.

    ``room_json_path`` is the room dict written by the planner
    (``json.dump(asdict(room))``); ``scene_dir`` is the layout's results
    folder that holds the object meshes (``<scene_dir>/<source>/<id>.ply``).
    """

    name: str = "base"

    def evaluate(self, room_json_path: str, scene_dir: str) -> CriticReport:  # pragma: no cover
        raise NotImplementedError

    # Critics that can also screen candidate placements (used by the object
    # placement planner) override this; others fall back to the default Isaac test.
    supports_placement_test: bool = False
