# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Physics protocols for SAGE's physics critic and physics evaluation.

A *protocol* bundles everything that decides whether a scene counts as
physically stable:

* ``PhysicsProfile``   - how the simulator is configured (friction, damping,
  velocity caps, solver, time step, collision approximation, mass handling).
* ``SettleConfig``     - optional settling pass run before the stability test.
  Initial interpenetration is resolved by the contact solver and the settled
  poses can be written back to the layout, so the stability test measures
  residual drift instead of depenetration motion.
* ``StabilityCriterion`` - how long to simulate and which displacement /
  rotation thresholds make an object unstable.

Different papers use different protocols. The critic used during generation
and the evaluator must use the *same* protocol, otherwise a scene that passed
the critic can fail the evaluation. Pick a preset by name, or load a JSON file:

    protocol = resolve_protocol("realistic")          # preset name
    protocol = resolve_protocol("/path/protocol.json")  # custom file
    protocol = resolve_protocol(None)                   # $SAGE_PHYSICS_PROTOCOL or default

This module has no Isaac Sim imports so it can be used anywhere.
"""
from __future__ import annotations

import copy
import json
import math
import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import Any, Dict, Optional

ENV_VAR = "SAGE_PHYSICS_PROTOCOL"
DEFAULT_PROTOCOL = "realistic"


@dataclass
class PhysicsProfile:
    """Simulator configuration. ``None`` means "leave the PhysX default"."""

    static_friction: float = 0.5
    dynamic_friction: float = 0.5
    restitution: float = 0.0
    # PhysX defaults: linear 0.0, angular 0.05.
    linear_damping: Optional[float] = None
    angular_damping: Optional[float] = None
    # m/s and deg/s (PhysX USD units). None = PhysX default (effectively unlimited).
    max_linear_velocity: Optional[float] = None
    max_angular_velocity: Optional[float] = None
    max_depenetration_velocity: Optional[float] = None
    solver_position_iterations: int = 16
    solver_velocity_iterations: int = 4
    contact_offset: Optional[float] = 0.005
    rest_offset: Optional[float] = 0.0
    # "sdf" | "convexDecomposition" | "convexHull" | "none"
    collision_approximation: str = "sdf"
    sdf_resolution: int = 256
    # Mass handling: "layout" uses the per-object mass from the layout JSON,
    # "density" uses ``density`` (kg/m^3) times the mesh volume.
    mass_source: str = "layout"
    density: float = 500.0
    default_mass: float = 1.0
    # Physics scene. ``define_physics_scene=False`` keeps whatever the stage has
    # (legacy behaviour: no scene authored, PhysX defaults at 60 Hz).
    define_physics_scene: bool = True
    time_step: float = 1.0 / 120.0
    gravity: float = 9.81
    solver_type: str = "TGS"  # "TGS" | "PGS"
    enable_stabilization: bool = False
    # How friction/restitution reach PhysX. "bound_material" authors a
    # UsdShade.Material with UsdPhysics.MaterialAPI and binds it with the
    # "physics" purpose (the documented way). "prim_api" applies MaterialAPI
    # directly on the collider prim, which is what SAGE originally did.
    material_binding: str = "bound_material"


@dataclass
class SettleConfig:
    """Settling pass before the stability test (SceneSmith-style)."""

    enabled: bool = False
    duration: float = 3.0  # seconds
    # Objects that move more than this while settling are reported as
    # unstable (they fell, slid off, or were badly interpenetrating).
    max_displacement: float = 0.05  # m
    max_rotation_deg: float = 10.0
    # Limit how violently the solver pushes interpenetrating bodies apart
    # during settling (m/s). None = profile/PhysX default.
    max_depenetration_velocity: Optional[float] = 0.5
    # Write the settled poses back into the layout so exported scenes start at rest.
    write_back: bool = True


@dataclass
class StabilityCriterion:
    duration: float = 5.0  # seconds simulated for the test
    max_displacement: float = 0.01  # m
    max_rotation_deg: float = 5.0
    # "final": compare last pose with the start pose.
    # "peak":  maximum deviation over the whole window.
    measure: str = "final"
    # Optional size-relative displacement threshold:
    # threshold = max(max_displacement, min(rel_cap, rel_factor * bbox_diagonal)).
    rel_displacement_factor: Optional[float] = None
    rel_displacement_cap: Optional[float] = None
    # Stop early once every object is at rest (legacy behaviour) or as soon
    # as one non-exempt object is unstable (useful for the generation critic).
    early_stop_on_equilibrium: bool = False
    early_stop_on_unstable: bool = False
    equilibrium_frames: int = 20
    equilibrium_tolerance: float = 1e-3  # m per frame and deg per frame

    @property
    def max_rotation_rad(self) -> float:
        return math.radians(self.max_rotation_deg)

    def displacement_threshold(self, bbox_diagonal: Optional[float] = None) -> float:
        if self.rel_displacement_factor is None or bbox_diagonal is None:
            return self.max_displacement
        rel = self.rel_displacement_factor * bbox_diagonal
        if self.rel_displacement_cap is not None:
            rel = min(self.rel_displacement_cap, rel)
        return max(self.max_displacement, rel)


@dataclass
class PhysicsProtocol:
    name: str
    description: str
    physics: PhysicsProfile = field(default_factory=PhysicsProfile)
    settle: SettleConfig = field(default_factory=SettleConfig)
    criterion: StabilityCriterion = field(default_factory=StabilityCriterion)
    # Literature reference / provenance, for reports.
    reference: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def summary(self) -> str:
        p, c = self.physics, self.criterion
        return (
            f"{self.name}: mu_s={p.static_friction} mu_d={p.dynamic_friction} "
            f"damping=({p.linear_damping},{p.angular_damping}) "
            f"vmax=({p.max_linear_velocity},{p.max_angular_velocity}) "
            f"dt={p.time_step if p.define_physics_scene else 'stage default'} "
            f"settle={'%.1fs' % self.settle.duration if self.settle.enabled else 'off'} | "
            f"test {c.duration:.1f}s {c.measure} disp<={c.max_displacement}m "
            f"rot<={c.max_rotation_deg}deg"
        )


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------

def _legacy_physics(**overrides) -> PhysicsProfile:
    """Exactly what SAGE v1 authored on every object (see .agents/.../legacy-physics-audit.md)."""
    values = dict(
        static_friction=1e20,
        dynamic_friction=1e20,
        restitution=None,  # not authored
        linear_damping=10.0,
        angular_damping=10.0,
        max_linear_velocity=0.5,
        max_angular_velocity=0.5,  # deg/s
        max_depenetration_velocity=50.0,
        solver_position_iterations=16,
        solver_velocity_iterations=4,
        contact_offset=0.005,
        rest_offset=0.001,
        collision_approximation="sdf",
        define_physics_scene=False,
        time_step=1.0 / 60.0,
        material_binding="prim_api",
    )
    values.update(overrides)
    return PhysicsProfile(**values)


def _presets() -> Dict[str, PhysicsProtocol]:
    presets = {}

    def add(p: PhysicsProtocol):
        presets[p.name] = p

    # --- SAGE v1 (paper) ---------------------------------------------------
    add(PhysicsProtocol(
        name="sage_legacy_critic",
        description="SAGE v1 generation-time critic. Unrealistic physics; kept only to reproduce old results.",
        physics=_legacy_physics(solver_velocity_iterations=1),
        criterion=StabilityCriterion(
            duration=2000 / 60.0, max_displacement=0.2, max_rotation_deg=8.0,
            measure="final", early_stop_on_equilibrium=True, early_stop_on_unstable=True,
            equilibrium_frames=20),
        reference="SAGE v1 sim_utils.start_simulation_and_track",
    ))
    add(PhysicsProtocol(
        name="sage_legacy_eval",
        description="SAGE v1 paper evaluation (also used by ScIntBench): 120 steps, 0.2 m / 8 deg, legacy physics.",
        physics=_legacy_physics(),
        criterion=StabilityCriterion(
            duration=120 / 60.0, max_displacement=0.2, max_rotation_deg=8.0, measure="final"),
        reference="SAGE v1 eval/eval_physics.py; ScIntBench arXiv:2610.37326 App. C.2",
    ))

    # --- SAGE v2 defaults: realistic physics ---------------------------------
    add(PhysicsProtocol(
        name="realistic",
        description="Default. Realistic rigid-body physics (mu=0.5, no artificial damping or velocity caps), "
                    "settle + write back, then a 5 s test with 1 cm / 5 deg thresholds.",
        physics=PhysicsProfile(),
        settle=SettleConfig(enabled=True),
        criterion=StabilityCriterion(duration=5.0, max_displacement=0.01, max_rotation_deg=5.0),
    ))
    add(PhysicsProtocol(
        name="realistic_strict",
        description="Realistic physics with SimNet++-level tolerances (5 mm / 0.01 rad over 10 s).",
        physics=PhysicsProfile(),
        settle=SettleConfig(enabled=True),
        criterion=StabilityCriterion(duration=10.0, max_displacement=0.005,
                                     max_rotation_deg=math.degrees(0.01)),
    ))

    # --- Isaac Sim approximations of external protocols -----------------------
    # These mimic other papers' thresholds inside PhysX. They are NOT the
    # papers' simulators (Drake / MuJoCo); use the real evaluators for
    # reported numbers.
    add(PhysicsProtocol(
        name="scenesmith_like",
        description="SceneSmith / SceneEval thresholds (5 s, final 1 cm / 0.1 rad). Drake default mu=1.0 for baselines.",
        physics=PhysicsProfile(static_friction=1.0, dynamic_friction=1.0),
        criterion=StabilityCriterion(duration=5.0, max_displacement=0.01,
                                     max_rotation_deg=math.degrees(0.1)),
        reference="SceneSmith arXiv:2602.09153 App. M.2.1; nepfaff/SceneEval configs/metrics.yaml",
    ))
    add(PhysicsProtocol(
        name="simnetpp_like",
        description="SimNet++ thresholds (10 s, 5 mm / 0.01 rad), MuJoCo default mu=1.0, convex decomposition.",
        physics=PhysicsProfile(static_friction=1.0, dynamic_friction=1.0,
                               collision_approximation="convexDecomposition"),
        criterion=StabilityCriterion(duration=10.0, max_displacement=0.005,
                                     max_rotation_deg=math.degrees(0.01)),
        reference="SimNet++ arXiv:2612.13621 Tab. 3, App. B",
    ))
    add(PhysicsProtocol(
        name="embodiedstudio_like",
        description="EmbodiedStudio PHYS (5 s, peak disp > max(1cm, min(2cm, 2% bbox diag)) or peak rot > 0.1 rad), "
                    "mu=0.5, density 500.",
        physics=PhysicsProfile(static_friction=0.5, dynamic_friction=0.5,
                               mass_source="density", density=500.0),
        criterion=StabilityCriterion(duration=5.0, max_displacement=0.01,
                                     max_rotation_deg=math.degrees(0.1), measure="peak",
                                     rel_displacement_factor=0.02, rel_displacement_cap=0.02),
        reference="EmbodiedStudio arXiv:2611.32534 App. B",
    ))
    add(PhysicsProtocol(
        name="rest3d_like",
        description="REST3D / SceneBloom (120 steps at 60 Hz, final 0.1 m / 0.1 rad).",
        physics=PhysicsProfile(time_step=1.0 / 60.0, solver_position_iterations=6,
                               solver_velocity_iterations=1, max_depenetration_velocity=5.0),
        criterion=StabilityCriterion(duration=2.0, max_displacement=0.1,
                                     max_rotation_deg=math.degrees(0.1)),
        reference="SceneBloom arXiv:2610.32978 App. B",
    ))
    return presets


PRESETS: Dict[str, PhysicsProtocol] = _presets()


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _update_dataclass(obj, overrides: Dict[str, Any], path: str = ""):
    valid = {f.name for f in fields(obj)}
    for key, value in overrides.items():
        if key not in valid:
            raise KeyError(f"Unknown physics protocol field '{path}{key}'. Valid: {sorted(valid)}")
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, dict):
            _update_dataclass(current, value, f"{path}{key}.")
        else:
            setattr(obj, key, value)
    return obj


def protocol_from_dict(data: Dict[str, Any]) -> PhysicsProtocol:
    """Build a protocol from a dict. ``"base"`` names a preset to start from."""
    data = dict(data)
    base = data.pop("base", DEFAULT_PROTOCOL)
    protocol = get_preset(base)
    protocol.name = data.pop("name", f"{base}+custom")
    return _update_dataclass(protocol, data)


def get_preset(name: str) -> PhysicsProtocol:
    if name not in PRESETS:
        raise KeyError(f"Unknown physics protocol '{name}'. Presets: {sorted(PRESETS)}")
    return copy.deepcopy(PRESETS[name])


def resolve_protocol(spec: Any = None) -> PhysicsProtocol:
    """Resolve a protocol from a preset name, a JSON path, a dict, or the environment."""
    if isinstance(spec, PhysicsProtocol):
        return spec
    if spec is None or spec == "":
        spec = os.environ.get(ENV_VAR, DEFAULT_PROTOCOL)
    if isinstance(spec, dict):
        return protocol_from_dict(spec)
    if isinstance(spec, str) and spec.endswith(".json"):
        with open(spec, "r") as f:
            return protocol_from_dict(json.load(f))
    if isinstance(spec, str) and spec.lstrip().startswith("{"):
        return protocol_from_dict(json.loads(spec))
    return get_preset(str(spec))


_active: Optional[PhysicsProtocol] = None


def get_active_protocol() -> PhysicsProtocol:
    global _active
    if _active is None:
        _active = resolve_protocol(None)
    return _active


def set_active_protocol(spec: Any) -> PhysicsProtocol:
    global _active
    _active = resolve_protocol(spec)
    return _active


if __name__ == "__main__":
    for preset in PRESETS.values():
        print(preset.summary())
