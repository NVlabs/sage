# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Author PhysX properties from a PhysicsProfile and run settle / stability tests.

Everything physical that SAGE puts on a USD stage goes through
``apply_rigid_body_physics`` and ``ensure_physics_scene`` so that a single
``PhysicsProtocol`` (see ``physics_profiles.py``) controls the simulation.
``run_stability_test`` steps PhysX at a fixed time step (independent of the
app's frame rate) and reports per-object motion.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade, PhysxSchema

try:
    from .physics_profiles import PhysicsProfile, PhysicsProtocol, get_active_protocol
except ImportError:  # imported standalone (eval scripts add this folder to sys.path)
    from physics_profiles import PhysicsProfile, PhysicsProtocol, get_active_protocol

PHYSICS_SCENE_PATH = "/physicsScene"
PHYSICS_MATERIAL_ROOT = "/World/PhysicsMaterials"


# ---------------------------------------------------------------------------
# Authoring
# ---------------------------------------------------------------------------

def ensure_physics_scene(stage: Usd.Stage, profile: PhysicsProfile) -> None:
    """Author an explicit physics scene (gravity, time step, solver)."""
    if not profile.define_physics_scene:
        return
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    scene = UsdPhysics.Scene.Define(stage, PHYSICS_SCENE_PATH)
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
    scene.CreateGravityMagnitudeAttr(profile.gravity)
    physx_scene = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    physx_scene.CreateTimeStepsPerSecondAttr(int(round(1.0 / profile.time_step)))
    physx_scene.CreateSolverTypeAttr(profile.solver_type)
    physx_scene.CreateEnableStabilizationAttr(profile.enable_stabilization)
    physx_scene.CreateEnableCCDAttr(True)


def _physics_material(stage: Usd.Stage, profile: PhysicsProfile) -> UsdShade.Material:
    """One shared physics material per (friction, restitution) combination."""
    key = f"mat_s{profile.static_friction:g}_d{profile.dynamic_friction:g}_r{profile.restitution or 0:g}"
    key = key.replace(".", "p").replace("-", "m").replace("+", "")
    path = f"{PHYSICS_MATERIAL_ROOT}/{key}"
    prim = stage.GetPrimAtPath(path)
    if prim.IsValid():
        return UsdShade.Material(prim)
    material = UsdShade.Material.Define(stage, path)
    mat_api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    mat_api.CreateStaticFrictionAttr(profile.static_friction)
    mat_api.CreateDynamicFrictionAttr(profile.dynamic_friction)
    if profile.restitution is not None:
        mat_api.CreateRestitutionAttr(profile.restitution)
    physx_mat = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
    physx_mat.CreateFrictionCombineModeAttr("average")
    physx_mat.CreateRestitutionCombineModeAttr("average")
    return material


def apply_physics_material(stage: Usd.Stage, prim: Usd.Prim, profile: PhysicsProfile) -> None:
    if profile.material_binding == "prim_api":
        # SAGE v1 behaviour, kept only so that legacy results can be reproduced.
        mat = UsdPhysics.MaterialAPI.Apply(prim)
        mat.CreateDynamicFrictionAttr(profile.dynamic_friction)
        mat.CreateStaticFrictionAttr(profile.static_friction)
        if profile.restitution is not None:
            mat.CreateRestitutionAttr(profile.restitution)
        return
    material = _physics_material(stage, profile)
    binding = UsdShade.MaterialBindingAPI.Apply(prim)
    binding.Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")


def mesh_mass(profile: PhysicsProfile, layout_mass: Optional[float], volume: Optional[float]) -> float:
    if profile.mass_source == "density" and volume is not None and volume > 0:
        return float(profile.density * volume)
    if layout_mass is not None and layout_mass > 0:
        return float(layout_mass)
    return float(profile.default_mass)


def apply_rigid_body_physics(
    stage: Usd.Stage,
    prim: Usd.Prim,
    profile: PhysicsProfile,
    static: bool,
    mass: Optional[float] = None,
    volume: Optional[float] = None,
    solver_iterations: Optional[Sequence[int]] = None,
    collision_approximation: Optional[str] = None,
) -> None:
    """Make ``prim`` a collider (and a dynamic rigid body unless ``static``)."""
    physx_rigid_body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    if not static:
        mass_api = UsdPhysics.MassAPI.Apply(prim)
        mass_api.CreateMassAttr(mesh_mass(profile, mass, volume))
        UsdPhysics.RigidBodyAPI.Apply(prim)
        pos_iters, vel_iters = solver_iterations or (
            profile.solver_position_iterations, profile.solver_velocity_iterations)
        physx_rigid_body.CreateSolverPositionIterationCountAttr(int(pos_iters))
        physx_rigid_body.CreateSolverVelocityIterationCountAttr(int(vel_iters))

    UsdPhysics.CollisionAPI.Apply(prim)
    collision_api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    if profile.contact_offset is not None:
        collision_api.CreateContactOffsetAttr(profile.contact_offset)
    if profile.rest_offset is not None:
        collision_api.CreateRestOffsetAttr(profile.rest_offset)
    collision_api.CreateTorsionalPatchRadiusAttr(0.01)

    if profile.linear_damping is not None:
        physx_rigid_body.CreateLinearDampingAttr(profile.linear_damping)
    if profile.angular_damping is not None:
        physx_rigid_body.CreateAngularDampingAttr(profile.angular_damping)
    if profile.max_linear_velocity is not None:
        physx_rigid_body.CreateMaxLinearVelocityAttr(profile.max_linear_velocity)
    if profile.max_angular_velocity is not None:
        physx_rigid_body.CreateMaxAngularVelocityAttr(profile.max_angular_velocity)
    if profile.max_depenetration_velocity is not None:
        physx_rigid_body.CreateMaxDepenetrationVelocityAttr(profile.max_depenetration_velocity)

    approximation = collision_approximation or profile.collision_approximation
    if approximation == "sdf":
        physx_sdf = PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(prim)
        physx_sdf.CreateSdfResolutionAttr(profile.sdf_resolution)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("sdf")
    elif approximation == "convexDecomposition":
        PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexDecomposition")
    elif approximation == "convexHull":
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
    elif approximation == "none":
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")
    else:
        raise ValueError(f"Unknown collision approximation '{approximation}'")

    apply_physics_material(stage, prim, profile)


def set_max_depenetration_velocity(stage: Usd.Stage, prim_paths: Iterable[str], value: Optional[float]) -> None:
    if value is None:
        return
    for path in prim_paths:
        prim = stage.GetPrimAtPath(path)
        if prim.IsValid() and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).GetMaxDepenetrationVelocityAttr().Set(value)


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def quat_angle_deg(q1_wxyz: np.ndarray, q2_wxyz: np.ndarray) -> float:
    q1 = np.asarray(q1_wxyz, dtype=np.float64)
    q2 = np.asarray(q2_wxyz, dtype=np.float64)
    q1 = q1 / np.linalg.norm(q1)
    q2 = q2 / np.linalg.norm(q2)
    dot = min(1.0, abs(float(np.dot(q1, q2))))
    return math.degrees(2.0 * math.acos(dot))


@dataclass
class ObjectMotion:
    prim_path: str
    displacement: float  # m, |p_final - p_0|
    rotation_deg: float  # deg, angle(R_0^-1 R_final)
    peak_displacement: float
    peak_rotation_deg: float
    stable: bool = True
    reason: str = ""
    final_position: List[float] = field(default_factory=list)
    final_orientation_wxyz: List[float] = field(default_factory=list)
    initial_position: List[float] = field(default_factory=list)
    initial_orientation_wxyz: List[float] = field(default_factory=list)
    # 4x4 row-major transform (relative to the prim's authored pose) to apply
    # to the object's layout pose to get the simulated pose.
    relative_transform: List[List[float]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class _PhysxStepper:
    """Fixed-step PhysX stepping that works both in a Kit app and standalone."""

    def __init__(self, time_step: float):
        from omni.physx import get_physx_interface, get_physx_simulation_interface
        self.dt = time_step
        self.physx = get_physx_interface()
        self.sim = get_physx_simulation_interface()
        self.t = 0.0

    def start(self):
        import omni.timeline
        timeline = omni.timeline.get_timeline_interface()
        if timeline.is_playing():
            timeline.stop()
        self.physx.reset_simulation()
        self.physx.force_load_physics_from_usd()
        self.physx.start_simulation()
        self.t = 0.0

    def step(self):
        self.physx.update_simulation(self.dt, self.t)
        self.t += self.dt

    def pose(self, prim_path: str):
        tf = self.physx.get_rigidbody_transformation(prim_path)
        if not tf or not tf.get("ret_val", False):
            return None
        p = np.array(tf["position"], dtype=np.float64)
        x, y, z, w = tf["rotation"]  # PhysX returns xyzw
        return p, np.array([w, x, y, z], dtype=np.float64)

    def stop(self):
        self.physx.reset_simulation()


def _pose_matrix(p, q_wxyz) -> np.ndarray:
    from scipy.spatial.transform import Rotation as R
    w, x, y, z = q_wxyz
    m = np.eye(4)
    m[:3, :3] = R.from_quat([x, y, z, w]).as_matrix()
    m[:3, 3] = p
    return m


def _relative_transform(p0, q0, p1, q1) -> np.ndarray:
    """T_rel such that T_rel @ T0 = T1 (world frame)."""
    return _pose_matrix(p1, q1) @ np.linalg.inv(_pose_matrix(p0, q0))


def _simulate_window(
    stepper: _PhysxStepper,
    prim_paths: Sequence[str],
    duration: float,
    criterion=None,
    exempt: Iterable[str] = (),
    bbox_diagonals: Optional[Dict[str, float]] = None,
) -> Dict[str, ObjectMotion]:
    exempt = set(exempt)
    init = {}
    for path in prim_paths:
        pose = stepper.pose(path)
        if pose is not None:
            init[path] = pose
    peak_d = {p: 0.0 for p in init}
    peak_r = {p: 0.0 for p in init}
    last = dict(init)
    still_frames = 0
    n_steps = max(1, int(round(duration / stepper.dt)))
    for _ in range(n_steps):
        stepper.step()
        moving = False
        any_unstable = False
        for path, (p0, q0) in init.items():
            pose = stepper.pose(path)
            if pose is None:
                continue
            p, q = pose
            d = float(np.linalg.norm(p - p0))
            r = quat_angle_deg(q0, q)
            peak_d[path] = max(peak_d[path], d)
            peak_r[path] = max(peak_r[path], r)
            if criterion is not None:
                lp, lq = last[path]
                if (np.linalg.norm(p - lp) > criterion.equilibrium_tolerance
                        or quat_angle_deg(lq, q) > criterion.equilibrium_tolerance):
                    moving = True
                if criterion.early_stop_on_unstable and path not in exempt:
                    thr = criterion.displacement_threshold((bbox_diagonals or {}).get(path))
                    if d > thr or r > criterion.max_rotation_deg:
                        any_unstable = True
            last[path] = (p, q)
        if criterion is not None:
            still_frames = 0 if moving else still_frames + 1
            if criterion.early_stop_on_equilibrium and still_frames >= criterion.equilibrium_frames:
                break
            if any_unstable:
                break

    results = {}
    for path, (p0, q0) in init.items():
        p1, q1 = last[path]
        results[path] = ObjectMotion(
            prim_path=path,
            displacement=float(np.linalg.norm(p1 - p0)),
            rotation_deg=quat_angle_deg(q0, q1),
            peak_displacement=peak_d[path],
            peak_rotation_deg=peak_r[path],
            final_position=p1.tolist(),
            final_orientation_wxyz=q1.tolist(),
            initial_position=p0.tolist(),
            initial_orientation_wxyz=q0.tolist(),
            relative_transform=_relative_transform(p0, q0, p1, q1).tolist(),
        )
    return results


def _judge(motion: ObjectMotion, criterion, bbox_diagonal: Optional[float]) -> None:
    if criterion.measure == "peak":
        d, r = motion.peak_displacement, motion.peak_rotation_deg
    else:
        d, r = motion.displacement, motion.rotation_deg
    thr = criterion.displacement_threshold(bbox_diagonal)
    reasons = []
    if d > thr:
        reasons.append(f"moved {d * 100:.1f} cm (limit {thr * 100:.1f} cm)")
    if r > criterion.max_rotation_deg:
        reasons.append(f"rotated {r:.1f} deg (limit {criterion.max_rotation_deg:.1f} deg)")
    motion.stable = not reasons
    motion.reason = "; ".join(reasons)


def describe_motion(m: ObjectMotion) -> str:
    """Short human/LLM-readable description of what happened to an object."""
    if m.initial_position and m.final_position:
        dz = m.final_position[2] - m.initial_position[2]
        if dz < -0.05:
            return f"fell {-dz * 100:.0f} cm ({m.reason})"
        if m.rotation_deg > 30:
            return f"tipped over ({m.reason})"
        if m.displacement > 0.02:
            return f"slid ({m.reason})"
    return m.reason


@dataclass
class StabilityReport:
    protocol: str
    settle: Dict[str, ObjectMotion]
    test: Dict[str, ObjectMotion]
    unstable: List[str]

    def to_dict(self) -> dict:
        return {
            "protocol": self.protocol,
            "unstable": self.unstable,
            "settle": {k: v.to_dict() for k, v in self.settle.items()},
            "test": {k: v.to_dict() for k, v in self.test.items()},
        }

    def settled_relative_transform(self, prim_path: str) -> Optional[np.ndarray]:
        """Total transform (settle) to apply to the layout pose, or None if not settled."""
        m = self.settle.get(prim_path)
        return None if m is None else np.array(m.relative_transform)


def run_stability_test(
    prim_paths: Sequence[str],
    protocol: Optional[PhysicsProtocol] = None,
    exempt: Iterable[str] = (),
    bbox_diagonals: Optional[Dict[str, float]] = None,
    stage: Optional[Usd.Stage] = None,
) -> StabilityReport:
    """Settle (optional) and test the stability of ``prim_paths`` on the current stage.

    ``exempt`` prims are simulated but never reported as unstable (e.g. the
    object being test-placed). The stage is left at its authored poses; use
    ``report.settle[...]`` / ``report.test[...]`` to read the simulated poses.
    """
    import omni.usd

    protocol = protocol or get_active_protocol()
    stage = stage or omni.usd.get_context().get_stage()
    profile, settle_cfg, criterion = protocol.physics, protocol.settle, protocol.criterion
    exempt = set(exempt)
    dt = profile.time_step if profile.define_physics_scene else 1.0 / 60.0
    stepper = _PhysxStepper(dt)

    settle_results: Dict[str, ObjectMotion] = {}
    unstable_settle = set()
    if settle_cfg.enabled:
        set_max_depenetration_velocity(stage, prim_paths, settle_cfg.max_depenetration_velocity)
        stepper.start()
        settle_results = _simulate_window(stepper, prim_paths, settle_cfg.duration)
        for path, m in settle_results.items():
            reasons = []
            if m.displacement > settle_cfg.max_displacement:
                reasons.append(f"moved {m.displacement * 100:.1f} cm while settling")
            if m.rotation_deg > settle_cfg.max_rotation_deg:
                reasons.append(f"rotated {m.rotation_deg:.1f} deg while settling")
            m.stable = not reasons
            m.reason = "; ".join(reasons)
            if reasons and path not in exempt:
                unstable_settle.add(path)
        # Continue the test from the settled state: velocities are already ~0.
        # Restore the profile's depenetration limit for the test window.
        set_max_depenetration_velocity(stage, prim_paths, profile.max_depenetration_velocity)
    else:
        stepper.start()

    test_results = _simulate_window(
        stepper, prim_paths, criterion.duration, criterion, exempt, bbox_diagonals)
    stepper.stop()

    unstable = []
    for path in prim_paths:
        m = test_results.get(path)
        if m is None:
            continue
        _judge(m, criterion, (bbox_diagonals or {}).get(path))
        if path in unstable_settle:
            m.stable = False
            m.reason = "; ".join(filter(None, [settle_results[path].reason, m.reason]))
        if not m.stable and path not in exempt:
            unstable.append(path)
    return StabilityReport(protocol=protocol.name, settle=settle_results, test=test_results, unstable=unstable)
