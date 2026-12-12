---
name: sage-physics-critic
description: Configure, change, add or evaluate SAGE's physics critic. Use it to pick which critic(s) check generated rooms, to define a stability criterion or physics protocol, to plug in another simulator or another paper's stability test, to settle a scene and write back its poses, or to report physical-stability numbers for SAGE scenes.
---

# SAGE physics critic

SAGE simulates every generated room and asks the agent to move or remove
unstable objects. **What "stable" means is not hard-coded.** It is a pluggable
critic, chosen by configuration:

```
SAGE_PHYSICS_CRITIC=isaac:realistic                     # default
SAGE_PHYSICS_CRITIC=isaac:realistic,mujoco:simnetpp     # must pass both
SAGE_PHYSICS_CRITIC=python:my_lab.critics:MyCritic      # your own
SAGE_PHYSICS_CRITIC=/path/to/critics.json               # {"critics": [...], "require": "all" | "any"}
```

Set it in the environment of the SAGE MCP server, or call
`physics_critics.configure(spec)` from Python.

## Where the code is

| Path | What |
|---|---|
| `server/physics_critics/__init__.py` | Registry (`create_critic`, `configure`), `combine`, `run_physics_critics`, `critique_room` |
| `server/physics_critics/base.py` | The interface: `PhysicsCritic`, `CriticReport`, `ObjectResult` |
| `server/physics_critics/isaac_critic.py` | `isaac:<protocol>`, Isaac Sim / PhysX through the MCP extension |
| `server/physics_critics/mujoco_critic.py` | `mujoco:<preset or json>`, MuJoCo + CoACD on the CPU |
| `server/isaacsim/isaac.sim.mcp_extension/isaac_sim_mcp_extension/physics_profiles.py` | Isaac physics protocols (presets, JSON loading; pure Python) |
| `.../isaac_sim_mcp_extension/physics_sim.py` | USD physics authoring and the fixed-step PhysX settle + test |
| `server/physics_writeback.py` | Applies settled transforms to layout objects |
| `server/eval/physics/` | Evaluation and sanity checks (see below) |

All generation paths go through `critique_room(room, scene_dir)`:
- the object placement planner (4 call sites);
- the movement planner (3 call sites);
- the agent tool `room_physics_critic` in `server/layout_core.py` (shared by all layout servers).

`critique_room` writes the room JSON, runs the configured critics, combines
their verdicts, and writes the settled poses of stable objects back to the room.

Two Isaac-only paths are not routed through the critics yet:
- the candidate screening in `objects/object_on_top_placement.py`
  (`test_object_placements_in_single_room`);
- the group test in `objects/object_augmentation.py`.

Both use the active Isaac protocol.

## Rule 1: generate and evaluate with the same critic

Scenes are only as stable as the critic that checked them. If you report
numbers under a stricter test, generate with that test too. Otherwise the
comparison measures the mismatch, not the method. Never hard-code physics
parameters anywhere else; put them in a protocol or a critic.

## Built-in critics

| Spec | Use for |
|---|---|
| `isaac:realistic` (default) | Normal generation. μ = 0.5, PhysX defaults otherwise, 3 s settle with pose write-back, then 5 s with limits 1 cm / 5°. |
| `isaac:realistic_strict` | 10 s, 5 mm / 0.01 rad after settling. |
| `isaac:scenesmith_like`, `isaac:simnetpp_like`, `isaac:embodiedstudio_like`, `isaac:rest3d_like` | Rough Isaac approximations of other papers' thresholds. They are not their evaluators. PhysX convex decomposition (`simnetpp_like`) is far coarser than CoACD and is much harsher. |
| `isaac:sage_legacy_critic`, `isaac:sage_legacy_eval` | Reproducing SAGE v1 paper numbers only. Unrealistic; see `references/legacy-physics-audit.md`. |
| `isaac:/path/protocol.json` | Custom Isaac protocol (below). |
| `mujoco:simnetpp` | SimNet++-style test: MuJoCo defaults, CoACD (threshold 0.05), 10 s, 5 mm / 0.01 rad. Matches the reference MuJoCo evaluation: the same 11 unstable objects on SAGE-10k `fef15043`, and 192 vs 193 of 290 objects stable over 5 scenes. Needs `pip install mujoco coacd`. |
| `mujoco:/path/settings.json` | `{"base": "simnetpp", "duration": 5, "max_displacement": 0.01, "friction": [0.5, 0.005, 0.0001], "collision": "hull"}`. Fields are the `MujocoSettings` names. |

**Cost.** CoACD takes 1–5 min per new mesh. Results are cached in
`<scene_dir>/.physics_cache/` per source mesh in its local frame, so moving an
object does not recompute them. The first check of a fresh room is slow. Later
checks took 6–21 s for rooms of 27–86 free objects.

**Combining critics.** Use `require: "all"` (the default) to make scenes robust
to collision geometry. Exact SDF contact (Isaac) and convex pieces (MuJoCo)
disagree for objects inside shelves or cabinets, because the convex pieces fill
the compartments. Settled poses are taken from the first critic that settles
(Isaac).

## Isaac protocols

An Isaac protocol has three parts:

| Part | Holds |
|---|---|
| `PhysicsProfile` | friction, restitution, damping, velocity caps, solver, time step, collision approximation, mass source |
| `SettleConfig` | optional settling pass before the test; settled poses are written back to the layout |
| `StabilityCriterion` | test duration, displacement and rotation thresholds, `final` or `peak` measurement |

A custom protocol is a JSON file that overrides fields of a base preset:

```json
{
  "base": "realistic",
  "name": "my_lab_protocol",
  "physics": {"static_friction": 0.4, "dynamic_friction": 0.35, "time_step": 0.005},
  "settle": {"duration": 5.0, "max_displacement": 0.03},
  "criterion": {"duration": 10.0, "max_displacement": 0.005, "max_rotation_deg": 1.0, "measure": "peak"}
}
```

Details:
- An unknown field raises an error that lists the valid names.
- Values are in SI units; velocity caps are in m/s and deg/s.
- `None` keeps the PhysX default.
- `SAGE_PHYSICS_PROTOCOL` sets the protocol for Isaac-only paths that do not go
  through the critics: candidate screening and augmentation.

## Adding your own critic

1. Subclass `PhysicsCritic` and implement
   `evaluate(room_json_path, scene_dir) -> CriticReport`.
   - `room_json_path` is `asdict(models.Room)`.
   - Object meshes are at `<scene_dir>/<source>/<source_id>.ply`, in the
     local frame.
   - The pose is world = T(position) · Rz·Ry·Rx(rotation, degrees) · local,
     z-up, in meters.
   - Weld `place_id == "wall"` objects; judge the free bodies.
2. Fill `CriticReport.objects[obj_id] = ObjectResult(stable, displacement,
   rotation_deg, reason)`.
   - Keep `reason` short and agent-readable ("fell 40 cm", "slid 3 cm"). The agent
     sees it in the fix-up prompt.
   - Return `settled_transforms` only if your critic settles the scene; they are
     4x4 world-frame deltas.
   - On failure, return `CriticReport(name, error=...)` instead of raising.
3. Use it with `SAGE_PHYSICS_CRITIC=python:your.module:YourCritic`. To make it
   built in, add it to `_BUILTIN` in `physics_critics/__init__.py`.
4. Validate it:
   - On a known layout, compare against the reference implementation of the
     criterion.
   - Render the failures and look at them: wrong axes, units or poses still
     produce clean-looking numbers.
   - For Isaac protocols, also run `server/eval/physics/sanity_checks.py`
     (slope, toppling and free fall have analytic answers).

## Evaluating layouts

| Script | Does |
|---|---|
| `server/eval/physics/eval_critics.py --critic <spec> --out <dir> layouts...` | Any critic, any layout. Writes per-room verdicts and `summary.csv`. |
| `server/eval/physics/eval_stability.py --layouts ... --protocols ... --render` | Standalone Isaac Sim (no MCP), several protocols. Writes settled layouts and renders. |
| `server/eval/physics/aggregate.py <out>` | Pooled, scene-mean and median stability, and failure modes. |
| `server/eval/physics/sanity_checks.py` | Analytic checks of an Isaac protocol. |

Report the object count per scene next to the stability ratio: removing
objects also raises stability.

## Things that silently skew results

- **Friction must reach PhysX.** Friction authored with `UsdPhysics.MaterialAPI`
  directly on a collider prim is ignored. Use a bound physics material
  (`material_binding="bound_material"`, the default).
- **Denominator.** Count free bodies only; wall-mounted objects are welded.
- **Initial interpenetration.** Unresolved penetration is pushed apart at t = 0,
  and that motion counts as instability. Settling with write-back fixes this,
  but only for the collision geometry it settled with.
- **Collision geometry.** Convex decompositions (CoACD, V-HACD, PhysX) fill
  concave spaces and can extend several mm past the visual mesh. Objects
  resting inside containers fail there even when they are visually clear.
- **Where displacement is measured.** Measure at the object's own frame or
  bbox center. A frame at the world origin turns a tiny rotation into
  centimeters of "displacement". SceneEval's baseline path does this, because it
  loads meshes pre-transformed to world coordinates.
- **Time step.** Isaac protocols author an explicit physics scene and step
  PhysX at that fixed `dt`, independent of the app's frame rate.
