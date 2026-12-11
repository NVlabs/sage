# Audit: the physics settings used by SAGE v1

This is what SAGE v1, the arXiv paper release, configured in Isaac Sim 4.2. The
numbers were measured with `server/eval/physics/sanity_checks.py`. They can be
reproduced with the `sage_legacy_critic` and `sage_legacy_eval` presets.

## What was authored on every object

The settings were applied in `convert_mesh_to_usd`. The same code was copied
into the SAGE-10k `kits/isaacsim_utils.py`.

| Parameter | SAGE v1 | PhysX default | Effect actually measured |
|---|---|---|---|
| static / dynamic friction | 1e20 | 0.5 | **No effect.** The value was set with `UsdPhysics.MaterialAPI` directly on the collider prim, without a physics-material binding, so PhysX ignored it. Results are identical to μ = 0.5. |
| linear / angular damping | 10 / 10 | 0 / 0.05 | Strongly slows every motion. A box on a 30° slope with μ = 0.5 slides 0.12 m in 2 s instead of 1.32 m. |
| max linear velocity | 0.5 m/s | unlimited | In free fall a box drops 0.22 m in 0.475 s instead of 1.10 m. |
| max angular velocity | 0.5 | ~5730 deg/s | Slows toppling but does not prevent it. A tall box tilts 43.9° in 3 s instead of 70°. |
| max depenetration velocity | 50 m/s | 3 m/s | Interpenetrating objects are pushed apart violently. |
| physics scene | not authored | 60 Hz | The time step followed the Kit app's update rate. |
| door hinge | damping 10, velocity caps, 255 solver iterations, friction 2.0 set the same ignored way | — | — |

## How "stable" was judged

| Setting | Generation critic | Paper eval (`eval/eval_physics.py`) |
|---|---|---|
| duration | up to 2000 frames (33 s); stops early when everything is at rest or one object is unstable | 120 frames (2 s) |
| unstable if | final displacement > **0.2 m** or rotation > **8°** | same |
| denominator | — | every non-architectural object, including wall-mounted objects that are welded to the wall and cannot move |

## Why these settings matter

- **Loose thresholds.** 0.2 m and 8° are 20–40× looser than what other papers
  use: SceneSmith 1 cm / 0.1 rad, SimNet++ 5 mm / 0.01 rad, EmbodiedStudio about
  1–2 cm peak / 0.1 rad.
- **Slowed motion.** Damping plus the velocity caps slow falling and sliding by
  about 5×. Inside a 2 s window, many failures therefore stay under 0.2 m.
- **Initial interpenetration is never resolved.** Evaluators that run unmodified
  physics see objects pushed apart at t = 0, and that motion counts as
  instability.
- **Inflated denominator.** Welded wall objects are always "stable", which raises the
  stability ratio.

Robotics users who load SAGE-10k with the released kit get the same damping and
velocity caps. Policies trained in those scenes learn in unrealistic physics.
Use the `realistic` profile instead; see `../SKILL.md`.
