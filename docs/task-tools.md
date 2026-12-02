# Task tools and guidance

Task-specific instructions are loaded from `configs/tasks/<task>.json` into the opening `TASK NOTE` paragraph. The runtime task instruction and public task documentation remain separate. Shared system instructions, task horizons, and task-specific motion limits use the same composition path.

Task notes describe manipulation strategy; tool schemas and usage instructions are supplied separately by the policy.

## Hang Mugs

`configs/tasks/hang_mugs.json` enables `icl_task_geometry_kind=hang_mugs`. The single `act` tool accepts `mode`, `icl_task_geometry`, `actions`, and `execution_note`.

- `mode=measure` supplies visible, normalized head/wrist landmarks and `actions=null`. It returns advisory handle/peg offsets, aperture geometry, and alignment axes without consuming simulator steps.
- The next reply at the same observation must use `mode=move`. Measurement cannot follow another measurement at that observation.
- The model retains responsibility for point identity, grasping, clearance, support verification, and motion. Missing or uncertain geometry does not establish a safe insertion.

The measurement and subsequent action share one provider request deadline. To run without landmark assistance, set `ROBOICL_TASK_GEOMETRY=` for that command.

Prepare a provider profile with its endpoint and model as described in the
[README](../README.md#run), then run:

```bash
"$ROBOICL_POLICY_PYTHON" -m roboicl.run hang_mugs --shots 1 --seed 0 \
  --profile /path/to/profile.json
```

## Pour Balls into Vase

`configs/tasks/pour_balls_into_vase.json` enables `icl_pour_variant=R`. In addition to ordinary `act`, it exposes four task-local functions:

| Function | Behavior |
|---|---|
| `icl_pour_measure_table` | Estimate table geometry from calibrated RGB |
| `icl_pour_measure_rim` | Fit an opening from model-selected image geometry |
| `icl_pour_plan_route` | Check a complete grasp/carry/pour/restore/release/home route |
| `icl_pour_execute_route` | Execute the cached route once, from its validated starting state |

The model supplies object identity and visible geometry. The tools do not read simulator object truth or reward state. Planning checks the full route before dispatch; stale plans and changed starting states are rejected. An ordinary movement invalidates a cached plan.

Execution uses native simulator steps and reports each executed action to the policy. The final receipt distinguishes completed phases, interruption, upright restoration, release, and return home. Motion completion does not establish that balls entered the vase; inspect fresh RGB. Partial execution remains part of the episode and must not be blindly repeated.

Provider calls retain their 105-second budget. The task's outer RPC allowance is 230 seconds to cover native route execution; other tasks keep the standard 120-second RPC allowance. To disable route tools for a command, set `ROBOICL_POUR_VARIANT=`.

```bash
"$ROBOICL_POLICY_PYTHON" -m roboicl.run pour_balls_into_vase --shots 1 --seed 0 \
  --profile /path/to/profile.json
```

The exact model-facing interface is [documented here](../roboicl/pour_route/interface.md).

## Visual-feedback presets

`configs/experimental/visual_feedback/` contains three independently selectable modes: model-estimated depth, conditional triangulation, and triangulation with head-camera gripper projections. See [visual feedback](visual-feedback.md) for image coordinates, calibration, refusal handling, and deadlines.

The final task notes cover grasp retention, handover, contact alignment, supported release, visual completion checks, and recovery. To customize a task, edit its `task_note`; do not change shared instructions to work around a task-local issue.
