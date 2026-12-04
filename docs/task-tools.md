# Optional Task-Local Tools

Task-local tools are **disabled by default** and are enabled only when explicitly requested via CLI flag or environment variable.

## Hang Mugs — Landmark Measurement

Enable with `--enable-task-geometry` (or `ROBOICL_TASK_GEOMETRY=hang_mugs`):

```bash
"$ROBOICL_POLICY_PYTHON" -m roboicl.run hang_mugs --shots 1 --seed 0 \
  --profile /path/to/profile.json --enable-task-geometry
```

When enabled, `act` supports an optional `mode=measure` call that accepts model-selected head/wrist landmarks (`actions=null`) and returns advisory handle/peg offsets and alignment axes without consuming simulator steps. The subsequent reply at the same observation uses `mode=move`.

## Pour Balls into Vase — Route Preview and Execution

Enable with `--enable-route-tools` (or `ROBOICL_POUR_VARIANT=R`):

```bash
"$ROBOICL_POLICY_PYTHON" -m roboicl.run pour_balls_into_vase --shots 1 --seed 0 \
  --profile /path/to/profile.json --enable-route-tools
```

In addition to `act`, this exposes four task-local functions (detailed in [roboicl/pour_route/interface.md](../roboicl/pour_route/interface.md)):

| Function | Description |
|---|---|
| `icl_pour_measure_table` | Estimates table geometry from calibrated RGB |
| `icl_pour_measure_rim` | Fits the container opening from model-selected image points |
| `icl_pour_plan_route` | Validates a grasp–carry–pour–restore–release–home trajectory preview |
| `icl_pour_execute_route` | Executes the validated cached route once and returns a phase-level receipt |

Planning validates kinematics prior to execution; stale plans or ordinary `act` motions invalidate cached routes. Provider calls keep the standard 105 s request budget, with a 230 s outer RPC timeout for multi-step route execution.

## Visual-Feedback Presets

Opt-in presets for calibrated two-view triangulation, head-camera gripper projections, and depth estimation are located under `configs/experimental/visual_feedback/`. See [docs/visual-feedback.md](visual-feedback.md).
