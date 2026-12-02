# Optional explicit depth, triangulation, and Head projection

These are opt-in policy features on the policy implementation. Existing
profiles and defaults retain the original act schema and prompting. The presets
share a task-independent grasp/carry/place/recovery prompt, 1-shot J12/B12,
the same model, and all three RGB cameras. No task notes are changed.

| Preset under `configs/experimental/visual_feedback/` | Explicit depth | Conditional triangulation | Head marks |
|---|---:|---:|---:|
| `depth.json` | yes | no | no |
| `tri.json` | no | yes | no |
| `headtri.json` | no | yes | yes |

For example, after the main README's installation and asset preparation:

```bash
cp configs/experimental/visual_feedback/tri.json /path/to/visual-profile.json
# Configure endpoint and model in the copied profile.
"$ROBOICL_POLICY_PYTHON" -m roboicl.run insert_tubes \
  --shots 1 --seed 0 \
  --profile /path/to/visual-profile.json --dry-run

"$ROBOICL_POLICY_PYTHON" -m roboicl.run insert_tubes \
  --shots 1 --seed 0 \
  --profile /path/to/visual-profile.json
```

Copy the chosen preset and configure its endpoint and model as described in the README.
Select the configured copy with `--profile`. The launch chain remains the runner's
`roboicl.run -> scripts/eval_policy.sh -> main.py -> deploy -> rollout`.
Do not pass `--layout` for official full-task evaluation; see the main README.
The presets omit unsupported provider cache extensions. Set `ASTRA_API_KEY` as described in the README. Offline tests require no API key or GPU.

## Input geometry and image coordinates

When any feature is on, rollout captures only camera intrinsics, current camera
poses, and whitelisted robot state alongside each RGB observation. It does not
request depth images, object poses, masks, detections, or task/reward information.
Wrist camera poses are refreshed per observation, not copied from an initial
frame. This capture does **not** certify RGB/renderer/proprioception timestamp
synchronization.

`observation_id` is an opaque episode/step/RGB/state/calibration-bound identity.
Current `view_specs` lists camera tile dimensions, scaled K, camera-to-environment
T, and `layout_offset_uv`. K already matches the displayed camera tile. Pixels
are continuous `[column,row]` from the tile's top-left, not from a whole triptych.
For the runner's native 640x480 triptych, offsets are left wrist `[0,0]`, Head `[640,0]`,
right wrist `[1280,0]`. Thumbnail K is scaled to the actual full-frame thumbnail.
Coordinates from old compressed boundary collages are never valid current inputs.
The existing causal TRAIN/LIVE packing and progress metadata remain in place.

If calibration fails validation, images remain usable and `view_specs` reports
calibration unavailable. Triangulation then rejects rather than inventing geometry.
Raw archived RGB and TRAIN files are never overwritten. Rendering is cached once
per observation in the episode; repeated payload construction reuses the result.

## Head projection

`include_head_gripper_projection=true` draws L/magenta and R/yellow crosses on a
copy of Head RGB only. The centre is the nominal point 0.150 m along link6 +X,
using the same nominal reference point as the wrist projections. It is not a
measured contact centre, object point, occlusion test, or successful-grasp signal.
Out-of-frame/behind-camera marks are omitted. Optional failures use unmarked RGB.
TRAIN marks use only the matching checked TRAIN Head calibration and historical
state; missing TRAIN calibration produces an explicit unavailable block, never a
substitute LIVE matrix. LIVE uses current observation calibration/state.

Head projections complement the existing wrist overlays and pad lines.
Both use observation-bound camera calibration.

## Triangulation protocol: original act is unchanged

`include_conditional_triangulation=true` permits one plain assistant JSON message
before act at the current observation. This is **not** a second tool:

```json
{"type":"localization_request","observation_id":"COPY_CURRENT_ID","target":"visible tube tip","pixels":{"cam_head":[220,237],"cam_left_wrist":[402,410]}}
```

The model chooses the same visible physical feature in exactly two current views.
There is no detector, automatic corner selection, or mandatory viewing motion.
The host validates the request and computes two-ray least squares locally, with
positive depth, ray-angle, conditioning, <=2 px reprojection, <=0.02 m ray-gap,
and <=0.02 m coordinatewise +/-1 px sensitivity checks. These are rejection
bounds, not accuracy guarantees or statistical confidence intervals.

The result (or rejection) returns as `localization_result`. The next model
response must use original `act(actions, execution_note)` from the SAME observation.
The query consumes zero simulator steps but adds a paid API request. Direct act
is always allowed when no query is needed. A second query at the same observation,
mixed text+act output, or stale identity cannot execute the proposed motion.
Accepted coordinates and offsets to nominal gripper centres are advisory: no
local controller automatically converts them into grasp/motion commands.

## Explicit depth protocol: opt-in act schema extension

`require_depth_estimates=true` changes only this profile's act schema:

```text
act(actions, execution_note, observation_id, depth_estimates)
```

`depth_estimates` is a nonempty list (bounded to 32 entries); each item has exactly:

```json
{"object":"visible object label","camera":"cam_head","pixel_uv":[220,237],"depth_m":0.45}
```

Depth is the model's estimated positive **optical-axis Z in metres**, not Euclidean
range or measured depth. Cover the current interaction object; during placement
include the destination. Both arm action vectors remain mandatory. Coverage follows
the actual interaction, not one estimate per arm. A declaration applies to the
current decision, not every future state in its predicted chunk.

The host checks identity, exact fields, labels, current cameras, finite numeric
values, tile bounds, and positive Z **before** accepting the tensor. It cannot
verify accuracy, semantic identity, object coverage, contact, or collision freedom.
No depth backprojection, ground-truth comparison, or action adjustment is performed.
The model still generates actions from RGB, calibration and proprioception.
Historical TRAIN acts remain original and are explicitly exempt from LIVE fields;
no synthetic depth labels are added to reference trajectories.

If current evidence is insufficient, the model may safely decline:

```json
{"type":"depth_unavailable","observation_id":"COPY_CURRENT_ID","reason":"target is occluded"}
```

This ends inference with zero new policy motion, preserving the existing official
failure/safety handling. It does not open grippers, restart the episode, or assign
a fabricated score. Invalid acts follow the runner's bounded observed-state recovery;
local recovery holds are explicitly logged and never given fake depth declarations.
Depth and triangulation are separate experiment modes; simultaneous enabling is
rejected rather than silently contaminating the comparison.

## Timing, budgets and evidence

Query and subsequent act share one 105 s decision allowance within the existing
120 s native RPC limit. A transport deadline covers connection/headers/body reads.
A late HTTP result is quarantined; no further POST is allowed until its worker
exits. Recovery holds preserve observed joint/gripper targets and consume a native
step; a localization calculation itself consumes none. Nonretryable HTTP errors,
including 402, stop further requests on that model instance. No account or model
fallback is introduced. The configured run, request and consecutive-failure limits apply.

Logs retain actual requests/responses and additionally include camera calibration,
Head projections, localization results/counts, depth declarations/rejections, and
transport quarantine events. `triangulation_ok` means geometry passed checks;
`syntax_valid` for depth means declaration validation only. Neither means that
the model used the information or that task performance improved. Offline checks
do not establish task performance; evaluate the selected preset in the simulator
for that purpose.

## Offline verification

Initialize the pinned RoboDojo and XPolicyLab submodules, install `setup/requirements-test.txt`,
then run:

```bash
python -m pytest tests -q
git diff --check
```

The tests exercise payload construction/parsing and the host action
validator; provider replies are supplied offline. They cover legacy-off behavior,
Head coordinates/RGB immutability, checked TRAIN provenance, triangulation rejection,
query->act accounting, declaration refusal/validation, stale identity, duplicate
JSON keys, whole-decision deadlines, late-result quarantine, and fatal HTTP 402.
