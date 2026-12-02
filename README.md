<h1 align="center">MXI-RoboICL</h1>
<p align="center"><em>Geometry-Aware Embodied In-Context Learning</em></p>
<p align="center"><a href="https://mxiteam.github.io/roboicl/">Project page</a> · <a href="docs/benchmark.md">Results</a> · <a href="docs/task-guidance.md">Task guidance</a> · <a href="docs/task-tools.md">Task tools</a></p>

![Benchmark performance](images/teaser_benchmark.png)

MXI-RoboICL controls a bimanual robot with a frozen multimodal model, expert demonstrations, and feedback from its own actions. It combines demonstration-focused context allocation, observation-bound camera geometry, and projected gripper references. No robot-specific training or robot checkpoint is required.

The core policy observes left-wrist, head, and right-wrist RGB together with robot proprioception, then predicts bounded Cartesian action chunks. Demonstrations and live interactions share the `observation -> action -> receipt -> observation` format. Camera poses stay bound to their images; execution receipts distinguish completed actions from rejected or discarded predictions.

## Results

The paper reports 34 non-Open tasks, with 20 scored layouts per task (680 total).

| Category | Tasks | Scored layouts | MXI-RoboICL |
|---|---:|---:|---:|
| Generalization | 12 | 240 | 61.96 |
| Precision | 8 | 160 | 72.13 |
| Long-Horizon | 8 | 160 | 71.53 |
| Memory | 6 | 120 | 98.33 |
| **Four-category overall** | **34** | **680** | **75.99** |

Tasks are weighted equally within categories; categories are weighted equally overall. The historical eight-task Open mean is **73.13**, giving **75.41** across five categories. These published results describe the stated benchmark configuration; optional tools or alternative prompts change that configuration. See [aggregate results and evaluation scope](docs/benchmark.md).

## Installation

Full simulation requires **Linux, an NVIDIA GPU, CUDA/Vulkan, and Isaac Sim 5.1**. The policy and simulator use separate Python environments because their dependency constraints differ. Use Python **3.11** for the policy environment. Offline tests also run on macOS without Isaac Sim or an API key.

```bash
# Set REPOSITORY_URL to the Git URL of the repository you are using.
git clone --recurse-submodules "$REPOSITORY_URL" MXI-RoboICL
cd MXI-RoboICL
```

For an existing checkout, run `git submodule update --init --recursive`. The four public dependencies are pinned in `configs/upstream.lock.json`; the runner checks their revisions and clean working trees before launch.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r setup/requirements-policy.txt

export ROBOICL_POLICY_PYTHON="$PWD/.venv/bin/python"
export ROBOICL_SIM_PYTHON=/path/to/isaac-sim-environment/bin/python
export ROBOICL_DATA_ROOT="$PWD/data"
export ROBOICL_RESULTS_ROOT="$PWD/results"
source setup/paths.sh  # Bash

"$ROBOICL_SIM_PYTHON" -m pip install -r setup/requirements-sim.txt -c setup/constraints-sim.txt
```

Install Isaac Sim and the pinned IsaacLab/cuRobo dependencies in the simulator environment first. `requirements-sim.txt` supplies direct adapter dependencies, not the simulator itself. If that environment requires its own C++ runtime, set `ROBOICL_SIM_LD_PRELOAD=/path/to/environment/lib/libstdc++.so.6`.

## Assets and demonstrations

Fetch the frozen public RoboDojo asset tree into an external Git LFS cache:

```bash
"$ROBOICL_POLICY_PYTHON" setup/fetch_assets.py --data-root "$ROBOICL_DATA_ROOT" --cache /path/to/robodojo-asset-cache
```

For one-shot tasks, install exactly one raw HDF5 demonstration under `data/runtime-data/<task>/train/episode_*.hdf5`. Choose a demonstration from the public [RoboDojo dataset](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo) or supply your own compatible recording. Demonstrations and generated bundles remain outside version control.

The runner hashes the HDF5, samples uniform non-overlapping action windows, and validates numerical actions, images, and observation-bound calibration. To enforce an externally maintained reference selection, pass both `--enforce-reference-selection` and `--reference-archive /path/to/manifest.json`; the manifest must declare each task's source SHA256 and selected action windows under `one_shot_references`.

To build a reference bundle separately:

```bash
"$ROBOICL_POLICY_PYTHON" -m roboicl.reference build \
  --task "$TASK" --source "$SOURCE_HDF5" \
  --source-id "runtime-data/$TASK/train/$(basename "$SOURCE_HDF5")" \
  --source-sha256 "$SOURCE_SHA256" --output /path/to/reference-bundle \
  --horizon "$H" --chunks 18
```

## Run

The default one-shot protocol uses J18/B6: 18 demonstration transitions and six live-memory blocks, using at most 48 of the 50 context images. Prediction and execution horizons are fixed per task by `configs/adaptive_horizons.json`. Task notes, instruction aliases, and motion-limit overrides live in `configs/tasks/`, composed after the shared harness and profile.

After preparing assets and demonstrations, preflight without starting Isaac Sim or contacting a model:

```bash
"$ROBOICL_POLICY_PYTHON" -m roboicl.run fill_pen_holder --shots 1 --seed 0 --dry-run
```

This validates inputs, configuration, interpreters, dependency revisions, and generated evaluator commands. It reports pending reference generation when a bundle will be built at runtime.

Run the official evaluator:

```bash
cp configs/protocols/one_shot_j18_b6.json /path/to/profile.json
# Set endpoint and model in /path/to/profile.json for your Responses API provider.
export ASTRA_API_KEY=your-provider-key
"$ROBOICL_POLICY_PYTHON" -m roboicl.run fill_pen_holder \
  --shots 1 --seed 0 --gpu 0 --profile /path/to/profile.json
```

Bundled profiles are provider-neutral templates: replace `https://api.example.com/v1/responses` and `your-model` before inference. Standard profiles omit provider-specific cache extensions. The `*_cache_extensions.json` templates enable optional cache fields and require a provider that supports them. `--model` or `ASTRA_MODEL` can override the model. The selected profile owns the endpoint; inherited `ASTRA_ENDPOINT` does not replace it.

Zero-shot runs use J0/B25 and need no demonstration. Configure a copy of
`configs/protocols/zero_shot_b25.json` with your provider:

```bash
"$ROBOICL_POLICY_PYTHON" -m roboicl.run align_blocks --shots 0 --seed 0 --gpu 0 --profile /path/to/zero-shot-profile.json
```

Use `--variant random` for random scenes and `--official-layout-id N` for one layout through the official evaluator. Omitting the layout ID runs the complete native layout list. `--layout N` is the separate development entry.

```text
roboicl.run -> RoboDojo/scripts/eval_policy.sh -> src/eval_client/main.py
            -> XPolicyLab/policy/RoboICL/deploy.py -> roboicl.rollout
```

The evaluator runs one environment per process and owns scoring, termination, and resume behavior. Exit code zero means evaluation completed; read evaluator result files for task success. Runtime logs and generated result JSON stay in the results directory, outside version control.

## Optional tools and prompts

- **Hang Mugs:** calibrated handle/peg measurement inside `act`, followed by motion from the same observation.
- **Pour Balls into Vase:** table measurement, rim fitting, complete route planning, and one-time execution of a checked cached route.
- **Visual feedback:** model-estimated depth, conditional triangulation, and head-camera gripper projections.
- **Task notes:** [20 tasks have dedicated guidance](docs/task-guidance.md) for alignment, grasping, release, and recovery, loaded directly from their task configurations.

Hang Mugs and Pour Balls into Vase enable their task-local tools in their task configurations. The three visual-feedback modes are opt-in. The published core benchmark uses its stated single-act configuration; the task-tool settings are separate configurations. See [task tools and prompts](docs/task-tools.md) and [visual feedback](docs/visual-feedback.md).

## Offline tests

Only RoboDojo and XPolicyLab are needed; IsaacLab, cuRobo, simulator assets, and an API key are not required:

```bash
git submodule update --init third_party/RoboDojo
git -C third_party/RoboDojo submodule update --init XPolicyLab
python -m pip install -r setup/requirements-test.txt
python -m pytest tests -q
```

Tests cover prompting, references, camera geometry, memory/image limits, IK rejection, route planning and execution receipts, WebSocket transport, and local HTTP/TLS deadline behavior. The suite blocks external network connections. Full benchmark evaluation requires the simulator setup.

## Layout

```text
roboicl/        policy, reference builder, runner, and task-local tools
configs/        task contracts, protocols, source hashes, and optional notes
setup/          dependency pins, asset fetching, and environment paths
tests/          offline functional and integration tests
docs/           benchmark results and tool interfaces
third_party/    pinned public simulator/evaluator dependencies
```

## Credits and license

MXI-RoboICL builds on [RoboICL](https://arxiv.org/abs/2609.34261) and [RoboDojo](https://github.com/Mosi-AI/RoboDojo). Project-owned code is licensed under [MIT](LICENSE), except the task-local route implementation, which retains its [Apache-2.0 license](roboicl/pour_route/LICENSE). Third-party dependencies and benchmark assets retain their own licenses and terms.
