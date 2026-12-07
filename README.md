<h1 align="center">MXI-RoboICL</h1>
<p align="center"><em>Geometry-Aware Embodied In-Context Learning</em></p>
<p align="center">
  <a href="https://nicoxdav.github.io/agp-trajectory-replay/roboicl/">Project Page</a> ·
  <a href="https://nicoxdav.github.io/agp-trajectory-replay/roboicl/MXI-RoboICL.pdf">Paper (PDF)</a> ·
  <a href="docs/benchmark.md">Results</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#offline-tests">Offline Tests</a>
</p>

![MXI-RoboICL overview](images/method_overview.png)

**MXI-RoboICL** controls a bimanual robot using a frozen vision-language model conditioned on a single visual demonstration and closed-loop execution feedback—without robot-specific pretraining or fine-tuning.

It introduces three input designs on top of the shared `observation -> action -> receipt -> observation` closed-loop interface:
- **Demonstration-focused context allocation (18/6):** Shifts a fixed 24-transition one-shot budget from 12/12 to 18 demonstration and 6 online transitions while retaining temporal anchors and recent execution receipts.
- **Observation-bound camera geometry:** Pairs every retained wrist image—across demonstrations and live rollouts—with its capture-time camera extrinsics and proprioceptive state.
- **Visual and numerical grasp references:** Marks the nominal grasp center and inner finger-pad edges in each wrist view. The policy receives their pixel coordinates, the 3D grasp center, and the distance between the pads.

By default, `roboicl.run` runs the shared one-shot **J18/B6** geometry-aware `act` policy with **no task-specific notes and no task-local tools**.

---

## Results

RoboDojo progress scores for GPT-6 Astra across 34 core tasks, with 591 scored layouts.

![Benchmark performance](images/teaser_benchmark.png)

| Category | Tasks | Scored layouts | MXI-RoboICL |
|---|---:|---:|---:|
| Generalization | 12 | 224 | 61.95 |
| Precision | 8 | 150 | 72.13 |
| Long-Horizon | 8 | 123 | 71.48 |
| Memory | 6 | 94 | 98.15 |
| **Four-category overall** | **34** | **591** | **75.93** |

The eight zero-shot Open tasks average **73.13**, bringing the five-category mean to **75.37** across 42 tasks. On the 22 non-Open tasks shared with RoboICL v1, the three-category mean rises from **50.88 to 80.58 (+29.71 points)**. On the 17 tasks both systems evaluated, it rises from **64.73 to 81.53 (+16.80 points)**. See [benchmark results](docs/benchmark.md) for the scoring protocol.

---

## Quick Start

### 1. Installation

Full simulation requires **Linux, an NVIDIA GPU (CUDA/Vulkan), and Isaac Sim 5.1**. The policy (Python 3.11) and simulator run in separate Python environments; offline tests also run on macOS without Isaac Sim or an API key.

```bash
git clone --recurse-submodules https://github.com/NicoXDav/MXI-RoboICL.git
cd MXI-RoboICL
```

For an existing checkout, initialize the pinned submodules (`configs/upstream.lock.json`):

```bash
git submodule update --init --recursive
```

Set up the policy environment and install the simulator adapter dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r setup/requirements-policy.txt

export ROBOICL_POLICY_PYTHON="$PWD/.venv/bin/python"
export ROBOICL_SIM_PYTHON=/path/to/isaac-sim-environment/bin/python
export ROBOICL_DATA_ROOT="$PWD/data"
export ROBOICL_RESULTS_ROOT="$PWD/results"
source setup/paths.sh

"$ROBOICL_SIM_PYTHON" -m pip install -r setup/requirements-sim.txt -c setup/constraints-sim.txt
```

*(Install Isaac Sim and the pinned IsaacLab/cuRobo dependencies in the simulator environment first. If required by your system, set `ROBOICL_SIM_LD_PRELOAD=/path/to/environment/lib/libstdc++.so.6`.)*

### 2. Assets and Demonstrations

Fetch the pinned RoboDojo asset tree:

```bash
"$ROBOICL_POLICY_PYTHON" setup/fetch_assets.py \
  --data-root "$ROBOICL_DATA_ROOT" \
  --cache /path/to/robodojo-asset-cache
```

For one-shot tasks, place one raw HDF5 demonstration from the [RoboDojo dataset](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo) under:

```text
data/runtime-data/<task>/train/episode_*.hdf5
```

At launch, the runner samples 18 non-overlapping action windows across the demonstration, from the first window to the last one that satisfies the action limits. It checks the images and their capture-time calibration.

### 3. Run Evaluation

Copy a provider-neutral protocol template and set your Responses API `endpoint` and `model`:

```bash
cp configs/protocols/one_shot_j18_b6.json /path/to/profile.json
export ASTRA_API_KEY=your-provider-key
```

Run a preflight check (no simulator or API calls):

```bash
"$ROBOICL_POLICY_PYTHON" -m roboicl.run fill_pen_holder \
  --shots 1 --seed 0 --profile /path/to/profile.json --dry-run
```

Launch evaluation:

```bash
# One-shot (default J18/B6, shared act interface)
"$ROBOICL_POLICY_PYTHON" -m roboicl.run fill_pen_holder \
  --shots 1 --seed 0 --gpu 0 --profile /path/to/profile.json

# Zero-shot Open tasks (J0/B25)
cp configs/protocols/zero_shot_b25.json /path/to/zero-shot-profile.json
"$ROBOICL_POLICY_PYTHON" -m roboicl.run align_blocks \
  --shots 0 --seed 0 --gpu 0 --profile /path/to/zero-shot-profile.json
```

Use `--variant random` for randomized layouts and `--official-layout-id N` to evaluate a single layout (omit it to run the full layout set).

---

## Optional Extensions

All optional extensions are **disabled by default** and can be enabled independently when desired:

- **Task notes (`--task-note`):** Includes an optional short task instruction available for 15 core tasks ([docs/task-guidance.md](docs/task-guidance.md)).
- **Task-local tools (`--enable-task-geometry` / `--enable-route-tools`):** Opt-in handle/peg measurement for `hang_mugs` and route preview/execution for `pour_balls_into_vase` ([docs/task-tools.md](docs/task-tools.md)).
- **Visual-feedback presets:** Opt-in calibrated two-view triangulation, head-camera gripper projections, and depth-estimation presets under `configs/experimental/visual_feedback/` ([docs/visual-feedback.md](docs/visual-feedback.md)).

---

## Offline Tests

Run the full offline test suite without Isaac Sim, simulator assets, or an API key:

```bash
git submodule update --init third_party/RoboDojo
git -C third_party/RoboDojo submodule update --init XPolicyLab
python -m pip install -r setup/requirements-test.txt
python -m pytest tests -q
```

---

## Repository Structure

```text
roboicl/        Policy loop, camera geometry, reference builder, runner, and optional extensions
configs/        Shared harness, protocol profiles, action horizons, and task configurations
setup/          Dependency pins, asset fetching, and environment setup scripts
tests/          Offline unit and integration tests
docs/           Benchmark tables and optional extension references
third_party/    Pinned RoboDojo simulator and evaluator submodules
```

---

## Citation

```bibtex
@article{mxi2026roboicl,
  title   = {MXI-RoboICL: Geometry-Aware Embodied In-Context Learning},
  author  = {MXI Team},
  year    = {2026},
  url     = {https://mxiteam.github.io/roboicl/}
}
```

## Credits and License

MXI-RoboICL builds on [RoboICL](https://arxiv.org/abs/2609.34261) and [RoboDojo](https://github.com/Mosi-AI/RoboDojo). Project code is released under the [MIT License](LICENSE), except the optional route-transfer module under `roboicl/pour_route/`, which retains its [Apache-2.0 License](roboicl/pour_route/LICENSE).
