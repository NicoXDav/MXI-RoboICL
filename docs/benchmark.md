# Benchmark Results

Summary of the evaluation results reported in the MXI-RoboICL paper on RoboDojo with GPT-6 Astra.

| Category | Tasks | Scored layouts | Mean |
|---|---:|---:|---:|
| Generalization | 12 | 240 | 61.96 |
| Precision | 8 | 160 | 72.13 |
| Long-Horizon | 8 | 160 | 71.53 |
| Memory | 6 | 120 | 98.33 |
| **Four-category overall** | **34** | **680** | **75.99** |

Tasks are weighted equally within each category, and categories are weighted equally overall. Each core task is evaluated on 20 layouts (10 standard and 10 randomized for Generalization).

| Additional comparison | Mean |
|---|---:|
| Open category (8 zero-shot tasks) | 73.13 |
| Five-category overall (42 tasks) | 75.41 |
| Shared 22-task, three-category mean | 80.66 |
| Original RoboICL Report (22 shared tasks) | 50.88 |
| Gain over original RoboICL | +29.79 |

The shared 22-task comparison covers Precision, Long-Horizon, and Memory.

## Default Configuration

The default one-shot profile (`configs/protocols/one_shot_j18_b6.json`) uses J18/B6 with task-specific action horizons (`configs/adaptive_horizons.json`), calibrated camera views, observation-bound wrist poses, and projected wrist grasp references over the `act` interface. Optional task notes and task-local tools are disabled by default; see the [README](../README.md#optional-extensions) to enable them.
