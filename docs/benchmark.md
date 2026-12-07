# Benchmark Results

Summary of the evaluation results reported in the MXI-RoboICL paper on RoboDojo with GPT-6 Astra.

| Category | Tasks | Scored layouts | Mean |
|---|---:|---:|---:|
| Generalization | 12 | 224 | 61.95 |
| Precision | 8 | 150 | 72.13 |
| Long-Horizon | 8 | 129 | 71.48 |
| Memory | 6 | 94 | 98.15 |
| **Four-category overall** | **34** | **597** | **75.93** |

Of 604 core layout records, 597 have numerical scores, with 8–20 scored layouts per task. Organize Table averages 83.33 on nine scored layouts, including six follow-up evaluations. Each task score averages its scored layouts. Each category weights its tasks equally, and the overall score weights the four categories equally. For Generalization, the paper pools standard and randomized layouts within each task. Weighting the two variants equally, as on the RoboDojo leaderboard, gives 61.91 for Generalization and 75.92 overall.

| Additional comparison | Mean |
|---|---:|
| Open category (8 zero-shot tasks) | 73.13 |
| Five-category overall (42 tasks) | 75.37 |
| Shared 22-task, three-category mean | 80.58 |
| Original RoboICL Report (22 shared tasks) | 50.88 |
| Gain over original RoboICL (22 shared tasks) | +29.71 |
| 17 tasks evaluated by both methods (MXI / RoboICL) | 81.53 / 64.73 (+16.80) |

The 22 shared tasks span Precision, Long-Horizon, and Memory. RoboICL v1 assigned zero to five of these tasks without evaluating them.

Table 5 of the paper lists the demonstration and action horizon for each core task. Fifteen tasks include an additional instruction; the remaining 19 use the shared inputs.

## Default Configuration

The default one-shot profile (`configs/protocols/one_shot_j18_b6.json`) uses J18/B6 with task-specific action horizons (`configs/adaptive_horizons.json`), calibrated camera views, observation-bound wrist poses, and projected wrist grasp references over the `act` interface. Optional task notes and task-local tools are disabled by default; see the [README](../README.md#optional-extensions) to enable them.
