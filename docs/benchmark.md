# Reported benchmark results

These are the aggregate results reported in the paper. The cover plot is rendered from the paper's benchmark figure.

| Category | Tasks | Scored layouts | Mean |
|---|---:|---:|---:|
| Generalization | 12 | 240 | 61.96 |
| Precision | 8 | 160 | 72.13 |
| Long-Horizon | 8 | 160 | 71.53 |
| Memory | 6 | 120 | 98.33 |
| **Four-category overall** | **34** | **680** | **75.99** |

The four-category score weights tasks equally within each category, then weights the four category means equally. Values are rounded only after aggregation. Every non-Open task contributes 20 scored layouts; Generalization includes standard and random scenes.

| Additional comparison | Mean |
|---|---:|
| Open: eight historical tasks | 73.13 |
| Five-category overall | 75.41 |
| Shared 22-task, three-category mean | 80.66 |
| Original RoboICL on those three categories | 50.88 |
| Gain over original RoboICL | 29.79 |

Open results are historical reported scores, separate from the final 680-layout non-Open evaluation. The shared 22-task comparison covers Precision, Long-Horizon, and Memory.

## Configuration scope

The reported non-Open configuration uses one demonstration, J18/B6, task-specific fixed action horizons, calibrated camera views, wrist gripper guides, and `act` as the model-facing tool. The Open configuration uses zero demonstrations and J0/B25.

Task-local route tools, landmark measurements, alternative task guidance, and visual-feedback presets define additional configurations. Enabling them or changing demonstrations is not a reproduction of the reported core benchmark.

Runtime evaluation writes its own outputs under the configured results directory.
