# reports/

## The current figures (paper)

Each figure exists as `.png` and `.pdf` with the same name. Index of every figure folder: [`figures/README.md`](figures/README.md).

| Figure | File | Made with |
|---|---|---|
| Throughput per power mode, five stages per mode (no profiler) | `figures/modes_v2/modes_v2_m15_fps`, `figures/modes_v2/modes_v2_yolo_fps` | `scripts/plot_power_modes.py` |
| Profiler overhead per power mode (ms per frame) | `figures/modes_v2/modes_v2_m15_profiler_overhead`, `figures/modes_v2/modes_v2_yolo_profiler_overhead` | `scripts/plot_power_modes.py` |
| Where the time goes, per power mode | `figures/modes_v2/modes_v2_m15_breakdown`, `figures/modes_v2/modes_v2_yolo_breakdown` | `scripts/plot_power_modes.py` |
| M15 frame time: mean, p50, p99 per stage (25 W) | `figures/paper25w_v2/paper25w_v2_m15_frame_percentiles` (+ `.csv`) | `scripts/plot_frame_percentiles.py` |
| Accuracy per stage, YOLOv8n (all classes / person only) | `figures/eval/accuracy_yolo`, `figures/eval/accuracy_yolo_person` | `scripts/plot_accuracy.py` |
| Accuracy per stage, M15 | `data/eval_m15/figures/accuracy_m15` (the owner's test data: local only, not in git) | `scripts/plot_accuracy.py --model m15` |

## What is where

| Folder | Contents | In git |
|---|---|---|
| `figures/` | All figures, one folder per figure set; see [`figures/README.md`](figures/README.md) | yes |
| `modes_v2/` | Power-mode runs of 2026-11-23 (`run_power_modes.sh`): `fps.csv`, `fps_table.md`, `breakdown.csv`, per-run logs | tables yes, logs no |
| `fps/` | FPS without a profiler at 25 W, 10 runs per stage (`bench_fps.sh`, set `fps25w`) | yes |
| `eval/` | YOLOv8n accuracy on COCO val2017 (`eval_yolo_coco.py`) | yes |
| `nsys_paper_reports/` | The nsys reports behind the paper figures (25 W, 2026-10-25 and -27) and their run logs | logs yes, reports no |
| `ncu/` | Nsight Compute: the M15 FP16 kernels (top level), `rfdetr_nano/` (RF-DETR Nano, 2026-10-24), `tests_2026-08/` (first trials) | summaries and CSVs yes, `.ncu-rep` no |
| `archive/` | Earlier nsys reports, superseded by the paper set: `yolov8n_iterations_2026-09/` (the September iteration runs, read by `plot_paper_figures.py`), `m15_25w_2026-10-24/`, `yolov8n_25w_desktop_2026-10-25/` | no (one report and one log yes) |

Profiler output (`.nsys-rep`, `.sqlite`, `.ncu-rep`) stays local: it is large, and `.sqlite` is regenerated from `.nsys-rep` with `nsys export --type=sqlite`. Everything under `reports/` is gitignored, so new figures and tables are added with `git add -f`.
