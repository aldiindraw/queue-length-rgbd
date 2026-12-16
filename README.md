# Depth-assisted self-calibration for camera-based vehicle queue length estimation in mixed traffic

Code, annotations, and per-frame outputs for the paper.

## Contents

| Path | Content |
|---|---|
| `main_yolo.py`, `config.py`, `src/` | Queue length pipeline |
| `scripts/` | Analysis scripts used for the paper |
| `data/annotations.csv` | 90 samples: system estimate and ground truth of two readers |
| `data/per_frame/` | Output of the pipeline on every frame of Recordings 02-09 |
| `reproduce_metrics.py` | Recomputes MAE, RMSE, bias, and ICC from the annotations |

## Reproducing the accuracy figures

    pip install numpy
    python reproduce_metrics.py

## Annotations

Ground truth is the distance in meters from the camera foot, read from RGB images against tape markers placed every 1 m.
`>20` means the queue was longer than 20 m; `gt_reader1_extended_m` gives the first reader's value on a ruler extrapolated to 30 m.
The first reader was the developer of the system. One entry of the first reader (recording 03, frame 7330) was corrected from 4 to 10 m after the errors had been computed; see the paper.

`system_estimate_m` is the value used in the paper. It equals `queue_length_m` in `data/per_frame/` for 45 of the 78 main samples; the others differ by at most 0.13 m.

## Running the pipeline

The pipeline reads ROS 2 bag (`.db3`) recordings of an Intel RealSense D435i. The raw recordings are not shared because they show faces and license plates, so the pipeline and most scripts in `scripts/` cannot be rerun from this repository alone. The scripts keep the local paths used in the study and are provided for transparency. `yolov8s.pt` is downloaded automatically by Ultralytics.

## License

AGPL-3.0 (see `LICENSE`), in line with the license of the Ultralytics library on which the pipeline depends.
