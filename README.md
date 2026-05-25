# K230 Edge CV — Real-Time Multi-Object Tracker

C++ production inference runtime for the Kendryte K230 embedded AI chip. Runs YOLOv8 detection + BoTSORT multi-object tracking as a native ELF binary under RTOS, achieving **22 FPS** on-device with **<5% mAP degradation** vs the cloud model.

Built for real-time textile production monitoring: counting finished pieces per operator, measuring cycle time, and streaming results as NDJSON over the network.

---

## Architecture

```
Camera feed
    │
    ▼
Video Pipeline (video_pipeline.cc)
    │
    ├──► YOLOv8 Detection (.kmodel inference via K230 KPU)
    │         yolov8_det.cc / ai_base.cc
    │
    └──► BoTSORT Tracker
              BoTSORT.cpp + KalmanFilter.cpp + matching.cpp (Hungarian/lapjv)
                    │
                    ▼
            Piece Counter Logic
            (overlap detection, alias merge, disappear threshold)
                    │
                    ▼
            NDJSON output → /results/piece_count_YYYY-MM-DD_HH-MM-SS.ndjson
```

---

## Key Features

- **YOLOv8 inference on K230 KPU** — `.kmodel` format, INT8 quantized, loaded via `ai_base.cc`
- **BoTSORT tracking** — Kalman filter + IoU matching + acceleration-based motion model
- **Piece counting logic** — tracks `in_progress` vs `finished` pieces with overlap detection and alias merge to avoid double-counting
- **NDJSON time-series output** — append-only, one line per confirmed finished piece, rotated every N seconds
- **NTP/RTC time sync** — timestamps on every finished piece event
- **Multi-class support** — tracks class `Object` (id=2), detects Hands (id=0) and Multiobjects (id=1) with per-class NMS rules

---

## Results

| Metric | Value |
|---|---|
| On-device FPS (K230) | **22 FPS** |
| mAP@50 (XLarge teacher) | **96.2%** |
| mAP degradation after INT8 KD | **< 5%** |
| Dataset size | 40k annotated frames |

---

## Model Pipeline

The `.kmodel` used here is the output of a full Knowledge Distillation + quantization pipeline:

```
YOLOv8 XLarge (teacher, mAP@50 96.2%)
    │  Knowledge Distillation (CWD loss)
    ▼
YOLOv8 nano (student)
    │  ONNX export
    ▼
TensorRT INT8 calibration
    │  nncase compile
    ▼
.kmodel  ◄── loaded here by ai_base.cc
```

See [yolo-kd-k230-pipeline](https://github.com/AchrafLamia/yolo-kd-k230-pipeline) for the full training and export pipeline.

---

## Build

Requires K230 cross-compilation toolchain (riscv64 gcc) and K230 SDK.

```bash
mkdir build && cd build
cmake .. -DCMAKE_TOOLCHAIN_FILE=../cmake/riscv64-toolchain.cmake
make -j4
```

Output: `botsort_track_app.elf` — deploy to K230 via SCP or SD card.

---

## Stack

`C++` · `K230 / KPU` · `RTOS` · `BoTSORT` · `Kalman Filter` · `OpenCV` · `nncase` · `NDJSON`
