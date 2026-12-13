<a id="english"></a>

# YOLO11 Detect on RPP

**English · [中文](#chinese)**

<img src="docs/logo/logo_color_horizontal.png" alt="XDL Technologies" width="200">

Run YOLO11n/s/m/l/x on RGB images and I420 frames with OpenRT. [Supported models and FPS](#performance) · [ONNX export](docs/export.md)

## Quick Start

Use Linux with the RPP SDK in `/usr/local/rpp`, RPP Clang, CMake ≥ 3.16.3, C++17 and OpenCV development libraries (`core`, `imgproc`, `imgcodecs`).

Use a static COCO80 Detect ONNX with batch 1 and no embedded NMS. Run from the repository root with your model path.

```bash
bash scripts/build.sh
bash scripts/run.sh -m /path/to/yolo11s.onnx
```

The demo runs both samples. Open `build/output/output_rgb.jpg` and `build/output/output_yuv.jpg` to see boxes, labels and scores.

## Processing Workflow

![Host input, RPP preprocessing, OpenRT inference, RPP postprocessing and annotated output](docs/diagrams/pipeline-en.svg)

For continuous input, initialize [`Yolo11Pipeline`](src/yolo11/README.md) once and reuse it. Run one inference process at a time on the same RPP device.

## Run Options

```bash
# Image
bash scripts/run.sh -m /path/to/yolo11s.onnx -d rgb -i /path/to/image.jpg -o result.jpg

# One packed I420 frame
bash scripts/run.sh -m /path/to/yolo11s.onnx -d yuv -i /path/to/frame.yuv \
  --yuv-width 1280 --yuv-height 720 -o frame.jpg

# Benchmark both samples
bash scripts/benchmark.sh -m /path/to/yolo11s.onnx --loop 20
```

| Option | Purpose |
| --- | --- |
| `-m` | ONNX file. The model determines the input resolution. |
| `-d` | `all` (default), `rgb` or `yuv` |
| `-i` / `-o` | Input file and output image for `rgb` or `yuv` |
| `--yuv-width` / `--yuv-height` | Even source dimensions. Default 1280×720. |
| `-l, --loop` | Frames per input. Default 1 for run and 20 for benchmark. |

Run `bash scripts/run.sh -h` for all options. Benchmark logs are saved in `build/logs/`.

## Performance

The table shows **end-to-end FPS (RGB / I420)** for each model input size.

| Model | 640×640 | 960×960 | 1280×1024 | 1920×1088 |
| --- | ---: | ---: | ---: | ---: |
| YOLO11n | 94.68 / 101.38 | 50.58 / 50.82 | 42.08 / 39.68 | 30.29 / 30.75 |
| YOLO11s | 56.69 / 56.32 | 43.35 / 46.20 | 28.51 / 28.99 | 20.72 / 21.05 |
| YOLO11m | 39.06 / 38.64 | 12.73 / 12.76 | 8.79 / 10.28 | 6.28 / 6.71 |
| YOLO11l | 35.34 / 35.45 | 8.77 / 8.95 | 7.29 / 7.04 | 4.28 / 4.19 |
| YOLO11x | 10.34 / 10.26 | 5.08 / 5.43 | 4.34 / 4.45 | 2.56 / 2.57 |

SDK 1.6.12.1 · RPP 920 MHz · BF16 · 1 warmup + 20 measured frames per input. [Full timings and validation](docs/performance.md)

## Repository Layout

```text
YOLO11/
├── CMakeLists.txt    Build targets
├── scripts/          Build, run, test and benchmark
├── demos/            Combined, RGB and I420 entry points
├── src/yolo11/       Pipeline, labels and rendering
├── rpp/              Preprocessing, inference and postprocessing
├── third_party/      Argument parser and optimized NMS
├── assets/           Sample image and I420 frame
└── docs/             Workflow, export and performance
```

[RGB guide](demos/rgb_image/README.md) · [I420 guide](demos/yuv_frame/README.md) · [RPP modules](rpp/README.md)

---

<a id="chinese"></a>

# RPP 加速 YOLO11 目标检测

**[English](#english) · 中文**

使用 OpenRT 在 RPP 上运行 YOLO11n/s/m/l/x，支持 RGB 图片和 I420 帧。[支持的模型与帧率](#性能数据) · [导出 ONNX](docs/export.md#chinese)

## 快速开始

在 Linux 上准备 RPP SDK（`/usr/local/rpp`）、RPP Clang、CMake ≥ 3.16.3、C++17 和 OpenCV 开发库（`core`、`imgproc`、`imgcodecs`）。

准备静态 batch 1、无内嵌 NMS 的 COCO80 Detect ONNX。在仓库根目录执行以下命令，将 `-m` 后的路径换成自己的模型路径。

```bash
bash scripts/build.sh
bash scripts/run.sh -m /path/to/yolo11s.onnx
```

默认运行两个样例。打开 `build/output/output_rgb.jpg` 和 `build/output/output_yuv.jpg` 即可查看检测框、类别和置信度。

## 方案流程图

![主机读取输入，RPP 完成前处理、OpenRT 推理和后处理，主机输出标注图](docs/diagrams/pipeline-zh.svg)

连续处理时，初始化一次 [`Yolo11Pipeline`](src/yolo11/README.md) 即可复用。同一台 RPP 设备上的推理进程请串行运行。

## 运行参数

```bash
# 图片检测
bash scripts/run.sh -m /path/to/yolo11s.onnx -d rgb -i /path/to/image.jpg -o result.jpg

# 单帧紧凑 I420 检测
bash scripts/run.sh -m /path/to/yolo11s.onnx -d yuv -i /path/to/frame.yuv \
  --yuv-width 1280 --yuv-height 720 -o frame.jpg

# 两种样例的性能测试
bash scripts/benchmark.sh -m /path/to/yolo11s.onnx --loop 20
```

| 参数 | 用途 |
| --- | --- |
| `-m` | ONNX 文件路径，输入分辨率由模型决定 |
| `-d` | `all`（默认）、`rgb` 或 `yuv` |
| `-i` / `-o` | `rgb` 或 `yuv` 模式的输入文件和输出图片 |
| `--yuv-width` / `--yuv-height` | I420 源帧宽高，均为正偶数，默认 1280×720 |
| `-l, --loop` | 每种输入的测量帧数，运行默认 1 帧，性能测试默认 20 帧 |

执行 `bash scripts/run.sh -h` 查看完整参数。性能日志保存在 `build/logs/`。

## 性能数据

下表按模型输入尺寸列出**端到端 FPS（RGB / I420）**。

| 模型 | 640×640 | 960×960 | 1280×1024 | 1920×1088 |
| --- | ---: | ---: | ---: | ---: |
| YOLO11n | 94.68 / 101.38 | 50.58 / 50.82 | 42.08 / 39.68 | 30.29 / 30.75 |
| YOLO11s | 56.69 / 56.32 | 43.35 / 46.20 | 28.51 / 28.99 | 20.72 / 21.05 |
| YOLO11m | 39.06 / 38.64 | 12.73 / 12.76 | 8.79 / 10.28 | 6.28 / 6.71 |
| YOLO11l | 35.34 / 35.45 | 8.77 / 8.95 | 7.29 / 7.04 | 4.28 / 4.19 |
| YOLO11x | 10.34 / 10.26 | 5.08 / 5.43 | 4.34 / 4.45 | 2.56 / 2.57 |

SDK 1.6.12.1 · RPP 920 MHz · BF16 · 每种输入预热 1 帧，测量 20 帧。[分阶段耗时与验证结果](docs/performance.md#chinese)

## 代码目录

```text
YOLO11/
├── CMakeLists.txt    构建配置
├── scripts/          构建、运行、测试和性能评估
├── demos/            双输入、RGB 和 I420 入口
├── src/yolo11/       推理流水线、类别和绘图
├── rpp/              前处理、推理和后处理
├── third_party/      参数解析与优化 NMS
├── assets/           图片和 I420 样例
└── docs/             流程图、模型导出和性能数据
```

[RGB 图片指南](demos/rgb_image/README.md) · [I420 帧指南](demos/yuv_frame/README.md) · [RPP 模块](rpp/README.md)
