<a id="english"></a>

**English · [中文](#chinese)**　[README](../README.md)

# Export YOLO11 Detect to ONNX

Skip export if you have a compatible static batch-1 COCO80 Detect ONNX without embedded NMS. The split detection head relies on Ultralytics node names.

| Models | Resolution (W×H) | ONNX input (FP32 NCHW) | ONNX output (FP32) |
| --- | --- | --- | --- |
| YOLO11n/s/m/l/x | 640×640 | `[1,3,640,640]` | `[1,84,8400]` |
| YOLO11n/s/m/l/x | 960×960 | `[1,3,960,960]` | `[1,84,18900]` |
| YOLO11n/s/m/l/x | 1280×1024 | `[1,3,1024,1280]` | `[1,84,26880]` |
| YOLO11n/s/m/l/x | 1920×1088 | `[1,3,1088,1920]` | `[1,84,42840]` |

The tested exports used Ultralytics 8.4.199 and opset 18. Install PyTorch, ONNX, ONNX Runtime and ONNXSim. Run in a separate folder containing `yolo11s.pt`. Pass `imgsz` in height, width order.

```bash
python3 - <<'PY'
from ultralytics import YOLO
from onnxsim import simplify
import onnx

width, height = 1280, 1024
name = "yolo11s"
path = YOLO(name + ".pt").export(
    format="onnx", imgsz=(height, width), batch=1, opset=18,
    dynamic=False, nms=False, simplify=False
)
shapes = {"images": [1, 3, height, width]}
model, ok = simplify(onnx.load(path), overwrite_input_shapes=shapes, test_input_shapes=shapes)
if not ok:
    raise RuntimeError("ONNXSim validation failed")
onnx.save(model, f"{name}_{width}x{height}_sim.onnx")
PY
```

Check both samples from the demo root.

```bash
bash scripts/test.sh -m /path/to/yolo11s_1280x1024_sim.onnx
```

---

<a id="chinese"></a>

**[English](#english) · 中文**　[返回首页](../README.md#chinese)

# 导出 YOLO11 Detect 模型

已有兼容 ONNX 时可直接运行。模型需为静态 batch 1、COCO80 Detect，关闭内嵌 NMS。分尺度路径依赖 Ultralytics 的节点名称。

| 模型 | 分辨率（宽×高） | ONNX 输入（FP32 NCHW） | ONNX 输出（FP32） |
| --- | --- | --- | --- |
| YOLO11n/s/m/l/x | 640×640 | `[1,3,640,640]` | `[1,84,8400]` |
| YOLO11n/s/m/l/x | 960×960 | `[1,3,960,960]` | `[1,84,18900]` |
| YOLO11n/s/m/l/x | 1280×1024 | `[1,3,1024,1280]` | `[1,84,26880]` |
| YOLO11n/s/m/l/x | 1920×1088 | `[1,3,1088,1920]` | `[1,84,42840]` |

已验证的导出使用 Ultralytics 8.4.199 和 opset 18。准备 PyTorch、ONNX、ONNX Runtime 和 ONNXSim，在含 `yolo11s.pt` 的独立目录执行。矩形输入的 `imgsz` 按高、宽传入。

```bash
python3 - <<'PY'
from ultralytics import YOLO
from onnxsim import simplify
import onnx

width, height = 1280, 1024
name = "yolo11s"
path = YOLO(name + ".pt").export(
    format="onnx", imgsz=(height, width), batch=1, opset=18,
    dynamic=False, nms=False, simplify=False
)
shapes = {"images": [1, 3, height, width]}
model, ok = simplify(onnx.load(path), overwrite_input_shapes=shapes, test_input_shapes=shapes)
if not ok:
    raise RuntimeError("ONNXSim validation failed")
onnx.save(model, f"{name}_{width}x{height}_sim.onnx")
PY
```

在 Demo 根目录验证两个样例。

```bash
bash scripts/test.sh -m /path/to/yolo11s_1280x1024_sim.onnx
```
