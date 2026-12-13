# OpenRT 推理 / OpenRT Inference

`RppInferEngine::init()` 读取一次原始 ONNX，在内存中构建执行计划。输入绑定默认采用线性 BF16，可通过 `--fp32-input` 保留 FP32。模型计算采用 BF16。引擎由流水线实例持有，供后续帧复用。

## 图适配

| 模型 | 640×640 | 960×960、1280×1024、1920×1088 |
| --- | --- | --- |
| n、s | 单引擎、集成检测头 | 单引擎、图内 C2PSA 分块、分尺度检测头 |
| m、l | 单引擎、集成检测头 | 分段执行、复用注意力引擎、分尺度检测头 |
| x | 分段执行、复用注意力引擎、分尺度检测头 | 分段执行、复用注意力引擎、分尺度检测头 |

[引擎入口](rpp_infer_engine.cpp) 从输入尺寸和 stride 8 主干通道数选择执行计划，通过图中的第二个注意力块判断 C2PSA 深度。模型文件可重命名。分段路径使用所提供 Ultralytics 导出图中的节点名来定位跨段张量。

- [图内注意力](rpp_yolo11_attention.cpp) 按头和查询分块，保留原图对查询的缩放。每个查询对所有有效键执行 softmax，填充键由加性掩码屏蔽。
- [分段执行](rpp_yolo11_stages.cpp) 在设备 DDR 中保留主干、残差和各检测尺度需要的中间张量。每个阶段独立持有 OpenRT 配置和执行上下文。输出沿通道切片，单片上限为 8 MiB，完成同一 stream 上的写回后再复用 SRAM。
- [注意力引擎](rpp_yolo11_attention_tile.cpp) 每次处理一个头的 96 个查询，在同一流水线中跨头、跨块复用。尾块只写回有效行。1920×1088 对应 2,040 个有效键，对齐后为 2,048 个。

## 输出约定

集成检测头通过 `getOutputDeviceBuffer()` 提供 FP32 的 `[N,84]`。分尺度检测头通过 `getPlanarDflOutputDeviceBuffers()` 提供按 stride 8、16、32 排序的六个 BF16 缓冲区，每个尺度依次为 `[64,Ns]` 的回归 logits 和 `[80,Ns]` 的分类 logits。后处理使用同一 RPP stream 完成筛选、框解码与 NMS。

[Inference API / 推理接口](rpp_infer_engine.h)
