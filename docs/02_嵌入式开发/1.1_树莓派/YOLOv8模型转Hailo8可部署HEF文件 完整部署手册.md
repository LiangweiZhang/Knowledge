# YOLOv8模型转Hailo8可部署HEF文件 完整部署手册

**文档用途**：解决YOLOv8模型转换Hailo8格式时的各类报错，实现大模型轻量化压缩，最终生成Hailo8硬件可直接部署的HEF文件

**适配环境**：Hailo DFC 3.33.0、Ultralytics YOLOv8、Linux/WSL2系统

**核心解决问题**：Agent infeasible资源分配失败、算子不支持、参数报错、模型过大无法编译

---

# 一、核心前置说明

1. **Hailo8硬件限制**：属于边缘NPU，算力和内存有限，仅支持YOLOv8n(nano)超轻量模型结构，原生YOLOv8m/l/x大模型直接转换必然失败

2. **轻量化逻辑**：保留自身训练权重，将模型迁移至YOLOv8n最小结构，配合320×320低分辨率，适配硬件资源

3. **标准流程**：模型轻量化导出ONNX → Hailo模型解析 → 量化优化 → 编译生成HEF

# 二、前置准备

1. 准备训练完成的YOLOv8权重文件：`best.pt`

2. 将`best.pt`放入单独工作目录，全程在该目录执行命令

3. 已配置好YOLO运行环境、Hailo DFC 3.33.0工具链及虚拟环境

# 三、完整实操步骤（逐行执行）

## 步骤1：模型轻量化导出ONNX（核心步骤，解决模型过大问题）

在工作目录新建 `export.py` 文件，复制以下代码，实现大权重迁移至YOLOv8n轻量结构：

```python
from ultralytics import YOLO

# 加载Hailo8专属的YOLOv8n最小模型结构
model = YOLO("yolov8n.yaml")
# 加载自身训练好的权重文件
model.load("best.pt")
# 导出适配Hailo的ONNX模型，无冗余算子
model.export(
    format="onnx",
    imgsz=320,      # 降低分辨率，大幅减少硬件内存占用，必设
    simplify=True,  # 简化模型结构，移除Hailo不支持的冗余算子
    batch=1         # 单批次推理，适配边缘硬件部署
)

```

执行导出命令：

```bash
python export.py

```

✅ 输出结果：`best.onnx`（轻量化后的模型文件）

## 步骤2：Hailo模型解析（截断不支持算子）

```bash
hailo parser onnx best.onnx --hw-arch hailo8 --end-node-names /model.22/Sigmoid /model.22/Concat

```

✅ 输出结果：`best.har`（Hailo中间格式模型）

## 步骤3：模型量化优化（Hailo8硬件强制要求）

```bash
hailo optimize best.har --hw-arch hailo8 --use-random-calib-set

```

✅ 输出结果：`best_optimized.har`（量化后的模型，适配硬件推理）

## 步骤4：编译生成最终HEF部署文件

```bash
hailo compiler best_optimized.har --hw-arch hailo8

```

✅ 最终输出：`best_optimized.hef`（Hailo8硬件可直接部署运行）

# 四、一键执行命令汇总

提前建好`export.py`后，直接复制以下命令批量执行：

```bash
# 1. 导出轻量化ONNX模型
python export.py

# 2. 解析模型生成HAR格式
hailo parser onnx best.onnx --hw-arch hailo8 --end-node-names /model.22/Sigmoid /model.22/Concat

# 3. 量化优化模型
hailo optimize best.har --hw-arch hailo8 --use-random-calib-set

# 4. 编译生成HEF部署文件
hailo compiler best_optimized.har --hw-arch hailo8

```

# 五、输出文件说明

|文件名称|文件用途|是否可删除|
|---|---|---|
|best.onnx|轻量化YOLOv8n结构模型|保留，用于后续重新编译|
|best.har|Hailo解析中间临时文件|编译完成后可删除|
|best_optimized.har|量化后的Hailo专用模型|编译完成后可删除|
|best_optimized.hef|Hailo8最终部署文件（核心成果）|必须保留，用于硬件部署|
# 六、正常日志说明（非报错，无需处理）

执行过程中出现以下日志，属于Hailo工具自动优化提示，完全不影响模型精度和部署：

- `[info] No Hailo PCIe device was found`：解析/编译无需连接真实硬件，CPU可完成

- `[warning] DEPRECATION WARNING`：旧版工具兼容提示，忽略即可

- `[info] No shifts available for layer... using max shift instead`：量化自动优化取值，无精度影响

# 七、Q&A 常见问题及解决办法

### Q1：执行hailo parser命令，报错 unrecognized arguments: -o best.har/--output best.har

**问题原因**：Hailo 3.x版本不支持-o/--output参数，旧版工具会自动生成HAR文件，无需手动指定输出路径

**解决办法**：删除命令中的-o/--output相关参数，使用文档内标准解析命令

### Q2：解析失败，提示推荐节点名 /model.22/Sigmoid、/model.22/Concat

**问题原因**：模型尾部DFL/Reshape算子Hailo不支持，需要截断模型到推荐节点

**解决办法**：命令中添加--end-node-names参数，指定推荐的两个节点，直接复用文档内解析命令

### Q3：执行hailo optimize报错，提示需要--calib-set-path/--use-random-calib-set

**问题原因**：Hailo量化必须指定校准数据，无真实数据集时需用随机数据校准

**解决办法**：命令中添加--use-random-calib-set参数，使用随机校准数据快速量化

### Q4：编译报错 Mapping Failed / Agent infeasible / concat14 分配失败

**问题原因**：模型结构过大（YOLOv8m/l/x）、分辨率640×640，Hailo8硬件资源不足，无法分配算力

**解决办法**：按文档步骤，将模型迁移至YOLOv8n结构，分辨率改为320×320，严禁使用大模型直接编译

### Q5：将imgsz从640改为320后，ONNX文件大小几乎没变化

**问题原因**：修改分辨率缩小的是模型运行时内存占用，而非模型权重体积，文件大小不变属于正常现象

**解决办法**：无需在意文件体积，运行时内存降低即可解决硬件资源不足问题，继续后续流程

### Q6：编译报错 Model requires quantized weights，提示未量化

**问题原因**：Hailo8仅支持INT8量化模型，未量化的浮点模型无法编译

**解决办法**：必须执行hailo optimize量化步骤，再编译量化后的HAR文件

# 八、注意事项

1. 严禁直接使用YOLOv8m/l/x大模型转换，仅支持YOLOv8n轻量结构
2. 本流程仅适配Hailo DFC 3.x版本，不兼容Hailo 4.x新版工具
4. 模型轻量化必须通过yolov8n.yaml加载权重实现，无其他简易替代方案