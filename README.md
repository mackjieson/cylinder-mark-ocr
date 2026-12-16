# cylinder-mark-ocr

[中文](#中文) | [English](#english)

---

## 中文

面向工业钢瓶冲压凹陷出厂编码（纯数字）的 OCR 识别项目，基于 **PaddleOCR PP-OCRv4**（`det + rec`）ONNX 推理管线，并提供针对纯数字钢印/镂空凹陷编码微调后的 **v2.2** 识别模型与训练配置。

### 模型运用场景

- **气瓶生产与充装产线自动化**：在工控机或产线工位端，对瓶肩钢印/镂空出厂编码进行离线高并发识别，配合条码/角阀码实现多码自动绑定与入库校验。
- **气瓶定期检验与档案核验**：辅助检验站快速录入钢瓶出厂唯一编码，减少人工抄录或强光反光下肉眼辨识错误。
- **金属表面冲压/镂空数字识别**：适用于高对比度凹陷数字字符（如钢瓶、压力容器、金属铭牌或机械零件上的点阵/冲压数字编码）的轻量级端侧部署（CPU ONNX Runtime 即可运行）。
- **业务清单兜底校验**：配合位数过滤（`--ok-lens`）或已知批次清单右对齐匹配，进一步提升产线实际过检率。

### 测试样例

仓库自带 2 张可直接复现的样例。v2.2 在本机实测结果如下。

**1. 瓶肩现场图（端到端检测 + 识别）**

冲压凹陷出厂编码位于瓶肩，角阀在上方开孔内。适合产线工位原图。

![瓶肩冲压出厂编码现场图](docs/samples/scene_068260903659.jpg)

```bash
python3 scripts/infer.py --input docs/samples/scene_068260903659.jpg --tighten --ok-lens 12
# 期望：068260903659
```

**2. 已裁切水平文字行（仅识别）**

检测框拉正后的文字行，可跳过检测直接识别。

![裁切后的水平文字行](docs/samples/crop_068260952003.jpg)

```bash
python3 scripts/infer.py --input docs/samples/crop_068260952003.jpg --no-det --tighten
# 期望：068260952003
```

### 适用范围与限制

- **适用范围**：钢瓶瓶肩冲压凹陷码、镂空数字码（高对比度纯数字编码，如 `020390060`、`0112216629451`）。
- **不支持场景**：凸码（浮雕、白底白字等低对比度凸起字符）不在本模型识别范围内。
- **字符集**：纯数字 `0-9`（共 10 个字符，见 `train/dict_alnum.txt`）。

### 模型版本与评测结果

| 模型组件 | 说明 | MD5 |
|---|---|---|
| `models/det/ch_PP-OCRv4_det.onnx` | 官方 PP-OCRv4 文本行检测模型（4.5 MB） | `70e8929d005459b82f8116451caf9e92` |
| `models/rec/v2.2/ch_PP-OCRv4_rec.onnx` | 纯数字微调识别模型 v2.2（74 MB，基于 v1 权重续训 30 epoch） | `133c80c4e87b6af2fe95fb3c4bae1736` |
| `models/rec/v2.2/ppocr_keys_v1.txt` | 纯数字字典（`0-9`） | - |

#### 同口径评测对比（全字完全匹配）

| 版本 | `holdout_prod` (368 张) | `union_ok` holdout (1425 张) | 备注 |
|---|---|---|---|
| v1 | 326 / 368 (88.59%) | 1413 / 1425 (99.16%) | 基线微调版本 |
| v2 | 361 / 368 (98.10%) | 185 / 1425 (12.98%) | 产线数据加强，但泛化回退 |
| **v2.2 (当前)** | **362 / 368 (98.37%)** | **1415 / 1425 (99.30%)** | **兼顾产线与通用集，偏短错例仅 1 例** |

### 目录结构

```text
cylinder-mark-ocr/
├── models/
│   ├── det/
│   │   └── ch_PP-OCRv4_det.onnx          # 文本行检测模型
│   └── rec/
│       └── v2.2/
│           ├── ch_PP-OCRv4_rec.onnx      # v2.2 纯数字识别模型
│           └── ppocr_keys_v1.txt         # 数字字典 (0-9)
├── docs/
│   └── samples/                          # README 测试样例图
├── scripts/
│   └── infer.py                          # 独立 ONNX 推理脚本
├── train/
│   ├── ch_PP-OCRv4_rec_alnum_v22.yml     # PaddleOCR v2.2 微调配置
│   └── dict_alnum.txt                    # 训练字典 (0-9)
├── requirements.txt
├── LICENSE
├── OPEN_SOURCE_NOTES.md
└── README.md
```

### 快速开始

#### 1. 安装依赖

建议使用 Python 3.8+：

```bash
pip install -r requirements.txt
```

#### 2. 命令行推理

```bash
# 端到端推理（原图自动检测 + 识别）
python3 scripts/infer.py --input /path/to/image.jpg

# 批量推理目录下所有图片
python3 scripts/infer.py --input /path/to/images_dir/

# 仅识别模式（输入为已裁切好的水平文字行）
python3 scripts/infer.py --input /path/to/crop.jpg --no-det
```

常用参数：
- `--tighten`：对裁切图左右低方差空白边缘做收边，减轻检测框偏大或半截字干扰。
- `--ok-lens 6,7,12`：按业务允许的编码位数过滤结果（逗号分隔）。
- `--det-model` / `--rec-model` / `--keys`：自定义模型或字典路径。

#### 3. Python 代码调用

```python
import cv2
from scripts.infer import CylinderMarkOCR

ocr = CylinderMarkOCR(tighten=True)
img = cv2.imread("sample.jpg")

# 端到端 det + rec
results = ocr.predict(img, use_det=True, ok_lens={9, 12, 13})
for item in results:
    print(item["text"], item["score"], item["box"])
```

### 微调训练指南

如需在自有数据集上继续微调：

1. 准备 PaddleOCR `SimpleDataSet` 格式数据（`imgs/sample_001.jpg\t020390060`），放置于 `./data/train.txt` 与 `./data/val.txt`。
2. 克隆 [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)（建议 `release/2.9` 分支），准备基础权重至 `./pretrain_models/ch_PP-OCRv4_rec_train/best_accuracy`。
3. 使用 `train/ch_PP-OCRv4_rec_alnum_v22.yml` 启动训练：
   ```bash
   python3 tools/train.py -c train/ch_PP-OCRv4_rec_alnum_v22.yml
   ```
4. 导出推理模型并转换为 ONNX（`paddle2onnx`），替换 `models/rec/v2.2/ch_PP-OCRv4_rec.onnx`。

### 开源协议与致谢

- 本项目采用 [Apache License 2.0](LICENSE) 开源协议。
- 检测基础模型与训练框架基于 [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)（Apache-2.0）。

---

## English

An industrial OCR project for recognizing stamped/debossed serial numbers (digits only) on gas cylinders, built on the **PaddleOCR PP-OCRv4** (`det + rec`) ONNX pipeline, including the fine-tuned **v2.2** recognition model and training configuration.

### Application Scenarios

- **Automated Production & Filling Lines**: Offline, low-latency recognition of stamped shoulder serial numbers on industrial PCs (IPCs), enabling automatic multi-code binding (e.g., valve QR code + cylinder QR code + serial number) and warehouse intake verification.
- **Periodic Cylinder Inspection & Record Auditing**: Assists inspection stations in digitizing unique factory serial numbers rapidly, reducing manual entry errors under harsh industrial lighting or surface glare.
- **Debossed Metal Digit Recognition**: Suitable for lightweight CPU deployment via ONNX Runtime on high-contrast stamped/hollowed digits (gas cylinders, pressure vessels, metal nameplates, or machined parts).
- **Business-Rule Post-Filtering**: Works seamlessly with digit-length constraints (`--ok-lens`) or candidate-list matching to further improve production pass rates.

### Sample Images

Two images are included so the commands below can be reproduced as-is. Results below were measured locally with v2.2.

**1. Shoulder scene (end-to-end detection + recognition)**

The stamped serial sits on the cylinder shoulder, with the valve opening above it. This is the production-station case.

![Stamped serial on a cylinder shoulder](docs/samples/scene_068260903659.jpg)

```bash
python3 scripts/infer.py --input docs/samples/scene_068260903659.jpg --tighten --ok-lens 12
# expected: 068260903659
```

**2. Cropped horizontal line (recognition only)**

A perspective-corrected text line. Skip detection and run recognition directly.

![Cropped horizontal serial line](docs/samples/crop_068260952003.jpg)

```bash
python3 scripts/infer.py --input docs/samples/crop_068260952003.jpg --no-det --tighten
# expected: 068260952003
```

### Scope & Limitations

- **In Scope**: High-contrast stamped/debossed or hollowed numeric serial numbers (e.g., `020390060`, `0112216629451`).
- **Out of Scope**: Embossed / raised low-contrast characters (e.g., white-on-white painted reliefs).
- **Character Set**: Digits `0-9` only (10 classes in `train/dict_alnum.txt`).

### Model Versions & Benchmarks

| Component | Description | MD5 |
|---|---|---|
| `models/det/ch_PP-OCRv4_det.onnx` | Official PP-OCRv4 text detector (4.5 MB) | `70e8929d005459b82f8116451caf9e92` |
| `models/rec/v2.2/ch_PP-OCRv4_rec.onnx` | Fine-tuned digits recognizer v2.2 (74 MB, 30-epoch continuation from v1) | `133c80c4e87b6af2fe95fb3c4bae1736` |
| `models/rec/v2.2/ppocr_keys_v1.txt` | Digits dictionary (`0-9`) | - |

#### Exact-Match Evaluation Comparison

| Version | `holdout_prod` (368 imgs) | `union_ok` holdout (1425 imgs) | Notes |
|---|---|---|---|
| v1 | 326 / 368 (88.59%) | 1413 / 1425 (99.16%) | Baseline fine-tuned model |
| v2 | 361 / 368 (98.10%) | 185 / 1425 (12.98%) | Overfitted to production subset |
| **v2.2 (Current)** | **362 / 368 (98.37%)** | **1415 / 1425 (99.30%)** | **Best balance across production & general sets (only 1 short-prediction error)** |

### Directory Structure

```text
cylinder-mark-ocr/
├── models/
│   ├── det/
│   │   └── ch_PP-OCRv4_det.onnx          # Text detection ONNX model
│   └── rec/
│       └── v2.2/
│           ├── ch_PP-OCRv4_rec.onnx      # v2.2 digits recognition ONNX model
│           └── ppocr_keys_v1.txt         # Digits dictionary (0-9)
├── docs/
│   └── samples/                          # README sample images
├── scripts/
│   └── infer.py                          # Standalone ONNX inference script
├── train/
│   ├── ch_PP-OCRv4_rec_alnum_v22.yml     # PaddleOCR v2.2 fine-tuning config
│   └── dict_alnum.txt                    # Training dictionary (0-9)
├── requirements.txt
├── LICENSE
├── OPEN_SOURCE_NOTES.md
└── README.md
```

### Quick Start

#### 1. Install Dependencies

Python 3.8+ is recommended:

```bash
pip install -r requirements.txt
```

#### 2. CLI Inference

```bash
# End-to-end detection + recognition on a full image
python3 scripts/infer.py --input /path/to/image.jpg

# Batch inference on a directory of images
python3 scripts/infer.py --input /path/to/images_dir/

# Recognition-only mode on pre-cropped horizontal text lines
python3 scripts/infer.py --input /path/to/crop.jpg --no-det
```

Optional flags:
- `--tighten`: Trim low-variance left/right margins on cropped lines to reduce partial-character noise.
- `--ok-lens 6,7,12`: Filter predictions by allowed digit lengths (comma-separated).
- `--det-model` / `--rec-model` / `--keys`: Override default model or dictionary paths.

#### 3. Python API

```python
import cv2
from scripts.infer import CylinderMarkOCR

ocr = CylinderMarkOCR(tighten=True)
img = cv2.imread("sample.jpg")

# End-to-end det + rec
results = ocr.predict(img, use_det=True, ok_lens={9, 12, 13})
for item in results:
    print(item["text"], item["score"], item["box"])
```

### Fine-Tuning Guide

To fine-tune on your own dataset:

1. Prepare labels in PaddleOCR `SimpleDataSet` format (`imgs/sample_001.jpg\t020390060`) at `./data/train.txt` and `./data/val.txt`.
2. Clone [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) (`release/2.9` recommended) and place base weights at `./pretrain_models/ch_PP-OCRv4_rec_train/best_accuracy`.
3. Run training with `train/ch_PP-OCRv4_rec_alnum_v22.yml`:
   ```bash
   python3 tools/train.py -c train/ch_PP-OCRv4_rec_alnum_v22.yml
   ```
4. Export the inference model and convert it to ONNX via `paddle2onnx`, then replace `models/rec/v2.2/ch_PP-OCRv4_rec.onnx`.

### License & Acknowledgements

- Licensed under the [Apache License 2.0](LICENSE).
- Base detection model and training framework are based on [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) (Apache-2.0).
