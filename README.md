# cylinder-mark-ocr

面向工业钢瓶冲压凹陷出厂编码（纯数字）的 OCR 识别项目，基于 **PaddleOCR PP-OCRv4**（`det + rec`）ONNX 推理管线，并提供针对纯数字钢印/镂空凹陷编码微调后的 **v2.2** 识别模型与训练配置。

## 适用范围与限制

- **适用场景**：钢瓶瓶肩冲压凹陷码、镂空数字码（高对比度纯数字编码，如 `020390060`、`0112216629451`）。
- **不支持场景**：凸码（浮雕、白底白字等低对比度凸起字符）不在本模型识别范围内。
- **字符集**：纯数字 `0-9`（共 10 个字符，见 `train/dict_alnum.txt`）。

## 模型版本与评测结果

| 模型组件 | 说明 | MD5 |
|---|---|---|
| `models/det/ch_PP-OCRv4_det.onnx` | 官方 PP-OCRv4 文本行检测模型（4.5 MB） | `70e8929d005459b82f8116451caf9e92` |
| `models/rec/v2.2/ch_PP-OCRv4_rec.onnx` | 纯数字微调识别模型 v2.2（74 MB，基于 v1 权重续训 30 epoch） | `133c80c4e87b6af2fe95fb3c4bae1736` |
| `models/rec/v2.2/ppocr_keys_v1.txt` | 纯数字字典（`0-9`） | - |

### 同口径评测对比（全字完全匹配）

| 版本 | `holdout_prod` (368 张) | `union_ok` holdout (1425 张) | 备注 |
|---|---|---|---|
| v1 | 326 / 368 (88.59%) | 1413 / 1425 (99.16%) | 基线微调版本 |
| v2 | 361 / 368 (98.10%) | 185 / 1425 (12.98%) | 产线数据加强，但泛化回退 |
| **v2.2 (当前)** | **362 / 368 (98.37%)** | **1415 / 1425 (99.30%)** | **兼顾产线与通用集，偏短错例仅 1 例** |

## 目录结构

```text
cylinder-mark-ocr/
├── models/
│   ├── det/
│   │   └── ch_PP-OCRv4_det.onnx          # 文本行检测模型
│   └── rec/
│       └── v2.2/
│           ├── ch_PP-OCRv4_rec.onnx      # v2.2 纯数字识别模型
│           └── ppocr_keys_v1.txt         # 数字字典 (0-9)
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

## 快速开始

### 1. 安装依赖

建议使用 Python 3.8+：

```bash
pip install -r requirements.txt
```

### 2. 命令行推理

**端到端推理（原图自动检测 + 识别）：**

```bash
python3 scripts/infer.py --input /path/to/image.jpg
```

**批量推理目录下所有图片：**

```bash
python3 scripts/infer.py --input /path/to/images_dir/
```

**仅识别模式（输入为已裁切好的水平文字行）：**

```bash
python3 scripts/infer.py --input /path/to/crop.jpg --no-det
```

**可选参数：**
- `--tighten`：对裁切图左右低方差空白边缘做收边，减轻检测框偏大或半截字干扰。
- `--ok-lens 6,7,12`：按业务允许的编码位数过滤结果（逗号分隔）。
- `--det-model` / `--rec-model` / `--keys`：自定义模型或字典路径。

### 3. Python 代码调用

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

## 微调训练指南

如需在自有数据集上继续微调：

1. 准备 PaddleOCR `SimpleDataSet` 格式数据：
   ```text
   imgs/sample_001.jpg	020390060
   imgs/sample_002.jpg	0112216629451
   ```
   放置于 `./data/train.txt` 与 `./data/val.txt`。
2. 克隆 [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)（建议 `release/2.9` 分支），准备基础训练权重至 `./pretrain_models/ch_PP-OCRv4_rec_train/best_accuracy`。
3. 使用 `train/ch_PP-OCRv4_rec_alnum_v22.yml` 启动训练：
   ```bash
   python3 tools/train.py -c train/ch_PP-OCRv4_rec_alnum_v22.yml
   ```
4. 导出推理模型并转换为 ONNX（`paddle2onnx`），替换 `models/rec/v2.2/ch_PP-OCRv4_rec.onnx` 即可。

## 开源协议与致谢

- 本项目采用 [Apache License 2.0](LICENSE) 开源协议。
- 检测基础模型与训练框架基于 [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)（Apache-2.0）。
