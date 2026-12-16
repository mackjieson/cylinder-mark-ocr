# 开源发布注意事项与检查清单

本文档面向项目维护者，记录将 `cylinder-mark-ocr` 开源发布至 `https://github.com/mackjieson/cylinder-mark-ocr.git` 前的检查项与操作建议（对外正式发布时可按需保留或移除本文件）。

---

## 1. 敏感信息与内部资产排查（已处理）

本临时发布目录已做以下脱敏与精简，**未包含**以下内部内容：
- 内网 IP 与训练机信息（如 `192.168.*`、`/var/root/...` 路径、Mac mini 部署脚本）。
- 数据库连接脚本与表结构信息（如 `06_db_batch.py` 等）。
- 内部产线样本图片、客户现场照片、失败记录数据（`data/` 目录）。
- 内部业务规划文档、历史废弃分支（`yolo-cnn/`、`backup/`、`v1`/`v2`/`v2.1` 旧权重）。

**额外建议**：
- 在首次推送前，确认本地创建的新 Git 仓库是**全新初始化**（不要直接 `git push` 内部旧仓库的历史 commit，避免旧 commit 中残留内网地址或内部文档）。

## 2. 大文件与 GitHub 存储限制

- `models/rec/v2.2/ch_PP-OCRv4_rec.onnx` 体积约 **74 MB**：
  - GitHub 单文件硬限制为 **100 MB**，超过 **50 MB** 时 `git push` 会出现 warning，但仍可正常推送。
  - **推荐做法（二选一）**：
    1. **直接推送（当前方案）**：74 MB 可直接入库，用户 `git clone` 即可开箱即用。
    2. **GitHub Releases + 下载脚本（长期更优）**：如果后续还会迭代 v2.3 / v3 模型，建议把 `.onnx` 放到 GitHub Releases，仓库中只保留代码、配置与下载脚本，避免仓库体积膨胀。
  - 若使用 **Git LFS**：需先在本地执行 `git lfs install` 与 `git lfs track "*.onnx"`，注意 GitHub 免费账号的 LFS 存储/流量配额（默认 1 GB）。

## 3. 开源协议与上游合规

- 本目录已附带 **Apache License 2.0**（`LICENSE`）。
- `models/det/ch_PP-OCRv4_det.onnx` 为 PaddleOCR 官方模型，微调配置及字典结构源自 PaddleOCR（同样为 Apache-2.0 协议），与 Apache-2.0 完全兼容。
- `scripts/infer.py` 仅依赖 `onnxruntime`、`opencv-python-headless`（Apache-2.0）、`numpy`（BSD-3-Clause），无 GPL 协议传染风险。

## 4. 建议补充的仓库元数据（推送后在 GitHub 网页端设置）

- **Topics**：`ocr`, `paddleocr`, `onnxruntime`, `pp-ocrv4`, `industrial-ocr`, `serial-number`
- **About 描述**：`PP-OCRv4 ONNX pipeline and fine-tuned v2.2 model for stamped cylinder serial number recognition (digits only).`
- **免责声明**：工业视觉识别受光照、反光、锈蚀与拍摄角度影响，建议生产环境结合业务规则（如位数校验、历史清单对齐）兜底。

## 5. 推送到 GitHub 的操作命令

确认远程空仓库 `https://github.com/mackjieson/cylinder-mark-ocr.git` 已在 GitHub 创建后，在本临时目录执行：

```bash
cd /tmp/cylinder-mark-ocr-oss
git branch -M main
git remote add origin https://github.com/mackjieson/cylinder-mark-ocr.git
git push -u origin main
```

如果远程仓库已有 README/LICENSE 初始化提交，请先拉取合并或强制覆盖（确认无人协作时）：

```bash
git push -u origin main --force
```
