#!/usr/bin/env python3
"""Standalone ONNX inference for cylinder-mark-ocr (PP-OCRv4 det + fine-tuned rec v2.2).

Supports end-to-end detection + recognition on full images, or recognition-only
mode (--no-det) on pre-cropped horizontal text lines.
"""
import argparse
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DET_MODEL = os.path.join(BASE_DIR, "models", "det", "ch_PP-OCRv4_det.onnx")
DEFAULT_REC_MODEL = os.path.join(BASE_DIR, "models", "rec", "v2.2", "ch_PP-OCRv4_rec.onnx")
DEFAULT_KEYS_PATH = os.path.join(BASE_DIR, "models", "rec", "v2.2", "ppocr_keys_v1.txt")

DET_MAX_SIDE = 960
REC_HEIGHT = 48
REC_WIDTH = 320
BOX_THRESH = 0.3
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STDV = np.array([0.229, 0.224, 0.225], np.float32)


def _to_det_tensor(bgr, pad_w=0, pad_h=0):
    h = bgr.shape[0] + pad_h
    w = bgr.shape[1] + pad_w
    tensor = np.zeros((3, h, w), np.float32)
    rgb = bgr[:, :, ::-1].astype(np.float32) / 255.0
    rgb = (rgb - MEAN) / STDV
    for c in range(3):
        tensor[c, : bgr.shape[0], : bgr.shape[1]] = rgb[:, :, c]
    return tensor[None]


def tighten_crop(bgr, side_frac=0.02, min_ink=8):
    """Trim low-variance margins on left/right sides of a cropped text line."""
    if bgr is None or bgr.size == 0:
        return bgr
    h, w = bgr.shape[:2]
    if w < 16 or h < 8:
        return bgr
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    col = gray.astype(np.float32).std(axis=0)
    thr = max(3.0, float(np.percentile(col, 40)))
    ink = np.where(col >= thr)[0]
    if ink.size < min_ink:
        return bgr
    x0 = max(0, int(ink[0]) - max(1, int(w * side_frac)))
    x1 = min(w, int(ink[-1]) + 1 + max(1, int(w * side_frac)))
    if x1 - x0 < min_ink:
        return bgr
    return bgr[:, x0:x1]


class CylinderMarkOCR:
    """ONNX-based detector + recognizer for stamped cylinder serial numbers."""

    def __init__(
        self,
        det_model=DEFAULT_DET_MODEL,
        rec_model=DEFAULT_REC_MODEL,
        keys_path=DEFAULT_KEYS_PATH,
        threads=4,
        tighten=False,
    ):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.log_severity_level = 3
        self.det = ort.InferenceSession(det_model, so) if det_model else None
        self.rec = ort.InferenceSession(rec_model, so)
        with open(keys_path, encoding="utf-8") as f:
            self.keys = [ln.rstrip("\r\n") for ln in f if ln.strip()]
        self.tighten = tighten

    def detect(self, bgr):
        if self.det is None:
            raise RuntimeError("Detector model is not loaded")
        scale = min(1.0, DET_MAX_SIDE / max(bgr.shape[:2]))
        small = cv2.resize(bgr, None, fx=scale, fy=scale)
        h = (small.shape[0] // 32) * 32 + 32
        w = (small.shape[1] // 32) * 32 + 32
        tensor = _to_det_tensor(small, w - small.shape[1], h - small.shape[0])
        prob = self.det.run(None, {self.det.get_inputs()[0].name: tensor})[0][0, 0]
        mask = (prob > BOX_THRESH).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in contours:
            if len(c) < 4:
                continue
            rr = cv2.minAreaRect(c)
            if min(rr[1]) < 3 or rr[1][0] * rr[1][1] < 64:
                continue
            rr = (rr[0], (rr[1][0] * 1.5, rr[1][1] * 1.5), rr[2])
            pts = (cv2.boxPoints(rr) / scale).astype(np.float32)
            boxes.append(pts)
        return boxes

    @staticmethod
    def _order_points(box):
        p = sorted(box, key=lambda q: q[0] + q[1])
        tl, br = p[0], p[3]
        p = sorted(box, key=lambda q: q[0] - q[1])
        bl, tr = p[0], p[3]
        return [tl, tr, br, bl]

    def crop_box(self, bgr, box):
        p = self._order_points(box)
        w = max(np.linalg.norm(np.subtract(p[0], p[1])), np.linalg.norm(np.subtract(p[3], p[2])))
        h = max(np.linalg.norm(np.subtract(p[0], p[3])), np.linalg.norm(np.subtract(p[1], p[2])))
        w, h = max(1.0, round(w)), max(1.0, round(h))
        dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
        m = cv2.getPerspectiveTransform(np.array(p, np.float32), dst)
        crop = cv2.warpPerspective(bgr, m, (int(w), int(h)))
        if self.tighten:
            crop = tighten_crop(crop)
        return crop

    def recognize(self, line_bgr):
        if line_bgr is None or line_bgr.size == 0:
            return "", 0.0
        w = max(10, min(round(REC_HEIGHT * line_bgr.shape[1] / line_bgr.shape[0]), REC_WIDTH))
        rz = cv2.resize(line_bgr, (w, REC_HEIGHT))
        tensor = np.full((3, REC_HEIGHT, REC_WIDTH), -1.0, np.float32)
        rgb = rz[:, :, ::-1].astype(np.float32) / 255.0
        rgb = (rgb - 0.5) / 0.5
        for c in range(3):
            tensor[c, :, :w] = rgb[:, :, c]
        logits = self.rec.run(None, {self.rec.get_inputs()[0].name: tensor[None]})[0][0]
        chars = []
        confs = []
        prev = -1
        for row in logits:
            best = int(np.argmax(row))
            if best != 0 and best != prev:
                if best - 1 < len(self.keys):
                    chars.append(self.keys[best - 1])
                    confs.append(float(row[best]))
            prev = best
        text = "".join(ch for ch in chars if ch.isdigit())
        score = float(np.mean(confs)) if confs else 0.0
        return text, score

    def predict(self, bgr, use_det=True, ok_lens=None):
        if not use_det:
            crop = tighten_crop(bgr) if self.tighten else bgr
            text, score = self.recognize(crop)
            if ok_lens and text and len(text) not in ok_lens:
                return []
            return [{"text": text, "score": score, "box": None}] if text else []

        boxes = self.detect(bgr)
        results = []
        for box in boxes:
            crop = self.crop_box(bgr, box)
            text, score = self.recognize(crop)
            if not text:
                continue
            if ok_lens and len(text) not in ok_lens:
                continue
            results.append({"text": text, "score": score, "box": box.tolist()})
        results.sort(key=lambda r: (len(r["text"]), r["score"]), reverse=True)
        return results


def iter_images(path):
    exts = (".jpg", ".jpeg", ".png", ".bmp")
    if os.path.isfile(path):
        yield path
        return
    if os.path.isdir(path):
        for name in sorted(os.listdir(path)):
            if name.lower().endswith(exts):
                yield os.path.join(path, name)
        return
    raise FileNotFoundError(f"Input path not found: {path}")


def main():
    ap = argparse.ArgumentParser(description="Cylinder mark OCR ONNX inference (v2.2)")
    ap.add_argument("--input", required=True, help="Image file or directory")
    ap.add_argument("--det-model", default=DEFAULT_DET_MODEL, help="Path to det ONNX model")
    ap.add_argument("--rec-model", default=DEFAULT_REC_MODEL, help="Path to rec ONNX model")
    ap.add_argument("--keys", default=DEFAULT_KEYS_PATH, help="Path to character dict")
    ap.add_argument("--no-det", action="store_true", help="Skip det and run rec on cropped lines")
    ap.add_argument("--tighten", action="store_true", help="Trim low-variance left/right margins")
    ap.add_argument("--ok-lens", default="", help="Optional comma-separated valid digit lengths, e.g. 6,7,12")
    args = ap.parse_args()

    ok_lens = {int(x) for x in args.ok_lens.split(",") if x.strip().isdigit()}
    ocr = CylinderMarkOCR(
        det_model=None if args.no_det else args.det_model,
        rec_model=args.rec_model,
        keys_path=args.keys,
        tighten=args.tighten,
    )

    for img_path in iter_images(args.input):
        bgr = cv2.imread(img_path)
        if bgr is None:
            print(f"[WARN] Failed to read image: {img_path}", file=sys.stderr)
            continue
        preds = ocr.predict(bgr, use_det=not args.no_det, ok_lens=ok_lens)
        if not preds:
            print(f"{img_path}\t<EMPTY>")
        else:
            best = preds[0]
            print(f"{img_path}\t{best['text']}\t(score={best['score']:.4f})")


if __name__ == "__main__":
    main()
