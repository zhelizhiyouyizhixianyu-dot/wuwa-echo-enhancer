import re
from typing import List, Optional, Sequence, Union

import numpy as np
from opencc import OpenCC
from onnxocr.onnx_paddleocr import ONNXPaddleOcr

from core.game_window import Box

MatchPattern = Union[str, re.Pattern, Sequence[Union[str, re.Pattern]]]


def _match_text(text: str, pattern: MatchPattern) -> bool:
    if isinstance(pattern, (list, tuple)):
        return any(_match_text(text, p) for p in pattern)
    if isinstance(pattern, re.Pattern):
        return bool(pattern.search(text))
    return pattern in text


class OcrEngine:
    """Lightweight wrapper around onnxocr-ppocrv6 with Traditional-to-Simplified conversion."""

    def __init__(self, use_openvino: bool = True, use_npu: bool = True):
        self._cc = OpenCC("t2s")
        try:
            self._ocr = ONNXPaddleOcr(
                use_angle_cls=False,
                use_openvino=use_openvino,
                use_npu=use_npu,
            )
        except Exception:
            self._ocr = ONNXPaddleOcr(use_angle_cls=False, use_openvino=False)

    def ocr(
        self,
        frame: np.ndarray,
        x1: float = 0.0,
        y1: float = 0.0,
        x2: float = 1.0,
        y2: float = 1.0,
        match: Optional[MatchPattern] = None,
        box: Optional[Box] = None,
    ) -> List[Box]:
        h, w = frame.shape[:2]
        if box is not None:
            px1 = max(0, int(round(box.x)))
            py1 = max(0, int(round(box.y)))
            px2 = min(w, int(round(box.x + box.width)))
            py2 = min(h, int(round(box.y + box.height)))
        else:
            px1 = max(0, int(round(x1 * w)))
            py1 = max(0, int(round(y1 * h)))
            px2 = min(w, int(round(x2 * w)))
            py2 = min(h, int(round(y2 * h)))

        if px2 <= px1 or py2 <= py1:
            return []

        crop = frame[py1:py2, px1:px2]
        raw = self._ocr.ocr(crop)
        if not raw or not raw[0]:
            return []

        results: List[Box] = []
        for line in raw[0]:
            pts, (text, score) = line[0], line[1]
            simplified = self._cc.convert(text).strip()
            if match is not None and not _match_text(simplified, match):
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            bx = px1 + min(xs)
            by = py1 + min(ys)
            bw = max(xs) - min(xs)
            bh = max(ys) - min(ys)
            results.append(Box(bx, by, bw, bh, name=simplified, confidence=float(score)))

        return results

    @staticmethod
    def find_boxes(boxes: List[Box], match: MatchPattern) -> List[Box]:
        return [b for b in boxes if _match_text(b.name, match)]
