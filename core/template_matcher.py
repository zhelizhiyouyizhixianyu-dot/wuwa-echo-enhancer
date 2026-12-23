import os
import re
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Union

import cv2
import numpy as np

from core.game_window import Box

_FILENAME_RE = re.compile(r"^(.+)_(\d+)x(\d+)_(\d+)_(\d+)\.png$")


def _resolve_template_folder(folder: str) -> str:
    if os.path.isabs(folder) and os.path.exists(folder):
        return folder
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    candidate = os.path.join(base, folder)
    if os.path.exists(candidate):
        return candidate
    return os.path.abspath(folder)


@dataclass
class TemplateFeature:
    name: str
    mat: np.ndarray
    ref_w: int
    ref_h: int
    ref_x: int
    ref_y: int


class TemplateMatcher:
    """OpenCV template matcher with multi-resolution scaling."""

    def __init__(self, template_folder: str = os.path.join("assets", "templates")):
        self.folder = _resolve_template_folder(template_folder)
        self.features: Dict[str, TemplateFeature] = {}
        self._load_templates()

    def _load_templates(self):
        if not os.path.isdir(self.folder):
            raise FileNotFoundError(f"Template folder not found: {self.folder}")
        for fname in os.listdir(self.folder):
            m = _FILENAME_RE.match(fname)
            if not m:
                continue
            name, rw, rh, rx, ry = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5))
            path = os.path.join(self.folder, fname)
            mat = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if mat is None:
                continue
            self.features[name] = TemplateFeature(name, mat, rw, rh, rx, ry)

    def _scaled_template_and_box(self, name: str, cur_w: int, cur_h: int):
        feat = self.features[name]
        sx = cur_w / feat.ref_w
        sy = cur_h / feat.ref_h
        th, tw = feat.mat.shape[:2]
        new_w = max(1, int(round(tw * sx)))
        new_h = max(1, int(round(th * sy)))
        if new_w != tw or new_h != th:
            interp = cv2.INTER_AREA if (sx < 1.0 or sy < 1.0) else cv2.INTER_LINEAR
            scaled_mat = cv2.resize(feat.mat, (new_w, new_h), interpolation=interp)
        else:
            scaled_mat = feat.mat

        if "_hcenter" in name:
            x = cur_w / 2 - (feat.ref_w / 2 - feat.ref_x) * sy
        else:
            x = feat.ref_x * sx
        if "_vcenter" in name:
            y = cur_h / 2 - (feat.ref_h / 2 - feat.ref_y) * sy
        else:
            y = feat.ref_y * sy
        return scaled_mat, Box(x, y, new_w, new_h, name=name)

    def get_box_by_name(self, name: str, cur_w: int, cur_h: int) -> Box:
        _, box = self._scaled_template_and_box(name, cur_w, cur_h)
        return box

    def find_one(
        self,
        frame: np.ndarray,
        names: Union[str, Sequence[str]],
        box: Optional[Box] = None,
        threshold: float = 0.8,
        horizontal_variance: float = 0.002,
        vertical_variance: float = 0.002,
        template: Optional[np.ndarray] = None,
    ) -> Optional[Box]:
        name_list = [names] if isinstance(names, str) else list(names)
        cur_h, cur_w = frame.shape[:2]

        for name in name_list:
            if name not in self.features:
                continue
            scaled_mat, expected_box = self._scaled_template_and_box(name, cur_w, cur_h)
            if template is not None:
                scaled_mat = template

            th, tw = scaled_mat.shape[:2]
            if box is not None:
                rx1 = max(0, int(round(box.x)))
                ry1 = max(0, int(round(box.y)))
                rx2 = min(cur_w, int(round(box.x + box.width)))
                ry2 = min(cur_h, int(round(box.y + box.height)))
            else:
                pad_x = int(round(horizontal_variance * cur_w))
                pad_y = int(round(vertical_variance * cur_h))
                rx1 = max(0, int(round(expected_box.x)) - pad_x)
                ry1 = max(0, int(round(expected_box.y)) - pad_y)
                rx2 = min(cur_w, int(round(expected_box.x + expected_box.width)) + pad_x)
                ry2 = min(cur_h, int(round(expected_box.y + expected_box.height)) + pad_y)

            region = frame[ry1:ry2, rx1:rx2]
            if region.shape[0] < th or region.shape[1] < tw:
                continue

            res = cv2.matchTemplate(region, scaled_mat, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val >= threshold:
                return Box(
                    rx1 + max_loc[0],
                    ry1 + max_loc[1],
                    tw,
                    th,
                    name=name,
                    confidence=float(max_val),
                )
        return None

    def find_best_match_in_box(
        self,
        frame: np.ndarray,
        box: Box,
        names: Sequence[str],
        threshold: float = 0.7,
    ) -> Optional[Box]:
        best: Optional[Box] = None
        for name in names:
            found = self.find_one(frame, name, box=box, threshold=threshold)
            if found and (best is None or found.confidence > best.confidence):
                best = found
        return best
