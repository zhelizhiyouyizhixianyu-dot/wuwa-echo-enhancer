import os
import re
import shutil
import threading
import time
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np

from core.game_window import (
    Box,
    bring_to_foreground,
    capture_frame,
    click_screen,
    find_game_window,
    get_bounding_box,
    get_client_rect,
    send_key,
)
from core.echo_optimizer import EchoDPOptimizer
from core.ocr_engine import OcrEngine
from core.template_matcher import TemplateMatcher

number_pattern = re.compile(r"^[\d.%％ ]+$")
property_pattern = re.compile(r"[\u4e00-\u9fff]{2,}")

ALL_VALID_STATS = [
    "暴击伤害",
    "暴击",
    "攻击百分比",
    "生命百分比",
    "防御百分比",
    "攻击",
    "生命",
    "防御",
    "共鸣效率",
    "普攻伤害加成",
    "重击伤害加成",
    "共鸣解放伤害加成",
    "共鸣技能伤害加成",
]

DEFAULT_CONFIG = {
    "优化模式": "balanced",
    "必须有双爆": True,
    "双爆出现之前必须全有效词条": True,
    "双爆总计>=": 13.8,
    "首条双爆>=": 6.9,
    "有效词条>=": 3,
    "第一条必须为有效词条": True,
    "有效词条": ["暴击", "暴击伤害", "攻击百分比"],
    "Pause after Success": True,
    "hotkey": "f9",
}


class TaskStoppedException(Exception):
    pass


def parse_number(text: str) -> float:
    try:
        return float(text.replace("％", "%").split("%")[0])
    except (ValueError, IndexError):
        return 0.0


class EchoEnhancer:
    """Standalone foreground Wuthering Waves Echo batch enhancer."""

    def __init__(
        self,
        config: Dict,
        ocr_engine: OcrEngine,
        matcher: TemplateMatcher,
        stop_event: threading.Event,
        pause_event: threading.Event,
        log_cb: Callable[[str], None],
        stats_cb: Callable[[int, int, str], None],
        on_paused_cb: Optional[Callable[[], None]] = None,
    ):
        self.config = config
        self.ocr_engine = ocr_engine
        self.matcher = matcher
        self.stop_event = stop_event
        self.pause_event = pause_event
        self.log = log_cb
        self.stats_cb = stats_cb
        self.on_paused_cb = on_paused_cb

        self.hwnd: Optional[int] = None
        self.frame: Optional[np.ndarray] = None
        self.success_count = 0
        self.failed_count = 0
        self.fail_reason = ""
        self.screenshots_dir = os.path.abspath("screenshots")

        opt_mode = self.config.get("优化模式", "balanced")
        self.optimizer: Optional[EchoDPOptimizer] = None
        if opt_mode != "classic":
            self.optimizer = EchoDPOptimizer(
                need_double_crit=self.config.get("必须有双爆", True),
                min_crit_total=self.config.get("双爆总计>=", 13.8),
                min_valid_count=self.config.get("有效词条>=", 3),
                valid_stats=self.config.get("有效词条") or [],
                mode=opt_mode,
            )

    def _check_control(self):
        if self.stop_event.is_set():
            raise TaskStoppedException("任务已停止")
        while self.pause_event.is_set():
            if self.stop_event.is_set():
                raise TaskStoppedException("任务已停止")
            time.sleep(0.1)

    def sleep(self, seconds: float):
        end = time.time() + seconds
        while time.time() < end:
            self._check_control()
            time.sleep(min(0.05, max(0.0, end - time.time())))

    def next_frame(self) -> np.ndarray:
        self._check_control()
        if not self.hwnd:
            raise RuntimeError("未找到鸣潮游戏窗口")
        frame = capture_frame(self.hwnd)
        if frame is None:
            raise RuntimeError("无法截取游戏画面（请确认游戏窗口未最小化）")
        self.frame = frame
        return frame

    def box_of_screen(self, x1: float, y1: float, x2: float, y2: float) -> Box:
        h, w = self.frame.shape[:2]
        return Box(x1 * w, y1 * h, (x2 - x1) * w, (y2 - y1) * h)

    def click(self, target, after_sleep: float = 0.0):
        self._check_control()
        rect = get_client_rect(self.hwnd)
        if rect is None:
            raise RuntimeError("无法获取游戏窗口坐标")
        left, top, width, height = rect

        if isinstance(target, list):
            if not target:
                return
            target = target[0]

        if isinstance(target, Box):
            sx = left + target.center_x
            sy = top + target.center_y
        elif isinstance(target, tuple) and len(target) == 2:
            sx = left + int(round(target[0] * width))
            sy = top + int(round(target[1] * height))
        else:
            raise TypeError(f"Unsupported click target: {target}")

        click_screen(sx, sy)
        if after_sleep > 0:
            self.sleep(after_sleep)

    def click_rel(self, rx: float, ry: float, after_sleep: float = 0.0):
        self.click((rx, ry), after_sleep=after_sleep)

    def send_key_pressed(self, key_name: str, after_sleep: float = 0.0):
        self._check_control()
        send_key(key_name)
        if after_sleep > 0:
            self.sleep(after_sleep)

    def ocr(self, x1=0.0, y1=0.0, x2=1.0, y2=1.0, match=None, box: Optional[Box] = None) -> List[Box]:
        frame = self.next_frame()
        return self.ocr_engine.ocr(frame, x1, y1, x2, y2, match=match, box=box)

    def wait_ocr(self, x1=0.0, y1=0.0, x2=1.0, y2=1.0, match=None, time_out: float = 2.0, settle_time: float = 0.0) -> List[Box]:
        start = time.time()
        while True:
            res = self.ocr(x1, y1, x2, y2, match=match)
            if res:
                if settle_time > 0:
                    self.sleep(settle_time)
                return res
            if time.time() - start >= time_out:
                return []
            self.sleep(0.1)

    def wait_click_ocr(self, x1=0.0, y1=0.0, x2=1.0, y2=1.0, match=None, time_out: float = 2.0, settle_time: float = 0.0, after_sleep: float = 0.0) -> bool:
        res = self.wait_ocr(x1, y1, x2, y2, match=match, time_out=time_out, settle_time=settle_time)
        if res:
            self.click(res[0], after_sleep=after_sleep)
            return True
        return False

    def find_echo_enhance(self):
        return self.ocr(0.82, 0.86, 0.97, 0.96, match="培养")

    def is_0_level(self):
        return self.ocr(0.65, 0.35, 1.0, 0.57, match=re.compile("声骸技能"))

    def select_0_level_echo(self) -> bool:
        self.click_rel(0.13, 0.21, after_sleep=0.5)
        if self.is_0_level():
            return True
        for _ in range(2):
            self.click_rel(0.35, 0.917, after_sleep=0.5)
        self.click_rel(0.13, 0.21, after_sleep=0.5)
        return bool(self.is_0_level())

    def find_add_mat(self):
        return self.wait_ocr(0.09, 0.6, 0.38, 0.86, match=["阶段放入"], time_out=1.0)

    def click_skip_dialog_confirm(self) -> bool:
        frame = self.next_frame()
        skip_dialog_confirm = self.matcher.find_one(
            frame,
            ["confirm_btn_hcenter_vcenter", "confirm_btn_highlight_hcenter_vcenter"],
            horizontal_variance=0.1,
            vertical_variance=0.1,
        )
        if not skip_dialog_confirm:
            return False

        skip_dialog_check = self.matcher.find_one(
            frame,
            "skip_dialog_check",
            horizontal_variance=0.1,
            vertical_variance=0.1,
        )
        if not skip_dialog_check:
            feat = self.matcher.features.get("skip_dialog_check")
            if feat:
                wide_tmpl = cv2.resize(feat.mat, (0, 0), fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA)
                skip_dialog_check = self.matcher.find_one(
                    frame,
                    "skip_dialog_check",
                    box=self.box_of_screen(0.35, 0.45, 0.55, 0.65),
                    template=wide_tmpl,
                )
        if not skip_dialog_check:
            return False

        self.log("检测到本次登录不再提示弹窗，自动确认")
        self.sleep(0.5)
        self.click(skip_dialog_check)
        self.sleep(0.5)
        self.click(skip_dialog_confirm)
        self.sleep(0.2)
        return True

    def screenshot_echo(self, rel_name: str):
        echo_img = self.box_of_screen(0.09, 0.09, 0.37, 0.55).crop_frame(self.frame)
        out_path = os.path.join(self.screenshots_dir, f"{rel_name}.png")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        ok, buf = cv2.imencode(".png", echo_img)
        if ok:
            buf.tofile(out_path)

    def esc(self):
        start = time.time()
        last_esc = 0.0
        while not self.find_echo_enhance() and time.time() - start < 10:
            if time.time() - last_esc >= 4.0:
                self.send_key_pressed("esc", after_sleep=0.2)
                last_esc = time.time()
            else:
                self.sleep(0.2)
        self.sleep(0.1)

    def trash_and_esc(self):
        self.failed_count += 1
        self.stats_cb(self.success_count, self.failed_count, "丢弃不达标声骸")
        start = time.time()
        success = False
        h, w = self.frame.shape[:2]
        drop_status_box = get_bounding_box([
            self.matcher.get_box_by_name("echo_dropped", w, h),
            self.matcher.get_box_by_name("echo_not_dropped", w, h),
        ]).scale(1.05)

        while time.time() - start < 5:
            frame = self.next_frame()
            drop_status = self.matcher.find_best_match_in_box(
                frame, drop_status_box, ["echo_dropped", "echo_not_dropped"], threshold=0.7
            )
            if not drop_status:
                raise RuntimeError("无法判断声骸丢弃状态！")
            if drop_status.name == "echo_not_dropped":
                self.send_key_pressed("z", after_sleep=1.0)
            else:
                self.log("丢弃成功")
                success = True
                break
        if not success:
            raise RuntimeError("丢弃声骸失败！")

        safe_reason = re.sub(r'[<>:"/\\|?*]', "", self.fail_reason)
        self.screenshot_echo(f"failed/{self.failed_count}_{safe_reason}")
        self.esc()
        self.log("不符合条件，已丢弃")
        self.wait_ocr(0.82, 0.86, 0.97, 0.96, match="培养", settle_time=0.1)

    def lock_and_esc(self):
        self.success_count += 1
        self.stats_cb(self.success_count, self.failed_count, "锁定达标声骸")
        start = time.time()
        success = False
        h, w = self.frame.shape[:2]
        lock_status_box = get_bounding_box([
            self.matcher.get_box_by_name("echo_locked", w, h),
            self.matcher.get_box_by_name("echo_not_locked", w, h),
        ]).scale(1.05)

        while time.time() - start < 5:
            frame = self.next_frame()
            lock_status = self.matcher.find_best_match_in_box(
                frame, lock_status_box, ["echo_locked", "echo_not_locked"], threshold=0.7
            )
            if not lock_status:
                raise RuntimeError("无法判断声骸锁定状态！")
            if lock_status.name == "echo_not_locked":
                self.send_key_pressed("c", after_sleep=1.0)
            else:
                self.log("锁定成功")
                success = True
                break
        if not success:
            raise RuntimeError("锁定声骸失败！")

        self.screenshot_echo(f"success/{self.success_count}")
        self.log("强化成功并已锁定！")
        if self.config.get("Pause after Success", True):
            self.log("已找到符合条件的声骸，任务暂停（按快捷键或点击继续）")
            self.pause_event.set()
            if self.on_paused_cb:
                self.on_paused_cb()
            self._check_control()
        self.esc()
        self.wait_ocr(0.82, 0.86, 0.97, 0.96, match="培养", settle_time=0.1)

    def check_echo_stats(self, properties: List[Box], values: List[Box]) -> bool:
        self.fail_reason = ""
        invalid_count = 0

        paired_stats = []
        unmatched_values = values.copy()
        for prop in properties:
            matched_val_text = "0"
            if unmatched_values:
                closest_val = min(unmatched_values, key=lambda v: abs(prop.y - v.y))
                matched_val_text = closest_val.name
                unmatched_values.remove(closest_val)
            paired_stats.append((prop.name, matched_val_text))

        total_count = len(paired_stats)
        crit_rate_val = 0.0
        crit_dmg_val = 0.0
        has_crit_rate = False
        has_crit_dmg = False
        other_valid_count = 0
        checked_first_crit = False
        has_encountered_crit = False
        use_dp = self.optimizer is not None

        valid_stats = self.config.get("有效词条") or []

        for p_raw, v_str in paired_stats:
            p = p_raw
            if "暴击伤害" in p:
                p = "暴击伤害"
            elif "暴击" in p:
                p = "暴击"
            elif "攻击" in p:
                p = "攻击" + ("百分比" if "%" in v_str or "％" in v_str else "")
            elif "生命" in p:
                p = "生命" + ("百分比" if "%" in v_str or "％" in v_str else "")
            elif "防御" in p:
                p = "防御" + ("百分比" if "%" in v_str or "％" in v_str else "")
            elif "效率" in p:
                p = "共鸣效率"
            elif "普攻" in p:
                p = "普攻伤害加成"
            elif "重击" in p:
                p = "重击伤害加成"
            elif "解放" in p:
                p = "共鸣解放伤害加成"
            elif "技能" in p:
                p = "共鸣技能伤害加成"

            v = parse_number(v_str)
            is_valid_prop = True
            is_crit_stat = p in ["暴击", "暴击伤害"]

            if (
                not use_dp
                and self.config.get("双爆出现之前必须全有效词条")
                and "暴击" in valid_stats
                and "暴击伤害" in valid_stats
                and not has_encountered_crit
            ):
                if not is_crit_stat:
                    if p not in valid_stats:
                        self.fail_reason = f"双爆前含无效_{p}"
                        self.log(f"双爆前出现无效词条 {p}，丢弃")
                        return False
                else:
                    has_encountered_crit = True

            if is_valid_prop and p not in valid_stats:
                is_valid_prop = False

            if p == "暴击":
                has_crit_rate = True
                crit_rate_val += v
                if not use_dp and "暴击" in valid_stats and not checked_first_crit:
                    checked_first_crit = True
                    if v < self.config.get("首条双爆>=", 6.9):
                        self.fail_reason = f"首条暴击不足_{v}"
                        self.log(f"首条暴击 {v} < {self.config.get('首条双爆>=')}，丢弃")
                        return False

            elif p == "暴击伤害":
                has_crit_dmg = True
                crit_dmg_val += v
                if not use_dp and "暴击伤害" in valid_stats and not checked_first_crit:
                    checked_first_crit = True
                    if v / 2 < self.config.get("首条双爆>=", 6.9):
                        self.fail_reason = f"首条爆伤不足_{v}"
                        self.log(f"首条爆伤 {v} (折算 {v/2:.1f}) < {self.config.get('首条双爆>=')}，丢弃")
                        return False
            elif is_valid_prop:
                other_valid_count += 1

            if not is_valid_prop:
                invalid_count += 1

        if self.config.get("必须有双爆"):
            missing_crit = (0 if has_crit_rate else 1) + (0 if has_crit_dmg else 1)
            remaining_slots = 5 - total_count
            if remaining_slots < missing_crit:
                self.fail_reason = f"无法凑齐双爆_缺{missing_crit}"
                self.log(f"剩余 {remaining_slots} 孔无法凑齐双爆（缺 {missing_crit}），丢弃")
                return False

        if has_crit_rate and has_crit_dmg:
            total_score = crit_rate_val + (crit_dmg_val / 2)
            if total_score < self.config.get("双爆总计>=", 13.8):
                self.fail_reason = f"双爆总计不足_{total_score:.1f}"
                self.log(f"双爆总分 {total_score:.1f} < {self.config.get('双爆总计>=')}，丢弃")
                return False

        valid_count = total_count - invalid_count
        remaining_slots = 5 - total_count
        if (valid_count + remaining_slots) < self.config.get("有效词条>=", 3):
            self.fail_reason = f"有效词条不足_上限{valid_count + remaining_slots}"
            self.log("剩余孔位无法凑齐所需有效词条数量，丢弃")
            return False

        if use_dp:
            keep, dp_reason = self.optimizer.should_continue(
                total_count,
                crit_rate_val if has_crit_rate else None,
                crit_dmg_val if has_crit_dmg else None,
                other_valid_count,
            )
            if not keep:
                self.fail_reason = dp_reason
                self.log(f"DP 智能止损触发 ({dp_reason})，停止强化并丢弃")
                return False
            return True

        if total_count == 1 and self.config.get("第一条必须为有效词条") and invalid_count == 1:
            self.fail_reason = "首条无效"
            self.log("第一条必须为有效词条，丢弃")
            return False

        return True

    def run(self):
        self.hwnd = find_game_window()
        if not self.hwnd:
            raise RuntimeError("未检测到鸣潮游戏窗口，请先启动游戏！")

        if not bring_to_foreground(self.hwnd):
            self.log("警告：未能自动将游戏置顶，请手动点击游戏窗口使其处于前台")
        self.sleep(0.3)

        if os.path.exists(self.screenshots_dir):
            shutil.rmtree(self.screenshots_dir, ignore_errors=True)
        os.makedirs(self.screenshots_dir, exist_ok=True)

        self.success_count = 0
        self.failed_count = 0
        self.stats_cb(0, 0, "运行中")

        while True:
            self._check_control()
            enhance = self.find_echo_enhance()
            if not enhance:
                raise RuntimeError("请先按 B 进入背包声骸界面，过滤并按等级从0排序后再开始！")

            if not self.select_0_level_echo():
                total = self.success_count + self.failed_count
                self.log(f"没有更多 0 级声骸可强化！已完成：共 {total} 个，成功 {self.success_count} 个")
                self.stats_cb(self.success_count, self.failed_count, "已完成")
                if self.success_count >= 1:
                    try:
                        os.startfile(self.screenshots_dir)
                    except Exception as e:
                        self.log(f"无法打开截图目录: {e}")
                return

            start = time.time()
            while time.time() - start < 5:
                if enhance:
                    self.click(enhance, after_sleep=0.5)
                enhance = self.find_echo_enhance()
                if not enhance:
                    break

            while True:
                self._check_control()
                start_wait = time.time()
                have_add_mat = False
                while time.time() - start_wait < 5:
                    add_mat = self.find_add_mat()
                    if add_mat:
                        have_add_mat = True
                        self.click(add_mat, after_sleep=0.3)
                    else:
                        self.next_frame()
                        if have_add_mat:
                            break
                if not have_add_mat:
                    raise RuntimeError("请在游戏强化设置中开启「阶段放入」！")

                if not self.wait_click_ocr(0.1, 0.88, 0.29, 0.96, match=["强化并调谐"], settle_time=0.1, after_sleep=1.5):
                    if self.ocr(0.17, 0.88, 0.29, 0.96, match=["强化"]):
                        raise RuntimeError("请在游戏强化设置中开启「同步调谐」！")
                    raise RuntimeError("未找到「强化并调谐」按钮！")

                while handle := self.wait_ocr(
                    0.24, 0.18, 0.75, 0.98,
                    match=[re.compile("不再提示"), "调谐成功", re.compile("点击任")],
                    time_out=2.0,
                ):
                    if handle[0].name in ["本次登录不再提示", "本次登入不再提示"]:
                        self.click_skip_dialog_confirm()
                    elif handle[0].name in ["点击任意位置返回", "调谐成功"]:
                        self.click(handle, after_sleep=1.0)
                    else:
                        self.sleep(0.5)

                self.sleep(0.1)
                texts = self.ocr(0.09, 0.3, 0.40, 0.53)
                self.log(f"OCR 识别结果: {[(t.name, round(t.y, 1)) for t in texts]}")
                properties = [p for p in self.ocr_engine.find_boxes(texts, property_pattern) if "辅音" not in p.name]
                for p in properties:
                    m = property_pattern.search(p.name)
                    if m:
                        p.name = m.group()
                values = self.ocr_engine.find_boxes(texts, number_pattern)

                if not self.check_echo_stats(properties, values):
                    self.trash_and_esc()
                    break

                if len(properties) >= 5:
                    self.lock_and_esc()
                    break
