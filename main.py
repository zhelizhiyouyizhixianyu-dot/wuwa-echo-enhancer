import ctypes
import json
import logging
import multiprocessing
import os
import sys
import threading
import traceback
from datetime import datetime
from typing import Dict

from pynput import keyboard
from PySide6.QtCore import Qt, QTimer, Signal, QObject
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.echo_enhancer import (
    ALL_VALID_STATS,
    DEFAULT_CONFIG,
    EchoEnhancer,
    TaskStoppedException,
)
from core.echo_optimizer import (
    EchoDPOptimizer,
    OPTIMIZE_MODES,
    get_double_crit_total_options,
)
from core.game_window import bring_to_foreground, find_game_window, get_client_rect, is_admin
from core.ocr_engine import OcrEngine
from core.template_matcher import TemplateMatcher

CONFIG_PATH = os.path.join("configs", "echo_enhancer.json")
HOTKEY_OPTIONS = ["f6", "f7", "f8", "f9", "f10", "f11", "f12", "insert", "home"]


def _resource_path(rel_path: str) -> str:
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, rel_path)


def load_config() -> Dict:
    cfg = dict(DEFAULT_CONFIG)
    if os.path.isfile(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                cfg.update(saved)
        except Exception:
            pass
    return cfg


def save_config(cfg: Dict):
    os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


class WorkerSignals(QObject):
    log = Signal(str)
    stats = Signal(int, int, str)
    finished = Signal()
    paused = Signal()
    ocr_ready = Signal(bool, str)
    hotkey_pressed = Signal()


class EchoEnhancerWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.config = load_config()
        self.signals = WorkerSignals()
        self.ocr_engine = None
        self.matcher = None
        self.worker_thread = None
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.hotkey_listener = None

        self.setWindowTitle("OK-WW 鸣潮批量强化声骸 (独立前台版)")
        icon_path = _resource_path(os.path.join("icons", "icon.png"))
        if os.path.isfile(icon_path):
            self.setWindowIcon(QIcon(icon_path))
        self.resize(860, 680)
        self.setMinimumSize(780, 600)

        self._build_ui()
        self._load_ui_from_config()
        self._connect_signals()
        self._start_hotkey_listener()
        self._init_engines_async()

        self.window_timer = QTimer(self)
        self.window_timer.timeout.connect(self._refresh_game_status)
        self.window_timer.start(2000)
        self._refresh_game_status()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setSpacing(10)
        root.setContentsMargins(14, 14, 14, 14)

        # Header / Status bar
        status_layout = QHBoxLayout()
        self.game_status_label = QLabel("游戏窗口：检测中...")
        self.admin_status_label = QLabel(
            "权限：管理员" if is_admin() else "权限：普通用户（建议以管理员运行）"
        )
        self.ocr_status_label = QLabel("OCR 引擎：正在加载...")
        status_layout.addWidget(self.game_status_label)
        status_layout.addSpacing(16)
        status_layout.addWidget(self.admin_status_label)
        status_layout.addStretch()
        status_layout.addWidget(self.ocr_status_label)
        root.addLayout(status_layout)

        # Rules group
        rules_group = QGroupBox("强化过滤规则与智能省资源方案")
        rules_layout = QGridLayout(rules_group)

        mode_layout = QHBoxLayout()
        mode_layout.addWidget(QLabel("强化优化策略:"))
        self.combo_opt_mode = QComboBox()
        for mode_key, meta in OPTIMIZE_MODES.items():
            self.combo_opt_mode.addItem(meta["label"], mode_key)
        mode_layout.addWidget(self.combo_opt_mode, 1)
        rules_layout.addLayout(mode_layout, 0, 0, 1, 2)

        self.cb_need_double_crit = QCheckBox("必须有双爆")
        self.cb_need_double_crit.setToolTip("如果开启，声骸最终必须同时拥有暴击和暴击伤害；剩余孔位不足则丢弃")
        self.cb_valid_before_crit = QCheckBox("双爆出现之前必须全有效词条 (仅经典模式)")
        self.cb_first_valid = QCheckBox("第一条必须为有效词条 (仅经典模式)")
        self.cb_pause_on_success = QCheckBox("强化成功后暂停")

        rules_layout.addWidget(self.cb_need_double_crit, 1, 0)
        rules_layout.addWidget(self.cb_valid_before_crit, 1, 1)
        rules_layout.addWidget(self.cb_first_valid, 2, 0)
        rules_layout.addWidget(self.cb_pause_on_success, 2, 1)

        self.combo_crit_total = QComboBox()
        for val, label in get_double_crit_total_options():
            self.combo_crit_total.addItem(label, val)

        self.spin_first_crit = QDoubleSpinBox()
        self.spin_first_crit.setRange(0.0, 50.0)
        self.spin_first_crit.setSingleStep(0.3)
        self.spin_first_crit.setDecimals(1)

        self.spin_valid_count = QSpinBox()
        self.spin_valid_count.setRange(0, 5)

        num_layout = QHBoxLayout()
        num_layout.addWidget(QLabel("双爆总计 >= (暴击+爆伤/2):"))
        num_layout.addWidget(self.combo_crit_total)
        num_layout.addSpacing(12)
        num_layout.addWidget(QLabel("首条双爆 >= (仅经典):"))
        num_layout.addWidget(self.spin_first_crit)
        num_layout.addSpacing(12)
        num_layout.addWidget(QLabel("有效词条 >=:"))
        num_layout.addWidget(self.spin_valid_count)
        num_layout.addStretch()
        rules_layout.addLayout(num_layout, 3, 0, 1, 2)

        self.lbl_dp_summary = QLabel("正在计算最优强化策略...")
        self.lbl_dp_summary.setWordWrap(True)
        self.lbl_dp_summary.setStyleSheet(
            "QLabel { background-color: rgba(100, 149, 237, 0.12); "
            "border: 1px solid rgba(100, 149, 237, 0.35); border-radius: 4px; padding: 6px 8px; }"
        )
        rules_layout.addWidget(self.lbl_dp_summary, 4, 0, 1, 2)

        root.addWidget(rules_group)

        # Valid stats checkboxes
        stats_group = QGroupBox("有效词条")
        stats_grid = QGridLayout(stats_group)
        self.stat_checkboxes: Dict[str, QCheckBox] = {}
        for idx, stat_name in enumerate(ALL_VALID_STATS):
            cb = QCheckBox(stat_name)
            self.stat_checkboxes[stat_name] = cb
            stats_grid.addWidget(cb, idx // 5, idx % 5)
        root.addWidget(stats_group)

        # Control bar + Hotkey
        ctrl_layout = QHBoxLayout()
        ctrl_layout.addWidget(QLabel("开始/停止快捷键:"))
        self.combo_hotkey = QComboBox()
        for hk in HOTKEY_OPTIONS:
            self.combo_hotkey.addItem(hk.upper(), hk)
        ctrl_layout.addWidget(self.combo_hotkey)

        ctrl_layout.addSpacing(12)
        self.btn_start = QPushButton("开始强化 (F9)")
        self.btn_start.setMinimumHeight(34)
        self.btn_pause_resume = QPushButton("继续")
        self.btn_pause_resume.setMinimumHeight(34)
        self.btn_pause_resume.setEnabled(False)
        self.btn_stop = QPushButton("停止")
        self.btn_stop.setMinimumHeight(34)
        self.btn_stop.setEnabled(False)
        self.btn_open_screenshots = QPushButton("打开截图目录")
        self.btn_open_screenshots.setMinimumHeight(34)

        ctrl_layout.addWidget(self.btn_start)
        ctrl_layout.addWidget(self.btn_pause_resume)
        ctrl_layout.addWidget(self.btn_stop)
        ctrl_layout.addStretch()
        ctrl_layout.addWidget(self.btn_open_screenshots)
        root.addLayout(ctrl_layout)

        # Stats summary
        summary_layout = QHBoxLayout()
        self.lbl_success = QLabel("成功声骸: 0")
        self.lbl_failed = QLabel("失败声骸: 0")
        self.lbl_state = QLabel("状态: 待机")
        summary_layout.addWidget(self.lbl_success)
        summary_layout.addSpacing(20)
        summary_layout.addWidget(self.lbl_failed)
        summary_layout.addSpacing(20)
        summary_layout.addWidget(self.lbl_state)
        summary_layout.addStretch()
        root.addLayout(summary_layout)

        # Tip + Log
        tip = QLabel("使用说明：游戏中按 B 进入背包声骸界面，过滤需要强化的声骸并按等级从 0 排序；开启「阶段放入」与「同步调谐」，语言需为简/繁体中文。")
        tip.setWordWrap(True)
        root.addWidget(tip)

        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        root.addWidget(self.log_view, 1)

    def _connect_signals(self):
        self.signals.log.connect(self._append_log)
        self.signals.stats.connect(self._update_stats)
        self.signals.finished.connect(self._on_worker_finished)
        self.signals.paused.connect(self._on_worker_paused)
        self.signals.ocr_ready.connect(self._on_ocr_ready)
        self.signals.hotkey_pressed.connect(self._on_hotkey_triggered)

        self.btn_start.clicked.connect(self.start_task)
        self.btn_pause_resume.clicked.connect(self.resume_task)
        self.btn_stop.clicked.connect(self.stop_task)
        self.btn_open_screenshots.clicked.connect(self._open_screenshots)
        self.combo_hotkey.currentIndexChanged.connect(self._on_hotkey_changed)
        self.combo_opt_mode.currentIndexChanged.connect(self._save_ui_to_config)

        for w in [
            self.cb_need_double_crit,
            self.cb_valid_before_crit,
            self.cb_first_valid,
            self.cb_pause_on_success,
        ]:
            w.stateChanged.connect(self._save_ui_to_config)
        self.combo_crit_total.currentIndexChanged.connect(self._save_ui_to_config)
        self.spin_first_crit.valueChanged.connect(self._save_ui_to_config)
        self.spin_valid_count.valueChanged.connect(self._save_ui_to_config)
        for cb in self.stat_checkboxes.values():
            cb.stateChanged.connect(self._save_ui_to_config)

    def _load_ui_from_config(self):
        opt_mode = str(self.config.get("优化模式", "balanced"))
        m_idx = self.combo_opt_mode.findData(opt_mode)
        if m_idx >= 0:
            self.combo_opt_mode.setCurrentIndex(m_idx)

        self.cb_need_double_crit.setChecked(bool(self.config.get("必须有双爆", True)))
        self.cb_valid_before_crit.setChecked(bool(self.config.get("双爆出现之前必须全有效词条", True)))
        self.cb_first_valid.setChecked(bool(self.config.get("第一条必须为有效词条", True)))
        self.cb_pause_on_success.setChecked(bool(self.config.get("Pause after Success", True)))
        target_crit_total = float(self.config.get("双爆总计>=", 13.8))
        best_c_idx = 0
        best_c_diff = float("inf")
        for i in range(self.combo_crit_total.count()):
            diff = abs(float(self.combo_crit_total.itemData(i)) - target_crit_total)
            if diff < best_c_diff:
                best_c_diff = diff
                best_c_idx = i
        self.combo_crit_total.setCurrentIndex(best_c_idx)
        self.spin_first_crit.setValue(float(self.config.get("首条双爆>=", 6.9)))
        self.spin_valid_count.setValue(int(self.config.get("有效词条>=", 3)))

        valid_stats = set(self.config.get("有效词条") or [])
        for name, cb in self.stat_checkboxes.items():
            cb.setChecked(name in valid_stats)

        hk = str(self.config.get("hotkey", "f9")).lower()
        idx = self.combo_hotkey.findData(hk)
        if idx >= 0:
            self.combo_hotkey.setCurrentIndex(idx)
        self._update_start_button_text()
        self._refresh_optimizer_preview()

    def _save_ui_to_config(self):
        self.config["优化模式"] = self.combo_opt_mode.currentData() or "balanced"
        self.config["必须有双爆"] = self.cb_need_double_crit.isChecked()
        self.config["双爆出现之前必须全有效词条"] = self.cb_valid_before_crit.isChecked()
        self.config["第一条必须为有效词条"] = self.cb_first_valid.isChecked()
        self.config["Pause after Success"] = self.cb_pause_on_success.isChecked()
        self.config["双爆总计>="] = round(float(self.combo_crit_total.currentData() or 13.8), 1)
        self.config["首条双爆>="] = round(self.spin_first_crit.value(), 1)
        self.config["有效词条>="] = self.spin_valid_count.value()
        self.config["有效词条"] = [
            name for name, cb in self.stat_checkboxes.items() if cb.isChecked()
        ]
        self.config["hotkey"] = self.combo_hotkey.currentData() or "f9"
        save_config(self.config)
        self._refresh_optimizer_preview()

    def _refresh_optimizer_preview(self):
        mode = self.config.get("优化模式", "balanced")
        is_classic = mode == "classic"
        self.cb_valid_before_crit.setEnabled(is_classic)
        self.cb_first_valid.setEnabled(is_classic)
        self.spin_first_crit.setEnabled(is_classic)

        opt = EchoDPOptimizer(
            need_double_crit=self.config.get("必须有双爆", True),
            min_crit_total=self.config.get("双爆总计>=", 13.8),
            min_valid_count=self.config.get("有效词条>=", 3),
            valid_stats=self.config.get("有效词条") or [],
            mode=mode,
        )
        self.lbl_dp_summary.setText(opt.format_summary())

    def _update_start_button_text(self):
        hk = (self.combo_hotkey.currentData() or "f9").upper()
        self.btn_start.setText(f"开始强化 ({hk})")

    def _on_hotkey_changed(self):
        self._update_start_button_text()
        self._save_ui_to_config()

    def _start_hotkey_listener(self):
        def _on_press(key):
            target = (self.config.get("hotkey") or "f9").lower()
            key_name = None
            if isinstance(key, keyboard.Key):
                key_name = key.name.lower()
            elif isinstance(key, keyboard.KeyCode) and key.char:
                key_name = key.char.lower()
            if key_name == target:
                self.signals.hotkey_pressed.emit()

        self.hotkey_listener = keyboard.Listener(on_press=_on_press)
        self.hotkey_listener.daemon = True
        self.hotkey_listener.start()

    def _on_hotkey_triggered(self):
        running = self.worker_thread is not None and self.worker_thread.is_alive()
        if not running:
            self.start_task()
        elif self.pause_event.is_set():
            self.resume_task()
        else:
            self.stop_task()

    def _init_engines_async(self):
        self.btn_start.setEnabled(False)

        def _init():
            try:
                matcher = TemplateMatcher(_resource_path(os.path.join("assets", "templates")))
                ocr = OcrEngine(use_openvino=True, use_npu=True)
                self.matcher = matcher
                self.ocr_engine = ocr
                self.signals.ocr_ready.emit(True, f"OCR 就绪 (已加载 {len(matcher.features)} 个模板)")
            except Exception as e:
                self.signals.ocr_ready.emit(False, f"OCR 加载失败: {e}")

        threading.Thread(target=_init, daemon=True).start()

    def _on_ocr_ready(self, ok: bool, msg: str):
        self.ocr_status_label.setText(f"OCR 引擎：{msg}")
        self._append_log(msg)
        if ok:
            self.btn_start.setEnabled(True)

    def _refresh_game_status(self):
        hwnd = find_game_window()
        if not hwnd:
            self.game_status_label.setText("游戏窗口：未检测到鸣潮")
            return
        rect = get_client_rect(hwnd)
        if rect:
            _, _, w, h = rect
            self.game_status_label.setText(f"游戏窗口：已连接 ({w}x{h})")
        else:
            self.game_status_label.setText("游戏窗口：已找到（当前最小化）")

    def _append_log(self, text: str):
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_view.append(f"[{ts}] {text}")

    def _update_stats(self, success: int, failed: int, state: str):
        self.lbl_success.setText(f"成功声骸: {success}")
        self.lbl_failed.setText(f"失败声骸: {failed}")
        self.lbl_state.setText(f"状态: {state}")

    def start_task(self):
        if self.ocr_engine is None or self.matcher is None:
            self._append_log("OCR 引擎尚未加载完成，请稍候")
            return
        if self.worker_thread is not None and self.worker_thread.is_alive():
            return

        self._save_ui_to_config()
        self.stop_event.clear()
        self.pause_event.clear()

        self.btn_start.setEnabled(False)
        self.btn_pause_resume.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self._append_log("开始执行批量强化声骸...")

        cfg_copy = dict(self.config)

        def _run():
            enhancer = EchoEnhancer(
                config=cfg_copy,
                ocr_engine=self.ocr_engine,
                matcher=self.matcher,
                stop_event=self.stop_event,
                pause_event=self.pause_event,
                log_cb=self.signals.log.emit,
                stats_cb=self.signals.stats.emit,
                on_paused_cb=self.signals.paused.emit,
            )
            try:
                enhancer.run()
            except TaskStoppedException as e:
                self.signals.log.emit(str(e))
                self.signals.stats.emit(enhancer.success_count, enhancer.failed_count, "已停止")
            except Exception as e:
                self.signals.log.emit(f"运行出错: {e}")
                self.signals.stats.emit(enhancer.success_count, enhancer.failed_count, "异常停止")
            finally:
                self.signals.finished.emit()

        self.worker_thread = threading.Thread(target=_run, daemon=True)
        self.worker_thread.start()

    def _on_worker_paused(self):
        self.btn_pause_resume.setEnabled(True)
        self.lbl_state.setText("状态: 已暂停（强化成功）")

    def resume_task(self):
        if self.pause_event.is_set():
            hwnd = find_game_window()
            if hwnd:
                bring_to_foreground(hwnd)
            self.pause_event.clear()
            self.btn_pause_resume.setEnabled(False)
            self.lbl_state.setText("状态: 运行中")
            self._append_log("继续强化...")

    def stop_task(self):
        self.stop_event.set()
        self.pause_event.clear()
        self.btn_stop.setEnabled(False)
        self.btn_pause_resume.setEnabled(False)
        self._append_log("正在停止任务...")

    def _on_worker_finished(self):
        self.btn_start.setEnabled(self.ocr_engine is not None)
        self.btn_pause_resume.setEnabled(False)
        self.btn_stop.setEnabled(False)

    def _open_screenshots(self):
        path = os.path.abspath("screenshots")
        os.makedirs(path, exist_ok=True)
        os.startfile(path)

    def closeEvent(self, event):
        self.stop_event.set()
        self.pause_event.clear()
        if self.hotkey_listener:
            self.hotkey_listener.stop()
        super().closeEvent(event)


def _setup_logging():
    os.makedirs("logs", exist_ok=True)
    logging.basicConfig(
        filename=os.path.join("logs", "echo_enhancer.log"),
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        encoding="utf-8",
    )

    def _excepthook(exc_type, exc_value, exc_tb):
        logging.error("Uncaught exception:\n%s", "".join(traceback.format_exception(exc_type, exc_value, exc_tb)))
        sys.__excepthook__(exc_type, exc_value, exc_tb)

    sys.excepthook = _excepthook


if __name__ == "__main__":
    multiprocessing.freeze_support()
    _setup_logging()
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass
    app = QApplication(sys.argv)
    win = EchoEnhancerWindow()
    win.show()
    sys.exit(app.exec())
