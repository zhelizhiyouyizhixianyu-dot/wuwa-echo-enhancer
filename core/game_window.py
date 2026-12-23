import ctypes
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
import psutil
import win32con
import win32gui
import win32process
from PIL import ImageGrab

# SendInput structures for reliable foreground mouse & keyboard input in Unreal Engine
PUL = ctypes.POINTER(ctypes.c_ulong)


class KeyBdInput(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_ushort),
        ("wScan", ctypes.c_ushort),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", PUL),
    ]


class HardwareInput(ctypes.Structure):
    _fields_ = [
        ("uMsg", ctypes.c_ulong),
        ("wParamL", ctypes.c_short),
        ("wParamH", ctypes.c_ushort),
    ]


class MouseInput(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", PUL),
    ]


class InputI(ctypes.Union):
    _fields_ = [
        ("ki", KeyBdInput),
        ("mi", MouseInput),
        ("hi", HardwareInput),
    ]


class Input(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_ulong),
        ("ii", InputI),
    ]


INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008

VK_MAP = {
    "esc": 0x1B,
    "z": 0x5A,
    "c": 0x43,
}


@dataclass
class Box:
    x: float
    y: float
    width: float
    height: float
    name: str = ""
    confidence: float = 1.0

    @property
    def center_x(self) -> int:
        return int(round(self.x + self.width / 2))

    @property
    def center_y(self) -> int:
        return int(round(self.y + self.height / 2))

    def scale(self, factor: float) -> "Box":
        cx = self.x + self.width / 2
        cy = self.y + self.height / 2
        nw = self.width * factor
        nh = self.height * factor
        return Box(cx - nw / 2, cy - nh / 2, nw, nh, self.name, self.confidence)

    def crop_frame(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        x1 = max(0, int(round(self.x)))
        y1 = max(0, int(round(self.y)))
        x2 = min(w, int(round(self.x + self.width)))
        y2 = min(h, int(round(self.y + self.height)))
        return frame[y1:y2, x1:x2]


def get_bounding_box(boxes) -> Box:
    x1 = min(b.x for b in boxes)
    y1 = min(b.y for b in boxes)
    x2 = max(b.x + b.width for b in boxes)
    y2 = max(b.y + b.height for b in boxes)
    return Box(x1, y1, x2 - x1, y2 - y1)


PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


def _get_process_name(pid: int) -> Optional[str]:
    """Query process executable name without requiring full process access."""
    handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if handle:
        try:
            buf = ctypes.create_unicode_buffer(512)
            size = ctypes.c_ulong(512)
            if ctypes.windll.kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                return buf.value.rsplit("\\", 1)[-1]
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        return psutil.Process(pid).name()
    except Exception:
        return None


def is_admin() -> bool:
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def find_game_window(
    exe_name: str = "Client-Win64-Shipping.exe",
    hwnd_class: str = "UnrealWindow",
) -> Optional[int]:
    """Find the Wuthering Waves game window handle."""
    matches = []

    def _enum_cb(hwnd, _):
        try:
            if not win32gui.IsWindowVisible(hwnd):
                return True
            if win32gui.GetClassName(hwnd) != hwnd_class:
                return True
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            proc_name = _get_process_name(pid)
            if proc_name and proc_name.lower() == exe_name.lower():
                matches.append(hwnd)
            else:
                title = win32gui.GetWindowText(hwnd)
                if any(k in title for k in ("鸣潮", "鳴潮", "Wuthering Waves")):
                    matches.append(hwnd)
        except Exception:
            pass
        return True

    try:
        win32gui.EnumWindows(_enum_cb, None)
    except Exception:
        pass
    return matches[0] if matches else None


def get_client_rect(hwnd: int) -> Optional[Tuple[int, int, int, int]]:
    """Return (left, top, width, height) of the window's client area in screen coords."""
    if not hwnd or not win32gui.IsWindow(hwnd):
        return None
    if win32gui.IsIconic(hwnd):
        return None
    left, top, right, bottom = win32gui.GetClientRect(hwnd)
    width = right - left
    height = bottom - top
    if width <= 0 or height <= 0:
        return None
    screen_left, screen_top = win32gui.ClientToScreen(hwnd, (0, 0))
    return screen_left, screen_top, width, height


def bring_to_foreground(hwnd: int) -> bool:
    """Restore if minimized and bring the game window to the foreground."""
    if not hwnd or not win32gui.IsWindow(hwnd):
        return False
    if win32gui.IsIconic(hwnd):
        win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        time.sleep(0.2)
    try:
        win32gui.SetForegroundWindow(hwnd)
        return True
    except Exception:
        # Fallback: simulate Alt key press to allow SetForegroundWindow
        ctypes.windll.user32.keybd_event(0x12, 0, 0, 0)
        ctypes.windll.user32.keybd_event(0x12, 0, KEYEVENTF_KEYUP, 0)
        try:
            win32gui.SetForegroundWindow(hwnd)
            return True
        except Exception:
            return False


def capture_frame(hwnd: int) -> Optional[np.ndarray]:
    """Capture the foreground game client area as a BGR numpy array."""
    rect = get_client_rect(hwnd)
    if rect is None:
        return None
    left, top, width, height = rect
    img = ImageGrab.grab(bbox=(left, top, left + width, top + height), all_screens=True)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def click_screen(x: int, y: int):
    """Move cursor to (x, y) and perform a foreground left click."""
    import win32api

    ix, iy = int(x), int(y)
    try:
        win32api.SetCursorPos((ix, iy))
    except Exception:
        ctypes.windll.user32.SetCursorPos(ix, iy)
    time.sleep(0.03)

    extra = ctypes.c_ulong(0)
    ii_down = InputI()
    ii_down.mi = MouseInput(0, 0, 0, MOUSEEVENTF_LEFTDOWN, 0, ctypes.pointer(extra))
    inp_down = Input(INPUT_MOUSE, ii_down)

    ii_up = InputI()
    ii_up.mi = MouseInput(0, 0, 0, MOUSEEVENTF_LEFTUP, 0, ctypes.pointer(extra))
    inp_up = Input(INPUT_MOUSE, ii_up)

    sent1 = ctypes.windll.user32.SendInput(1, ctypes.byref(inp_down), ctypes.sizeof(inp_down))
    time.sleep(0.03)
    sent2 = ctypes.windll.user32.SendInput(1, ctypes.byref(inp_up), ctypes.sizeof(inp_up))
    if sent1 == 0 or sent2 == 0:
        win32api.mouse_event(win32con.MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
        time.sleep(0.03)
        win32api.mouse_event(win32con.MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)


def send_key(key_name: str):
    """Send a foreground key press using hardware scan code."""
    import win32api

    vk = VK_MAP.get(key_name.lower())
    if vk is None:
        raise ValueError(f"Unsupported key: {key_name}")
    scan = ctypes.windll.user32.MapVirtualKeyW(vk, 0)
    extra = ctypes.c_ulong(0)

    ii_down = InputI()
    ii_down.ki = KeyBdInput(0, scan, KEYEVENTF_SCANCODE, 0, ctypes.pointer(extra))
    inp_down = Input(INPUT_KEYBOARD, ii_down)

    ii_up = InputI()
    ii_up.ki = KeyBdInput(0, scan, KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP, 0, ctypes.pointer(extra))
    inp_up = Input(INPUT_KEYBOARD, ii_up)

    sent1 = ctypes.windll.user32.SendInput(1, ctypes.byref(inp_down), ctypes.sizeof(inp_down))
    time.sleep(0.05)
    sent2 = ctypes.windll.user32.SendInput(1, ctypes.byref(inp_up), ctypes.sizeof(inp_up))
    if sent1 == 0 or sent2 == 0:
        win32api.keybd_event(vk, scan, 0, 0)
        time.sleep(0.05)
        win32api.keybd_event(vk, scan, win32con.KEYEVENTF_KEYUP, 0)
