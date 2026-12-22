"""Native Windows window discovery, frame capture and keyboard/mouse input.

Pure ctypes implementation with no third-party dependencies: enumerate visible
top-level windows and their process names, focus a game window, capture its
client area (GDI BitBlt from the screen DC, cropping to the window, or
PrintWindow), and inject scan-code keyboard plus relative/absolute mouse input
through SendInput. Ctrl+F12 is polled through GetAsyncKeyState as an emergency
stop chord.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass
from typing import Any

if sys.platform != "win32":
    raise RuntimeError("windows_game is only available on Windows")

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)

HDC = ctypes.c_void_p
HGDIOBJ = ctypes.c_void_p
HBITMAP = ctypes.c_void_p
HMONITOR = ctypes.c_void_p
ULONG_PTR = ctypes.c_size_t

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
MONITOR_DEFAULTTOPRIMARY = 1
MONITOR_DEFAULTTONEAREST = 2
SW_RESTORE = 9

SRCCOPY = 0x00CC0020
CAPTUREBLT = 0x40000000
DIB_RGB_COLORS = 0
BI_RGB = 0
PW_RENDERFULLCONTENT = 0x00000002


class RECT(ctypes.Structure):
    _fields_ = [("left", wintypes.LONG), ("top", wintypes.LONG),
                ("right", wintypes.LONG), ("bottom", wintypes.LONG)]


class POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


class MONITORINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", RECT),
                ("rcWork", RECT), ("dwFlags", wintypes.DWORD)]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG),
                ("biHeight", wintypes.LONG), ("biPlanes", wintypes.WORD),
                ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG),
                ("biYPelsPerMeter", wintypes.LONG), ("biClrUsed", wintypes.DWORD),
                ("biClrImportant", wintypes.DWORD)]


class RGBQUAD(ctypes.Structure):
    _fields_ = [("rgbBlue", ctypes.c_ubyte), ("rgbGreen", ctypes.c_ubyte),
                ("rgbRed", ctypes.c_ubyte), ("rgbReserved", ctypes.c_ubyte)]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", RGBQUAD * 1)]


WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

user32.EnumWindows.argtypes = [WNDENUMPROC, wintypes.LPARAM]
user32.EnumWindows.restype = wintypes.BOOL
user32.IsWindow.argtypes = [wintypes.HWND]
user32.IsWindow.restype = wintypes.BOOL
user32.IsWindowVisible.argtypes = [wintypes.HWND]
user32.IsWindowVisible.restype = wintypes.BOOL
user32.IsIconic.argtypes = [wintypes.HWND]
user32.IsIconic.restype = wintypes.BOOL
user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
user32.GetWindowTextLengthW.restype = ctypes.c_int
user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
user32.GetWindowTextW.restype = ctypes.c_int
user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
user32.GetWindowThreadProcessId.restype = wintypes.DWORD
user32.GetForegroundWindow.argtypes = []
user32.GetForegroundWindow.restype = wintypes.HWND
user32.SetForegroundWindow.argtypes = [wintypes.HWND]
user32.SetForegroundWindow.restype = wintypes.BOOL
user32.BringWindowToTop.argtypes = [wintypes.HWND]
user32.BringWindowToTop.restype = wintypes.BOOL
user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
user32.ShowWindow.restype = wintypes.BOOL
user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
user32.AttachThreadInput.restype = wintypes.BOOL
user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(RECT)]
user32.GetClientRect.restype = wintypes.BOOL
user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(RECT)]
user32.GetWindowRect.restype = wintypes.BOOL
user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(POINT)]
user32.ClientToScreen.restype = wintypes.BOOL
user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
user32.MonitorFromWindow.restype = HMONITOR
user32.MonitorFromPoint.argtypes = [POINT, wintypes.DWORD]
user32.MonitorFromPoint.restype = HMONITOR
user32.GetMonitorInfoW.argtypes = [HMONITOR, ctypes.POINTER(MONITORINFO)]
user32.GetMonitorInfoW.restype = wintypes.BOOL
user32.GetSystemMetrics.argtypes = [ctypes.c_int]
user32.GetSystemMetrics.restype = ctypes.c_int
user32.GetCursorPos.argtypes = [ctypes.POINTER(POINT)]
user32.GetCursorPos.restype = wintypes.BOOL
user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
user32.SetCursorPos.restype = wintypes.BOOL
user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
user32.GetAsyncKeyState.restype = ctypes.c_short
user32.PrintWindow.argtypes = [wintypes.HWND, HDC, wintypes.UINT]
user32.PrintWindow.restype = wintypes.BOOL
user32.GetDC.argtypes = [wintypes.HWND]
user32.GetDC.restype = HDC
user32.ReleaseDC.argtypes = [wintypes.HWND, HDC]
user32.ReleaseDC.restype = ctypes.c_int
user32.MapVirtualKeyW.argtypes = [wintypes.UINT, wintypes.UINT]
user32.MapVirtualKeyW.restype = wintypes.UINT
if hasattr(user32, "SetProcessDpiAwarenessContext"):
    user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
    user32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL
if hasattr(user32, "GetDpiForWindow"):
    user32.GetDpiForWindow.argtypes = [wintypes.HWND]
    user32.GetDpiForWindow.restype = wintypes.UINT
if hasattr(user32, "GetDpiForSystem"):
    user32.GetDpiForSystem.argtypes = []
    user32.GetDpiForSystem.restype = wintypes.UINT

kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
kernel32.CloseHandle.restype = wintypes.BOOL
kernel32.QueryFullProcessImageNameW.argtypes = [
    wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
kernel32.GetCurrentThreadId.argtypes = []
kernel32.GetCurrentThreadId.restype = wintypes.DWORD

gdi32.CreateCompatibleDC.argtypes = [HDC]
gdi32.CreateCompatibleDC.restype = HDC
gdi32.CreateCompatibleBitmap.argtypes = [HDC, ctypes.c_int, ctypes.c_int]
gdi32.CreateCompatibleBitmap.restype = HBITMAP
gdi32.SelectObject.argtypes = [HDC, HGDIOBJ]
gdi32.SelectObject.restype = HGDIOBJ
gdi32.DeleteObject.argtypes = [HGDIOBJ]
gdi32.DeleteObject.restype = wintypes.BOOL
gdi32.DeleteDC.argtypes = [HDC]
gdi32.DeleteDC.restype = wintypes.BOOL
gdi32.BitBlt.argtypes = [HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                         HDC, ctypes.c_int, ctypes.c_int, wintypes.DWORD]
gdi32.BitBlt.restype = wintypes.BOOL
gdi32.GetDIBits.argtypes = [HDC, HBITMAP, wintypes.UINT, wintypes.UINT,
                            ctypes.c_void_p, ctypes.c_void_p, wintypes.UINT]
gdi32.GetDIBits.restype = ctypes.c_int


class StopRequested(KeyboardInterrupt):
    """Raised when the user stops the client (Ctrl+F12 / stop event)."""


def enable_dpi_awareness() -> None:
    """Make screenshots and cursor positions use physical pixels."""
    if hasattr(user32, "SetProcessDpiAwarenessContext"):
        try:
            user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
            return
        except Exception:
            pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass


def _hwnd_int(hwnd: Any) -> int:
    return int(hwnd) if hwnd else 0


def iwindow(hwnd: int) -> bool:
    return bool(hwnd) and bool(user32.IsWindow(hwnd))


is_window = iwindow


def is_iconic(hwnd: int) -> bool:
    return bool(user32.IsIconic(hwnd))


def foreground_window() -> int:
    return _hwnd_int(user32.GetForegroundWindow())


def window_title(hwnd: int) -> str:
    length = user32.GetWindowTextLengthW(hwnd)
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 2)
    user32.GetWindowTextW(hwnd, buf, length + 2)
    return buf.value


def process_name(pid: int) -> str:
    if not pid:
        return ""
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return ""
    try:
        size = wintypes.DWORD(32768)
        buf = ctypes.create_unicode_buffer(32768)
        if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return os.path.basename(buf.value)
    finally:
        kernel32.CloseHandle(handle)
    return ""


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    pid: int
    process: str
    title: str
    client: tuple[int, int, int, int] | None


def client_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    rect = RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    if rect.right <= 0 or rect.bottom <= 0:
        return None
    top_left = POINT(0, 0)
    bottom_right = POINT(rect.right, rect.bottom)
    if (not user32.ClientToScreen(hwnd, ctypes.byref(top_left))
            or not user32.ClientToScreen(hwnd, ctypes.byref(bottom_right))):
        return None
    return top_left.x, top_left.y, bottom_right.x, bottom_right.y


def window_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    rect = RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None
    return rect.left, rect.top, rect.right, rect.bottom


def monitor_rect(hwnd: int | None = None) -> tuple[int, int, int, int]:
    if hwnd:
        monitor = user32.MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST)
    else:
        monitor = user32.MonitorFromPoint(POINT(0, 0), MONITOR_DEFAULTTOPRIMARY)
    if monitor:
        info = MONITORINFO()
        info.cbSize = ctypes.sizeof(MONITORINFO)
        if user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
            rect = info.rcMonitor
            return rect.left, rect.top, rect.right, rect.bottom
    return 0, 0, user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)


def list_windows(*, include_untitled: bool = False) -> list[WindowInfo]:
    """Visible top-level windows in z-order (topmost first)."""
    raw: list[tuple[int, int, str]] = []

    def collect(hwnd, _):
        try:
            h = _hwnd_int(hwnd)
            if not h or not user32.IsWindowVisible(h):
                return True
            length = user32.GetWindowTextLengthW(h)
            if length <= 0 and not include_untitled:
                return True
            title = window_title(h) if length > 0 else ""
            pid = wintypes.DWORD(0)
            user32.GetWindowThreadProcessId(h, ctypes.byref(pid))
            raw.append((h, int(pid.value), title))
        except Exception:
            pass
        return True

    callback = WNDENUMPROC(collect)
    user32.EnumWindows(callback, 0)
    names: dict[int, str] = {}
    windows = []
    for hwnd, pid, title in raw:
        if pid not in names:
            names[pid] = process_name(pid)
        windows.append(WindowInfo(hwnd=hwnd, pid=pid, process=names[pid],
                                  title=title, client=client_rect(hwnd)))
    return windows


def find_windows(*, process_name: str | None = None, title: str | None = None) -> list[WindowInfo]:
    """Find visible windows matching a process executable name and/or title part."""
    want_proc = process_name.casefold() if process_name else None
    want_stem = os.path.splitext(want_proc)[0] if want_proc else None
    want_title = title.casefold() if title else None
    matches = []
    for info in list_windows():
        if want_proc is not None:
            proc = info.process.casefold()
            stem = os.path.splitext(proc)[0]
            if proc != want_proc and stem != want_stem:
                continue
        if want_title is not None and want_title not in info.title.casefold():
            continue
        matches.append(info)
    return matches


def wait_until(predicate, timeout: float, stop_event: threading.Event | None = None,
               interval: float = 0.02) -> bool:
    deadline = time.monotonic() + max(0.0, float(timeout))
    while True:
        if predicate():
            return True
        if stop_event is not None and stop_event.is_set():
            raise StopRequested("stop requested")
        if time.monotonic() >= deadline:
            return False
        time.sleep(min(interval, max(0.0, deadline - time.monotonic())))


def activate_window(hwnd: int, *, wait_seconds: float = 1.0,
                    stop_event: threading.Event | None = None) -> bool:
    """Bring the window to the foreground; False when Windows denied it."""
    if not iwindow(hwnd):
        raise RuntimeError("the selected game window has closed")
    if is_iconic(hwnd):
        user32.ShowWindow(hwnd, SW_RESTORE)
        time.sleep(0.05)
    if foreground_window() == hwnd:
        return True
    user32.BringWindowToTop(hwnd)
    user32.SetForegroundWindow(hwnd)
    if wait_until(lambda: foreground_window() == hwnd, min(0.3, wait_seconds), stop_event):
        return True
    # Windows may refuse foreground activation from a background process; attach
    # to the current foreground thread once and retry.
    foreground = foreground_window()
    current_tid = kernel32.GetCurrentThreadId()
    foreground_tid = user32.GetWindowThreadProcessId(foreground, None) if foreground else 0
    target_tid = user32.GetWindowThreadProcessId(hwnd, None)
    attached_foreground = attached_target = False
    try:
        if foreground_tid and foreground_tid != current_tid:
            attached_foreground = bool(user32.AttachThreadInput(current_tid, foreground_tid, True))
        if target_tid and target_tid != current_tid:
            attached_target = bool(user32.AttachThreadInput(current_tid, target_tid, True))
        user32.BringWindowToTop(hwnd)
        user32.SetForegroundWindow(hwnd)
    finally:
        if attached_target:
            user32.AttachThreadInput(current_tid, target_tid, False)
        if attached_foreground:
            user32.AttachThreadInput(current_tid, foreground_tid, False)
    return wait_until(lambda: foreground_window() == hwnd, wait_seconds, stop_event)


def pointer_input_scale(hwnd: int | None = None) -> float:
    """Factor Windows applies to relative mouse input (DPI / 96)."""
    try:
        dpi = 0
        if hwnd and hasattr(user32, "GetDpiForWindow"):
            dpi = int(user32.GetDpiForWindow(hwnd))
        if not dpi and hasattr(user32, "GetDpiForSystem"):
            dpi = int(user32.GetDpiForSystem())
        return (dpi / 96.0) if dpi > 0 else 1.0
    except Exception:
        return 1.0


def cursor_pos() -> tuple[int, int] | None:
    point = POINT()
    if not user32.GetCursorPos(ctypes.byref(point)):
        return None
    return point.x, point.y


@dataclass(frozen=True)
class Frame:
    image: Any  # PIL.Image.Image
    rect: tuple[int, int, int, int]
    hwnd: int | None
    method: str
    captured_monotonic: float


def _capture_bitmap(source_dc: int, src_x: int, src_y: int, width: int, height: int,
                    *, print_hwnd: int | None = None):
    from PIL import Image
    mem_dc = gdi32.CreateCompatibleDC(source_dc)
    if not mem_dc:
        raise OSError("CreateCompatibleDC failed")
    bitmap = gdi32.CreateCompatibleBitmap(source_dc, width, height)
    if not bitmap:
        gdi32.DeleteDC(mem_dc)
        raise OSError("CreateCompatibleBitmap failed")
    old = gdi32.SelectObject(mem_dc, bitmap)
    try:
        if print_hwnd is not None:
            ok = bool(user32.PrintWindow(print_hwnd, mem_dc, PW_RENDERFULLCONTENT))
            if not ok:
                ok = bool(user32.PrintWindow(print_hwnd, mem_dc, 0))
        else:
            ok = bool(gdi32.BitBlt(mem_dc, 0, 0, width, height, source_dc, src_x, src_y,
                                   SRCCOPY | CAPTUREBLT))
            if not ok:
                ok = bool(gdi32.BitBlt(mem_dc, 0, 0, width, height, source_dc, src_x, src_y,
                                       SRCCOPY))
        if not ok:
            raise OSError("GDI frame capture failed (BitBlt/PrintWindow)")
        info = BITMAPINFO()
        info.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        info.bmiHeader.biWidth = width
        info.bmiHeader.biHeight = -height  # top-down rows
        info.bmiHeader.biPlanes = 1
        info.bmiHeader.biBitCount = 32
        info.bmiHeader.biCompression = BI_RGB
        buf = ctypes.create_string_buffer(width * height * 4)
        got = gdi32.GetDIBits(mem_dc, bitmap, 0, height, buf, ctypes.byref(info), DIB_RGB_COLORS)
        if got != height:
            raise OSError(f"GetDIBits returned {got}/{height} scanlines")
        return Image.frombytes("RGB", (width, height), buf.raw, "raw", "BGRX", 0, 1)
    finally:
        if old:
            gdi32.SelectObject(mem_dc, old)
        gdi32.DeleteObject(bitmap)
        gdi32.DeleteDC(mem_dc)


def capture_frame(hwnd: int | None = None, *, region: str = "client",
                  method: str = "screen") -> Frame:
    """Capture the game window's client area, full window, or monitor.

    region: "client" (default, cropped to the client area), "window" (full
    window including borders) or "monitor" (the window's monitor / primary).
    method: "screen" (GDI BitBlt from the composited screen; needs the window
    visible) or "print" (PrintWindow of the window, works while occluded for
    many windows, not for exclusive fullscreen).
    """
    if region not in ("client", "window", "monitor"):
        raise ValueError("region must be 'client', 'window' or 'monitor'")
    if method not in ("screen", "print"):
        raise ValueError("method must be 'screen' or 'print'")
    if hwnd is not None and not iwindow(hwnd):
        raise RuntimeError("the selected game window has closed")
    if hwnd is None and region != "monitor":
        region = "monitor"
    rect = None
    if hwnd is not None:
        if region == "client":
            rect = client_rect(hwnd)
        elif region == "window":
            rect = window_rect(hwnd)
        if rect is None:
            rect = monitor_rect(hwnd)
    else:
        rect = monitor_rect(None)
    left, top, right, bottom = rect
    width, height = right - left, bottom - top
    if width <= 0 or height <= 0:
        raise RuntimeError(f"capture area is empty ({width}x{height})")
    screen_dc = user32.GetDC(None)
    if not screen_dc:
        raise OSError("GetDC(NULL) failed")
    try:
        if method == "print" and hwnd is not None:
            try:
                image = _capture_bitmap(screen_dc, 0, 0, width, height, print_hwnd=hwnd)
                used = "print"
            except OSError:
                image = _capture_bitmap(screen_dc, left, top, width, height)
                used = "screen"
        else:
            # The screen DC origin is the primary monitor; BitBlt takes desktop
            # coordinates, which also covers multi-monitor layouts on XP+.
            image = _capture_bitmap(screen_dc, left, top, width, height)
            used = "screen"
    finally:
        user32.ReleaseDC(None, screen_dc)
    return Frame(image=image, rect=(left, top, right, bottom), hwnd=hwnd,
                 method=used, captured_monotonic=time.monotonic())


# ---------------------------------------------------------------------------
# Keyboard and mouse input (SendInput scan codes / mouse events)
# ---------------------------------------------------------------------------
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_WHEEL = 0x0800
WHEEL_DELTA = 120
MOUSE_BUTTON_FLAGS = {
    "left": (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
    "right": (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
    "middle": (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
}
BUTTON_ALIASES = {"lmb": "left", "left": "left", "rmb": "right", "right": "right",
                  "mmb": "middle", "middle": "middle", "click": "left"}


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG),
                ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                ("dwExtraInfo", ULONG_PTR)]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD),
                ("wParamH", wintypes.WORD)]


class INPUTUNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", INPUTUNION)]


user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
user32.SendInput.restype = wintypes.UINT

_KEY_SCAN = {
    "esc": 0x01, "1": 0x02, "2": 0x03, "3": 0x04, "4": 0x05, "5": 0x06,
    "6": 0x07, "7": 0x08, "8": 0x09, "9": 0x0A, "0": 0x0B, "-": 0x0C, "=": 0x0D,
    "backspace": 0x0E, "tab": 0x0F, "q": 0x10, "w": 0x11, "e": 0x12, "r": 0x13,
    "t": 0x14, "y": 0x15, "u": 0x16, "i": 0x17, "o": 0x18, "p": 0x19,
    "[": 0x1A, "]": 0x1B, "enter": 0x1C, "ctrl": 0x1D, "a": 0x1E, "s": 0x1F,
    "d": 0x20, "f": 0x21, "g": 0x22, "h": 0x23, "j": 0x24, "k": 0x25, "l": 0x26,
    ";": 0x27, "'": 0x28, chr(96): 0x29, "shift": 0x2A, "\\": 0x2B, "z": 0x2C,
    "x": 0x2D, "c": 0x2E, "v": 0x2F, "b": 0x30, "n": 0x31, "m": 0x32, ",": 0x33,
    ".": 0x34, "/": 0x35, "shiftright": 0x36, "alt": 0x38, "space": 0x39,
    "capslock": 0x3A, "f1": 0x3B, "f2": 0x3C, "f3": 0x3D, "f4": 0x3E, "f5": 0x3F,
    "f6": 0x40, "f7": 0x41, "f8": 0x42, "f9": 0x43, "f10": 0x44, "numlock": 0x45,
    "scrolllock": 0x46, "numpad7": 0x47, "numpad8": 0x48, "numpad9": 0x49,
    "subtract": 0x4A, "numpad4": 0x4B, "numpad5": 0x4C, "numpad6": 0x4D,
    "add": 0x4E, "numpad1": 0x4F, "numpad2": 0x50, "numpad3": 0x51,
    "numpad0": 0x52, "decimal": 0x53, "f11": 0x57, "f12": 0x58,
}
_ARROW_VK = {"left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28}
_EXTENDED_KEYS = {
    "insert": 0x52, "delete": 0x53, "home": 0x47, "end": 0x4F, "pageup": 0x49,
    "pagedown": 0x51, "ctrlright": 0x1D, "altright": 0x38, "numpadenter": 0x1C,
    "printscreen": 0x37, "win": 0x5B, "winright": 0x5C, "apps": 0x5D,
    "divide": 0x35, "multiply": 0x37,
}
_KEY_ALIASES = {
    "return": "enter", "escape": "esc", "control": "ctrl", "lctrl": "ctrl",
    "ctrlleft": "ctrl", "rctrl": "ctrlright", "ctrlright": "ctrlright",
    "lshift": "shift", "shiftleft": "shift", "rshift": "shiftright",
    "shiftright": "shiftright", "lalt": "alt", "altleft": "alt",
    "ralt": "altright", "altright": "altright", "spacebar": "space",
    "del": "delete", "ins": "insert", "pgup": "pageup", "pgdn": "pagedown",
    "prtsc": "printscreen", "prtscr": "printscreen", "winleft": "win",
    " ": "space", "arrowleft": "left", "arrowup": "up", "arrowright": "right",
    "arrowdown": "down",
}


def canonical_key(name: str) -> str:
    key = str(name).strip().lower()
    key = _KEY_ALIASES.get(key, key)
    if key in _KEY_SCAN or key in _ARROW_VK or key in _EXTENDED_KEYS:
        return key
    raise ValueError(f"unsupported key: {name!r}")


def _normalize_button(button: str) -> str:
    key = str(button).strip().lower()
    if key not in BUTTON_ALIASES:
        raise ValueError(f"unsupported mouse button: {button!r}")
    return BUTTON_ALIASES[key]


class InputError(RuntimeError):
    pass


class NativeInput:
    """SendInput keyboard/mouse controller that tracks held inputs for cleanup."""

    def __init__(self):
        self._lock = threading.RLock()
        self._held_keys: set[str] = set()
        self._held_buttons: set[str] = set()

    def _send(self, event: INPUT) -> None:
        sent = user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(INPUT))
        if sent != 1:
            raise InputError(f"SendInput failed (error {ctypes.get_last_error()})")

    def _key_event(self, key: str, up: bool) -> None:
        canonical = canonical_key(key)
        extended = canonical in _EXTENDED_KEYS
        if canonical in _ARROW_VK:
            scan = int(user32.MapVirtualKeyW(_ARROW_VK[canonical], 0))
            extended = True
        else:
            scan = _EXTENDED_KEYS.get(canonical, _KEY_SCAN.get(canonical, 0))
        flags = KEYEVENTF_SCANCODE | (KEYEVENTF_KEYUP if up else 0)
        if extended:
            flags |= KEYEVENTF_EXTENDEDKEY
        event = INPUT(type=INPUT_KEYBOARD)
        event.u.ki = KEYBDINPUT(0, scan, flags, 0, 0)
        self._send(event)

    def key_down(self, key: str) -> None:
        canonical = canonical_key(key)
        with self._lock:
            self._key_event(canonical, False)
            self._held_keys.add(canonical)

    def key_up(self, key: str) -> None:
        canonical = canonical_key(key)
        with self._lock:
            try:
                self._key_event(canonical, True)
            finally:
                self._held_keys.discard(canonical)

    def tap_key(self, key: str, hold_ms: float = 60.0,
                stop_event: threading.Event | None = None) -> None:
        self.key_down(key)
        try:
            sleep_interruptible(hold_ms / 1000.0, stop_event)
        finally:
            self.key_up(key)

    def move_rel(self, dx: float, dy: float) -> None:
        ix, iy = int(round(dx)), int(round(dy))
        if ix == 0 and iy == 0:
            return
        event = INPUT(type=INPUT_MOUSE)
        event.u.mi = MOUSEINPUT(ix, iy, 0, MOUSEEVENTF_MOVE, 0, 0)
        self._send(event)

    def move_abs(self, x: float, y: float) -> None:
        if not user32.SetCursorPos(int(round(x)), int(round(y))):
            raise InputError(f"SetCursorPos({x}, {y}) failed (error {ctypes.get_last_error()})")

    def mouse_down(self, button: str = "left") -> None:
        name = _normalize_button(button)
        with self._lock:
            event = INPUT(type=INPUT_MOUSE)
            event.u.mi = MOUSEINPUT(0, 0, 0, MOUSE_BUTTON_FLAGS[name][0], 0, 0)
            self._send(event)
            self._held_buttons.add(name)

    def mouse_up(self, button: str = "left") -> None:
        name = _normalize_button(button)
        with self._lock:
            try:
                event = INPUT(type=INPUT_MOUSE)
                event.u.mi = MOUSEINPUT(0, 0, 0, MOUSE_BUTTON_FLAGS[name][1], 0, 0)
                self._send(event)
            finally:
                self._held_buttons.discard(name)

    def wheel(self, clicks: int) -> None:
        if not clicks:
            return
        event = INPUT(type=INPUT_MOUSE)
        event.u.mi = MOUSEINPUT(0, 0, int(clicks) * WHEEL_DELTA, MOUSEEVENTF_WHEEL, 0, 0)
        self._send(event)

    def release_all(self) -> None:
        with self._lock:
            for key in list(self._held_keys):
                try:
                    self._key_event(key, True)
                except Exception:
                    pass
                self._held_keys.discard(key)
            for name in list(self._held_buttons):
                try:
                    event = INPUT(type=INPUT_MOUSE)
                    event.u.mi = MOUSEINPUT(0, 0, 0, MOUSE_BUTTON_FLAGS[name][1], 0, 0)
                    self._send(event)
                except Exception:
                    pass
                self._held_buttons.discard(name)


def sleep_interruptible(seconds: float, stop_event: threading.Event | None = None,
                        focus_check=None) -> None:
    deadline = time.monotonic() + max(0.0, float(seconds))
    while True:
        if stop_event is not None and stop_event.is_set():
            raise StopRequested("stop requested")
        if focus_check is not None and not focus_check():
            raise RuntimeError("game window lost focus; input aborted")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(0.02, remaining))


def _parse_keys(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        parts = [p for p in value.replace("+", " ").split() if p]
    elif isinstance(value, (list, tuple)):
        parts = []
        for item in value:
            if not isinstance(item, str):
                raise ValueError("action.keys entries must be key names")
            parts.extend(p for p in item.split() if p)
    else:
        raise ValueError("action.keys must be a key name or a list of key names")
    return [canonical_key(p) for p in parts]


def execute_action(action: dict, *, input_ctrl: NativeInput | None = None,
                   frame_rect: tuple[int, int, int, int] | None = None,
                   pointer_scale: float = 1.0,
                   stop_event: threading.Event | None = None,
                   focus_check=None) -> None:
    """Run one configured input action (keys / mouse / click / wheel / wait)."""
    if not isinstance(action, dict):
        raise ValueError("action must be a JSON object")
    ctrl = input_ctrl or NativeInput()

    def check() -> None:
        if stop_event is not None and stop_event.is_set():
            raise StopRequested("stop requested")
        if focus_check is not None and not focus_check():
            raise RuntimeError("game window lost focus; input aborted")

    keys = _parse_keys(action.get("keys"))
    mouse = action.get("mouse")
    wheel = action.get("wheel")
    click = action.get("click")
    hold_ms = action.get("hold_ms")
    wait_ms = action.get("wait_ms")
    click_hold_ms = action.get("click_hold_ms")
    if keys and hold_ms is None:
        hold_ms = 100.0
    started = time.perf_counter()
    held_keys: list[str] = []
    held_buttons: list[str] = []
    try:
        check()
        for key in keys:
            ctrl.key_down(key)
            held_keys.append(key)
        if mouse is not None:
            if not isinstance(mouse, (list, tuple)) or len(mouse) != 2:
                raise ValueError("action.mouse must be [dx, dy]")
            scale = pointer_scale if pointer_scale and pointer_scale > 0 else 1.0
            check()
            ctrl.move_rel(float(mouse[0]) / scale, float(mouse[1]) / scale)
        if wheel is not None:
            check()
            ctrl.wheel(int(wheel))
        if click is not None:
            button = _normalize_button(click)
            target = action.get("screen")
            at = action.get("at")
            if at is not None:
                if frame_rect is None:
                    raise ValueError("click action with 'at' needs a captured frame rect")
                if not isinstance(at, (list, tuple)) or len(at) != 2:
                    raise ValueError("action.at must be [fx, fy]")
                left, top, right, bottom = frame_rect
                target = (left + float(at[0]) * (right - left),
                          top + float(at[1]) * (bottom - top))
            if target is not None:
                if not isinstance(target, (list, tuple)) or len(target) != 2:
                    raise ValueError("action.screen must be [x, y]")
                check()
                ctrl.move_abs(float(target[0]), float(target[1]))
            count = max(1, int(action.get("count", 1)))
            press_seconds = max(0.01, float(
                click_hold_ms if click_hold_ms is not None else 40.0) / 1000.0)
            for index in range(count):
                check()
                ctrl.mouse_down(button)
                held_buttons.append(button)
                sleep_interruptible(press_seconds, stop_event, focus_check)
                ctrl.mouse_up(button)
                held_buttons.remove(button)
                if index + 1 < count:
                    sleep_interruptible(0.06, stop_event, focus_check)
        if hold_ms is not None and float(hold_ms) > 0:
            remaining = float(hold_ms) / 1000.0 - (time.perf_counter() - started)
            if remaining > 0:
                sleep_interruptible(remaining, stop_event, focus_check)
        if wait_ms is not None and float(wait_ms) > 0:
            sleep_interruptible(float(wait_ms) / 1000.0, stop_event, focus_check)
    finally:
        for key in reversed(held_keys):
            try:
                ctrl.key_up(key)
            except Exception:
                pass
        for button in list(held_buttons):
            try:
                ctrl.mouse_up(button)
            except Exception:
                pass


def stop_chord_pressed() -> bool:
    """True while Ctrl+F12 is held down."""
    return bool((user32.GetAsyncKeyState(0x11) & 0x8000)
                and (user32.GetAsyncKeyState(0x7B) & 0x8000))


class StopHotkey:
    """Background watcher that sets an event when Ctrl+F12 is pressed."""

    def __init__(self):
        self.event = threading.Event()
        self._closed = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> "StopHotkey":
        def watch():
            try:
                while not self._closed.wait(0.015):
                    if stop_chord_pressed():
                        self.event.set()
                        return
            except Exception:
                self.event.set()

        self._thread = threading.Thread(target=watch, name="game-stop-hotkey", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._closed.set()
        self.event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def __enter__(self) -> "StopHotkey":
        return self.start()

    def __exit__(self, *_):
        self.stop()
