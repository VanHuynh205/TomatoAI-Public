"""Lightweight Win32 startup splash using only Python stdlib and ctypes."""

from __future__ import annotations

import ctypes
import sys
import threading

_WM_QUIT = 0x0012
_WS_POPUP = 0x80000000
_WS_VISIBLE = 0x10000000
_WS_BORDER = 0x00800000
_SS_CENTER = 0x00000001
_SS_CENTERIMAGE = 0x00000200
_WS_EX_TOOLWINDOW = 0x00000080
_SW_SHOWNOACTIVATE = 4
_SM_CXSCREEN = 0
_SM_CYSCREEN = 1
_SPLASH_WIDTH = 420
_SPLASH_HEIGHT = 120
_SPLASH_TEXT = "Tomato — Đang khởi động ứng dụng..."


class _Point(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class _Msg(ctypes.Structure):
    _fields_ = [
        ("hwnd", ctypes.c_void_p),
        ("message", ctypes.c_uint),
        ("wParam", ctypes.c_size_t),
        ("lParam", ctypes.c_ssize_t),
        ("time", ctypes.c_uint),
        ("pt", _Point),
        ("lPrivate", ctypes.c_uint),
    ]


class StartupSplash:
    """Display a non-topmost native STATIC window on its own message-loop thread."""

    def __init__(self, *, force: bool = False) -> None:
        self._enabled = sys.platform == "win32" and (
            force or bool(getattr(sys, "frozen", False))
        )
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._closed = False
        self._thread: threading.Thread | None = None
        self._thread_id: int = 0

    @property
    def active(self) -> bool:
        with self._lock:
            return self._thread is not None and not self._closed

    def start(self) -> None:
        if not self._enabled:
            return
        with self._lock:
            if self._closed or self._thread is not None:
                return
            try:
                thread = threading.Thread(
                    target=self._run, name="tomato-splash", daemon=True
                )
                self._thread = thread
                thread.start()
            except Exception:  # noqa: BLE001 -- splash must never block startup
                self._thread = None
                return
        self._ready.wait(timeout=1.0)

    def _run(self) -> None:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        hwnd = None
        try:
            # Match pywebview's early DPI awareness so creating splash does not blur WebView2.
            user32.SetProcessDPIAware()
            thread_id = int(kernel32.GetCurrentThreadId())
            screen_w = int(user32.GetSystemMetrics(_SM_CXSCREEN))
            screen_h = int(user32.GetSystemMetrics(_SM_CYSCREEN))
            x = max(0, (screen_w - _SPLASH_WIDTH) // 2)
            y = max(0, (screen_h - _SPLASH_HEIGHT) // 2)

            user32.CreateWindowExW.restype = ctypes.c_void_p
            user32.CreateWindowExW.argtypes = [
                ctypes.c_uint,
                ctypes.c_wchar_p,
                ctypes.c_wchar_p,
                ctypes.c_uint,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            hwnd = user32.CreateWindowExW(
                _WS_EX_TOOLWINDOW,
                "STATIC",
                _SPLASH_TEXT,
                _WS_POPUP | _WS_VISIBLE | _WS_BORDER | _SS_CENTER | _SS_CENTERIMAGE,
                x,
                y,
                _SPLASH_WIDTH,
                _SPLASH_HEIGHT,
                None,
                None,
                None,
                None,
            )
            if not hwnd:
                return
            user32.ShowWindow.argtypes = [ctypes.c_void_p, ctypes.c_int]
            user32.UpdateWindow.argtypes = [ctypes.c_void_p]
            user32.DestroyWindow.argtypes = [ctypes.c_void_p]
            user32.PeekMessageW.argtypes = [
                ctypes.POINTER(_Msg),
                ctypes.c_void_p,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_uint,
            ]
            user32.GetMessageW.argtypes = [
                ctypes.POINTER(_Msg),
                ctypes.c_void_p,
                ctypes.c_uint,
                ctypes.c_uint,
            ]
            user32.TranslateMessage.argtypes = [ctypes.POINTER(_Msg)]
            user32.DispatchMessageW.argtypes = [ctypes.POINTER(_Msg)]
            user32.ShowWindow(ctypes.c_void_p(hwnd), _SW_SHOWNOACTIVATE)
            user32.UpdateWindow(ctypes.c_void_p(hwnd))

            msg = _Msg()
            # Force creation of the thread message queue before publishing thread_id.
            user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)
            with self._lock:
                self._thread_id = thread_id
                already_closed = self._closed
            self._ready.set()
            if already_closed:
                return

            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
        except Exception:  # noqa: BLE001 -- splash must never block startup
            return
        finally:
            self._ready.set()
            if hwnd:
                try:
                    user32.DestroyWindow(ctypes.c_void_p(hwnd))
                except OSError:
                    # Best-effort teardown when the OS already closed the window.
                    return

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            thread = self._thread
            thread_id = self._thread_id
        if thread is None:
            return
        if not thread_id:
            self._ready.wait(timeout=0.5)
            with self._lock:
                thread_id = self._thread_id
        if thread_id and sys.platform == "win32":
            try:
                post = ctypes.windll.user32.PostThreadMessageW
                post.argtypes = [
                    ctypes.c_uint,
                    ctypes.c_uint,
                    ctypes.c_size_t,
                    ctypes.c_ssize_t,
                ]
                post(thread_id, _WM_QUIT, 0, 0)
            except OSError:
                # Thread may have already exited before receiving WM_QUIT.
                thread_id = 0
        if threading.current_thread() is not thread:
            thread.join(timeout=1.0)
