"""
Transparent Always-On-Top Overlay (Windows)
"""

import cv2
import numpy as np
import ctypes
import time

GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOPMOST = 0x00000008
WS_EX_TOOLWINDOW = 0x00000080
LWA_COLORKEY = 0x00000001
HWND_TOPMOST = -1
SWP_SHOWWINDOW = 0x0040


class TransparentOverlay:
    def __init__(self, width: int, height: int, x: int = 0, y: int = 0):
        self.width = width
        self.height = height
        self.x = x
        self.y = y
        self.window_name = "PoolAimOverlay"

        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, width, height)
        cv2.moveWindow(self.window_name, x, y)
        self._make_transparent()

    def _get_hwnd(self):
        user32 = ctypes.windll.user32
        return user32.FindWindowW(None, self.window_name)

    def _make_transparent(self):
        hwnd = self._get_hwnd()
        if not hwnd:
            time.sleep(0.1)
            hwnd = self._get_hwnd()
        if not hwnd:
            print("[Overlay] Warning: tidak bisa menemukan window handle")
            return

        user32 = ctypes.windll.user32
        style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        style = style | WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW
        user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)
        user32.SetLayeredWindowAttributes(hwnd, 0x000000, 0, LWA_COLORKEY)
        user32.SetWindowPos(hwnd, HWND_TOPMOST, self.x, self.y, self.width, self.height, SWP_SHOWWINDOW)

    def update(self, frame: np.ndarray):
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height))
        cv2.imshow(self.window_name, frame)
        cv2.waitKey(1)

    def move(self, x: int, y: int):
        self.x = x
        self.y = y
        cv2.moveWindow(self.window_name, x, y)
        self._make_transparent()

    def close(self):
        cv2.destroyWindow(self.window_name)
