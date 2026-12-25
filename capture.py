"""
Screen Capture + Region Selector
"""

import cv2
import numpy as np
import mss
from typing import Optional, Tuple


class RegionSelector:
    """Pilih region dengan drag mouse"""

    def __init__(self):
        self.start_point = None
        self.end_point = None
        self.selecting = False
        self.region = None

    def _mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.start_point = (x, y)
            self.selecting = True
            self.end_point = None
        elif event == cv2.EVENT_MOUSEMOVE and self.selecting:
            self.end_point = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            self.end_point = (x, y)
            self.selecting = False
            if self.start_point and self.end_point:
                x1 = min(self.start_point[0], self.end_point[0])
                y1 = min(self.start_point[1], self.end_point[1])
                x2 = max(self.start_point[0], self.end_point[0])
                y2 = max(self.start_point[1], self.end_point[1])
                w = x2 - x1
                h = y2 - y1
                if w > 20 and h > 20:
                    self.region = (x1, y1, w, h)

    def select(self, monitor_index: int = 1) -> Optional[Tuple[int, int, int, int]]:
        with mss.mss() as sct:
            mon = sct.monitors[monitor_index]
            screenshot = np.array(sct.grab(mon))
            frame = cv2.cvtColor(screenshot, cv2.COLOR_BGRA2BGR)

        scale = 1.0
        h, w = frame.shape[:2]
        if w > 1600:
            scale = 1600 / w
            frame = cv2.resize(frame, None, fx=scale, fy=scale)

        clone = frame.copy()
        window_name = "Pilih Region Meja Biliar (Drag mouse -> Enter konfirmasi / ESC batal)"

        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window_name, self._mouse_callback)

        print("\n=== REGION SELECTOR ===")
        print("1. Drag mouse untuk pilih area meja biliar")
        print("2. Tekan ENTER untuk konfirmasi")
        print("3. Tekan ESC untuk batal\n")

        while True:
            display = clone.copy()
            if self.start_point and self.end_point:
                cv2.rectangle(display, self.start_point, self.end_point, (0, 255, 0), 2)
            cv2.imshow(window_name, display)
            key = cv2.waitKey(20) & 0xFF
            if key == 13 or key == 10:
                if self.region:
                    x, y, w, h = self.region
                    x = int(x / scale)
                    y = int(y / scale)
                    w = int(w / scale)
                    h = int(h / scale)
                    x += mon["left"]
                    y += mon["top"]
                    cv2.destroyWindow(window_name)
                    print(f"[Capture] Region dipilih: x={x}, y={y}, w={w}, h={h}")
                    return (x, y, w, h)
                else:
                    print("Belum ada region yang dipilih!")
            elif key == 27:
                cv2.destroyWindow(window_name)
                print("[Capture] Dibatalkan")
                return None
        return None


class ScreenCapture:
    def __init__(self, region: Optional[Tuple[int, int, int, int]] = None):
        self.region = region
        self.sct = mss.mss()

    def set_region(self, region: Tuple[int, int, int, int]):
        self.region = region

    def grab(self) -> np.ndarray:
        if self.region is None:
            mon = self.sct.monitors[1]
            shot = self.sct.grab(mon)
        else:
            x, y, w, h = self.region
            monitor = {"left": x, "top": y, "width": w, "height": h}
            shot = self.sct.grab(monitor)
        frame = np.array(shot)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        return frame

    def close(self):
        self.sct.close()
