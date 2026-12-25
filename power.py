"""
Power Bar Detector for 8 Ball Pool
Lower indicator position = higher power
"""

import cv2
import numpy as np

def detect_power(frame, bar_region=None):
    """
    Deteksi power dari power bar di sebelah kiri.
    Semakin rendah indikator, semakin besar power.
    
    Returns:
        power: float 0.0 - 1.0 (1.0 = full power)
        indicator_y: posisi indikator (atau None)
    """
    h, w = frame.shape[:2]
    
    if bar_region is None:
        x1 = int(w * 0.02)
        x2 = int(w * 0.08)
        y1 = int(h * 0.25)
        y2 = int(h * 0.75)
    else:
        x1, y1, x2, y2 = bar_region
    
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.0, None
    
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    
    lower_yellow = np.array([15, 100, 150])
    upper_yellow = np.array([35, 255, 255])
    lower_orange = np.array([5, 100, 150])
    upper_orange = np.array([20, 255, 255])
    lower_red1 = np.array([0, 100, 150])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 100, 150])
    upper_red2 = np.array([180, 255, 255])
    
    mask_y = cv2.inRange(hsv, lower_yellow, upper_yellow)
    mask_o = cv2.inRange(hsv, lower_orange, upper_orange)
    mask_r1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask_r2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask = cv2.bitwise_or(mask_y, mask_o)
    mask = cv2.bitwise_or(mask, mask_r1)
    mask = cv2.bitwise_or(mask, mask_r2)
    
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return 0.0, None
    
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 50:
        return 0.0, None
    
    x, y, bw, bh = cv2.boundingRect(largest)
    
    indicator_y_local = y + bh
    
    bar_height = y2 - y1
    relative_pos = indicator_y_local / bar_height
    
    power = max(0.0, min(1.0, 1.0 - relative_pos))
    
    indicator_y_global = y1 + indicator_y_local
    
    return power, indicator_y_global

def draw_power_info(image, power, indicator_y=None):
    """Gambar info power di layar."""
    text = f'Power: {int(power * 100)}%'
    color = (0, 255, 0) if power > 0.3 else (0, 165, 255)
    cv2.putText(image, text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    
    bar_x, bar_y = 10, 75
    bar_w, bar_h = 120, 12
    cv2.rectangle(image, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), -1)
    fill_w = int(bar_w * power)
    cv2.rectangle(image, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), color, -1)
    cv2.rectangle(image, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (200, 200, 200), 1)
    
    return image
