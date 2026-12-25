import cv2
import time
import sys
import math
import numpy as np
from pathlib import Path

from detector import PoolDetector
from capture import ScreenCapture, RegionSelector
from aim import get_aim_data, predict_cue_path, get_stick_direction

def get_model_path():
    if getattr(sys, 'frozen', False):
        base_path = Path(sys._MEIPASS)
    else:
        base_path = Path(__file__).parent
    return base_path / 'models' / 'best.onnx'

def draw_aim(image, aim_data, show_ghost=True, path_points=None):
    img = image.copy()
    if aim_data['cue'] is None:
        return img
    cue = aim_data['cue']
    cx, cy = cue['center']
    radius = cue.get('radius', 18)
    cv2.circle(img, (cx, cy), radius + 4, (0, 255, 255), 2)
    if path_points and len(path_points) > 1:
        pts = [(int(p[0]), int(p[1])) for p in path_points]
        for i in range(len(pts) - 1):
            cv2.line(img, pts[i], pts[i + 1], (255, 100, 0), 2)
        cv2.circle(img, pts[-1], 5, (255, 100, 0), -1)
    for gb in aim_data['ghost_balls']:
        ghost = gb['ghost_pos']
        target_c = gb['target_center']
        pocket_c = gb['pocket_center']
        gx, gy = int(ghost[0]), int(ghost[1])
        cv2.line(img, (cx, cy), (gx, gy), (0, 255, 255), 2)
        if show_ghost:
            cv2.circle(img, (gx, gy), int(radius), (255, 0, 255), 2)
            cv2.circle(img, (gx, gy), 3, (255, 0, 255), -1)
        cv2.line(img, target_c, pocket_c, (0, 255, 0), 2)
        cv2.circle(img, pocket_c, 8, (0, 165, 255), 2)
        dx = gx - cx
        dy = gy - cy
        length = max(math.hypot(dx, dy), 1)
        dx /= length
        dy /= length
        ax = int(gx + dx * 25)
        ay = int(gy + dy * 25)
        cv2.arrowedLine(img, (gx, gy), (ax, ay), (0, 255, 255), 2, tipLength=0.4)
    return img

def create_overlay_frame(width, height, detections, aim_data, show_ghost=True):
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    for det in detections:
        name = det['class_name']
        if name not in ['cue_ball', 'ball', 'eight_ball', 'pockets', 'ghost_ball']:
            continue
        x1, y1, x2, y2 = det['bbox']
        color = {'cue_ball': (255,255,255), 'ball': (0,255,0), 'eight_ball': (80,80,80), 'pockets': (0,140,255), 'ghost_ball': (255,0,255)}.get(name, (0,255,0))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cx, cy = det['center']
        cv2.circle(frame, (cx, cy), 3, color, -1)
    frame = draw_aim(frame, aim_data, show_ghost=show_ghost)
    return frame

def main():
    model_path = get_model_path()
    if not model_path.exists():
        print('ERROR: Model tidak ditemukan!')
        input('Tekan Enter...')
        return
    detector = PoolDetector(str(model_path), conf_thres=0.30, iou_thres=0.45)
    selector = RegionSelector()
    region = selector.select()
    if region is None:
        return
    capture = ScreenCapture(region=region)
    x, y, w, h = region
    overlay_mode = False
    show_ghost = True
    overlay = None
    print('\n=== 8 Ball Pool Aim Assist ===')
    print('Q/ESC=Keluar  R=Region  O=Overlay  G=Ghost')
    fps_time = time.time()
    frame_count = 0
    fps = 0
    window_name = 'Pool Aim Assist'
    try:
        while True:
            frame = capture.grab()
            detections = detector.detect(frame)
            aim_data = get_aim_data(detections)
            path_points = None
            if aim_data['cue'] is not None:
                cue_c = tuple(aim_data['cue']['center'])
                direction = get_stick_direction(detections, cue_c)
                if direction is None and aim_data['ghost_balls']:
                    gb = aim_data['ghost_balls'][0]['ghost_pos']
                    direction = (gb[0] - cue_c[0], gb[1] - cue_c[1])
                if direction is not None:
                    power = 0.6
                    table_bounds = (0, 0, w, h)
                    path_points = predict_cue_path(cue_c, direction, power, table_bounds)
            if overlay_mode:
                overlay_frame = create_overlay_frame(w, h, detections, aim_data, show_ghost)
                if overlay is None:
                    from overlay import TransparentOverlay
                    overlay = TransparentOverlay(w, h, x, y)
                overlay.update(overlay_frame)
                preview = cv2.resize(overlay_frame, (400, max(1, int(400 * h / w))))
                cv2.putText(preview, f'OVERLAY | FPS: {fps}', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
                cv2.imshow(window_name, preview)
            else:
                if overlay is not None:
                    overlay.close()
                    overlay = None
                result = detector.draw(frame, detections)
                result = draw_aim(result, aim_data, show_ghost, path_points)
                info = f'FPS: {fps} | Det: {len(detections)} | Ghost: {len(aim_data["ghost_balls"])}'
                cv2.putText(result, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                cv2.imshow(window_name, result)
            frame_count += 1
            if time.time() - fps_time >= 1.0:
                fps = frame_count
                frame_count = 0
                fps_time = time.time()
            key = cv2.waitKey(1) & 0xFF
            if key in [ord('q'), 27]:
                break
            elif key == ord('r'):
                if overlay:
                    overlay.close()
                    overlay = None
                cv2.destroyWindow(window_name)
                new_region = selector.select()
                if new_region:
                    capture.set_region(new_region)
                    x, y, w, h = new_region
                cv2.namedWindow(window_name)
            elif key == ord('o'):
                overlay_mode = not overlay_mode
            elif key == ord('g'):
                show_ghost = not show_ghost
            elif key in [ord('+'), ord('=')]:
                detector.conf_thres = min(0.9, detector.conf_thres + 0.05)
            elif key == ord('-'):
                detector.conf_thres = max(0.1, detector.conf_thres - 0.05)
    finally:
        if overlay:
            overlay.close()
        capture.close()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
