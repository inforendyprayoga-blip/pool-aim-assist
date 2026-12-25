"""
YOLO ONNX Detector for 8 Ball Pool
"""

import cv2
import numpy as np
import onnxruntime as ort

class PoolDetector:
    def __init__(self, model_path: str, conf_thres: float = 0.35, iou_thres: float = 0.45):
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.class_names = {
            0: 'ball', 1: 'cue_ball', 2: 'eight_ball', 3: 'ghost_ball',
            4: 'line1', 5: 'line2', 6: 'pockets', 7: 'spin',
            8: 'table_rail', 9: 'taco'
        }
        self.colors = {
            'ball': (0,255,0), 'cue_ball': (255,255,255), 'eight_ball': (0,0,0),
            'ghost_ball': (255,0,255), 'line1': (0,255,255), 'line2': (255,255,0),
            'pockets': (0,165,255), 'spin': (128,0,128), 'table_rail': (100,100,100),
            'taco': (0,140,255)
        }
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape
        self.input_height = self.input_shape[2]
        self.input_width = self.input_shape[3]

    def preprocess(self, image):
        self.orig_h, self.orig_w = image.shape[:2]
        r = min(self.input_width / self.orig_w, self.input_height / self.orig_h)
        new_w, new_h = int(self.orig_w * r), int(self.orig_h * r)
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        padded = np.full((self.input_height, self.input_width, 3), 114, dtype=np.uint8)
        dw = (self.input_width - new_w) // 2
        dh = (self.input_height - new_h) // 2
        padded[dh:dh + new_h, dw:dw + new_w] = resized
        self.ratio = r
        self.pad = (dw, dh)
        blob = padded[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = np.expand_dims(blob, axis=0)
        return blob

    def postprocess(self, outputs):
        preds = np.squeeze(outputs[0]).T
        boxes = preds[:, :4]
        scores = preds[:, 4:]
        class_ids = np.argmax(scores, axis=1)
        confidences = np.max(scores, axis=1)
        mask = confidences > self.conf_thres
        boxes = boxes[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]
        if len(boxes) == 0:
            return []
        x, y, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        x1 = x - w / 2
        y1 = y - h / 2
        x2 = x + w / 2
        y2 = y + h / 2
        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)
        boxes_xyxy[:, [0, 2]] -= self.pad[0]
        boxes_xyxy[:, [1, 3]] -= self.pad[1]
        boxes_xyxy[:, [0, 2]] /= self.ratio
        boxes_xyxy[:, [1, 3]] /= self.ratio
        boxes_xyxy[:, [0, 2]] = np.clip(boxes_xyxy[:, [0, 2]], 0, self.orig_w)
        boxes_xyxy[:, [1, 3]] = np.clip(boxes_xyxy[:, [1, 3]], 0, self.orig_h)
        indices = cv2.dnn.NMSBoxes(boxes_xyxy.tolist(), confidences.tolist(), self.conf_thres, self.iou_thres)
        results = []
        if len(indices) > 0:
            for i in indices.flatten():
                x1, y1, x2, y2 = boxes_xyxy[i].astype(int)
                cls_id = int(class_ids[i])
                conf = float(confidences[i])
                name = self.class_names.get(cls_id, f'cls_{cls_id}')
                results.append({
                    'class_id': cls_id,
                    'class_name': name,
                    'confidence': conf,
                    'bbox': [x1, y1, x2, y2],
                    'center': [(x1 + x2) // 2, (y1 + y2) // 2],
                    'radius': max((x2 - x1), (y2 - y1)) // 2
                })
        return results

    def detect(self, image):
        blob = self.preprocess(image)
        outputs = self.session.run(None, {self.input_name: blob})
        return self.postprocess(outputs)

    def draw(self, image, detections):
        img = image.copy()
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            name = det['class_name']
            conf = det['confidence']
            color = self.colors.get(name, (0, 255, 0))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label = f'{name} {conf:.2f}'
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw, y1), color, -1)
            cv2.putText(img, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            if name in ['ball', 'cue_ball', 'eight_ball', 'ghost_ball']:
                cx, cy = det['center']
                cv2.circle(img, (cx, cy), 3, color, -1)
        return img
