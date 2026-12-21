import os
import time
import urllib.request
import numpy as np
import cv2

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

COCO80 = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed", "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"]

COCO91_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90]
ID_TO_NAME = {i: n for i, n in zip(COCO91_IDS, COCO80)}

SOURCES = {
    "yolov3.weights": "https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v3_optimal/yolov3.weights",
    "yolov3.cfg": "https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg",
    "retinanet-9.onnx": "https://media.githubusercontent.com/media/onnx/models/main/validated/vision/object_detection_segmentation/retinanet/model/retinanet-9.onnx",
    "ssd_mobilenet_v1_10.onnx": "https://media.githubusercontent.com/media/onnx/models/main/validated/vision/object_detection_segmentation/ssd-mobilenetv1/model/ssd_mobilenet_v1_10.onnx",
    "person_detection_mediapipe_2023mar.onnx": "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/person_detection_mediapipe/person_detection_mediapipe_2023mar.onnx",
    "pose_estimation_mediapipe_2023mar.onnx": "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/pose_estimation_mediapipe/pose_estimation_mediapipe_2023mar.onnx",
    "mp_persondet.py": "https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/person_detection_mediapipe/mp_persondet.py",
    "mp_pose.py": "https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/pose_estimation_mediapipe/mp_pose.py",
}


def ensure_models():
    os.makedirs(MODEL_DIR, exist_ok=True)
    for name, url in SOURCES.items():
        path = os.path.join(MODEL_DIR, name)
        if not os.path.exists(path) or os.path.getsize(path) < 1000:
            print("Downloading", name)
            urllib.request.urlretrieve(url, path)
    return MODEL_DIR


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def nms_per_class(boxes, scores, classes, iou_thr):
    keep = []
    for c in set(classes):
        idx = [i for i, k in enumerate(classes) if k == c]
        idx.sort(key=lambda i: -scores[i])
        chosen = []
        for i in idx:
            if all(iou(boxes[i], boxes[j]) < iou_thr for j in chosen):
                chosen.append(i)
        keep += chosen
    return keep


class YOLOv3:
    name = "YOLOv3"
    size_file = "yolov3.weights"

    def __init__(self, conf=0.5, nms=0.4, input_size=416):
        ensure_models()
        self.conf, self.nms, self.input_size = conf, nms, input_size
        self.net = cv2.dnn.readNetFromDarknet(os.path.join(MODEL_DIR, "yolov3.cfg"), os.path.join(MODEL_DIR, "yolov3.weights"))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.outputs = self.net.getUnconnectedOutLayersNames()

    def detect(self, frame):
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (self.input_size, self.input_size), swapRB=True, crop=False)
        self.net.setInput(blob)
        outs = self.net.forward(self.outputs)
        boxes, scores, classes = [], [], []
        for out in outs:
            for row in out:
                cls_scores = row[5:]
                c = int(np.argmax(cls_scores))
                s = float(row[4] * cls_scores[c])
                if s >= self.conf:
                    cx, cy, bw, bh = row[0] * w, row[1] * h, row[2] * w, row[3] * h
                    boxes.append([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
                    scores.append(s)
                    classes.append(c)
        keep = nms_per_class(boxes, scores, classes, self.nms)
        return [(COCO80[classes[i]], scores[i], [float(v) for v in boxes[i]]) for i in keep]


class SSD:
    name = "SSD (MobileNet-v1)"
    size_file = "ssd_mobilenet_v1_10.onnx"

    def __init__(self, conf=0.5):
        import onnxruntime as ort
        ensure_models()
        self.conf = conf
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.sess = ort.InferenceSession(os.path.join(MODEL_DIR, "ssd_mobilenet_v1_10.onnx"), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name

    def detect(self, frame):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)[None]
        boxes, classes, scores, num = self.sess.run(None, {self.input_name: rgb})
        out = []
        for b, c, s in zip(boxes[0], classes[0], scores[0]):
            if s >= self.conf and int(c) in ID_TO_NAME:
                out.append((ID_TO_NAME[int(c)], float(s), [float(b[1] * w), float(b[0] * h), float(b[3] * w), float(b[2] * h)]))
        return out


class RetinaNet:
    name = "RetinaNet (ResNet)"
    size_file = "retinanet-9.onnx"
    STRIDES = [8, 16, 32, 64, 128]
    H, W = 480, 640

    def __init__(self, conf=0.4, nms=0.5):
        import onnxruntime as ort
        ensure_models()
        self.conf, self.nms = conf, nms
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.sess = ort.InferenceSession(os.path.join(MODEL_DIR, "retinanet-9.onnx"), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.anchors = [self.make_anchors(s) for s in self.STRIDES]

    @staticmethod
    def base_anchors(stride):
        ratios = [1.0, 2.0, 0.5]
        scales = [4 * 2 ** (i / 3) for i in range(3)]
        scale_arr = np.repeat(np.array(scales, np.float32)[:, None], len(ratios), axis=1).reshape(-1)
        ratio_arr = np.array(ratios * len(scales), np.float32)
        ws = np.sqrt(stride * stride / ratio_arr)
        dw, dh = ws * scale_arr, ws * ratio_arr * scale_arr
        return np.stack([0.5 * (stride - dw), 0.5 * (stride - dh), 0.5 * (stride + dw), 0.5 * (stride + dh)], axis=1)

    def make_anchors(self, stride):
        base = self.base_anchors(stride)
        fh, fw = self.H // stride, self.W // stride
        if self.H % stride:
            fh = int(np.ceil(self.H / stride))
        if self.W % stride:
            fw = int(np.ceil(self.W / stride))
        ys, xs = np.meshgrid(np.arange(fh) * stride, np.arange(fw) * stride, indexing="ij")
        shifts = np.stack([xs, ys, xs, ys], axis=-1).reshape(-1, 1, 4).astype(np.float32)
        return (shifts + base[None]).reshape(-1, 4)

    def detect(self, frame):
        h, w = frame.shape[:2]
        ratio = min(self.H / h, self.W / w)
        nh, nw = int(round(h * ratio)), int(round(w * ratio))
        img = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        img = (img - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        canvas = np.zeros((self.H, self.W, 3), np.float32)
        canvas[:nh, :nw] = img
        outs = self.sess.run(None, {self.input_name: canvas.transpose(2, 0, 1)[None]})
        cls_outs, box_outs = outs[:5], outs[5:]
        all_boxes, all_scores, all_classes = [], [], []
        for cls, box, anchors in zip(cls_outs, box_outs, self.anchors):
            a = anchors.shape[0] // (cls.shape[2] * cls.shape[3])
            c = cls[0].reshape(a, 80, cls.shape[2], cls.shape[3]).transpose(2, 3, 0, 1).reshape(-1, 80)
            d = box[0].reshape(a, 4, box.shape[2], box.shape[3]).transpose(2, 3, 0, 1).reshape(-1, 4)
            best = c.max(1)
            sel = np.where(best >= self.conf)[0]
            if len(sel) == 0:
                continue
            an = anchors[sel]
            aw, ah = an[:, 2] - an[:, 0] + 1, an[:, 3] - an[:, 1] + 1
            ax, ay = an[:, 0] + 0.5 * aw, an[:, 1] + 0.5 * ah
            px, py = d[sel, 0] * aw + ax, d[sel, 1] * ah + ay
            pw, ph = np.exp(np.clip(d[sel, 2], -10, 10)) * aw, np.exp(np.clip(d[sel, 3], -10, 10)) * ah
            bx = np.stack([px - 0.5 * pw, py - 0.5 * ph, px + 0.5 * pw - 1, py + 0.5 * ph - 1], axis=1)
            all_boxes += bx.tolist()
            all_scores += best[sel].tolist()
            all_classes += c[sel].argmax(1).tolist()
        keep = nms_per_class(all_boxes, all_scores, all_classes, self.nms)
        return [(COCO80[all_classes[i]], float(all_scores[i]), [v / ratio for v in all_boxes[i]]) for i in keep]


def draw_detections(frame, detections, thickness=None):
    out = frame.copy()
    t = thickness or max(2, int(round(max(out.shape[:2]) / 400)))
    fs = max(0.5, max(out.shape[:2]) / 1000)
    for name, score, (x1, y1, x2, y2) in detections:
        color = tuple(int(v) for v in np.random.default_rng(abs(hash(name)) % (2 ** 32)).integers(60, 255, 3))
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(out, p1, p2, color, t)
        label = f"{name} {score:.2f}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, t - 1))
        top = max(p1[1] - th - base - 2, 0)
        cv2.rectangle(out, (p1[0], top), (p1[0] + tw + 4, top + th + base + 2), color, -1)
        cv2.putText(out, label, (p1[0] + 2, top + th + 1), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), max(1, t - 1), cv2.LINE_AA)
    return out


def open_source(source):
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    cap = cv2.VideoCapture(source)
    return cap if cap.isOpened() else None


class Display:
    def __init__(self, title, enabled=True):
        self.title = title
        self.enabled = enabled
        if enabled:
            try:
                cv2.namedWindow(title, cv2.WINDOW_NORMAL)
            except cv2.error:
                self.enabled = False

    def show(self, frame):
        if not self.enabled:
            return None
        try:
            cv2.imshow(self.title, frame)
            return cv2.waitKey(1) & 0xFF
        except cv2.error:
            self.enabled = False
            return None

    def close(self):
        if self.enabled:
            cv2.destroyAllWindows()


MODELS = {"yolov3": YOLOv3, "ssd": SSD, "retinanet": RetinaNet}
LAB_ASSETS = ["person", "laptop", "tvmonitor", "keyboard", "mouse", "cell phone", "chair", "bottle", "cup", "book", "remote", "backpack", "clock", "scissors"]
SAMPLE_VIDEO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images", "vtest.avi")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
