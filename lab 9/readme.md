# Lab 09: YOLOv3, SSD, RetinaNet and Pose Estimation

Install and download the pretrained models (about 510 MB, downloaded once):

```
pip install -r requirements.txt
python download_models.py
```

OpenCV is pinned to 4.11 because OpenCV 5 removed the Darknet loader that YOLOv3 needs.

| Task | Command | What it does |
|---|---|---|
| 1 | `python task1.py` | Live webcam detection of lab assets (`--model yolov3\|ssd\|retinanet`, `--all-classes`, press q to quit, s to save) |
| 2 | `python task2.py` | Runs YOLOv3, SSD and RetinaNet on the sample images, saves boxes, labels and confidence |
| 3 | `python task3.py` | Measures FPS, ms per frame, model size, confidence per class, small objects |
| 4 | `python task4.py` | Writes `output/discussion.md` from the measured numbers |
| 5 | `python task5.py` | Live webcam pose estimation with skeleton, joint angles and live coordinates |

Tasks 1 and 5 use the webcam by default (`--source 0`). If no camera is found they fall back to a sample video (task 1) or a demo image sequence (task 5), which is how the files in `output/` were produced.

Measured on 2 CPU cores (see `output/discussion.md`): SSD 31.9 FPS and 29 MB, YOLOv3 2.1 FPS and 248 MB, RetinaNet 0.8 FPS and 228 MB.

Models: YOLOv3 (Darknet weights via OpenCV DNN), SSD MobileNet-v1 and RetinaNet (ONNX model zoo via ONNX Runtime), MediaPipe BlazePose (OpenCV Zoo ONNX).
