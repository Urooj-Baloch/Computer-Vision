import argparse
import os
import time
import cv2
from common import MODELS, LAB_ASSETS, SAMPLE_VIDEO, OUTPUT_DIR, Display, draw_detections, open_source

parser = argparse.ArgumentParser()
parser.add_argument("--source", default="0")
parser.add_argument("--model", default="yolov3", choices=list(MODELS))
parser.add_argument("--conf", type=float, default=0.5)
parser.add_argument("--all-classes", action="store_true")
parser.add_argument("--max-frames", type=int, default=0)
parser.add_argument("--no-show", action="store_true")
args = parser.parse_args()

os.makedirs(OUTPUT_DIR, exist_ok=True)
cap = open_source(args.source)
using_webcam = cap is not None and args.source.isdigit()
if cap is None:
    print(f"Source {args.source} could not be opened, using sample video instead")
    cap = open_source(SAMPLE_VIDEO)
    max_frames = args.max_frames or 150
else:
    max_frames = args.max_frames

detector = MODELS[args.model](conf=args.conf)
display = Display("Lab asset detection (press q to quit, s to save)", enabled=not args.no_show)

writer = None
fps_smooth = 0.0
counts = {}
frame_id = 0
screenshots = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    start = time.perf_counter()
    detections = detector.detect(frame)
    elapsed = time.perf_counter() - start
    if not args.all_classes:
        detections = [d for d in detections if d[0] in LAB_ASSETS]
    for name, score, box in detections:
        counts[name] = counts.get(name, 0) + 1
    fps_smooth = 1.0 / elapsed if fps_smooth == 0 else 0.9 * fps_smooth + 0.1 / elapsed
    annotated = draw_detections(frame, detections)
    cv2.putText(annotated, f"{detector.name}  {fps_smooth:.1f} FPS  {elapsed * 1000:.0f} ms/frame  objects: {len(detections)}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    if writer is None:
        h, w = annotated.shape[:2]
        writer = cv2.VideoWriter(os.path.join(OUTPUT_DIR, f"task1_{args.model}_live.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))
    writer.write(annotated)
    key = display.show(annotated)
    if frame_id in (10, 60, 120) or key == ord("s"):
        cv2.imwrite(os.path.join(OUTPUT_DIR, f"task1_{args.model}_screenshot_{screenshots}.png"), annotated)
        screenshots += 1
    frame_id += 1
    if key == ord("q") or (max_frames and frame_id >= max_frames):
        break

cap.release()
if writer is not None:
    writer.release()
display.close()
print(f"Processed {frame_id} frames with {detector.name}, average {fps_smooth:.1f} FPS")
print("Detections per class:", counts)
