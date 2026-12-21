import csv
import glob
import os
import time
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import MODELS, MODEL_DIR, OUTPUT_DIR, SAMPLE_VIDEO

os.makedirs(OUTPUT_DIR, exist_ok=True)
FRAMES = 20
WARMUP = 2

cap = cv2.VideoCapture(SAMPLE_VIDEO)
video_frames = []
while len(video_frames) < FRAMES + WARMUP:
    ok, frame = cap.read()
    if not ok:
        break
    video_frames.append(frame)
cap.release()

images = {os.path.splitext(os.path.basename(p))[0]: cv2.imread(p) for p in sorted(glob.glob("images/*.jpg"))}

speed_rows, conf_rows, small_rows = [], [], []
for key, cls in MODELS.items():
    det = cls(conf=0.5)
    for f in video_frames[:WARMUP]:
        det.detect(f)
    times = []
    for f in video_frames[WARMUP:]:
        t = time.perf_counter()
        det.detect(f)
        times.append(time.perf_counter() - t)
    times = np.array(times)
    size_mb = os.path.getsize(os.path.join(MODEL_DIR, det.size_file)) / 1e6
    speed_rows.append({"model": det.name, "fps": 1 / times.mean(), "ms_per_frame": times.mean() * 1000, "ms_std": times.std() * 1000, "model_size_mb": size_mb, "frames": len(times)})

    per_class = {}
    small = []
    for stem, img in images.items():
        h, w = img.shape[:2]
        for name, score, (x1, y1, x2, y2) in det.detect(img):
            per_class.setdefault(name, []).append(score)
            rel_area = (x2 - x1) * (y2 - y1) / (w * h)
            if rel_area < 0.01:
                small.append(score)
    for name, scores in per_class.items():
        conf_rows.append({"model": det.name, "class": name, "mean_confidence": float(np.mean(scores)), "detections": len(scores)})
    small_rows.append({"model": det.name, "small_objects_detected": len(small), "small_mean_confidence": float(np.mean(small)) if small else 0.0})
    print(speed_rows[-1])

for name, rows in (("task3_speed_size.csv", speed_rows), ("task3_confidence_by_class.csv", conf_rows), ("task3_small_objects.csv", small_rows)):
    with open(f"{OUTPUT_DIR}/{name}", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

names = [r["model"] for r in speed_rows]
fig, axes = plt.subplots(1, 4, figsize=(20, 4.8))
axes[0].bar(names, [r["fps"] for r in speed_rows], color="tab:blue")
axes[0].set_title("Detection speed (FPS, CPU)")
axes[1].bar(names, [r["ms_per_frame"] for r in speed_rows], yerr=[r["ms_std"] for r in speed_rows], color="tab:orange")
axes[1].set_title("Inference time per frame (ms)")
axes[2].bar(names, [r["model_size_mb"] for r in speed_rows], color="tab:green")
axes[2].set_title("Model size (MB)")
axes[3].bar(names, [r["small_objects_detected"] for r in small_rows], color="tab:red")
axes[3].set_title("Small objects detected (box < 1% of image)")
for ax in axes:
    ax.tick_params(axis="x", rotation=15)
plt.tight_layout()
plt.savefig(OUTPUT_DIR + "/task3_speed_size.png", dpi=90)
plt.close()

classes = sorted({r["class"] for r in conf_rows})
fig, ax = plt.subplots(figsize=(15, 5.5))
width = 0.27
for i, n in enumerate(names):
    vals = []
    for c in classes:
        match = [r["mean_confidence"] for r in conf_rows if r["model"] == n and r["class"] == c]
        vals.append(match[0] if match else 0)
    ax.bar(np.arange(len(classes)) + (i - 1) * width, vals, width, label=n)
ax.set_xticks(np.arange(len(classes)))
ax.set_xticklabels(classes, rotation=45, ha="right")
ax.set_ylabel("mean confidence")
ax.set_title("Mean confidence per object type (0 = not detected)")
ax.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR + "/task3_confidence_by_class.png", dpi=90)
plt.close()
