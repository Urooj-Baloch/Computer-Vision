import csv
import os
from common import OUTPUT_DIR


def read(name):
    with open(os.path.join(OUTPUT_DIR, name)) as f:
        return list(csv.DictReader(f))


speed = read("task3_speed_size.csv")
small = read("task3_small_objects.csv")
conf = read("task3_confidence_by_class.csv")

for r in speed:
    r["fps"], r["ms_per_frame"], r["model_size_mb"] = float(r["fps"]), float(r["ms_per_frame"]), float(r["model_size_mb"])
for r in small:
    r["small_objects_detected"], r["small_mean_confidence"] = int(r["small_objects_detected"]), float(r["small_mean_confidence"])
for r in conf:
    r["mean_confidence"], r["detections"] = float(r["mean_confidence"]), int(r["detections"])

fastest = max(speed, key=lambda r: r["fps"])
smallest = min(speed, key=lambda r: r["model_size_mb"])
most_small = max(small, key=lambda r: (r["small_objects_detected"], r["small_mean_confidence"]))
avg_conf = {}
for r in conf:
    avg_conf.setdefault(r["model"], []).append(r["mean_confidence"])
avg_conf = {k: sum(v) / len(v) for k, v in avg_conf.items()}
most_confident = max(avg_conf, key=avg_conf.get)
cpu_score = {r["model"]: r["fps"] / (1 + r["model_size_mb"] / 100) for r in speed}
cpu_best = max(cpu_score, key=cpu_score.get)

lines = ["# Discussion: which model performs best", "", "## Measured results (CPU only)", "", "| Model | FPS | ms per frame | Size (MB) | Small objects found | Mean confidence over classes |", "|---|---|---|---|---|---|"]
for r in speed:
    s = next(x for x in small if x["model"] == r["model"])
    lines.append(f"| {r['model']} | {r['fps']:.2f} | {r['ms_per_frame']:.0f} | {r['model_size_mb']:.0f} | {s['small_objects_detected']} | {avg_conf[r['model']]:.2f} |")
lines += [
    "",
    "## Real-time detection",
    f"{fastest['model']} is the fastest at {fastest['fps']:.1f} FPS ({fastest['ms_per_frame']:.0f} ms per frame). A webcam runs at 30 FPS, so only a model near that rate keeps up with the live feed; slower models drop frames or lag behind the camera.",
    "",
    "## Small object recognition",
    "Counts of detections with boxes under 1% of the image area, over the sample images: " + ", ".join(f"{x['model']} {x['small_objects_detected']}" for x in small) + ". There are no ground-truth labels, so a count includes any false alarms and a difference of one or two detections is not meaningful. " + f"{most_small['model']} has the highest count; the model with a clearly lower count misses more of the small targets at the 0.5 confidence threshold. Higher input resolution and multi-scale outputs (YOLOv3 has three scales, RetinaNet a five-level feature pyramid) are what help small objects; raising the input size improves them further at a large cost in speed.",
    "",
    "## Resource-limited systems (CPU only)",
    f"{smallest['model']} has the smallest file ({smallest['model_size_mb']:.0f} MB). Weighing speed against size, {cpu_best} is the most practical choice on a CPU-only machine. The heavy models need far more memory and time per frame.",
    "",
    "## Confidence",
    f"{most_confident} gave the highest mean confidence over the classes it detected ({avg_conf[most_confident]:.2f}). Confidence is the model's own score, not measured accuracy. No ground-truth labels were used, and the three models calibrate their scores differently (RetinaNet scores are trained with focal loss and run lower), so compare models cautiously.",
]
with open(os.path.join(OUTPUT_DIR, "discussion.md"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
