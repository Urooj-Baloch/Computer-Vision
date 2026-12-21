import glob
import os
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import MODELS, OUTPUT_DIR, draw_detections

os.makedirs(OUTPUT_DIR + "/task2", exist_ok=True)
detectors = {key: cls(conf=0.5) for key, cls in MODELS.items()}
paths = sorted(glob.glob("images/*.jpg"))

rows = []
for path in paths:
    image = cv2.imread(path)
    stem = os.path.splitext(os.path.basename(path))[0]
    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    for ax, (key, det) in zip(axes, detectors.items()):
        results = det.detect(image)
        annotated = draw_detections(image, results)
        cv2.imwrite(f"{OUTPUT_DIR}/task2/{stem}_{key}.jpg", annotated)
        ax.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{det.name}: {len(results)} objects", fontsize=15)
        ax.axis("off")
        for name, score, box in results:
            rows.append((stem, det.name, name, round(score, 3)))
        print(stem, det.name, [(n, round(s, 2)) for n, s, b in results])
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/task2/compare_{stem}.png", dpi=70)
    plt.close()

with open(OUTPUT_DIR + "/task2_detections.csv", "w") as f:
    f.write("image,model,class,confidence\n")
    for r in rows:
        f.write(",".join(str(v) for v in r) + "\n")
print("Saved", len(rows), "detections to output/task2_detections.csv")
