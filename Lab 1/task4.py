import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

canvas = np.zeros((800, 800, 3), dtype=np.uint8)
center = (canvas.shape[1] // 2, canvas.shape[0] // 2)

radii = [380, 304, 228, 152, 76]
colors = [(255, 255, 255), (0, 0, 255), (255, 255, 255), (0, 0, 255), (0, 215, 255)]
for r, c in zip(radii, colors):
    cv2.circle(canvas, center, r, c, -1)

outer = radii[0]
top_left = (center[0] - outer, center[1] - outer)
bottom_right = (center[0] + outer, center[1] + outer)
cv2.rectangle(canvas, top_left, bottom_right, (0, 255, 0), 3)

box_center = ((top_left[0] + bottom_right[0]) / 2, (top_left[1] + bottom_right[1]) / 2)
print("Canvas size:", canvas.shape[1], "x", canvas.shape[0])
print("Bounding box top-left:", top_left, "bottom-right:", bottom_right)
print("Exact center of the canvas (x, y):", center)
print("Exact center of the bounding box (x, y):", box_center)

cv2.circle(canvas, center, 5, (255, 0, 0), -1)
cv2.imwrite("output/task4_target.png", canvas)

plt.figure(figsize=(8, 8))
plt.imshow(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
plt.title(f"Target board, center = {center}", fontsize=14, pad=12)
plt.axis("off")
plt.savefig("output/task4_target_figure.png", dpi=120)
plt.show()
