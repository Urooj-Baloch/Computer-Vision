import sys
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

img1 = cv2.imread("images/Sukuna.jpeg")
img2 = cv2.imread("images/starry_night.jpg")
if img1 is None or img2 is None:
    print("Error: Image not found.")
    sys.exit(1)

img1 = cv2.resize(img1[160:880, :], (500, 500))
img2 = cv2.resize(img2, (500, 500))
print("Image shapes:", img1.shape, img2.shape)

mask = np.zeros((500, 500), dtype=np.uint8)
hexagon = np.array([[250, 60], [420, 155], [420, 345], [250, 440], [80, 345], [80, 155]], np.int32)
cv2.fillPoly(mask, [hexagon], 255)
cv2.polylines(mask, [hexagon], True, 255, 12)

foreground = cv2.bitwise_and(img1, img1, mask=mask)
inverse_mask = cv2.bitwise_not(mask)
background = cv2.bitwise_and(img2, img2, mask=inverse_mask)
combined = cv2.bitwise_or(foreground, background)

cv2.imwrite("output/task8_combined.png", combined)

panels = [
    ("Image 1", cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)),
    ("Image 2", cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)),
    ("Mask", mask),
    ("bitwise_and (cutout of image 1)", cv2.cvtColor(foreground, cv2.COLOR_BGR2RGB)),
    ("bitwise_not (inverted mask)", inverse_mask),
    ("Background cutout of image 2", cv2.cvtColor(background, cv2.COLOR_BGR2RGB)),
    ("bitwise_or (final)", cv2.cvtColor(combined, cv2.COLOR_BGR2RGB)),
]
fig, axes = plt.subplots(2, 4, figsize=(18, 9))
for ax, (title, im) in zip(axes.ravel(), panels):
    ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
    ax.set_title(title, fontsize=12)
    ax.axis("off")
axes.ravel()[-1].axis("off")
plt.tight_layout()
plt.savefig("output/task8_bitwise_pipeline.png", dpi=110)
plt.show()
