import sys
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

image = cv2.imread("images/Sukuna.jpeg")
if image is None:
    print("Error: Image not found.")
    sys.exit(1)

rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
blurred = cv2.GaussianBlur(rgb, (25, 25), 0)

h, w = rgb.shape[:2]
size = 300
y0 = (h - size) // 2
x0 = (w - size) // 2
roi_original = rgb[y0:y0 + size, x0:x0 + size]
roi_blurred = blurred[y0:y0 + size, x0:x0 + size]

print("Image shape:", rgb.shape)
print(f"ROI rows {y0}:{y0 + size}, columns {x0}:{x0 + size}, shape {roi_original.shape}")

fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
axes[0].imshow(roi_original)
axes[0].set_title("Original 300x300 ROI", fontsize=15, color="navy")
axes[0].axis("off")
axes[1].imshow(roi_blurred)
axes[1].set_title("Gaussian blur 25x25 ROI", fontsize=15, color="firebrick")
axes[1].axis("off")
plt.tight_layout()
plt.savefig("output/task5_roi_comparison.png", dpi=120)
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
axes[0].imshow(rgb)
axes[0].add_patch(plt.Rectangle((x0, y0), size, size, fill=False, edgecolor="red", linewidth=2))
axes[0].set_title("Original with ROI box", fontsize=14)
axes[0].axis("off")
axes[1].imshow(blurred)
axes[1].add_patch(plt.Rectangle((x0, y0), size, size, fill=False, edgecolor="red", linewidth=2))
axes[1].set_title("Blurred with ROI box", fontsize=14)
axes[1].axis("off")
plt.tight_layout()
plt.savefig("output/task5_full_images.png", dpi=120)
plt.show()
