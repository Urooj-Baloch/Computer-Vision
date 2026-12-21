import sys
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

gray = cv2.imread("images/sudoku.png", cv2.IMREAD_GRAYSCALE)
if gray is None:
    print("Error: Image not found.")
    sys.exit(1)

_, global_th = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
adaptive_th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)

fig, axes = plt.subplots(1, 3, figsize=(16, 6))
axes[0].imshow(gray, cmap="gray")
axes[0].set_title("Grayscale original", fontsize=13)
axes[1].imshow(global_th, cmap="gray")
axes[1].set_title("Global binary (T = 127)", fontsize=13)
axes[2].imshow(adaptive_th, cmap="gray")
axes[2].set_title("Adaptive Gaussian (11, 2)", fontsize=13)
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.savefig("output/task7_thresholding.png", dpi=120)
plt.show()

h, w = adaptive_th.shape
matrix = cv2.getRotationMatrix2D((w / 2, h / 2), 45, 0.8)
rotated = cv2.warpAffine(adaptive_th, matrix, (w, h), borderValue=255)
print("Rotation matrix:\n", matrix)

cv2.imwrite("output/task7_rotated_adaptive.png", rotated)

fig, axes = plt.subplots(1, 2, figsize=(13, 6.5))
axes[0].imshow(adaptive_th, cmap="gray")
axes[0].set_title("Adaptive threshold", fontsize=13)
axes[1].imshow(rotated, cmap="gray")
axes[1].set_title("Rotated 45 degrees, scale 0.8", fontsize=13)
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.savefig("output/task7_rotation.png", dpi=120)
plt.show()
