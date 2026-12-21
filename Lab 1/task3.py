import sys
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

image_path = "images/Sukuna.jpeg"
image = cv2.imread(image_path)

if image is None:
    print("Error: Image not found.")
    sys.exit(1)

rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
axes[0].imshow(image)
axes[0].set_title("Without conversion (BGR shown as RGB)", fontsize=13, color="gray", pad=15)
axes[0].axis("off")
axes[1].imshow(rgb)
axes[1].set_title("After cv2.COLOR_BGR2RGB", fontsize=13, color="darkgreen", pad=15)
axes[1].axis("off")
plt.tight_layout()
plt.savefig("output/task3_bgr_vs_rgb.png", dpi=120)
plt.show()

plt.figure(figsize=(8, 6))
plt.imshow(rgb)
plt.axis("off")
plt.title("King of Curses - Ryomen Sukuna", fontsize=16, color="darkred", pad=15)
plt.savefig("output/task3_rgb_image.png", dpi=120)
plt.show()

print("Loaded", image_path, "with shape", image.shape)
