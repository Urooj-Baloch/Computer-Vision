import sys
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

image = cv2.imread("images/Sukuna.jpeg")
if image is None:
    print("Error: Image not found.")
    sys.exit(1)

h, w = image.shape[:2]
band_top = int(h * 0.8)

overlay = image.copy()
cv2.rectangle(overlay, (0, band_top), (w, h), (255, 0, 0), -1)

alpha = 0.55
blended = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)

text = "King of Curses - Ryomen Sukuna"
font = cv2.FONT_HERSHEY_SIMPLEX
scale = 0.8
thickness = 2
(tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
origin = ((w - tw) // 2, band_top + (h - band_top + th) // 2)
cv2.putText(blended, text, origin, font, scale, (255, 255, 255), thickness, cv2.LINE_AA)

cv2.imwrite("output/task6_captioned.png", blended)

fig, axes = plt.subplots(1, 2, figsize=(13, 6.5))
axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
axes[0].set_title("Original", fontsize=14)
axes[0].axis("off")
axes[1].imshow(cv2.cvtColor(blended, cv2.COLOR_BGR2RGB))
axes[1].set_title("Bottom 20% blue overlay with caption", fontsize=14)
axes[1].axis("off")
plt.tight_layout()
plt.savefig("output/task6_alpha_blend.png", dpi=120)
plt.show()
