import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

print("OpenCV version:", cv2.__version__)
print("Matplotlib version:", matplotlib.__version__)

test = np.zeros((100, 100, 3), np.uint8)
cv2.circle(test, (50, 50), 30, (0, 255, 0), -1)
assert test[50, 50, 1] == 255

fig = plt.figure(figsize=(3, 3))
plt.imshow(cv2.cvtColor(test, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.title("Validation")
fig.savefig("output/setup_validation.png")
plt.close(fig)
print("cv2 and matplotlib.pyplot are working properly")
