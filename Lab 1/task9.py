import sys
import cv2
import pandas as pd

image = cv2.imread("images/Sukuna.jpeg")
if image is None:
    print("Error: Image not found.")
    sys.exit(1)

rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
print("Image shape:", rgb.shape)

red = rgb[:, :, 0].flatten()
green = rgb[:, :, 1].flatten()
blue = rgb[:, :, 2].flatten()
print("Flattened array lengths:", len(red), len(green), len(blue))

df = pd.DataFrame({"Red": red, "Green": green, "Blue": blue})
print()
print(df.head())
print()
pd.set_option("display.float_format", "{:.3f}".format)
summary = df.describe()
print(summary)
print()
print("Channel means:")
print(summary.loc["mean"].to_string())
print("Channel minimums:")
print(summary.loc["min"].to_string())
print("Channel maximums:")
print(summary.loc["max"].to_string())
print("Channel standard deviations:")
print(summary.loc["std"].to_string())
summary.to_csv("output/task9_channel_summary.csv")
