import cv2
import numpy as np
from matplotlib import pyplot as plt
import os

# Load the low-contrast image in grayscale
image_path = os.path.expanduser('~/Desktop/imageprocessing/tulips.png')
img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError(f"Cannot find image at {image_path}.")

# Compute global histogram
hist = cv2.calcHist([img], [0], None, [256], [0,256])
hist_norm = hist / hist.sum()  # Normalize for plotting

# Plot histogram
plt.figure(figsize=(10,5))
plt.plot(hist_norm, color='black')
plt.title('Global Histogram of tulips.png')
plt.xlabel('Pixel Intensity (0-255)')
plt.ylabel('Normalized Frequency')
plt.grid(True)
plt.show()

# Display image alongside histogram
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.imshow(img, cmap='gray')
plt.title('Low-Contrast Image: tulips.png')
plt.axis('off')

plt.subplot(1,2,2)
plt.plot(hist_norm, color='black')
plt.title('Global Histogram')
plt.xlabel('Pixel Intensity (0-255)')
plt.ylabel('Normalized Frequency')
plt.grid(True)
plt.show()
