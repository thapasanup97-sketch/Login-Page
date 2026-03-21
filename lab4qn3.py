import cv2
import numpy as np
from matplotlib import pyplot as plt
import os

# Load the grayscale image
image_path = os.path.expanduser('~/Desktop/imageprocessing/peppers.png')
img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError(f"Cannot find image at {image_path}.")

# -----------------------------
# Step 1: Compute Histogram
# -----------------------------
hist = np.zeros(256, dtype=int)
rows, cols = img.shape
for i in range(rows):
    for j in range(cols):
        hist[img[i,j]] += 1

# -----------------------------
# Step 2: Compute Cumulative Distribution Function (CDF)
# -----------------------------
cdf = hist.cumsum()

# Normalize CDF to [0, 255]
cdf_normalized = ((cdf - cdf.min()) / (cdf.max() - cdf.min()) * 255).astype(np.uint8)

# -----------------------------
# Step 3: Map the original image using CDF
# -----------------------------
img_he = cdf_normalized[img]

# Save the result
output_path = os.path.expanduser('~/Desktop/imageprocessing/peppers_hist_equalized.png')
cv2.imwrite(output_path, img_he)
print("Saved Histogram Equalized image for peppers.png")

# -----------------------------
# Step 4: Display original and equalized images with histograms
# -----------------------------
images = [img, img_he]
titles = ['Original', 'Histogram Equalized (from scratch)']

plt.figure(figsize=(12,6))
for i, image in enumerate(images):
    plt.subplot(2,2,2*i+1)
    plt.imshow(image, cmap='gray')
    plt.title(titles[i])
    plt.axis('off')

    plt.subplot(2,2,2*i+2)
    hist_i = np.zeros(256, dtype=int)
    rows, cols = image.shape
    for r in range(rows):
        for c in range(cols):
            hist_i[image[r,c]] += 1
    hist_i = hist_i / hist_i.sum()  # Normalize
    plt.plot(hist_i, color='black')
    plt.title(f'Histogram: {titles[i]}')
    plt.xlabel('Pixel Intensity')
    plt.ylabel('Normalized Frequency')
    plt.grid(True)

plt.tight_layout()
plt.show()
