import cv2
import numpy as np
from matplotlib import pyplot as plt
import os

# Load the image in grayscale
image_path = os.path.expanduser('~/Desktop/imageprocessing/peppers.png')
img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError(f"Cannot find image at {image_path}.")

# ---- Histogram Sliding ----
# Add a constant value to all pixels (e.g., +50)
shift_value = 50
hist_sliding = cv2.add(img, shift_value)  # automatically clips at 255

# ---- Histogram Stretching (Contrast Stretching) ----
# Formula: g(x,y) = ((f(x,y) - fmin) / (fmax - fmin)) * 255
fmin = np.min(img)
fmax = np.max(img)
hist_stretching = ((img - fmin) / (fmax - fmin) * 255).astype(np.uint8)

# Save the results
output_sliding = os.path.expanduser('~/Desktop/imageprocessing/peppers_hist_sliding.png')
output_stretching = os.path.expanduser('~/Desktop/imageprocessing/peppers_hist_stretching.png')
cv2.imwrite(output_sliding, hist_sliding)
cv2.imwrite(output_stretching, hist_stretching)
print("Saved Histogram Sliding and Stretching results for peppers.png")

# Display the images and histograms
images = [img, hist_sliding, hist_stretching]
titles = ['Original', 'Histogram Sliding (+50)', 'Histogram Stretching']

plt.figure(figsize=(15,8))
for i, image in enumerate(images):
    plt.subplot(3,2,2*i+1)
    plt.imshow(image, cmap='gray')
    plt.title(titles[i])
    plt.axis('off')

    plt.subplot(3,2,2*i+2)
    hist = cv2.calcHist([image], [0], None, [256], [0,256])
    hist_norm = hist / hist.sum()
    plt.plot(hist_norm, color='black')
    plt.title(f'Histogram: {titles[i]}')
    plt.xlabel('Pixel Intensity')
    plt.ylabel('Normalized Frequency')
    plt.grid(True)

plt.tight_layout()
plt.show()
