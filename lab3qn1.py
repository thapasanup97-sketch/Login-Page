import cv2
import numpy as np
from matplotlib import pyplot as plt
import os

# Full path to your image
image_path = os.path.expanduser('~/Desktop/imageprocessing/baboon.png')

# Load the image
img = cv2.imread(image_path, cv2.IMREAD_COLOR)
if img is None:
    raise FileNotFoundError(f"Cannot find image at {image_path}. Check path!")

# Convert image to float for processing
img_float = img.astype(np.float32)

# Find min and max pixel values for each channel
min_val = np.min(img_float, axis=(0,1))
max_val = np.max(img_float, axis=(0,1))

# Apply contrast stretching (Normalization)
stretched = (img_float - min_val) * (255 / (max_val - min_val))
stretched = np.clip(stretched, 0, 255).astype(np.uint8)

# Save the result
output_path = os.path.expanduser('~/Desktop/imageprocessing/baboon_contrast_stretched.png')
cv2.imwrite(output_path, stretched)
print(f"Contrast-stretched image saved at: {output_path}")

# Display original and stretched image side by side
plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.title('Original')
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.axis('off')

plt.subplot(1,2,2)
plt.title('Contrast Stretched')
plt.imshow(cv2.cvtColor(stretched, cv2.COLOR_BGR2RGB))
plt.axis('off')

plt.show()
