import cv2
import numpy as np
from matplotlib import pyplot as plt
import os

# Load the color image
image_path = os.path.expanduser('~/Desktop/imageprocessing/HappyFish.jpg')
img = cv2.imread(image_path, cv2.IMREAD_COLOR)
if img is None:
    raise FileNotFoundError(f"Cannot find image at {image_path}.")

# Define intensity range to highlight
min_intensity = 100
max_intensity = 200

# ---- With Background ----
with_bg = img.copy()
mask = cv2.inRange(img, (min_intensity, min_intensity, min_intensity),
                          (max_intensity, max_intensity, max_intensity))
with_bg[mask > 0] = [255, 255, 255]

# ---- Without Background ----
without_bg = np.zeros_like(img)
without_bg[mask > 0] = [255, 255, 255]

# Save results
output_with_bg = os.path.expanduser('~/Desktop/imageprocessing/HappyFish_slicing_with_bg.png')
output_without_bg = os.path.expanduser('~/Desktop/imageprocessing/HappyFish_slicing_without_bg.png')
cv2.imwrite(output_with_bg, with_bg)
cv2.imwrite(output_without_bg, without_bg)
print("Saved intensity level sliced images for HappyFish.jpg (with and without background).")

# Display the images
plt.figure(figsize=(15,5))

plt.subplot(1,3,1)
plt.title('Original')
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.axis('off')

plt.subplot(1,3,2)
plt.title('Slicing with Background')
plt.imshow(cv2.cvtColor(with_bg, cv2.COLOR_BGR2RGB))
plt.axis('off')

plt.subplot(1,3,3)
plt.title('Slicing without Background')
plt.imshow(cv2.cvtColor(without_bg, cv2.COLOR_BGR2RGB))
plt.axis('off')

plt.show()
