import cv2
import numpy as np
from matplotlib import pyplot as plt
import os

# Load the image in grayscale
image_path = os.path.expanduser('~/Desktop/imageprocessing/baboon.png')
img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError(f"Cannot find image at {image_path}.")

# Extract bit-planes 0 (LSB) to 7 (MSB)
bit_planes = []
for i in range(8):
    bit_plane = (img >> i) & 1  # Extract i-th bit
    bit_plane = bit_plane * 255  # Scale 0/1 to 0/255 for display
    bit_planes.append(bit_plane)

# Save each bit-plane
for i, plane in enumerate(bit_planes):
    output_path = os.path.expanduser(f'~/Desktop/imageprocessing/baboon_bitplane_{i}.png')
    cv2.imwrite(output_path, plane)
    print(f"Saved bit-plane {i} at {output_path}")

# Display all bit-planes
plt.figure(figsize=(15,6))
for i, plane in enumerate(bit_planes):
    plt.subplot(2,4,i+1)
    plt.title(f'Bit-plane {i}')
    plt.imshow(plane, cmap='gray')
    plt.axis('off')
plt.suptitle('Bit-plane Slicing of baboon.png', fontsize=16)
plt.show()
