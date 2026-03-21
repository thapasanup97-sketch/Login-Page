from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import os

# Path to the image
img_path = '/Users/sagunt/Desktop/imageprocessing/HappyFish.jpg'

# Load image
if os.path.exists(img_path):
    img = Image.open(img_path).convert("L")  # Convert to grayscale
    img_np = np.array(img)
    
    # Digital Negative transformation
    img_negative_np = 255 - img_np
    img_negative = Image.fromarray(img_negative_np)
    
    # Display original and negative
    fig, axs = plt.subplots(1, 2, figsize=(12,6))
    
    axs[0].imshow(img, cmap='gray')
    axs[0].set_title("Original Grayscale")
    axs[0].axis('off')
    
    axs[1].imshow(img_negative, cmap='gray')
    axs[1].set_title("Digital Negative")
    axs[1].axis('off')
    
    plt.show()
    
else:
    print("HappyFish.jpg not found!")
