from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import os

# Path to baboon image
img_path = '/Users/sagunt/Desktop/imageprocessing/baboon.png'
output_path = '/Users/sagunt/Desktop/imageprocessing/baboon_gamma.png'

# Gamma value (adjust to brighten or darken)
gamma = 0.5  # <1 brightens, >1 darkens
c = 1        # scaling constant

if os.path.exists(img_path):
    # Load image and convert to grayscale
    img = Image.open(img_path).convert("L")
    img_np = np.array(img, dtype=float) / 255.0  # normalize 0-1
    
    # Apply Power-Law (Gamma) transformation
    img_gamma_np = c * (img_np ** gamma)
    img_gamma_np = np.uint8(np.clip(img_gamma_np * 255, 0, 255))
    img_gamma = Image.fromarray(img_gamma_np)
    
    # Display original and gamma-corrected images
    fig, axs = plt.subplots(1, 2, figsize=(12,6))
    
    axs[0].imshow(img, cmap='gray')
    axs[0].set_title("Original Grayscale")
    axs[0].axis('off')
    
    axs[1].imshow(img_gamma, cmap='gray')
    axs[1].set_title(f"Gamma Correction (γ={gamma})")
    axs[1].axis('off')
    
    plt.show()
    
    # Save gamma-corrected image
    img_gamma.save(output_path)
    print(f"Gamma corrected image saved as {output_path}")
    
else:
    print("baboon.png not found!")
