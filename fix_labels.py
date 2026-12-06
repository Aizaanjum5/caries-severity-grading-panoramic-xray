import os
import numpy as np
from PIL import Image
from tqdm import tqdm

# Get the current working directory automatically
current_dir = os.getcwd()
labels_dir = os.path.join(current_dir, "nnUNet_raw", "Dataset001_DentalCaries", "labelsTr")

print(f"Looking for labels in: {labels_dir}")

if not os.path.exists(labels_dir):
    print(f"Error: The folder {labels_dir} does not exist. Let's check where your files are.")
else:
    label_files = [f for f in os.listdir(labels_dir) if f.endswith(".png")]
    print(f"Found {len(label_files)} mask files. Converting pixel values from 255 to 1...")

    for filename in tqdm(label_files):
        file_path = os.path.join(labels_dir, filename)
        
        # Open the label image
        img = Image.open(file_path)
        img_np = np.array(img)
        
        # Replace any pixel value of 255 with 1
        img_np[img_np == 255] = 1
        
        # Save it back as an 8-bit grayscale image
        fixed_img = Image.fromarray(img_np.astype(np.uint8))
        fixed_img.save(file_path)

    print("All mask labels successfully fixed! Pixel values 255 are now 1.")