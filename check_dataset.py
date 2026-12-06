import os
from PIL import Image

# Use an absolute path with your exact Windows username, or a raw string relative path
data_dir = r"C:\Users\Aiza anjum\Desktop\DentalCarriesAgent\DC1000_dataset\train"
train_images_dir = os.path.join(data_dir, "images")
train_labels_dir = os.path.join(data_dir, "labels")

print("Checking dataset directories...")

# Check if directories exist
if os.path.exists(train_images_dir) and os.path.exists(train_labels_dir):
    images = os.listdir(train_images_dir)
    labels = os.listdir(train_labels_dir)
    
    print(f"Total training images found: {len(images)}")
    print(f"Total training masks/labels found: {len(labels)}")
    
    if len(images) > 0:
        sample_img_path = os.path.join(train_images_dir, images[0])
        img = Image.open(sample_img_path)
        print(f"\nSample Image Name: {images[0]}")
        print(f"Image Size (Width, Height): {img.size}")
        print(f"Image Mode: {img.mode}")
else:
    print(f"Error: Could not find folders at:\nImages: {train_images_dir}\nLabels: {train_labels_dir}")