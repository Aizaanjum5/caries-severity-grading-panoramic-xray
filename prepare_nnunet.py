import os
import shutil
from tqdm import tqdm

# Define your source directories
src_images_dir = r"C:\Users\Aiza anjum\Desktop\DentalCarriesAgent\DC1000_dataset\train\images"
src_labels_dir = r"C:\Users\Aiza anjum\Desktop\DentalCarriesAgent\DC1000_dataset\train\labels"

# Define the target nnU-Net raw data directory structure
# nnU-Net expects: nnU-Net_raw/Dataset001_DentalCaries/imagesTr and labelsTr
base_nnunet_dir = r"C:\Users\Aiza anjum\Desktop\DentalCarriesAgent\nnUNet_raw\Dataset001_DentalCaries"
target_images_dir = os.path.join(base_nnunet_dir, "imagesTr")
target_labels_dir = os.path.join(base_nnunet_dir, "labelsTr")

# Create target directories if they don't exist
os.makedirs(target_images_dir, exist_ok=True)
os.makedirs(target_labels_dir, exist_ok=True)

print("Preparing nnU-Net dataset structure...")

# Get list of images
images = sorted(os.listdir(src_images_dir))

copied_count = 0
for idx, img_name in enumerate(images, start=1):
    # Construct standard nnU-Net case ID (e.g., Dental_001)
    case_id = f"Dental_{idx:03d}"
    
    # Source paths
    src_img_path = os.path.join(src_images_dir, img_name)
    # Assuming labels have the exact same filename or matching base name
    # Let's verify if the label file exists with the same name
    src_lbl_path = os.path.join(src_labels_dir, img_name)
    
    if os.path.exists(src_lbl_path):
        # Target paths with nnU-Net naming convention
        # Images need '_0000.png' suffix for the input channel
        dst_img_name = f"{case_id}_0000.png"
        dst_lbl_name = f"{case_id}.png"
        
        dst_img_path = os.path.join(target_images_dir, dst_img_name)
        dst_lbl_path = os.path.join(target_labels_dir, dst_lbl_name)
        
        # Copy files
        shutil.copyfile(src_img_path, dst_img_path)
        shutil.copyfile(src_lbl_path, dst_lbl_path)
        copied_count += 1

print(f"\nSuccessfully processed and copied {copied_count} cases into:")
print(f"Images -> {target_images_dir}")
print(f"Labels -> {target_labels_dir}")