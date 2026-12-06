import os
import json

# Define path to your dataset folder
base_nnunet_dir = r"C:\Users\Aiza anjum\Desktop\DentalCarriesAgent\nnUNet_raw\Dataset001_DentalCaries"
images_tr_dir = os.path.join(base_nnunet_dir, "imagesTr")

# Count how many training cases we have
image_files = [f for f in os.listdir(images_tr_dir) if f.endswith("_0000.png")]
num_training = len(image_files)

# Build the dataset.json dictionary structure required by nnU-Net v2
dataset_info = {
    "channel_names": {
        "0": "panoramic_xray"
    },
    "labels": {
        "background": 0,
        "caries": 1
    },
    "numTraining": num_training,
    "file_ending": ".png"
}

# Save to dataset.json inside the Dataset001 folder
json_path = os.path.join(base_nnunet_dir, "dataset.json")
with open(json_path, 'w') as f:
    json.dump(dataset_info, f, indent=4)

print(f"Successfully generated dataset.json at: {json_path}")
print(f"Total training cases registered: {num_training}")