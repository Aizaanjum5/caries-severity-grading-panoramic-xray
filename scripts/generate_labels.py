import os
import numpy as np
from PIL import Image
import pandas as pd

def generate_severity_annotations():
    data_dir = os.path.expanduser('~/DentalCarriesAgent/multi_size_crops')
    crop_path = os.path.join(data_dir, "crops_224")
    masks_dir = os.path.join(crop_path, "masks")
    images_dir = os.path.join(crop_path, "images")
    
    if not os.path.exists(masks_dir):
        print(f"Error: {masks_dir} not found!")
        return
        
    mask_files = sorted([f for f in os.listdir(masks_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
    
    data = []
    pixel_counts = []
    
    print("Scanning segmentation masks to compute true lesion pixel areas...")
    for m_file in mask_files:
        m_path = os.path.join(masks_dir, m_file)
        mask_img = Image.open(m_path).convert('L')
        mask_np = np.array(mask_img)
        lesion_pixels = np.count_nonzero(mask_np > 0)
        pixel_counts.append((m_file, lesion_pixels))
        
    # Calculate severity thresholds based on non-zero lesion pixel quantiles
    non_zero_counts = [p[1] for p in pixel_counts if p[1] > 0]
    
    if len(non_zero_counts) > 0:
        q33 = np.percentile(non_zero_counts, 33)
        q66 = np.percentile(non_zero_counts, 66)
    else:
        q33, q66 = 10, 50

    print(f"Severity thresholds (lesion pixels) -> Mild/Mod: {q33:.1f}, Mod/Severe: {q66:.1f}")
    
    for m_file, p_count in pixel_counts:
        img_file = m_file # Assuming 1-to-1 filename mapping between images and masks
        
        if p_count == 0:
            label = 0 # No caries / Background
        elif p_count <= q33:
            label = 1 # Mild caries
        elif p_count <= q66:
            label = 2 # Moderate caries
        else:
            label = 3 # Severe caries
            
        data.append({
            'image_filename': img_file,
            'mask_filename': m_file,
            'severity_label': label,
            'lesion_pixels': p_count
        })
        
    df = pd.DataFrame(data)
    csv_path = os.path.join(data_dir, 'dataset_annotations.csv')
    df.to_csv(csv_path, index=False)
    print(f"\nSuccessfully saved true annotations to {csv_path}")
    print("Severity Class Distribution:")
    print(df['severity_label'].value_counts().sort_index())

if __name__ == '__main__':
    generate_severity_annotations()
