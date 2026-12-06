import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision.models as models
from PIL import Image
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import numpy as np

class MultiResolutionCariesDataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, "images", row['image_filename'])
        mask_path = os.path.join(self.img_dir, "masks", row['mask_filename'])
        
        image = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')
        
        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)
            
        combined_tensor = torch.cat([image, mask], dim=0)
        label = int(row['severity_label'])
        return combined_tensor, label

def get_model(num_classes=4):
    model = models.resnet50(pretrained=True)
    old_conv1 = model.conv1
    model.conv1 = nn.Conv2d(
        in_channels=4,
        out_channels=old_conv1.out_channels,
        kernel_size=old_conv1.kernel_size,
        stride=old_conv1.stride,
        padding=old_conv1.padding,
        bias=False
    )
    with torch.no_grad():
        model.conv1.weight[:, :3, :, :] = old_conv1.weight
        model.conv1.weight[:, 3:, :, :] = old_conv1.weight.mean(dim=1, keepdim=True)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

def evaluate(img_size):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data_dir = os.path.expanduser('~/DentalCarriesAgent/multi_size_crops')
    csv_path = os.path.join(data_dir, 'dataset_annotations.csv')
    
    if not os.path.exists(csv_path):
        print("Annotation file missing. Please run generate_labels.py first.")
        return
        
    df = pd.read_csv(csv_path)
    num_classes = df['severity_label'].nunique()
    
    _, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['severity_label'])
    crop_path = os.path.join(data_dir, f"crops_{img_size}")
    
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])
    
    val_dataset = MultiResolutionCariesDataset(val_df, crop_path, transform=transform)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)
    
    model_path = os.path.expanduser(f'~/DentalCarriesAgent/models/resnet50_caries_{img_size}px.pth')
    if not os.path.exists(model_path):
        print(f"Model weights not found at {model_path}")
        return
        
    model = get_model(num_classes=num_classes).to(device)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average=None, zero_division=0)
    macro_f1 = np.mean(f1)
    cm = confusion_matrix(all_labels, all_preds)
    
    print(f"\n========================================")
    print(f"       Evaluation for {img_size}px Model")
    print(f"========================================")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Macro F1:  {macro_f1:.4f}")
    for i in range(len(precision)):
        print(f"  Class {i} -> Precision: {precision[i]:.4f} | Recall: {recall[i]:.4f} | F1: {f1[i]:.4f}")
    print(f"Confusion Matrix:\n{cm}\n")

if __name__ == '__main__':
    for size in [160, 224, 256]:
        evaluate(size)
