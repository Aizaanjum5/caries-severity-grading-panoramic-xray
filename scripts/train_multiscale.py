import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import pandas as pd
from sklearn.model_selection import train_test_split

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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True, help='Path to multi_size_crops directory')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--img_size', type=int, default=224)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
    ])

    csv_path = os.path.join(args.data_dir, 'dataset_annotations.csv')
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        print(f"Loaded real annotations from {csv_path} (Total samples: {len(df)})")
    else:
        raise FileNotFoundError(f"Annotation file not found at {csv_path}. Please run generate_labels.py first!")

    num_classes = df['severity_label'].nunique()
    print(f"Detected {num_classes} severity classes.")

    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['severity_label'])

    crop_path = os.path.join(args.data_dir, f"crops_{args.img_size}")
    train_dataset = MultiResolutionCariesDataset(train_df, crop_path, transform=transform)
    val_dataset = MultiResolutionCariesDataset(val_df, crop_path, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = get_model(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    print(f"Starting training for {args.img_size}px resolution...")
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = 100.0 * correct / total
        print(f"Epoch [{epoch+1}/{args.epochs}], Loss: {epoch_loss:.4f}, Train Acc: {epoch_acc:.2f}%")

    os.makedirs('models', exist_ok=True)
    torch.save(model.state_dict(), f'models/resnet50_caries_{args.img_size}px.pth')
    print(f"Model saved to models/resnet50_caries_{args.img_size}px.pth")

if __name__ == '__main__':
    main()
