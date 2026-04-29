import os
import torch
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from ocr_utils import encode, clean_label

# Image Constants
IMG_W, IMG_H = 128, 32

class LicensePlateDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        df = pd.read_csv(csv_file).dropna()
        df['label'] = df['label'].apply(clean_label)
        # Keep only plates with 4 to 12 characters
        self.df = df[df['label'].str.len().between(4, 12)].reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row['filename'])
        try:
            img = Image.open(img_path).convert('L')
            # Manually resize back to the needed dimensions
            img = img.resize((IMG_W, IMG_H), Image.Resampling.BILINEAR)
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            # Return a blank image as fallback
            img = Image.new('L', (IMG_W, IMG_H), color=0)

        if self.transform:
            img = self.transform(img)
            
        label_encoded = encode(row['label'])
        label = torch.tensor(label_encoded, dtype=torch.long)
        return img, label

class ValSubset(Dataset):
    """Auxiliary dataset to apply specific validation transforms 
    on a subset of the main dataset."""
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform
        
    def __len__(self):
        return len(self.subset)
        
    def __getitem__(self, idx):
        img_tensor, label = self.subset[idx]
        # De-normalize tensor back to PIL (standard for val logic)
        img_pil = transforms.ToPILImage()(img_tensor * 0.5 + 0.5)
        return self.transform(img_pil), label

def collate_fn(batch):
    images, labels = zip(*batch)
    return (torch.stack(images),
            torch.cat(labels),
            torch.tensor([len(l) for l in labels], dtype=torch.long))

# Training Augmentations
train_transform = transforms.Compose([
    transforms.Resize((IMG_H, IMG_W), Image.Resampling.BILINEAR),
    transforms.RandomRotation(4),
    transforms.RandomPerspective(distortion_scale=0.15, p=0.4),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
    transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.3),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Validation/Inference Transforms
val_transform = transforms.Compose([
    transforms.Resize((IMG_H, IMG_W), Image.Resampling.BILINEAR),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])
