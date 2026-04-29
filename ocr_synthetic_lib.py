import os
import random
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, ConcatDataset
from ocr_utils import encode, CHARS
from ocr_dataset_lib import IMG_W, IMG_H, LicensePlateDataset

class OCRDatabaseDataset(Dataset):
    """
    Dataset that uses individual character images from OCRDATABASE.
    It can either return individual characters as single-character 'plates'
    or generate synthetic multi-character plates by concatenating them.
    """
    def __init__(self, root_dir, transform=None, mode='synthetic', samples_per_epoch=5000):
        self.root_dir = root_dir
        self.transform = transform
        self.mode = mode
        self.samples_per_epoch = samples_per_epoch
        
        # Map characters to their image paths
        self.char_to_paths = {}
        for char_dir in os.listdir(root_dir):
            if not char_dir.startswith("class_"):
                continue
            char = char_dir.split("_")[1]
            if char not in CHARS:
                continue
                
            dir_path = os.path.join(root_dir, char_dir)
            paths = [os.path.join(dir_path, f) for f in os.listdir(dir_path) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            if paths:
                self.char_to_paths[char] = paths
                
        self.available_chars = list(self.char_to_paths.keys())
        print(f"Loaded {len(self.available_chars)} classes from {root_dir}")

    def __len__(self):
        return self.samples_per_epoch

    def __getitem__(self, idx):
        if self.mode == 'single':
            # Pick a random character and return it
            char = random.choice(self.available_chars)
            img_path = random.choice(self.char_to_paths[char])
            img = Image.open(img_path).convert('L')
            label = char
        else:
            # Generate a synthetic plate (4 to 10 characters)
            length = random.randint(4, 10)
            chars = [random.choice(self.available_chars) for _ in range(length)]
            label = "".join(chars)
            
            # Load and concatenate images
            char_imgs = []
            for c in chars:
                p = random.choice(self.char_to_paths[c])
                char_imgs.append(Image.open(p).convert('L'))
            
            # Stack horizontally
            # First resize all characters to a standard height
            target_h = IMG_H
            resized_chars = []
            total_w = 0
            for ci in char_imgs:
                # Keep aspect ratio? No, let's just resize to a fixed width or proportional
                # Typically, characters in plates have similar heights.
                w, h = ci.size
                new_w = int(w * (target_h / h))
                ci = ci.resize((new_w, target_h), Image.Resampling.BILINEAR)
                resized_chars.append(ci)
                total_w += new_w
            
            # Create a canvas of total_w x target_h
            combined_img = Image.new('L', (total_w, target_h), color=0)
            curr_x = 0
            for ci in resized_chars:
                combined_img.paste(ci, (curr_x, 0))
                curr_x += ci.width
            
            img = combined_img

        # Finally resize to canonical IMG_W, IMG_H
        img = img.resize((IMG_W, IMG_H), Image.Resampling.BILINEAR)

        if self.transform:
            img = self.transform(img)
            
        label_encoded = encode(label)
        label_tensor = torch.tensor(label_encoded, dtype=torch.long)
        return img, label_tensor

def get_augmented_dataset(labels_file, real_img_dir, ocr_db_dir, transform=None, synthetic_samples=5000):
    real_ds = LicensePlateDataset(labels_file, real_img_dir, transform=transform)
    
    if os.path.exists(ocr_db_dir):
        synth_ds = OCRDatabaseDataset(ocr_db_dir, transform=transform, mode='synthetic', samples_per_epoch=synthetic_samples)
        return ConcatDataset([real_ds, synth_ds])
    else:
        print(f"Warning: OCRDATABASE not found at {ocr_db_dir}")
        return real_ds
