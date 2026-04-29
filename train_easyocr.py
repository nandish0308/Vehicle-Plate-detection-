import os
import torch
import torch.nn as nn
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# Modular imports
from ocr_model import CRNN
from ocr_dataset_lib import LicensePlateDataset, train_transform, collate_fn
from ocr_utils import num_classes

# --- 1. SET UP HARDWARE ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🚀 Initializing Supercomputer! Hardware: {device}")

# --- 2. THE DATASET ENGINE ---
# (LicensePlateDataset and transforms are now imported from ocr_dataset_lib)

labels_csv = 'ocr_dataset/labels.csv'
if not os.path.exists(labels_csv):
    raise FileNotFoundError(f"Missing {labels_csv}. Run 'python crop_plate.py' first!")

dataset = LicensePlateDataset(
    csv_file=labels_csv, 
    img_dir='ocr_dataset/',
    transform=train_transform
)

# We shuffle our images and feed them 32 at a time
train_loader = DataLoader(
    dataset, batch_size=32, shuffle=True, collate_fn=collate_fn
)

# --- 3. THE TRAINING LOOP ---
model = CRNN(num_classes).to(device)

# CTC Loss algorithm parameters
criterion = nn.CTCLoss(blank=0, zero_infinity=True)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

num_epochs = 100 

print("\n--- Starting Neural Training ---")
for epoch in range(num_epochs):
    model.train()
    epoch_loss = 0.0
    
    for i, (images, targets, target_lengths) in enumerate(train_loader):
        images  = images.to(device)
        targets = targets.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        
        # Softmax converts raw RNN numbers to percentages (LogSoftmax for CTCLoss)
        outputs = torch.nn.functional.log_softmax(outputs, dim=2)
        
        # Calculate exactly how many sequence steps the CNN squeezed the image into
        batch_size = images.size(0)
        seq_len    = outputs.size(0)

        input_lengths = torch.full(
            size=(batch_size,),
            fill_value=seq_len,
            dtype=torch.long
        )
        
        loss = criterion(outputs, targets, input_lengths, target_lengths)
        loss.backward()
        
        # Gradient clipping actively prevents our RNN sequence logic from exploding
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5) 
        
        optimizer.step()
        epoch_loss += loss.item()
        
    print(f"Epoch [{epoch+1}/{num_epochs}]  -  CTC Loss: {epoch_loss/len(train_loader):.4f}")

# Save the 100% custom specialized architecture weights
torch.save(model.state_dict(), 'custom_plate_crnn.pth')
print("\n✅ Training Complete! Weights saved as 'custom_plate_crnn.pth'")
