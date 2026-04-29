import os
import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, random_split
from PIL import Image

# Import from our new modules
from ocr_model import CRNN
from ocr_utils import num_classes, idx2char, decode_ctc, clean_label
from ocr_dataset_lib import (LicensePlateDataset, ValSubset, collate_fn, 
                             train_transform, val_transform, IMG_W, IMG_H)

# ============================================================
# 1. Config & Device
# ============================================================
OUT_DIR    = 'ocr_dataset'
MODEL_PATH = 'best_crnn.pth'
BATCH_SIZE = 32
NUM_EPOCHS = 100
LR         = 1e-3

def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

device = get_device()
print(f"Using device: {device}")
print(f"Total Classes: {num_classes}")

def train():
    # ============================================================
    # 2. Dataset & DataLoader (Augmented with OCRDATABASE)
    # ============================================================
    # 1. Load real dataset
    labels_file = os.path.join(OUT_DIR, 'labels.csv')
    if not os.path.exists(labels_file):
        raise FileNotFoundError(f"Missing {labels_file}. Run 'python crop_plate.py' first!")

    real_ds = LicensePlateDataset(labels_file, OUT_DIR, transform=train_transform)

    # 2. Prepare Synthetic Dataset from OCRDATABASE
    OCR_DB_DIR = '/kaggle/input/datasets/umeshpatel96/ocrdataset/OCRDATABASE/train'
    # OCR_DB_DIR = 'OCRDATABASE/train'
    if os.path.exists(OCR_DB_DIR):
        from ocr_synthetic_lib import OCRDatabaseDataset
        from torch.utils.data import ConcatDataset
        
        # Create synthetic training samples (e.g., 5000 synthetic plates)
        synth_ds = OCRDatabaseDataset(OCR_DB_DIR, transform=train_transform, mode='synthetic', samples_per_epoch=5000)
        
        print(f"Augmented Training Set: {len(real_ds)} real plates available.")
    else:
        print(f"Warning: {OCR_DB_DIR} not found. Using real data only.")
        synth_ds = None

    # 3. Create Validation Set (Use only REAL data for validation)
    n_val = int(0.15 * len(real_ds))
    n_train_real = len(real_ds) - n_val
    train_real_ds, val_ds = random_split(
        real_ds, [n_train_real, n_val], generator=torch.Generator().manual_seed(42))

    # Combine real train subset with synthetic data
    if synth_ds:
        train_ds = ConcatDataset([train_real_ds, synth_ds])
    else:
        train_ds = train_real_ds

    # Use custom subset that doesn't apply training augmentations to the validation set
    val_ds_clean = ValSubset(val_ds, val_transform)

    train_loader = DataLoader(train_ds,       batch_size=BATCH_SIZE, shuffle=True,
                              collate_fn=collate_fn, num_workers=0, pin_memory=(device.type != 'mps'))
    val_loader   = DataLoader(val_ds_clean,   batch_size=BATCH_SIZE, shuffle=False,
                              collate_fn=collate_fn, num_workers=0, pin_memory=(device.type != 'mps'))

    print(f"Train samples: {len(train_ds)} | Val samples: {len(val_ds)}")
    print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    # ============================================================
    # 3. Model & Optimizer
    # ============================================================
    model = CRNN(num_classes).to(device)
    
    # Check if a best model already exists and load it
    if os.path.exists(MODEL_PATH):
        print(f"Loading existing weights from {MODEL_PATH} to resume training...")
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    criterion = nn.CTCLoss(blank=0, zero_infinity=True, reduction='mean')
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    best_val_loss = float('inf')
    history = []

    # ============================================================
    # 4. Training Loop
    # ============================================================
    print("\n🚀 Starting training...")
    for epoch in range(NUM_EPOCHS):
        # ── Train ──────────────────────────────────────────────
        model.train()
        train_loss = 0.0
        for images, targets, target_lengths in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()

            logits        = model(images)
            log_probs     = torch.nn.functional.log_softmax(logits, dim=2)
            input_lengths = torch.full((images.size(0),), logits.size(0), dtype=torch.long)

            # Move to CPU for CTC Loss as it's not implemented on MPS
            loss = criterion(log_probs.cpu(), targets.cpu(), input_lengths.cpu(), target_lengths.cpu())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            train_loss += loss.item()

        # ── Validate ───────────────────────────────────────────
        model.eval()
        val_loss, correct, total = 0.0, 0, 0

        with torch.no_grad():
            for images, targets, target_lengths in val_loader:
                images = images.to(device)
                logits        = model(images)
                log_probs     = torch.nn.functional.log_softmax(logits, dim=2)
                input_lengths = torch.full((images.size(0),), logits.size(0), dtype=torch.long)

                # Move to CPU for CTC Loss as it's not implemented on MPS
                val_loss += criterion(log_probs.cpu(), targets.cpu(),
                                      input_lengths.cpu(), target_lengths.cpu()).item()

                preds  = logits.argmax(dim=2).permute(1, 0)   # [B, T]
                offset = 0
                for i, length in enumerate(target_lengths):
                    gt   = ''.join(idx2char[t.item()] for t in targets[offset:offset+length])
                    pred = decode_ctc(preds[i])
                    correct += int(pred == gt)
                    total   += 1
                    offset  += length.item()

        t_loss = train_loss / len(train_loader)
        v_loss = val_loss   / len(val_loader)
        acc    = 100 * correct / max(total, 1)

        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(v_loss)
        new_lr = optimizer.param_groups[0]['lr']
        lr_msg = f"  ↓ LR → {new_lr:.2e}" if new_lr != old_lr else ""

        history.append({'epoch': epoch+1, 'train_loss': t_loss, 'val_loss': v_loss, 'acc': acc})

        print(f"Epoch {epoch+1:3d}/{NUM_EPOCHS}  train={t_loss:.4f}  val={v_loss:.4f}  acc={acc:.1f}%{lr_msg}")

        if v_loss < best_val_loss:
            best_val_loss = v_loss
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"  ✓ Best model saved (val_loss={v_loss:.4f})")

    print("\n✅ Training complete!")

    # ============================================================
    # 5. Evaluation & Inference Sample
    # ============================================================
    # Load best model for a quick check
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    def predict(image_path):
        img = Image.open(image_path).convert('L').resize((IMG_W, IMG_H), Image.Resampling.BILINEAR)
        tensor = val_transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(tensor)
        preds = logits.argmax(dim=2).squeeze(1)
        return decode_ctc(preds)

    # Show 10 random val predictions vs ground truth
    val_df = pd.read_csv(labels_file)
    samples = val_df.sample(min(10, len(val_df)), random_state=7).reset_index(drop=True)

    print(f"\n{'Filename':<25} {'Ground Truth':<15} {'Predicted':<15} {'Match'}")
    print("-" * 65)
    for _, row in samples.iterrows():
        path = os.path.join(OUT_DIR, row['filename'])
        if os.path.exists(path):
            pred = predict(path)
            gt   = clean_label(row['label'])
            ok   = "✓" if pred == gt else "✗"
            print(f"{row['filename']:<25} {gt:<15} {pred:<15} {ok}")

if __name__ == '__main__':
    train()