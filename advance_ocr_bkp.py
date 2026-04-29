import os, re, glob
import cv2
import pandas as pd
import xml.etree.ElementTree as ET
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

# ============================================================
# CELL 3 — Config (change dataset path here if needed)
# ============================================================
XML_DIR   = 'archive'   # ← your Kaggle dataset path
OUT_DIR   = 'ocr_dataset'
MODEL_PATH= 'best_crnn.pth'

CHARS       = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
char2idx    = {c: i + 1 for i, c in enumerate(CHARS)}
idx2char    = {v: k for k, v in char2idx.items()}
num_classes = len(CHARS) + 1   # index 0 = CTC blank

BATCH_SIZE  = 32
NUM_EPOCHS  = 100
LR          = 1e-3
IMG_W, IMG_H= 128, 32

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
print(f"Classes: {num_classes}")

# ============================================================
# CELL 4 — Extract plate crops (handles all 3 subfolders)
# ============================================================
import os, glob, re, cv2
import pandas as pd
import xml.etree.ElementTree as ET

XML_DIR = 'archive'
OUT_DIR = 'ocr_dataset'
os.makedirs(OUT_DIR, exist_ok=True)

data = []
skipped_no_image = 0
skipped_bad_label = 0
skipped_bad_box = 0

xml_files = glob.glob(os.path.join(XML_DIR, '**', '*.xml'), recursive=True)
print(f"Total XML files found: {len(xml_files)}")

for xml_path in xml_files:
    # ── Parse XML ──────────────────────────────────────────
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except ET.ParseError:
        continue

    # ── Find matching image (same name, any image extension) ──
    base = os.path.splitext(xml_path)[0]
    img_path = None
    for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
        if os.path.exists(base + ext):
            img_path = base + ext
            break
    if img_path is None:
        skipped_no_image += 1
        continue

    img = cv2.imread(img_path)
    if img is None:
        skipped_no_image += 1
        continue
    h_img, w_img = img.shape[:2]

    # ── Loop over every annotated object in the XML ────────
    for obj in root.findall('.//object'):
        # Get label text
        name_tag = obj.find('.//name')
        if name_tag is None or not name_tag.text:
            continue

        raw_label  = name_tag.text.strip().upper()
        plate_text = re.sub(r'[^A-Z0-9]', '', raw_label)

        if not (4 <= len(plate_text) <= 12):
            skipped_bad_label += 1
            continue

        # Get bounding box
        xmlbox = obj.find('.//bndbox')
        if xmlbox is None:
            continue
        try:
            x1 = max(0,     int(float(xmlbox.find('xmin').text)))
            y1 = max(0,     int(float(xmlbox.find('ymin').text)))
            x2 = min(w_img, int(float(xmlbox.find('xmax').text)))
            y2 = min(h_img, int(float(xmlbox.find('ymax').text)))
        except (TypeError, ValueError):
            skipped_bad_box += 1
            continue

        if x2 <= x1 or y2 <= y1:
            skipped_bad_box += 1
            continue

        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            skipped_bad_box += 1
            continue

        crop_name = f"plate_{len(data)}.jpg"
        cv2.imwrite(os.path.join(OUT_DIR, crop_name), crop)
        data.append({'filename': crop_name, 'label': plate_text})

# ── Save manifest ──────────────────────────────────────────
df = pd.DataFrame(data)
df.to_csv(os.path.join(OUT_DIR, 'labels.csv'), index=False)

print(f"\n✅ Extracted : {len(df)} plate crops")
print(f"   Skipped (no image) : {skipped_no_image}")
print(f"   Skipped (bad label): {skipped_bad_label}")
print(f"   Skipped (bad box)  : {skipped_bad_box}")
print(f"\nSample labels:")
print(df['label'].value_counts().head(15).to_string())

df = pd.read_csv('ocr_dataset/labels.csv')
print(f"Total crops: {len(df)}")
print(f"Label length distribution:\n{df['label'].str.len().value_counts().sort_index()}")

# Show 8 random crops with their labels
sample = df.sample(min(8, len(df)), random_state=1).reset_index(drop=True)
fig, axes = plt.subplots(2, 4, figsize=(16, 5))
for i, ax in enumerate(axes.flat):
    if i >= len(sample):
        ax.axis('off')
        continue
    img_path = os.path.join('ocr_dataset', sample.loc[i, 'filename'])
    img = mpimg.imread(img_path)
    ax.imshow(img, cmap='gray')
    ax.set_title(sample.loc[i, 'label'], fontsize=12, fontweight='bold')
    ax.axis('off')
plt.tight_layout()
plt.show()

# ============================================================
# CELL 5 — CRNN Model
# ============================================================
class CRNN(nn.Module):
    def __init__(self, num_classes, dropout=0.3):
        super().__init__()
        self.cnn = nn.Sequential(
            # Block 1 — [1,32,128] → [64,16,64]
            nn.Conv2d(1, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            # Block 2 — [64,16,64] → [128,8,32]
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            # Block 3 — H: 8→4, W stays 32
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(True),
            nn.MaxPool2d((2, 1)),
            # Block 4 — H: 4→2, W stays 32
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(True),
            nn.MaxPool2d((2, 1)),
            # Block 5 — H: 2→1, W stays 32
            nn.Conv2d(512, 512, kernel_size=(2, 1), padding=0),
            nn.BatchNorm2d(512), nn.ReLU(True),
        )
        self.dropout = nn.Dropout(dropout)
        self.lstm1   = nn.LSTM(512, 256, bidirectional=True, batch_first=True)
        self.proj    = nn.Linear(512, 256)
        self.lstm2   = nn.LSTM(256, 256, bidirectional=True, batch_first=True)
        self.fc      = nn.Linear(512, num_classes)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        conv = self.cnn(x)                        # [B, 512, 1, 32]
        b, c, h, w = conv.size()
        assert h == 1, f"Expected height=1, got {h}. Architecture bug."
        conv = conv.squeeze(2).permute(0, 2, 1)   # [B, 32, 512]
        conv = self.dropout(conv)
        out, _ = self.lstm1(conv)                 # [B, 32, 512]
        out    = torch.relu(self.proj(out))        # [B, 32, 256]
        out    = self.dropout(out)
        out, _ = self.lstm2(out)                  # [B, 32, 512]
        out    = self.fc(out)                     # [B, 32, num_classes]
        return out.permute(1, 0, 2)               # [32, B, num_classes] for CTC

model = CRNN(num_classes).to(device)
total_params = sum(p.numel() for p in model.parameters())
print(f"✅ Model ready — {total_params:,} parameters")

# ============================================================
# CELL 6 — Dataset + DataLoader
# ============================================================
def encode(text):
    return [char2idx[c] for c in text if c in char2idx]

def decode_ctc(seq):
    result, prev = [], None
    for idx in seq:
        idx = idx.item() if hasattr(idx, 'item') else idx
        if idx != prev and idx != 0:
            result.append(idx2char.get(idx, '?'))
        prev = idx
    return ''.join(result)


class LicensePlateDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        df = pd.read_csv(csv_file).dropna()
        df['label'] = df['label'].astype(str).str.upper()
        df['label'] = df['label'].apply(lambda x: re.sub(r'[^A-Z0-9]', '', x))
        self.df      = df[df['label'].str.len().between(4, 12)].reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        img   = Image.open(os.path.join(self.img_dir, row['filename'])).convert('L')
        img   = img.resize((IMG_W, IMG_H), Image.Resampling.BILINEAR)
        if self.transform:
            img = self.transform(img)
        label = torch.tensor(encode(row['label']), dtype=torch.long)
        return img, label


def collate_fn(batch):
    images, labels = zip(*batch)
    return (torch.stack(images),
            torch.cat(labels),
            torch.tensor([len(l) for l in labels], dtype=torch.long))


train_transform = transforms.Compose([
    transforms.RandomRotation(4),
    transforms.RandomPerspective(distortion_scale=0.15, p=0.4),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
    transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.3),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])
val_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Build dataset ONCE, then split
full_ds = LicensePlateDataset(
    os.path.join(OUT_DIR, 'labels.csv'), OUT_DIR, transform=train_transform)

n_val   = int(0.2 * len(full_ds))
n_train = len(full_ds) - n_val
train_ds, val_ds = random_split(
    full_ds, [n_train, n_val], generator=torch.Generator().manual_seed(42))

# Val split should not use augmentations
# Easiest way on Kaggle: wrap with a no-aug dataset
class ValSubset(Dataset):
    def __init__(self, subset, transform):
        self.subset    = subset
        self.transform = transform
    def __len__(self):
        return len(self.subset)
    def __getitem__(self, idx):
        img_tensor, label = self.subset[idx]
        # Convert tensor back to PIL, apply val transform
        img_pil = transforms.ToPILImage()(img_tensor * 0.5 + 0.5)
        return self.transform(img_pil), label

val_ds_clean = ValSubset(val_ds, val_transform)

train_loader = DataLoader(train_ds,       batch_size=BATCH_SIZE, shuffle=True,
                          collate_fn=collate_fn, num_workers=2, pin_memory=True)
val_loader   = DataLoader(val_ds_clean,   batch_size=BATCH_SIZE, shuffle=False,
                          collate_fn=collate_fn, num_workers=2, pin_memory=True)

print(f"Train samples: {n_train} | Val samples: {n_val}")
print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

# ============================================================
# CELL 7 — Training loop (fixed)
# ============================================================
criterion = nn.CTCLoss(blank=0, zero_infinity=True, reduction='mean')
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=5)  # ← removed verbose=True

best_val_loss = float('inf')
history = []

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

        loss = criterion(log_probs, targets, input_lengths, target_lengths)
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

            val_loss += criterion(log_probs, targets.to(device),
                                  input_lengths, target_lengths).item()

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

    # Print LR if it changed (replaces verbose=True)
    old_lr = optimizer.param_groups[0]['lr']
    scheduler.step(v_loss)
    new_lr = optimizer.param_groups[0]['lr']
    lr_msg = f"  ↓ LR → {new_lr:.2e}" if new_lr != old_lr else ""

    history.append({'epoch': epoch+1, 'train_loss': t_loss,
                    'val_loss': v_loss, 'acc': acc})

    print(f"Epoch {epoch+1:3d}/{NUM_EPOCHS}  "
          f"train={t_loss:.4f}  val={v_loss:.4f}  acc={acc:.1f}%{lr_msg}")

    if v_loss < best_val_loss:
        best_val_loss = v_loss
        torch.save(model.state_dict(), MODEL_PATH)
        print(f"  ✓ Best model saved (val_loss={v_loss:.4f})")

print("\n✅ Training complete!")

# ============================================================
# CELL 8 — Plot training curves
# ============================================================
import matplotlib.pyplot as plt

epochs     = [h['epoch']      for h in history]
train_loss = [h['train_loss'] for h in history]
val_loss   = [h['val_loss']   for h in history]
acc        = [h['acc']        for h in history]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))

ax1.plot(epochs, train_loss, label='Train loss')
ax1.plot(epochs, val_loss,   label='Val loss')
ax1.set_xlabel('Epoch'); ax1.set_ylabel('CTC Loss')
ax1.set_title('Loss curves'); ax1.legend(); ax1.grid(True)

ax2.plot(epochs, acc, color='green', label='Plate accuracy')
ax2.set_xlabel('Epoch'); ax2.set_ylabel('Accuracy %')
ax2.set_title('Full plate accuracy (val)'); ax2.legend(); ax2.grid(True)

plt.tight_layout()
plt.savefig('/kaggle/working/training_curves.png', dpi=120)
plt.show()

# ============================================================
# CELL 9 — Load best model & run inference on val samples
# ============================================================
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

def predict(image_path):
    img = Image.open(image_path).convert('L').resize((IMG_W, IMG_H),
                                                      Image.Resampling.BILINEAR)
    tensor = val_transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
    preds = logits.argmax(dim=2).squeeze(1)
    return decode_ctc(preds)

# Show 10 random val predictions vs ground truth
import random
val_df = pd.read_csv(os.path.join(OUT_DIR, 'labels.csv'))
samples = val_df.sample(10, random_state=7).reset_index(drop=True)

print(f"{'Filename':<25} {'Ground Truth':<15} {'Predicted':<15} {'Match'}")
print("-" * 65)
for _, row in samples.iterrows():
    path = os.path.join(OUT_DIR, row['filename'])
    pred = predict(path)
    gt   = re.sub(r'[^A-Z0-9]', '', str(row['label']).upper())
    ok   = "✓" if pred == gt else "✗"
    print(f"{row['filename']:<25} {gt:<15} {pred:<15} {ok}")