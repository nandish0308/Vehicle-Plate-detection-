import os
import random
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from torchvision import transforms

# Modular imports
from ocr_model import CRNN
from ocr_utils import num_classes, decode_ctc
from enhancer_model import PlateEnhancer

warnings.filterwarnings('ignore')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# ── Degradation augmentation ──────────────────────────────────
def make_degraded(img_tensor):
    img = img_tensor.clone()
    k   = random.choice([3, 5, 7])
    kernel = torch.ones(1, 1, k, k, device=img.device) / (k * k)
    img = F.conv2d(img, kernel, padding=k // 2)
    img = img + torch.randn_like(img) * random.uniform(0.02, 0.08)
    # Random motion blur (horizontal smear)
    if random.random() > 0.5:
        mk = random.choice([3, 5])
        motion = torch.zeros(1, 1, 1, mk, device=img.device)
        motion[0, 0, 0, :] = 1.0 / mk
        img = F.conv2d(img, motion, padding=(0, mk // 2))
    return img.clamp(0, 1)

# ── Training ──────────────────────────────────────────────────
CSV_PATH      = 'ocr_dataset/labels.csv'
IMG_DIR       = 'ocr_dataset'
ENHANCER_PATH = 'plate_enhancer.pth'
EPOCHS        = 100
BATCH_SIZE    = 16

if os.path.exists(ENHANCER_PATH):
    print("✅ Enhancer weights already exist — skipping training.")
    print("   Delete plate_enhancer.pth to retrain.")
else:
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Missing {CSV_PATH}. Run 'python crop_plate.py' first!")
        
    df    = pd.read_csv(CSV_PATH)
    paths = [os.path.join(IMG_DIR, f) for f in df['filename'].tolist()]
    paths = [p for p in paths if os.path.exists(p)]
    print(f"Found {len(paths)} plate crops for enhancer training")

    # HR target transform (2× of OCR input)
    hr_transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((64, 256)),
        transforms.ToTensor(),
    ])
    # LR input transform
    lr_transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((32, 128)),
        transforms.ToTensor(),
    ])

    enhancer  = PlateEnhancer(channels=32, n_blocks=6).to(device)
    optimizer = torch.optim.Adam(enhancer.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    lap_k     = torch.tensor([[0,-1,0],[-1,4,-1],[0,-1,0]],
                              dtype=torch.float32, device=device).view(1,1,3,3)

    print(f"\nTraining PlateEnhancer for {EPOCHS} epochs...")
    print(f"{'Epoch':<8} {'Loss':<12} {'LR'}")
    print("─" * 35)

    for epoch in range(EPOCHS):
        enhancer.train()
        random.shuffle(paths)
        epoch_loss, n_batches = 0.0, 0

        for i in range(0, len(paths), BATCH_SIZE):
            batch = paths[i:i + BATCH_SIZE]
            hr_list, lr_list = [], []

            for p in batch:
                try:
                    img = Image.open(p).convert('RGB')
                    hr_list.append(hr_transform(img))
                    lr_list.append(make_degraded(lr_transform(img)))
                except Exception:
                    continue

            if not hr_list:
                continue

            hr = torch.stack(hr_list).to(device)   # [B,1,64,256]
            lr = torch.stack(lr_list).to(device)   # [B,1,32,128]

            optimizer.zero_grad()
            restored = enhancer(lr)                 # [B,1,64,256]

            loss_l1   = F.l1_loss(restored, hr)
            loss_edge = F.l1_loss(
                F.conv2d(restored, lap_k, padding=1),
                F.conv2d(hr,       lap_k, padding=1)
            )
            loss_mean = F.mse_loss(restored.mean(), hr.mean())
            loss = loss_l1 + 0.1 * loss_edge + 0.05 * loss_mean

            loss.backward()
            torch.nn.utils.clip_grad_norm_(enhancer.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
            n_batches  += 1

        scheduler.step()
        cur_lr = optimizer.param_groups[0]['lr']

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  {epoch+1:<6} {epoch_loss/max(n_batches,1):<12.4f} {cur_lr:.2e}")

    torch.save(enhancer.state_dict(), ENHANCER_PATH)
    print(f"\n✅ PlateEnhancer saved → {ENHANCER_PATH}")

# ── Visual check: compare raw vs enhanced on 4 random crops ──
if os.path.exists(ENHANCER_PATH) and os.path.exists(CSV_PATH):
    print("\n── Enhancement preview on random crops ──")
    enhancer_check = PlateEnhancer(channels=32, n_blocks=6).to(device)
    enhancer_check.load_state_dict(torch.load(ENHANCER_PATH, map_location=device))
    enhancer_check.eval()

    df_check   = pd.read_csv(CSV_PATH)
    # Ensure images exist
    valid_paths = [os.path.join(IMG_DIR, f) for f in df_check['filename'].tolist() 
                  if os.path.exists(os.path.join(IMG_DIR, f))]
    
    if valid_paths:
        sample_paths = random.sample(valid_paths, min(4, len(valid_paths)))

        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(3, len(sample_paths), figsize=(16, 6))
        fig.suptitle("Enhancement preview  |  top: original · mid: degraded · bot: restored", fontsize=12)

        lr_t = transforms.Compose([transforms.Grayscale(), transforms.Resize((32,128)), transforms.ToTensor()])

        for col, p in enumerate(sample_paths):
            img = Image.open(p).convert('RGB')
            orig = np.array(img.convert('L').resize((128,32)))

            lr_tensor = make_degraded(lr_t(img)).unsqueeze(0).to(device)
            with torch.no_grad():
                restored = enhancer_check(lr_tensor)
                restored_down = F.interpolate(restored, size=(32,128), mode='bilinear', align_corners=False)
            deg  = (lr_tensor.squeeze().cpu().numpy() * 255).astype(np.uint8)
            rest = (restored_down.squeeze().cpu().numpy() * 255).astype(np.uint8)

            axes[0, col].imshow(orig,  cmap='gray'); axes[0, col].axis('off')
            axes[1, col].imshow(deg,   cmap='gray'); axes[1, col].axis('off')
            axes[2, col].imshow(rest,  cmap='gray'); axes[2, col].axis('off')

        plt.tight_layout()
        plt.show()
    else:
        print("No valid images found for preview.")