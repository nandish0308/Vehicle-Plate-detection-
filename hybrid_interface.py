import os
import cv2
import torch
import numpy as np
import pandas as pd
from PIL import Image
from ultralytics import YOLO
from torchvision import transforms
import matplotlib.pyplot as plt
from tabulate import tabulate

# Modular OCR imports
from ocr_model import CRNN
from ocr_utils import num_classes, decode_ctc
from ocr_dataset_lib import val_transform

# ============================================================
# 1. Hardware & Models Setup
# ============================================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# Load YOLO Detector (Your Model)
plate_model = YOLO("yolo_plate_detector.pt")
print("✅ YOLO Detection Model Loaded")

# Load CRNN OCR (Your Model)
ocr_model = CRNN(num_classes).to(device)
if os.path.exists('test_crnn.pth'):
    ocr_model.load_state_dict(torch.load('best_crnn.pth', map_location=device))
    print("✅ CRNN OCR Model Loaded (best_crnn.pth)")
ocr_model.eval()


# ============================================================
# 2. Hybrid Image Processing & OCR Pipeline
# ============================================================
def run_ocr_on_img(img_gray):
    """Encapsulates the full OCR pass on a single grayscale image."""
    # Ensure it's correctly sized (128x32) as per model logic
    pil_img = Image.fromarray(img_gray).convert('L')
    tensor  = val_transform(pil_img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        logits = ocr_model(tensor)
    
    preds = logits.argmax(2).squeeze(1)
    return decode_ctc(preds)


def process_frame(img_path):
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        return

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h_orig, w_orig = img_rgb.shape[:2]

    results = plate_model(img_rgb, conf=0.4, verbose=False)
    boxes = results[0].boxes

    if len(boxes) == 0:
        print(f"❌ No plates found in {os.path.basename(img_path)}")
        return

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    for plate_idx, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])

        pad = 5
        y1_p = max(0, y1 - pad); y2_p = min(h_orig, y2 + pad)
        x1_p = max(0, x1 - pad); x2_p = min(w_orig, x2 + pad)
        crop_bgr = img_bgr[y1_p:y2_p, x1_p:x2_p]
        if crop_bgr.size == 0:
            continue

        # ── work at 256×64 throughout, shrink only for OCR ──────────────────

        crop_large = cv2.resize(crop_bgr, (256, 64))
        gray_large = cv2.cvtColor(crop_large, cv2.COLOR_BGR2GRAY)

        # Pass 1: CLAHE + Unsharp Mask
        gray_clahe  = clahe.apply(gray_large)
        blur        = cv2.GaussianBlur(gray_clahe, (3, 3), 0)
        gray_sharp  = cv2.addWeighted(gray_clahe, 1.5, blur, -0.5, 0)  # 256×64 display
        gray_basic  = cv2.resize(gray_sharp, (128, 32))                 # 128×32 for OCR
        res_basic   = run_ocr_on_img(gray_basic)

        # Pass 2: Bilateral + CLAHE re-boost
        gray_bilateral  = cv2.bilateralFilter(gray_sharp, 9, 17, 17)
        gray_reboost    = clahe.apply(gray_bilateral)                   # 256×64 display
        gray_filtered   = cv2.resize(gray_reboost, (128, 32))          # 128×32 for OCR
        res_filtered    = run_ocr_on_img(gray_filtered)

        # Pass 3: Otsu binarisation (replaces Canny — matches CRNN training distribution)
        _, gray_otsu_large = cv2.threshold(
            gray_reboost, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        # Morphological close to fill tiny gaps inside characters
        k_close     = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        gray_otsu_large = cv2.morphologyEx(gray_otsu_large, cv2.MORPH_CLOSE, k_close)
        gray_otsu   = cv2.resize(gray_otsu_large, (128, 32))           # 128×32 for OCR
        res_otsu    = run_ocr_on_img(gray_otsu)

        # ── all display images are now 256×64 ───────────────────────────────
        table_data = [
            ["CLAHE + Sharpen",          res_basic],
            ["Bilateral + CLAHE boost",  res_filtered],
            ["Otsu binary + morph close", res_otsu],
        ]

        print(f"\n📍 Plate #{plate_idx+1} in {os.path.basename(img_path)} (Conf: {conf:.2f}):")
        print(tabulate(table_data, headers=["Preprocessing Type", "OCR Result"], tablefmt="grid"))

        # Matplotlib Visualizer
        plt.figure(figsize=(15, 6))

        plt.subplot(2, 3, (1, 2))
        scene_vis = img_rgb.copy()
        cv2.rectangle(scene_vis, (x1, y1), (x2, y2), (255, 165, 0), 4)
        plt.imshow(scene_vis)
        plt.title(f"Detection Scene: {os.path.basename(img_path)}")
        plt.axis('off')

        plt.subplot(2, 3, 3)
        plt.axis('off')
        table = plt.table(
            cellText=table_data,
            colLabels=["Pass", "Result"],
            loc='center', cellLoc='center'
        )
        table.set_fontsize(14)
        table.scale(1.2, 2.0)
        plt.title("OCR Results Table", pad=20)

        plt.subplot(2, 3, 4)
        plt.imshow(gray_sharp, cmap='gray')          # 256×64
        plt.title(f'CLAHE + Sharpen: "{res_basic}"', color='blue')
        plt.axis('off')

        plt.subplot(2, 3, 5)
        plt.imshow(gray_reboost, cmap='gray')        # 256×64
        plt.title(f'Bilateral + CLAHE: "{res_filtered}"', color='green', fontweight='bold')
        plt.axis('off')

        plt.subplot(2, 3, 6)
        plt.imshow(gray_otsu_large, cmap='gray')     # 256×64
        plt.title(f'Otsu binary: "{res_otsu}"', color='purple')
        plt.axis('off')

        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.5)

        # OpenCV side-by-side — all three are 256×64, hstack works cleanly
        cv2.imshow(
            "Plate Passes (Sharpen / Bilateral+CLAHE / Otsu)",
            np.hstack([gray_sharp, gray_reboost, gray_otsu_large])
        )

        key = cv2.waitKey(0)
        plt.close()
        if key == 27:
            cv2.destroyAllWindows()
            exit()

# ============================================================
# 3. Main Runner
# ============================================================
if __name__ == "__main__":
    SOURCE_DIR = 'archive' # Update to your target folder
    print(f"\n--- Hybrid ANPR Multi-Pass Pipeline (Detection + Comparison Table) ---")
    
    if os.path.exists(SOURCE_DIR):
        if os.path.isdir(SOURCE_DIR):
            for root, _, files in os.walk(SOURCE_DIR):
                for f in files:
                    if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                        process_frame(os.path.join(root, f))
        else:
            process_frame(SOURCE_DIR)
    else:
        print(f"Error: Directory '{SOURCE_DIR}' not found.")

    cv2.destroyAllWindows()
    print("\n🏁 Pipeline Finished.")
