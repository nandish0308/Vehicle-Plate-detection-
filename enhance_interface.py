# ============================================================
# CELL 9 — End-to-end inference (ENHANCED VERSION)
# ============================================================

import torch
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
import random, os

from ocr_model import CRNN
from ocr_utils import num_classes, decode_ctc
from ocr_dataset_lib import val_transform

# ── 2. Load models ───────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

general_model = YOLO("yolov8n.pt")
plate_model   = YOLO("yolo_plate_detector.pt")

ocr_model = CRNN(num_classes).to(device)
ocr_model.load_state_dict(torch.load('best_crnn.pth', map_location=device))
ocr_model.eval()

print("✅ All models loaded")

# (Transform is now imported from ocr_dataset_lib)

# ── 4. IMAGE ENHANCEMENT PIPELINE ────────────────────────────
def enhance_plate(crop_bgr, mode="gray"):
    """
    mode:
        'gray'    -> soft enhancement
        'thresh'  -> aggressive binarization
    """

    # Resize (important)
    crop = cv2.resize(crop_bgr, (128, 32))

    # Upscale (helps blurry plates)
    crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    # Grayscale
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    # Denoise
    gray = cv2.bilateralFilter(gray, 9, 75, 75)

    # CLAHE (contrast boost)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # Sharpen
    kernel = np.array([[0, -1, 0],
                       [-1, 5,-1],
                       [0, -1, 0]])
    gray = cv2.filter2D(gray, -1, kernel)

    if mode == "thresh":
        processed = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11, 2
        )
    else:
        processed = gray

    return processed


def preprocess_for_model(img):
    pil = Image.fromarray(img)
    return val_transform(pil).unsqueeze(0).to(device)

# ── 5. OCR (MULTI-PASS) ─────────────────────────────────────
def run_ocr(crop_bgr):
    """Run OCR with multiple enhancement modes"""

    results = []

    for mode in ["gray", "thresh"]:
        processed = enhance_plate(crop_bgr, mode)
        tensor = preprocess_for_model(processed)

        with torch.no_grad():
            logits = ocr_model(tensor)

        preds = logits.argmax(dim=2).squeeze(1)
        text  = decode_ctc(preds)

        results.append((text, mode, processed))

    # Pick best result (simple heuristic: longest valid string)
    best = max(results, key=lambda x: len(x[0]))

    return best  # (text, mode, image)


# ── 6. Pick random test image ───────────────────────────────
source_dir = 'archive'

all_imgs = [
    os.path.join(r, f)
    for r, _, files in os.walk(source_dir)
    for f in files
    if f.lower().endswith(('.jpg', '.jpeg', '.png'))
       and not f.endswith('.xml')
]

test_img_path = random.choice(all_imgs)
print(f"\nTest image: {test_img_path}")

# ── 7. Detection + OCR ─────────────────────────────────────
img_bgr = cv2.imread(test_img_path)

if img_bgr is None:
    print("Image load failed")
else:
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]

    # Vehicle detection (visual only)
    general_results = general_model(
        img_rgb, classes=[0, 2, 3, 5, 7], conf=0.5, verbose=False)
    annotated_img = general_results[0].plot()

    # Plate detection
    plate_results = plate_model(img_rgb, conf=0.4, verbose=False)
    boxes = plate_results[0].boxes

    plate_crops = []

    if len(boxes) == 0:
        print("No plates detected")
    else:
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])

            # Padding
            pad = 5
            y1p = max(0, y1 - pad)
            y2p = min(h, y2 + pad)
            x1p = max(0, x1 - pad)
            x2p = min(w, x2 + pad)

            crop = img_bgr[y1p:y2p, x1p:x2p]

            if crop.size == 0:
                continue

            text, mode, processed = run_ocr(crop)

            print(f"Plate (conf={conf:.2f}) [{mode}]: {text}")

            # Draw
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (255, 0, 0), 3)
            cv2.putText(
                annotated_img, text,
                (x1, max(0, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2
            )

            plate_crops.append((processed, text, mode))

    # ── 8. Show result ───────────────────────────────────────
    plt.figure(figsize=(12, 8))
    plt.imshow(annotated_img)
    plt.axis('off')
    plt.title("Detection + Enhanced OCR")
    plt.show()

    # Show processed plates
    if plate_crops:
        fig, axes = plt.subplots(1, len(plate_crops),
                                 figsize=(4 * len(plate_crops), 3))

        if len(plate_crops) == 1:
            axes = [axes]

        for ax, (img, text, mode) in zip(axes, plate_crops):
            ax.imshow(img, cmap='gray')
            ax.set_title(f"{text} ({mode})")
            ax.axis('off')

        plt.suptitle("Processed Plates for OCR")
        plt.show()