# ============================================================
# CELL 9 — End-to-end inference with trained model
# ============================================================
import torch
from ultralytics import YOLO
import cv2
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
import random, os, re

from ocr_model import CRNN
from ocr_utils import num_classes, decode_ctc
from ocr_dataset_lib import val_transform

# ── 2. Load models ───────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

print("Loading YOLOv8 general detector...")
general_model = YOLO("yolov8n.pt")

print("Loading custom plate detector (YOLO)...")
plate_model = YOLO("yolo_plate_detector.pt")

print("Loading trained CRNN OCR model...")
ocr_model = CRNN(num_classes).to(device)
ocr_model.load_state_dict(
    torch.load('best_crnn.pth', map_location=device)  # ← updated path
)
ocr_model.eval()
print("✅ All models loaded")

# (Transform is now imported from ocr_dataset_lib)

def preprocess_plate(crop_bgr):
    """Takes a BGR crop from cv2, returns a ready tensor."""
    # Resize first so equalizeHist works on the right scale
    crop = cv2.resize(crop_bgr, (128, 32))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    pil  = Image.fromarray(gray)
    return val_transform(pil).unsqueeze(0).to(device)

def run_ocr(crop_bgr):
    """Returns decoded plate string from a BGR crop."""
    tensor = preprocess_plate(crop_bgr)
    with torch.no_grad():
        logits = ocr_model(tensor)          # [T, 1, C]
    preds = logits.argmax(dim=2).squeeze(1) # [T]
    return decode_ctc(preds)

# ── 4. Pick a random test image ───────────────────────────────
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

# ── 5. Run detection + OCR ────────────────────────────────────
img_bgr = cv2.imread(test_img_path)
if img_bgr is None:
    print("Could not read image, re-run the cell.")
else:
    img_rgb  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_h, img_w = img_rgb.shape[:2]

    # General vehicle detection (for visual context only)
    general_results = general_model(
        img_rgb, classes=[0, 2, 3, 5, 7], conf=0.5, verbose=False)
    annotated_img = general_results[0].plot()

    # Plate detection
    plate_results = plate_model(img_rgb, conf=0.4, verbose=False)
    boxes = plate_results[0].boxes

    plate_crops = []

    if len(boxes) == 0:
        print("No plates detected — try re-running on another image.")
    else:
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf_score      = float(box.conf[0])

            # Crop with small padding
            pad    = 4
            cy1    = max(0,     y1 - pad)
            cy2    = min(img_h, y2 + pad)
            cx1    = max(0,     x1 - pad)
            cx2    = min(img_w, x2 + pad)
            crop   = img_bgr[cy1:cy2, cx1:cx2]   # keep BGR for cv2 ops

            if crop.size == 0:
                continue

            plate_text = run_ocr(crop)
            print(f"  Plate detected (conf={conf_score:.2f}): {plate_text}")

            # Draw on annotated image
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (255, 0, 0), 3)
            cv2.putText(
                annotated_img, plate_text,
                (x1, max(0, y1 - 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2
            )
            plate_crops.append((crop, plate_text))

    # ── 6. Display ────────────────────────────────────────────
    plt.figure(figsize=(12, 8))
    plt.imshow(annotated_img)
    plt.axis('off')
    plt.title("Detected vehicles + plate OCR", fontsize=14)
    plt.tight_layout()
    plt.show()

    # Show each cropped plate individually
    if plate_crops:
        fig, axes = plt.subplots(1, len(plate_crops),
                                 figsize=(4 * len(plate_crops), 2))
        if len(plate_crops) == 1:
            axes = [axes]
        for ax, (crop, text) in zip(axes, plate_crops):
            # Show grayscale equalised version (what CRNN saw)
            gray = cv2.equalizeHist(
                cv2.cvtColor(cv2.resize(crop, (128, 32)), cv2.COLOR_BGR2GRAY))
            ax.imshow(gray, cmap='gray')
            ax.set_title(f"OCR: {text}", fontsize=12, fontweight='bold')
            ax.axis('off')
        plt.suptitle("Plate crops fed to CRNN", fontsize=13)
        plt.tight_layout()
        plt.show()