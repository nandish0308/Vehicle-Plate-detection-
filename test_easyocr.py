import os
import random
import torch
from PIL import Image
from torchvision import transforms

# Modular imports
from ocr_model import CRNN
from ocr_utils import num_classes, decode_ctc
from ocr_dataset_lib import val_transform

# --- 1. SET UP HARDWARE ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Hardware: {device}")

# --- 2. LOAD THE INTELLIGENCE ---
custom_ocr = CRNN(num_classes).to(device)
if os.path.exists('best_crnn.pth'):
    custom_ocr.load_state_dict(torch.load('best_crnn.pth', map_location=device))
    print("✅ CRNN Brains loaded (best_crnn.pth)")
elif os.path.exists('custom_plate_crnn.pth'):
    custom_ocr.load_state_dict(torch.load('custom_plate_crnn.pth', map_location=device))
    print("✅ CRNN Brains loaded (custom_plate_crnn.pth)")
else:
    print("⚠ No trained weights found!")

custom_ocr.eval()

# --- 3. TEST ON A REAL LICENSE PLATE CROP ---
val_dir = 'ocr_dataset/'
if not os.path.exists(val_dir):
    print(f"Missing {val_dir}. Run 'python crop_plate.py' first!")
else:
    # Pick a random image from our extracted dataset
    test_list = [f for f in os.listdir(val_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if not test_list:
        print("No images found in ocr_dataset/")
    else:
        test_img_path = os.path.join(val_dir, random.choice(test_list))

        # Prepare the image 
        img_pil = Image.open(test_img_path).convert('L')
        # We must use exactly the same transform the model was trained/validated on
        img_tensor = val_transform(img_pil).unsqueeze(0).to(device)

        print(f"Scanning Plate -> {test_img_path}...\n")

        with torch.no_grad():
            raw_outputs = custom_ocr(img_tensor)
            # Use shared decoding logic
            predicted_text = decode_ctc(raw_outputs.argmax(dim=2).squeeze(1))
            
            print(f"🎯 Output from Custom CRNN: {predicted_text}")
