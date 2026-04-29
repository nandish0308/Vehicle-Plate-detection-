import os
import glob
import re
import cv2
import pandas as pd
import xml.etree.ElementTree as ET

# Configuration
XML_DIR = 'archive'   # Path to original XML/Image dataset
OUT_DIR = 'ocr_dataset'
os.makedirs(OUT_DIR, exist_ok=True)

data = []
skipped_no_image = 0
skipped_bad_label = 0
skipped_bad_box = 0

xml_files = glob.glob(os.path.join(XML_DIR, '**', '*.xml'), recursive=True)
print(f"Total XML files found: {len(xml_files)}")

def clean_label(text):
    """Normalize label to uppercase and keep only alphanumeric chars."""
    if not text: return ""
    text = text.strip().upper()
    return re.sub(r'[^A-Z0-9]', '', text)

print("Starting OCR Dataset Extraction...")
for xml_path in xml_files:
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except ET.ParseError:
        print(f"Failed to parse XML: {xml_path}")
        continue

    # Construct image path (try several common extensions)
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

    # Process all objects in XML
    for obj in root.findall('.//object'):
        name_tag = obj.find('.//name')
        if name_tag is None or not name_tag.text:
            continue

        raw_label  = name_tag.text
        plate_text = clean_label(raw_label)

        # Basic filtration for realistic plate lengths
        if not (4 <= len(plate_text) <= 12):
            skipped_bad_label += 1
            continue

        # Get bounding box coordinates
        xmlbox = obj.find('.//bndbox')
        if xmlbox is None:
            continue
            
        try:
            x1 = max(0,     int(float(xmlbox.find('xmin').text)))
            y1 = max(0,     int(float(xmlbox.find('ymin').text)))
            x2 = min(w_img, int(float(xmlbox.find('xmax').text)))
            y2 = min(h_img, int(float(xmlbox.find('ymax').text)))
        except (TypeError, ValueError, AttributeError):
            skipped_bad_box += 1
            continue

        if x2 <= x1 or y2 <= y1:
            skipped_bad_box += 1
            continue

        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            skipped_bad_box += 1
            continue

        # Save the crop
        crop_name = f"plate_{len(data)}.jpg"
        cv2.imwrite(os.path.join(OUT_DIR, crop_name), crop)
        data.append({'filename': crop_name, 'label': plate_text})

# Save manifest to CSV
df = pd.DataFrame(data)
df.to_csv(os.path.join(OUT_DIR, 'labels.csv'), index=False)

print(f"\n✅ Extraction Summary:")
print(f"   Successfully Created: {len(df)} plate crops")
print(f"   Skipped (No Image)  : {skipped_no_image}")
print(f"   Skipped (Bad Label) : {skipped_bad_label}")
print(f"   Skipped (Bad Box)   : {skipped_bad_box}")
print(f"\nSaved labels manifest to {os.path.join(OUT_DIR, 'labels.csv')}")
