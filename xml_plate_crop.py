os.makedirs(OUT_DIR, exist_ok=True)
data = []

xml_files = glob.glob(os.path.join(XML_DIR, '**', '*.xml'), recursive=True)
print(f"Found {len(xml_files)} XML files")

for i, xml_path in enumerate(xml_files):
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except ET.ParseError:
        continue

    # Find matching image file
    base = os.path.splitext(xml_path)[0]
    img_path = None
    for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
        if os.path.exists(base + ext):
            img_path = base + ext
            break
    if not img_path:
        continue

    img = cv2.imread(img_path)
    if img is None:
        continue
    h_img, w_img = img.shape[:2]

    for obj in root.findall('object'):
        name_tag = obj.find('name')
        if name_tag is None:
            continue
        
        plate_text = re.sub(r'[^A-Z0-9]', '', name_tag.text.upper().strip())
        
        # Skip labels that are too short/long — likely annotation noise
        if not (4 <= len(plate_text) <= 12):
            continue

        xmlbox = obj.find('bndbox')
        if xmlbox is None:
            continue

        x1 = max(0, int(float(xmlbox.find('xmin').text)))
        y1 = max(0, int(float(xmlbox.find('ymin').text)))
        x2 = min(w_img, int(float(xmlbox.find('xmax').text)))
        y2 = min(h_img, int(float(xmlbox.find('ymax').text)))

        if x2 <= x1 or y2 <= y1:
            continue

        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        crop_name = f"plate_{i}_{len(data)}.jpg"
        cv2.imwrite(os.path.join(OUT_DIR, crop_name), crop)
        data.append({'filename': crop_name, 'label': plate_text})

df = pd.DataFrame(data)
df.to_csv(os.path.join(OUT_DIR, 'labels.csv'), index=False)
print(f"✅ Extracted {len(df)} plate crops")
print(df['label'].head(10).to_string())