import os
import glob
import random
import shutil
import xml.etree.ElementTree as ET

def create_directory_structure(base_dir):
    folders = [
        'images/train',
        'images/val',
        'labels/train',
        'labels/val'
    ]
    for folder in folders:
        os.makedirs(os.path.join(base_dir, folder), exist_ok=True)

def parse_xml_to_yolo(xml_file):
    try:
        tree = ET.parse(xml_file)
        root = tree.getroot()
        
        size = root.find('size')
        if size is None: return None
            
        w_image = float(size.find('width').text)
        h_image = float(size.find('height').text)
        
        annotations = []
        for obj in root.findall('object'):
            xmlbox = obj.find('bndbox')
            if xmlbox is None: continue
                
            xmin = float(xmlbox.find('xmin').text)
            xmax = float(xmlbox.find('xmax').text)
            ymin = float(xmlbox.find('ymin').text)
            ymax = float(xmlbox.find('ymax').text)
            
            x_center = (xmin + xmax) / 2.0
            y_center = (ymin + ymax) / 2.0
            w = xmax - xmin
            h = ymax - ymin
            
            x_center /= w_image
            y_center /= h_image
            w /= w_image
            h /= h_image
            
            annotations.append(f"0 {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}")
            
        return annotations
    except Exception as e:
        print(f"Error parsing {xml_file}: {e}")
        return None

def main():
    # Read-only input dataset directory
    source_dir = 'archive'
    
    # Writable working directory
    yolo_dir = 'yolo_dataset'
    split_ratio = 0.8  

    print(f"Creating YOLO directory structure in '{yolo_dir}'...")
    create_directory_structure(yolo_dir)

    # Note: We now look for .xml files instead of .txt
    xml_files = glob.glob(os.path.join(source_dir, '**', '*.xml'), recursive=True)
    
    dataset_pairs = []
    valid_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
    
    for xml_path in xml_files:
        base_path = os.path.splitext(xml_path)[0]
        # Find corresponding image
        img_path = None
        for ext in valid_extensions:
            if os.path.exists(base_path + ext):
                img_path = base_path + ext
                break
        
        if img_path:
            dataset_pairs.append((img_path, xml_path))

    print(f"Found {len(dataset_pairs)} valid image-xml pairs.")
    if len(dataset_pairs) == 0:
        print("Please double check your source directory path!")
        return
    
    # Shuffle and split
    random.seed(42)  # For reproducibility
    random.shuffle(dataset_pairs)
    
    split_idx = int(len(dataset_pairs) * split_ratio)
    train_pairs = dataset_pairs[:split_idx]
    val_pairs = dataset_pairs[split_idx:]
    
    print(f"Splitting into {len(train_pairs)} training and {len(val_pairs)} validation samples.")

    def process_pairs(pairs, split_name):
        success_count = 0
        for img_path, xml_path in pairs:
            # Parse XML directly to memory
            annotations = parse_xml_to_yolo(xml_path)
            if annotations is None: continue
                
            img_filename = os.path.basename(img_path)
            
            # Avoid Kaggle duplicate names issues when dumping everything into single train folder
            prefix = os.path.basename(os.path.dirname(img_path)) + "_"
            safe_img_filename = prefix + img_filename
            txt_filename = os.path.splitext(safe_img_filename)[0] + '.txt'
            
            # 1. Copy image file to writable Kaggle directory
            shutil.copy2(img_path, os.path.join(yolo_dir, 'images', split_name, safe_img_filename))
            
            # 2. CREATE text file fresh inside writable Kaggle directory
            with open(os.path.join(yolo_dir, 'labels', split_name, txt_filename), 'w') as f:
                f.write('\n'.join(annotations))
                
            success_count += 1
        return success_count

    print("Processing training files...")
    success_train = process_pairs(train_pairs, 'train')
    
    print("Processing validation files...")
    success_val = process_pairs(val_pairs, 'val')
    
    print(f"Successfully processed {success_train} train and {success_val} val images.")
    
    # Create dataset.yaml
    yaml_content = f"""path: {yolo_dir} # dataset root dir
train: images/train
val: images/val

names:
  0: license_plate
"""
    yaml_path = os.path.join(yolo_dir, 'dataset.yaml')
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
        
    print(f"\nSuccess! '{yaml_path}' created for YOLO training. Training paths are completely setup.")

if __name__ == '__main__':
    main()
