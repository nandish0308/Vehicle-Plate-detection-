import os
import cv2
import random
import torch
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
# (moviepy removed, using cv2 for better performance)
import torch.nn.functional as F
from torchvision import transforms

# Modular imports
from ocr_model import CRNN
from ocr_utils import num_classes, decode_ctc
from ocr_dataset_lib import val_transform
from enhancer_model import PlateEnhancer
from ultralytics import YOLO

# ============================================================
# 1. Config & Page Setup
# ============================================================
st.set_page_config(page_title="Indian ANPR — Web UI", layout="wide")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Cache model loading to avoid reloading on every streamlit refresh
@st.cache_resource
def load_models():
    # Enhancer
    enhancer = PlateEnhancer(channels=32, n_blocks=6).to(device)
    if os.path.exists('plate_enhancer.pth'):
        enhancer.load_state_dict(torch.load('plate_enhancer.pth', map_location=device))
    enhancer.eval()

    # OCR
    ocr_model = CRNN(num_classes).to(device)
    if os.path.exists('best_crnn.pth'):
        ocr_model.load_state_dict(torch.load('best_crnn.pth', map_location=device))
    elif os.path.exists('custom_plate_crnn.pth'):
        ocr_model.load_state_dict(torch.load('custom_plate_crnn.pth', map_location=device))
    ocr_model.eval()

    # YOLO
    plate_model   = YOLO("yolo_plate_detector.pt")
    general_model = YOLO("yolov8n.pt")

    return enhancer, ocr_model, plate_model, general_model

enhancer, ocr_model, plate_model, general_model = load_models()

# ============================================================
# 2. Processing Helpers
# ============================================================
def cv2_enhance(gray):
    blur     = cv2.GaussianBlur(gray, (0, 0), 3)
    sharp    = cv2.addWeighted(gray, 1.8, blur, -0.8, 0)
    clahe    = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    enhanced = clahe.apply(sharp)
    return cv2.fastNlMeansDenoising(enhanced, h=10)

def enhance_plate(crop_bgr, use_nn=True):
    crop_resized = cv2.resize(crop_bgr, (128, 32))
    gray         = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2GRAY)
    gray_cv      = cv2_enhance(gray)

    if use_nn:
        with torch.no_grad():
            t = transforms.ToTensor()(Image.fromarray(gray_cv))
            t = t.unsqueeze(0).to(device)
            restored      = enhancer(t)
            restored_down = F.interpolate(restored, size=(32,128), mode='bilinear', align_corners=False)
        gray_out = (restored_down.squeeze().cpu().numpy() * 255).astype(np.uint8)
    else:
        gray_out = gray_cv

    tensor = val_transform(Image.fromarray(gray_out)).unsqueeze(0).to(device)
    return gray_out, tensor

def run_ocr(tensor):
    with torch.no_grad():
        logits = ocr_model(tensor)
    preds = logits.argmax(2).squeeze(1)
    return decode_ctc(preds)

def process_image(img_bgr, conf=0.4, use_nn=True):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]

    # Vehicle detection
    general_res = general_model(img_rgb, classes=[0,2,3,5,7], conf=0.4, verbose=False)
    plate_res   = plate_model(img_rgb, conf=conf, verbose=False)
    annotated   = general_res[0].plot().copy()

    plates = []
    for box in plate_res[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf_score      = float(box.conf[0])
        pad  = 4
        crop = img_bgr[max(0,y1-pad):min(h,y2+pad), max(0,x1-pad):min(w,x2+pad)]
        if crop.size == 0: continue

        enh_gray, enh_tensor = enhance_plate(crop, use_nn=use_nn)
        plate_text           = run_ocr(enh_tensor)

        plates.append({'text': plate_text, 'conf': conf_score, 'crop': crop, 'enh_gray': enh_gray})

        cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 165, 0), 3)
        cv2.putText(annotated, f"{plate_text}", (x1, max(0, y1 - 10)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    return annotated, plates

def display_image_results(annotated, plates):
    """Shared display logic for images (uploads or random samples)"""
    col1, col2 = st.columns([2, 1])
    with col1:
        st.image(annotated, caption="Detection Result", use_column_width=True)
    
    with col2:
        st.subheader("Detected Plates")
        if not plates:
            st.info("No plates detected.")
        else:
            for p in plates:
                st.write(f"**Plate: {p['text']}** (Conf: {p['conf']:.2f})")
                sub_col1, sub_col2 = st.columns(2)
                sub_col1.image(p['crop'], caption="Raw Crop", use_column_width=True)
                sub_col2.image(p['enh_gray'], caption="Enhanced", use_column_width=True)
            
            df = pd.DataFrame([{'Plate Number': p['text'], 'Confidence': f"{p['conf']:.2f}"} for p in plates])
            st.table(df)

# ============================================================
# 3. Streamlit UI
# ============================================================
st.title("🚗 Indian ANPR — Enhanced Web Interface")
st.markdown("Automated License Plate Recognition with Neural Enhancement.")

# Sidebar Settings
st.sidebar.header("Settings")
conf_thresh = st.sidebar.slider("Detection Confidence", 0.1, 1.0, 0.4)
use_nn_enhancer = st.sidebar.checkbox("Neural Plate Enhancement", value=True)
process_video_step = st.sidebar.slider("Video Processing (Skip Frames)", 1, 10, 3)

upload_file = st.file_uploader("Upload Image or Video", type=['jpg', 'jpeg', 'png', 'mp4', 'avi', 'mov'])

if upload_file is not None:
    file_type = upload_file.type.split('/')[0]
    
    if file_type == 'image':
        image = Image.open(upload_file).convert('RGB')
        img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        with st.spinner("Analyzing image..."):
            annotated, plates = process_image(img_bgr, conf=conf_thresh, use_nn=use_nn_enhancer)
        
        display_image_results(annotated, plates)

    elif file_type == 'video':
        # Save uploaded video to temp file
        tfile = "temp_video.mp4"
        with open(tfile, "wb") as f:
            f.write(upload_file.read())
        
        cap = cv2.VideoCapture(tfile)
        
        st.subheader("Video Processing")
        st_frame = st.empty()
        
        # New: Sections for live results
        st.subheader("Live Detection Gallery (Recent)")
        gallery_cols = st.columns(4)
        
        st_table = st.empty()
        
        detected_plates = {} # Store unique plates {text: count}
        recent_detections = [] # Store last 4 unique detection results [(text, crop, enh_gray)]
        
        processed_frames = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            
            if processed_frames % process_video_step == 0:
                annotated, plates = process_image(frame, conf=conf_thresh, use_nn=use_nn_enhancer)
                st_frame.image(annotated, channels="BGR", use_column_width=True)
                
                for p in plates:
                    text = p['text']
                    if len(text) >= 4:
                        detected_plates[text] = detected_plates.get(text, 0) + 1
                        
                        # Add to recent gallery if not already there in last bunch
                        if not recent_detections or recent_detections[0][0] != text:
                            recent_detections.insert(0, (text, p['crop'], p['enh_gray']))
                            recent_detections = recent_detections[:4] # Keep last 4
                
                # Update gallery visuals
                for i, col in enumerate(gallery_cols):
                    if i < len(recent_detections):
                        txt, crop, enh = recent_detections[i]
                        with col:
                            st.image(enh, caption=f"OCR: {txt}", use_column_width=True)
                            st.image(crop, use_column_width=True)
                
                # Update results table lives
                if detected_plates:
                    top_plates = sorted(detected_plates.items(), key=lambda x: x[1], reverse=True)
                    df_video = pd.DataFrame([{'Plate': k, 'Detections': v} for k, v in top_plates])
                    st_table.table(df_video.head(10))
            
            processed_frames += 1
            
        cap.release()
        st.success("Video processing complete!")

else:
    st.info("Please upload an image or video file to start.")
    
    # Optional: Gallery of random samples
    if st.button("Try Random Sample from Archive"):
        SOURCE = 'archive'
        if os.path.exists(SOURCE):
            all_imgs = [os.path.join(r, f) for r, _, files in os.walk(SOURCE) for f in files if f.lower().endswith(('.jpg','.jpeg','.png'))]
            if all_imgs:
                sample = random.choice(all_imgs)
                image = Image.open(sample).convert('RGB')
                img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
                with st.spinner("Analyzing sample..."):
                    annotated, plates = process_image(img_bgr, conf=conf_thresh, use_nn=use_nn_enhancer)
                display_image_results(annotated, plates)
            else:
                st.warning("No images found in archive/")
        else:
            st.warning("Archive folder not found.")