# 🚗 Vehicle Plate Detection & OCR System

An advanced Automatic Number Plate Recognition (ANPR) system utilizing **YOLOv8** for vehicle/plate detection and **EasyOCR/CRNN** for character recognition. Includes tools for plate enhancement and data synthetic generation.

---

## 🚀 Key Features

- 🎯 **Plate Detection**: High-accuracy detection using YOLOv8 (yolov8n.pt).
- 🔠 **Advanced OCR**: Multi-model support including EasyOCR and custom CRNN models.
- ✨ **Plate Enhancement**: Integrated image super-resolution/enhancement for blurry plates.
- 🛠️ **Training Pipeline**: Scripts for training YOLO detectors and OCR models from scratch.
- 🖼️ **Interface**: Multiple interface modes (Hybrid, Final, Enhance) for different use cases.

---

## 📂 Project Structure

- `interface.py`: Main entry point for the ANPR system.
- `train_plate_detector.py`: Training script for YOLOv8 plate detection.
- `ocr_model.py`: Architecture definitions for character recognition.
- `plate_enhancer.pth`: Pre-trained weights for image enhancement.
- `yolo_dataset/`: Training data for the object detection model.
- `ocr_dataset/`: Data for character recognition training.

---

## ⚙️ Installation

### 1. Requirements
Ensure you have Python 3.8+ installed.
```bash
pip install -r requirements.txt
```

### 2. Run the Interface
```bash
python interface.py
```

---

## 🧠 Model Details
- **Detection**: YOLOv8 Nano
- **OCR**: EasyOCR + Custom CRNN
- **Enhancement**: Custom PyTorch CNN
