from ultralytics import YOLO

# Load a pre-trained base model for faster convergence
model = YOLO("yolov8n.pt") 

# Train the model on your dataset (Uses Kaggle GPU automatically)
results = model.train(
    data="yolo_dataset/dataset.yaml",
    epochs=50,             # Number of training epochs (increase if underfitting)
    imgsz=640,             # Image size
    batch=16,              # Batch size
    device="cuda",              # 0 means use the Kaggle GPU
    project="anpr_project",
    name="plate_detector",
    save=True              # Saves the best model weights
)

print("Training complete! Best weights saved at: best.pt")