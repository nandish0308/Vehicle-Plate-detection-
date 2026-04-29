from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt

# 1. Load the general YOLOv8 model (It knows 80 general objects including vehicles and people)
general_model = YOLO("yolov8n.pt") 

# 2. Load your custom License Plate Model that you just finished training!
plate_model = YOLO("best.pt")

# Example image to test
img_path = "yolo_dataset/images/val/DL_DL14.jpg"
img = cv2.imread(img_path)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # Matplotlib uses RGB

# A. Detect Vehicles and Humans using the general model
# COCO Class IDs: 0(person), 2(car), 3(motorcycle), 5(bus), 7(truck)
general_results = general_model(img_rgb, classes=[0, 2, 3, 5, 7], conf=0.5)

# B. Detect License Plates using your custom model
plate_results = plate_model(img_rgb, conf=0.5)

# Draw results on the image
annotated_img = general_results[0].plot()   # Draws vehicles + humans
annotated_img = plate_results[0].plot(img=annotated_img) # Draws plates on top

# Display the final output
plt.figure(figsize=(10, 10))
plt.imshow(annotated_img)
plt.axis('off')
plt.show()
