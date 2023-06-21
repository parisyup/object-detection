from ultralytics import YOLO


model = YOLO('yolov8n.pt')  # load a custom trained

# Export the model
results = model("test/P0043.png") 
