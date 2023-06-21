from ultralytics import YOLO

# Load a model
model = YOLO("yolov8n.yaml")  # build a new model from scratch

# Use the model
results = model.train(data="config.yaml", epochs=50)  # train the model
#model = YOLO('yolo.pt') 
inputs = ["test/P0017.png", "test/P0024.png", "test/P0035.png", "test/P0037.png", "test/P0040.png", "test/P0043.png"]  # list of numpy arrays
results = model.predict(inputs, save=True, conf=0.05)  # generator of Results objects

for result in results:
    boxes = result.boxes  # Boxes object for bbox outputs
    masks = result.masks  # Masks object for segmentation masks outputs
    probs = result.probs  # Class probabilities for classification outputs

