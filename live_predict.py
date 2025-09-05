import torch
from torchvision import models, transforms
from PIL import Image

# Define class labels (in same order used during training)
class_names = ['Bud Root Dropping', 'Bud Rot', 'Gray Leaf Spot', 'Leaf Rot', 'Stem Bleeding', 'Unknown']

# Load trained model
model = models.resnet50(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, len(class_names))
model.load_state_dict(torch.load("models/resnet_leaf_classifier.pth", map_location="cpu"))
model.eval()

# Image pre-processing (must match training)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

def predict(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0)  # Add batch dimension
    with torch.no_grad():
        output = model(image)
        probs = torch.softmax(output, dim=1)[0]
        pred_idx = torch.argmax(probs).item()
        label = class_names[pred_idx]
        confidence = probs[pred_idx].item()
    return label, confidence

# Run prediction on your image
if __name__ == "__main__":
    label, confidence = predict("image.jpeg")  # Change to your image path
    print(f"🩺 Predicted: {label} ({confidence:.2%} confidence)")