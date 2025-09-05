import tensorflow as tf
import numpy as np
from PIL import Image

# Define class labels (adjust to your model)
class_names = ['Bud Root Dropping', 'Bud Rot', 'Gray Leaf Spot', 'Leaf Rot', 'Stem Bleeding', 'Unknown']

# Load TFLite model
interpreter = tf.lite.Interpreter(model_path="saved_model/model_float32.tflite")
interpreter.allocate_tensors()

# Get input and output details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Preprocess image (adjust if your model was trained differently)
def preprocess_image(image_path):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((224, 224))  # Resize to match model
    img = np.array(img, dtype=np.float32) / 255.0
    img = np.expand_dims(img, axis=0)  # Add batch dimension
    return img

# Run inference
def predict(image_path):
    img = preprocess_image(image_path)
    interpreter.set_tensor(input_details[0]['index'], img)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])[0]
    probs = tf.nn.softmax(output).numpy()
    pred_idx = np.argmax(probs)
    confidence = probs[pred_idx]
    return class_names[pred_idx], confidence

# Run
if __name__ == "__main__":
    label, confidence = predict("image.jpeg")  # Change path to your test image
    print(f"🩺 Predicted: {label} ({confidence:.2%} confidence)")
