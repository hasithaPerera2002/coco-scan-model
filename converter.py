import torch
import torchvision.models as models

# Load your trained model
model = models.resnet50(pretrained=False)
model.fc = torch.nn.Linear(model.fc.in_features, 6)  # Update output for your number of classes

# Load weights (.pt or .pth)
model.load_state_dict(torch.load("resnet_leaf_classifier.pth", map_location="cpu"))
model.eval()

# Dummy input for tracing
dummy_input = torch.randn(1, 3, 224, 224)
onnx_path = "model.onnx"


# Export to ONNX
torch.onnx.export(
    model, 
    dummy_input, 
    "model.onnx",                # output file name
    input_names=["input"], 
    output_names=["output"], 
    dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    opset_version=11             # Good default for compatibility
)

print("✅ Exported to model.onnx")
