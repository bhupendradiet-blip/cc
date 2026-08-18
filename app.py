import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
import numpy as np

st.set_page_config(page_title="MNIST CNN Digit Classifier", page_icon="🔢")

class MNISTCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

@st.cache_resource
def load_model():
    model = MNISTCNN()
    checkpoint = torch.load("mnist_cnn_pytorch_final.pth",
                            map_location="cpu", weights_only=False)

    # Support common checkpoint formats.
    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get("state_dict") or checkpoint.get("model_state_dict")
        if state_dict is None:
            state_dict = checkpoint
    else:
        state_dict = checkpoint.state_dict()

    # Remove a possible DataParallel prefix.
    state_dict = {k.replace("module.", "", 1) if k.startswith("module.") else k: v
                  for k, v in state_dict.items()}

    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model

def preprocess(image):
    image = image.convert("L")
    image = image.resize((28, 28))
    arr = np.asarray(image, dtype=np.float32) / 255.0

    # MNIST normally has a dark background and bright digit.
    # If the uploaded image looks like black digit on white background,
    # invert it automatically.
    if arr.mean() > 0.5:
        arr = 1.0 - arr

    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    return tensor

st.title("🔢 MNIST CNN Digit Classifier")
st.write("Upload an image of a handwritten digit (0–9) to classify it.")

try:
    model = load_model()
except Exception as e:
    st.error("Could not load the model checkpoint.")
    st.exception(e)
    st.stop()

uploaded = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg", "bmp"])

if uploaded:
    image = Image.open(uploaded)
    st.image(image, caption="Uploaded image", width=250)

    x = preprocess(image)

    with torch.no_grad():
        logits = model(x)
        probabilities = torch.softmax(logits, dim=1)[0]
        prediction = int(torch.argmax(probabilities))

    st.subheader(f"Prediction: **{prediction}**")
    st.write(f"Confidence: **{probabilities[prediction].item() * 100:.2f}%**")

    probs = probabilities.numpy()
    st.bar_chart({"Probability": probs})
else:
    st.info("Upload a digit image to get a prediction.")
