
import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms

st.set_page_config(
    page_title="Retinal Disease Detection",
    page_icon="👁️",
    layout="wide"
)

class_names = ["CNV", "DME", "DRUSEN", "NORMAL"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CustomCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 28 * 28, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 4)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


@st.cache_resource
def load_model():
    model = CustomCNN().to(device)

    checkpoint = torch.load(
        "custom_cnn_l2.pth",
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint)
    model.eval()

    return model


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


def generate_gradcam(model, image_tensor, target_class):
    activations = []
    gradients = []

    def forward_hook(module, inputs, output):
        activations.append(output)

        output.register_hook(
            lambda grad: gradients.append(grad)
        )

    hook = model.features[6].register_forward_hook(forward_hook)

    model.zero_grad()

    output = model(image_tensor)
    output[0, target_class].backward()

    activation = activations[0].detach()
    gradient = gradients[0].detach()

    weights = gradient.mean(dim=(2, 3), keepdim=True)

    cam = torch.sum(weights * activation, dim=1)
    cam = torch.relu(cam)

    cam = cam.squeeze().cpu().numpy()
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)

    hook.remove()

    return cam


st.title("Retinal Disease Detection Using Deep Learning")
st.write("AI-based classification of Optical Coherence Tomography (OCT) images.")

st.info(
    "Upload an OCT image to obtain a model prediction "
    "and Grad-CAM visualization."
)

uploaded_file = st.file_uploader(
    "Upload OCT Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("L")

    model = load_model()

    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

    predicted_class = probabilities.argmax().item()
    confidence = probabilities[predicted_class].item() * 100

    st.subheader("Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Uploaded OCT Image", use_container_width=True)

    with col2:
        st.success(f"Predicted Class: {class_names[predicted_class]}")
        st.metric("Prediction Confidence", f"{confidence:.2f}%")

        st.write("Class Probabilities")

        for name, probability in zip(class_names, probabilities.tolist()):
            st.write(f"{name}: {probability * 100:.2f}%")

    st.subheader("Grad-CAM Visualization")

    with torch.enable_grad():
        heatmap = generate_gradcam(
            model,
            image_tensor,
            predicted_class
        )

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.imshow(image.resize((224, 224)), cmap="gray")
    ax.imshow(heatmap, cmap="jet", alpha=0.45)
    ax.axis("off")
    ax.set_title("Grad-CAM Heatmap")

    st.pyplot(fig)
    plt.close(fig)

st.warning(
    "Educational prototype only. This application is not intended "
    "for medical diagnosis or clinical decision-making."
)
