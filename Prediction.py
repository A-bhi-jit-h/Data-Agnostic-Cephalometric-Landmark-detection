# =========================
# predict.py
# =========================

import cv2
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# ---------- CONFIG ----------
NUM_LANDMARKS = 19
IMAGE_SIZE = 512
HEATMAP_SIZE = 128

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------- MODEL ----------
class UNet(nn.Module):
    def __init__(self, out_channels):
        super().__init__()

        def block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(),
                nn.Conv2d(out_c, out_c, 3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU()
            )

        self.enc1 = block(1, 64)
        self.enc2 = block(64, 128)
        self.enc3 = block(128, 256)

        self.pool = nn.MaxPool2d(2)
        self.out = nn.Conv2d(256, out_channels, 1)

    def forward(self, x):
        x = self.enc1(x)
        x = self.pool(x)
        x = self.enc2(x)
        x = self.pool(x)
        x = self.enc3(x)
        return self.out(x)


# ---------- GENERALIZED PREPROCESSING ----------
def preprocess_xray_generalized(img):
    """
    Makes an unseen X-ray similar to training distribution
    """

    # 1. Convert to uint8 if needed
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # 2. Contrast Limited Adaptive Histogram Equalization (CLAHE)
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )
    img = clahe.apply(img)

    # 3. Remove extreme intensity outliers
    p1, p99 = np.percentile(img, (1, 99))
    img = np.clip(img, p1, p99)

    # 4. Resize to model input
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

    # 5. Standardization (same as training)
    img = img.astype(np.float32)
    img = (img - img.mean()) / (img.std() + 1e-8)

    return img


# ---------- UTILS ----------
def heatmaps_to_landmarks(heatmaps, img_shape):
    h, w = img_shape
    landmarks = []

    for hm in heatmaps:
        y, x = np.unravel_index(np.argmax(hm), hm.shape)
        x = x * w / HEATMAP_SIZE
        y = y * h / HEATMAP_SIZE
        landmarks.append([x, y])

    return np.array(landmarks)


def predict_xray(image_path, model, show_preprocessed=False):
    # Load original image
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(image_path)

    h, w = img.shape

    # 🔹 Generalized preprocessing
    img_pre = preprocess_xray_generalized(img)
    
    if show_preprocessed:
        plt.figure(figsize=(4, 4))
        plt.imshow(img_pre, cmap="gray")
        plt.title("Preprocessed Image (Model Input)")
        plt.axis("off")
        #plt.show()

    tensor = torch.tensor(img_pre).unsqueeze(0).unsqueeze(0).to(DEVICE)

    model.eval()
    with torch.no_grad():
        heatmaps = model(tensor)[0].cpu().numpy()

    landmarks = heatmaps_to_landmarks(heatmaps, (h, w))
    return img, landmarks


def show_prediction(image, landmarks):
    plt.figure(figsize=(6, 8))
    plt.imshow(image, cmap="gray")
    plt.scatter(landmarks[:, 0], landmarks[:, 1], c="red", s=15)

    for i, (x, y) in enumerate(landmarks):
        plt.text(x + 3, y + 3, str(i + 1), color="yellow", fontsize=8)

    plt.axis("off")
    plt.title("Predicted Cephalometric Landmarks")
    plt.show()


# ---------- RUN ----------
if __name__ == "__main__":
    model = UNet(NUM_LANDMARKS).to(DEVICE)
    model.load_state_dict(torch.load("model_A_plus_ISBI.pth", map_location=DEVICE))

    image_path = r"C:\Users\Asus\Downloads\archive (4)\Cephalometric Profile Dataset\Plane\238.jpg"

    image, landmarks = predict_xray(
        image_path,
        model,
        show_preprocessed=True   # 👈 set False if not needed
    )

    show_prediction(image, landmarks)

    print("Predicted landmarks (pixel coordinates):")
    print(landmarks)