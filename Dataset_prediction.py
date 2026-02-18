# =====================================================
# prediction_sdr2_fixed.py
# Visualize only landmarks contributing to SDR @ 2 mm
# =====================================================

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt

# ================= CONFIG =================
MODEL_PATH = "model_A_plus_ISBI.pth"

IMAGE_DIR = r"C:\Users\Asus\OneDrive\Desktop\Cephalometric\archive_2\cepha400\cepha400"
GT_CSV = r"C:\Users\Asus\OneDrive\Desktop\Cephalometric\archive_2\test1_senior.csv"

IMAGE_NAME = "280.jpg"   # image to visualize
PIXEL_MM = 0.1           # pixel spacing (mm)

NUM_LANDMARKS = 19
IMAGE_SIZE = 512
HEATMAP_SIZE = 128
SDR_THRESHOLD = 2.0      # mm

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ================= MODEL =================
class UNet(nn.Module):
    def __init__(self, out_channels):
        super().__init__()

        def block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, 3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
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

# ================= UTILS =================
def heatmaps_to_landmarks(heatmaps, img_shape):
    h, w = img_shape
    landmarks = []

    for hm in heatmaps:
        y, x = np.unravel_index(np.argmax(hm), hm.shape)
        x = float(x * w / HEATMAP_SIZE)
        y = float(y * h / HEATMAP_SIZE)
        landmarks.append([x, y])

    return np.array(landmarks, dtype=np.float32)


def load_ground_truth(csv_path, image_name):
    """
    Robust GT loader:
    - Works if CSV stores full paths or filenames
    - Avoids IndexError
    """
    df = pd.read_csv(csv_path)

    target = os.path.basename(image_name).strip()

    # Extract filename from CSV paths
    df["_fname_"] = df["image_path"].apply(
        lambda x: os.path.basename(str(x)).strip()
    )

    match = df[df["_fname_"] == target]

    if len(match) == 0:
        raise ValueError(
            f"No ground-truth found for image '{target}' in CSV.\n"
            f"Check image_path column."
        )

    row = match.iloc[0]

    gt = np.array(
        [[row[f"{i}_x"], row[f"{i}_y"]] for i in range(1, NUM_LANDMARKS + 1)],
        dtype=np.float32,
    )
    return gt

# ================= MAIN =================
def main():
    # ----- Load model -----
    model = UNet(NUM_LANDMARKS).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    # ----- Load image -----
    img_path = os.path.join(IMAGE_DIR, IMAGE_NAME)
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(img_path)

    h, w = img.shape

    img_resized = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    img_resized = (img_resized - img_resized.mean()) / (img_resized.std() + 1e-8)
    img_tensor = torch.tensor(img_resized, dtype=torch.float32)[None, None].to(DEVICE)

    # ----- Predict -----
    with torch.no_grad():
        heatmaps = model(img_tensor)[0].cpu().numpy()

    pred = heatmaps_to_landmarks(heatmaps, (h, w))
    gt = load_ground_truth(GT_CSV, IMAGE_NAME)

    # ----- Compute errors -----
    errors_px = np.linalg.norm(pred - gt, axis=1)
    errors_mm = errors_px * PIXEL_MM

    good_idx = np.where(errors_mm <= SDR_THRESHOLD)[0]
    bad_idx = np.where(errors_mm > SDR_THRESHOLD)[0]

    # ----- Print summary -----
    print(f"\nImage: {IMAGE_NAME}")
    print(f"SDR @ {SDR_THRESHOLD} mm: {len(good_idx)}/{NUM_LANDMARKS}\n")

    for i in range(NUM_LANDMARKS):
        status = "✔ SDR@2mm" if i in good_idx else "✘"
        print(f"Landmark {i+1:02d}: {errors_mm[i]:.2f} mm {status}")

    # ----- Visualization -----
    plt.figure(figsize=(6, 8))
    plt.imshow(img, cmap="gray")

    # Good landmarks
    plt.scatter(
        pred[good_idx, 0],
        pred[good_idx, 1],
        c="lime",
        s=30,
        label="≤ 2 mm (SDR@2)"
    )

    # Bad landmarks
    plt.scatter(
        pred[bad_idx, 0],
        pred[bad_idx, 1],
        c="red",
        s=30,
        label="> 2 mm"
    )

    # Label indices
    for i, (x, y) in enumerate(pred):
        plt.text(x + 2, y + 2, str(i + 1), color="yellow", fontsize=8)

    plt.title("Landmarks contributing to SDR @ 2 mm")
    plt.axis("off")
    plt.legend()
    plt.show()

# ================= ENTRY =================
if __name__ == "__main__":
    main()