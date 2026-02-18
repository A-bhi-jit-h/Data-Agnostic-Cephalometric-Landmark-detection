# =====================================================
# evaluation_option_A.py
# Option A: Evaluate 19-landmark model on Dataset A + ISBI
# =====================================================

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ================= CONFIG =================
MODEL_PATH = "model_A_plus_ISBI.pth"

# ---- Dataset A ----
DATASET_A_IMG_DIR = r"C:\Users\Asus\OneDrive\Desktop\Cephalometric\archive_2\cepha400\cepha400"
DATASET_A_CSV = r"C:\Users\Asus\OneDrive\Desktop\Cephalometric\archive_2\test1_senior.csv"
DATASET_A_PIXEL_MM = 0.1

# ---- ISBI Dataset ----
ISBI_IMG_DIR = r"C:\Users\Asus\OneDrive\Desktop\Cephalometric\datasets\ISBI Dataset\Dataset\Testing\Test1"
ISBI_ANN_DIR = r"C:\Users\Asus\OneDrive\Desktop\Cephalometric\datasets\ISBI Dataset\Annotations\Senior Orthodontist"
ISBI_PIXEL_MM = 0.1

NUM_LANDMARKS = 19
IMAGE_SIZE = 512
HEATMAP_SIZE = 128
BATCH_SIZE = 1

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


def compute_metrics(pred, gt, pixel_mm):
    errors_px = np.linalg.norm(pred - gt, axis=1)
    errors_mm = errors_px * pixel_mm

    return {
        "MRE_mm": errors_mm.mean(),
        "SDR_2.0": (errors_mm <= 2.0).mean() * 100,
        "SDR_2.5": (errors_mm <= 2.5).mean() * 100,
        "SDR_3.0": (errors_mm <= 3.0).mean() * 100,
        "SDR_4.0": (errors_mm <= 4.0).mean() * 100,
        "per_landmark_mm": errors_mm,
    }

# ================= ROBUST ISBI PARSER =================
def read_isbi_landmarks(ann_path, num_landmarks=19):
    landmarks = []

    with open(ann_path, "r") as f:
        for line in f:
            line = line.strip()

            if not line or line.startswith("#"):
                continue

            parts = line.replace(",", " ").split()
            if len(parts) < 2:
                continue

            try:
                x = float(parts[0])
                y = float(parts[1])
                landmarks.append([x, y])
            except ValueError:
                continue

            if len(landmarks) == num_landmarks:
                break

    if len(landmarks) != num_landmarks:
        raise ValueError(
            f"{ann_path}: expected {num_landmarks}, got {len(landmarks)}"
        )

    return np.array(landmarks, dtype=np.float32)

# ================= DATASET A =================
class DatasetA(Dataset):
    def __init__(self, csv_path, img_dir):
        self.df = pd.read_csv(csv_path)
        self.img_dir = img_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row["image_path"])

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        h, w = img.shape

        gt = np.array(
            [[row[f"{i}_x"], row[f"{i}_y"]] for i in range(1, NUM_LANDMARKS + 1)],
            dtype=np.float32,
        )

        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
        img = (img - img.mean()) / (img.std() + 1e-8)
        img = img[np.newaxis]

        return torch.tensor(img, dtype=torch.float32), gt, (h, w)

# ================= ISBI DATASET =================
class ISBIDataset(Dataset):
    def __init__(self, img_dir, ann_dir):
        self.img_dir = img_dir
        self.ann_dir = ann_dir
        self.images = sorted(os.listdir(img_dir))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        name = self.images[idx]
        img_id = os.path.splitext(name)[0]

        img = cv2.imread(os.path.join(self.img_dir, name), cv2.IMREAD_GRAYSCALE)
        h, w = img.shape

        ann_path = os.path.join(self.ann_dir, img_id + ".txt")
        gt = read_isbi_landmarks(ann_path, NUM_LANDMARKS)

        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
        img = (img - img.mean()) / (img.std() + 1e-8)
        img = img[np.newaxis]

        return torch.tensor(img, dtype=torch.float32), gt, (h, w)

# ================= EVALUATION =================
def evaluate(dataset, pixel_mm, name):
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    model = UNet(NUM_LANDMARKS).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    all_errors = []

    print(f"\n🔍 Evaluating on {name}")
    with torch.no_grad():
        for img, gt, shape in tqdm(loader):
            img = img.to(DEVICE)
            gt = gt.numpy()[0]
            h, w = shape

            heatmaps = model(img)[0].cpu().numpy()
            pred = heatmaps_to_landmarks(heatmaps, (h, w))

            metrics = compute_metrics(pred, gt, pixel_mm)
            all_errors.append(metrics["per_landmark_mm"])

    all_errors = np.vstack(all_errors)

    print(f"\n📊 Results — {name}")
    print(f"MRE (mm): {all_errors.mean():.2f}")
    print(f"SDR @2.0mm: {(all_errors <= 2.0).mean() * 100:.2f}%")
    print(f"SDR @2.5mm: {(all_errors <= 2.5).mean() * 100:.2f}%")
    print(f"SDR @3.0mm: {(all_errors <= 3.0).mean() * 100:.2f}%")
    print(f"SDR @4.0mm: {(all_errors <= 4.0).mean() * 100:.2f}%")

# ================= MAIN =================
if __name__ == "__main__":
    evaluate(DatasetA(DATASET_A_CSV, DATASET_A_IMG_DIR),
             DATASET_A_PIXEL_MM,
             "Dataset A")

    evaluate(ISBIDataset(ISBI_IMG_DIR, ISBI_ANN_DIR),
             ISBI_PIXEL_MM,
             "ISBI Dataset")