# =========================
# train.py
# =========================

import os
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# =========================
# CONFIGURATION
# =========================
DATASET_ROOT = r"C:\Users\Asus\Downloads\archive_2"
IMAGE_DIR = os.path.join(DATASET_ROOT, "cepha400")
TRAIN_CSV = os.path.join(DATASET_ROOT, "train_senior.csv")

NUM_LANDMARKS = 19
IMAGE_SIZE = 512
HEATMAP_SIZE = 128
SIGMA = 2.5

BATCH_SIZE = 4
EPOCHS = 150          # ⬅ increased
LR = 5e-5             # ⬅ reduced

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =========================
# HEATMAP FUNCTIONS
# =========================
def gaussian_heatmap(h, w, cx, cy, sigma):
    x = np.arange(0, w)
    y = np.arange(0, h)[:, None]
    return np.exp(-((x - cx)**2 + (y - cy)**2) / (2 * sigma**2))


def generate_heatmaps(landmarks, img_shape):
    h, w = img_shape
    heatmaps = np.zeros(
        (NUM_LANDMARKS, HEATMAP_SIZE, HEATMAP_SIZE),
        dtype=np.float32
    )

    for i, (x, y) in enumerate(landmarks):
        x = x * HEATMAP_SIZE / w
        y = y * HEATMAP_SIZE / h
        heatmaps[i] = gaussian_heatmap(
            HEATMAP_SIZE, HEATMAP_SIZE, x, y, SIGMA
        )

    return heatmaps


# =========================
# DATASET (WITH AUGMENTATION)
# =========================
class CephDataset(Dataset):
    def __init__(self, csv_path, image_dir):
        self.df = pd.read_csv(csv_path)
        self.image_dir = image_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img_path = os.path.join(self.image_dir, row["image_path"])
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(img_path)

        h, w = image.shape

        landmarks = np.array(
            [[row[f"{i}_x"], row[f"{i}_y"]] for i in range(1, NUM_LANDMARKS + 1)],
            dtype=np.float32
        )

        # -------- DATA AUGMENTATION --------
        if np.random.rand() < 0.5:
            image = np.fliplr(image)
            landmarks[:, 0] = w - landmarks[:, 0]

        image = image.astype(np.float32)
        image *= np.random.uniform(0.9, 1.1)
        image += np.random.uniform(-10, 10)

        # -------- RESIZE & NORMALIZE --------
        image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
        image = (image - image.mean()) / (image.std() + 1e-8)
        image = image[np.newaxis, :, :]

        heatmaps = generate_heatmaps(landmarks, (h, w))

        return (
            torch.tensor(image, dtype=torch.float32),
            torch.tensor(heatmaps, dtype=torch.float32)
        )


# =========================
# MODEL (128×128 OUTPUT)
# =========================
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
                nn.ReLU(inplace=True)
            )

        self.enc1 = block(1, 64)
        self.enc2 = block(64, 128)
        self.enc3 = block(128, 256)

        self.pool = nn.MaxPool2d(2)
        self.out = nn.Conv2d(256, out_channels, 1)

    def forward(self, x):
        x = self.enc1(x)
        x = self.pool(x)      # 512 → 256
        x = self.enc2(x)
        x = self.pool(x)      # 256 → 128
        x = self.enc3(x)
        return self.out(x)    # (B, 19, 128, 128)


# =========================
# TRAINING
# =========================
def main():
    dataset = CephDataset(TRAIN_CSV, IMAGE_DIR)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0   # Windows safe
    )

    model = UNet(NUM_LANDMARKS).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    print(f"Training on {DEVICE}")
    print(f"Samples: {len(dataset)}")

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0

        pbar = tqdm(
            loader,
            desc=f"Epoch {epoch+1}/{EPOCHS}",
            unit="batch"
        )

        for images, heatmaps in pbar:
            images = images.to(DEVICE)
            heatmaps = heatmaps.to(DEVICE)

            preds = model(images)
            loss = criterion(preds, heatmaps)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.5f}")

        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch+1} completed | Avg Loss: {avg_loss:.5f}")

    torch.save(model.state_dict(), "model.pth")
    print("✅ Model saved as model.pth")


# =========================
# ENTRY POINT
# =========================
if __name__ == "__main__":
    main()