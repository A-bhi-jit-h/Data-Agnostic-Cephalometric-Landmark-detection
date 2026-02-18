# =====================================================
# train_isbi_with_pretrained.py
# =====================================================

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ================= CONFIG =================
ISBI_ROOT = r"C:\Users\Asus\Downloads\CEPHMark-Net\datasets\ISBI Dataset"   # folder that contains Dataset/, Annotations/
IMAGE_DIR = os.path.join(ISBI_ROOT, "Dataset", "Training")
ANN_DIR = os.path.join(ISBI_ROOT, "Annotations", "Senior Orthodontist")

NUM_LANDMARKS = 19
IMAGE_SIZE = 512
HEATMAP_SIZE = 128
SIGMA = 2.5

BATCH_SIZE = 4
EPOCHS = 30
LR = 1e-5                    # LOW LR is critical

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PRETRAINED_MODEL = "model.pth"      # trained on Dataset A
OUTPUT_MODEL = "model_A_plus_ISBI.pth"


# ================= HEATMAP =================
def gaussian_heatmap(h, w, cx, cy, sigma):
    x = np.arange(0, w)
    y = np.arange(0, h)[:, None]
    return np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma ** 2))


def generate_heatmaps(landmarks, img_shape):
    h, w = img_shape
    heatmaps = np.zeros((NUM_LANDMARKS, HEATMAP_SIZE, HEATMAP_SIZE), dtype=np.float32)

    for i, (x, y) in enumerate(landmarks):
        x = x * HEATMAP_SIZE / w
        y = y * HEATMAP_SIZE / h
        heatmaps[i] = gaussian_heatmap(
            HEATMAP_SIZE, HEATMAP_SIZE, x, y, SIGMA
        )

    return heatmaps


# ================= DATASET =================
class ISBIDataset(Dataset):
    def __init__(self, image_dir, ann_dir):
        self.image_dir = image_dir
        self.ann_dir = ann_dir
        self.images = sorted(os.listdir(image_dir))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_id = os.path.splitext(img_name)[0]

        img_path = os.path.join(self.image_dir, img_name)
        ann_path = os.path.join(self.ann_dir, img_id + ".txt")

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(img_path)

        h, w = img.shape

        # Read only the first NUM_LANDMARKS lines from the annotation file
        with open(ann_path, 'r') as f:
            landmarks = []
            for i in range(NUM_LANDMARKS):
                line = f.readline().strip()
                x, y = map(float, line.split(','))
                landmarks.append([x, y])
        landmarks = np.array(landmarks, dtype=np.float32)

        # ---------- STRONG AUGMENTATION ----------
        if np.random.rand() < 0.5:
            img = np.fliplr(img)
            landmarks[:, 0] = w - landmarks[:, 0]

        angle = np.random.uniform(-10, 10)
        scale = np.random.uniform(0.9, 1.1)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
        img = cv2.warpAffine(img, M, (w, h))

        pts = np.hstack([landmarks, np.ones((NUM_LANDMARKS, 1))])
        landmarks = (M @ pts.T).T

        img = img.astype(np.float32)
        img *= np.random.uniform(0.9, 1.1)
        img += np.random.uniform(-10, 10)

        # ---------- RESIZE & NORMALIZE ----------
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
        img = (img - img.mean()) / (img.std() + 1e-8)
        img = img[np.newaxis, :, :]

        heatmaps = generate_heatmaps(landmarks, (h, w))

        return (
            torch.tensor(img, dtype=torch.float32),
            torch.tensor(heatmaps, dtype=torch.float32)
        )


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
                nn.ReLU(inplace=True)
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


# ================= TRAIN =================
def main():
    dataset = ISBIDataset(IMAGE_DIR, ANN_DIR)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    model = UNet(NUM_LANDMARKS).to(DEVICE)
    model.load_state_dict(torch.load(PRETRAINED_MODEL, map_location=DEVICE))
    print("Loaded pretrained model from Dataset A")

    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for imgs, heatmaps in pbar:
            imgs = imgs.to(DEVICE)
            heatmaps = heatmaps.to(DEVICE)

            preds = model(imgs)
            loss = criterion(preds, heatmaps)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.5f}")

        print(f"Epoch {epoch+1} Avg Loss: {total_loss / len(loader):.5f}")

    torch.save(model.state_dict(), OUTPUT_MODEL)
    print(f"✅ Saved generalized model: {OUTPUT_MODEL}")


if __name__ == "__main__":
    main()