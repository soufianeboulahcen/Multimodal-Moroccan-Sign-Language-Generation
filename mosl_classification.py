"""
Moroccan Sign Language (MoSL) Classification
CNN-based video classification using PyTorch (CPU only)
"""

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vedios-dataset")
CATEGORIES   = ["Diverse", "Numbers", "Letters"]
FRAMES_PER_VIDEO = 10
IMG_SIZE         = 64
BATCH_SIZE       = 16
EPOCHS           = 30
LEARNING_RATE    = 1e-3
TEST_SIZE        = 0.2
RANDOM_SEED      = 42
OUTPUT_DIR       = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
MODEL_SAVE_PATH  = os.path.join(OUTPUT_DIR, "mosl_cnn_model.pth")

os.makedirs(OUTPUT_DIR, exist_ok=True)
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
DEVICE = torch.device("cpu")
print(f"Device: {DEVICE}")

# Map category labels to actual folder names
FOLDER_MAP = {
    "Diverse": "mosl_videos_dataset_Diverse",
    "Numbers": "mosl_videos_dataset_Numbers",
    "Letters": "mosl_videos_dataset_Letters",
}


# ─────────────────────────────────────────────
# 1. FRAME EXTRACTION
# ─────────────────────────────────────────────
def extract_frames(video_path, num_frames=FRAMES_PER_VIDEO, img_size=IMG_SIZE):
    """
    Returns ndarray (num_frames, img_size, img_size, 3) float32.
    Frames are sampled uniformly. Missing frames repeat the last valid one.
    """
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames == 0:
        cap.release()
        return None

    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    frames = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            frame = frames[-1] if frames else np.zeros((img_size, img_size, 3), dtype=np.uint8)
        else:
            frame = cv2.resize(frame, (img_size, img_size))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    cap.release()

    while len(frames) < num_frames:
        frames.append(frames[-1])

    return np.array(frames, dtype=np.float32)


# ─────────────────────────────────────────────
# 2. DATASET LOADING
# ─────────────────────────────────────────────
def load_dataset(dataset_path, categories):
    """
    Walks category folders, extracts frames from each video.
    Returns X (N, frames, H, W, C) and y (N,) integer labels.
    """
    X, y = [], []
    label_map = {cat: idx for idx, cat in enumerate(categories)}

    for category in categories:
        folder_name = FOLDER_MAP.get(category, category)
        folder = os.path.join(dataset_path, folder_name)
        if not os.path.exists(folder):
            print(f"[WARNING] Folder not found: {folder}")
            continue

        video_files = [
            f for f in os.listdir(folder)
            if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
        ]

        print(f"\nLoading '{category}' ({len(video_files)} videos)...")

        for video_file in tqdm(video_files, desc=category):
            video_path = os.path.join(folder, video_file)
            frames = extract_frames(video_path)
            if frames is None:
                continue
            X.append(frames)
            y.append(label_map[category])

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)


# ─────────────────────────────────────────────
# 3. PYTORCH DATASET
# ─────────────────────────────────────────────
class SignLanguageDataset(Dataset):
    """
    Input  X: (N, frames, H, W, C)
    Output  : tensor (frames*C, H, W) — channels-first for 2D CNN
    """

    def __init__(self, X, y):
        self.X = torch.tensor(X / 255.0, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        frames = self.X[idx]                              # (10, 64, 64, 3)
        frames = frames.permute(0, 3, 1, 2)               # (10, 3, 64, 64)
        frames = frames.reshape(-1, IMG_SIZE, IMG_SIZE)   # (30, 64, 64)
        return frames, self.y[idx]


# ─────────────────────────────────────────────
# 4. CNN ARCHITECTURE
# ─────────────────────────────────────────────
class MoSLCNN(nn.Module):
    """
    3-block 2D CNN for MoSL category classification.
    Input: (batch, frames*3, 64, 64) = (batch, 30, 64, 64)
    """

    def __init__(self, num_classes, in_channels=FRAMES_PER_VIDEO * 3):
        super(MoSLCNN, self).__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        return self.classifier(x)


# ─────────────────────────────────────────────
# 5. TRAINING LOOP
# ─────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for inputs, labels in loader:
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return total_loss / total, correct / total, all_preds, all_labels


# ─────────────────────────────────────────────
# 6. VISUALIZATIONS
# ─────────────────────────────────────────────
def plot_training_curves(history):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs_range = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs_range, history["train_loss"], label="Train Loss", color="steelblue")
    axes[0].plot(epochs_range, history["val_loss"],   label="Val Loss",   color="tomato")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs_range, history["train_acc"], label="Train Acc", color="steelblue")
    axes[1].plot(epochs_range, history["val_acc"],   label="Val Acc",   color="tomato")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "training_curves.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


def plot_confusion_matrix(y_true, y_pred, categories):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=categories, yticklabels=categories)
    plt.title("Confusion Matrix")
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


# ─────────────────────────────────────────────
# 7. MAIN PIPELINE
# ─────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  MoSL Classification — Loading dataset")
    print("=" * 55)
    X, y = load_dataset(DATASET_PATH, CATEGORIES)
    print(f"\nDataset loaded: {X.shape[0]} videos | shape: {X.shape}")
    print(f"Class distribution: { {CATEGORIES[i]: int((y == i).sum()) for i in range(len(CATEGORIES))} }")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )
    print(f"\nTrain: {len(X_train)} | Test: {len(X_test)}")

    train_dataset = SignLanguageDataset(X_train, y_train)
    test_dataset  = SignLanguageDataset(X_test,  y_test)
    train_loader  = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    test_loader   = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model     = MoSLCNN(num_classes=len(CATEGORIES)).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel: {total_params:,} trainable parameters")

    print("\n" + "=" * 55)
    print("  Training")
    print("=" * 55)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0

    for epoch in tqdm(range(1, EPOCHS + 1), desc="Epochs"):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss,   val_acc, _, _ = evaluate(model, test_loader, criterion)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_SAVE_PATH)

        if epoch % 5 == 0 or epoch == 1:
            print(
                f"  Epoch {epoch:3d}/{EPOCHS} | "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
            )

    print(f"\nBest Val Accuracy: {best_val_acc:.4f}")
    print(f"Model saved: {MODEL_SAVE_PATH}")

    print("\n" + "=" * 55)
    print("  Final evaluation on test set")
    print("=" * 55)

    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))
    _, test_acc, y_pred, y_true = evaluate(model, test_loader, criterion)

    print(f"\nTest Accuracy: {test_acc:.4f} ({test_acc * 100:.2f}%)")
    print("\nClassification report:")
    print(classification_report(y_true, y_pred, target_names=CATEGORIES))

    plot_training_curves(history)
    plot_confusion_matrix(y_true, y_pred, CATEGORIES)

    print("\n" + "=" * 55)
    print("  Done.")
    print("=" * 55)


if __name__ == "__main__":
    main()
