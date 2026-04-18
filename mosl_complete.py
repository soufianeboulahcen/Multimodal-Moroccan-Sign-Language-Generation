# ================================================================
# MoSL — Moroccan Sign Language Classification
# Complete script — Steps 1 to 12
# ================================================================

# ----------------------------------------------------------------
# STEP 1 — INSTALL LIBRARIES
# ----------------------------------------------------------------
import subprocess, sys

for _pkg in [
    "mediapipe",
    "opencv-python-headless",
    "albumentations",
    "tqdm",
]:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", _pkg])

print("All libraries installed.")

# ----------------------------------------------------------------
# STEP 2 — IMPORTS
# ----------------------------------------------------------------
import os
import re
import json
import warnings
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

warnings.filterwarnings("ignore")
torch.manual_seed(42)
np.random.seed(42)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

# ----------------------------------------------------------------
# STEP 3 — DATASET EXPLORATION
# ----------------------------------------------------------------
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.path.join(BASE_DIR, "vedios-dataset")
OUTPUT_DIR   = os.path.join(BASE_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Map display names to actual folder names
CATEGORY_FOLDERS = {
    "Letters":            "mosl_videos_dataset_Letters",
    "Days_Months_Seasons":"mosl_videos_dataset_days_months_seasons",
    "Pronouns":           "mosl_videos_dataset_Pronouns",
    "Diverse":            "mosl_videos_dataset_Diverse",
    "Numbers":            "mosl_videos_dataset_Numbers",
}
CATEGORIES = list(CATEGORY_FOLDERS.keys())

print("\n=== Dataset Structure ===")
cat_counts = {}
for cat, folder_name in CATEGORY_FOLDERS.items():
    folder = os.path.join(DATASET_ROOT, folder_name)
    if not os.path.isdir(folder):
        print(f"  [WARN] Missing: {folder}")
        cat_counts[cat] = 0
        continue
    videos = [f for f in os.listdir(folder) if f.lower().endswith((".mp4", ".avi", ".mov"))]
    cat_counts[cat] = len(videos)
    sample = videos[0] if videos else "—"
    print(f"  {cat:25s}: {len(videos):4d} videos  |  sample: {sample}")

print(f"\nTotal videos: {sum(cat_counts.values())}")

plt.figure(figsize=(9, 4))
plt.bar(cat_counts.keys(), cat_counts.values(), color="steelblue", edgecolor="white")
plt.title("Videos per Category — MoSL Dataset")
plt.xlabel("Category")
plt.ylabel("Number of videos")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "category_distribution.png"), dpi=150)
plt.close()

# ----------------------------------------------------------------
# STEP 4 — DATA LOADING
# Extract label from filename: text before the first '(' or digit group.
# ----------------------------------------------------------------
def extract_label(filename):
    """
    Derive a sign label from the video filename.
    Strips signer index suffixes: 'alef(1).mp4' -> 'alef', 'word_1.mp4' -> 'word'.
    """
    stem = os.path.splitext(filename)[0]
    stem = re.sub(r"\(\d+\)$", "", stem).strip()
    stem = re.sub(r"_\d+$", "", stem).strip()
    return stem if stem else "unknown"

records = []
for cat, folder_name in CATEGORY_FOLDERS.items():
    folder = os.path.join(DATASET_ROOT, folder_name)
    if not os.path.isdir(folder):
        continue
    for fname in sorted(os.listdir(folder)):
        if fname.lower().endswith((".mp4", ".avi", ".mov")):
            records.append({
                "video_path": os.path.join(folder, fname),
                "label":      extract_label(fname),
                "category":   cat,
            })

df = pd.DataFrame(records)
print(f"\nTotal records: {len(df)}")
print(df.head(10).to_string(index=False))
print(f"\nUnique labels: {df['label'].nunique()}")
print(f"\nLabel distribution (top 20):")
print(df["label"].value_counts().head(20).to_string())

# ----------------------------------------------------------------
# STEP 5 — FRAME EXTRACTION
# 10 frames per video, resized to 64x64, normalised to [0, 1].
# Videos shorter than 10 frames are zero-padded.
# ----------------------------------------------------------------
FRAMES_PER_VIDEO = 10
IMG_SIZE         = 64


def extract_frames(video_path, n_frames=FRAMES_PER_VIDEO, img_size=IMG_SIZE):
    """Returns ndarray (n_frames, img_size, img_size, 3) float32 in [0,1]."""
    cap   = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frames = []
    if total > 0:
        indices = np.linspace(0, total - 1, n_frames, dtype=int)
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frame = cv2.resize(frame, (img_size, img_size))
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame.astype(np.float32) / 255.0)
            else:
                frames.append(np.zeros((img_size, img_size, 3), dtype=np.float32))
    cap.release()

    while len(frames) < n_frames:
        frames.append(np.zeros((img_size, img_size, 3), dtype=np.float32))

    return np.array(frames[:n_frames], dtype=np.float32)  # (10, 64, 64, 3)


X_list, y_list = [], []
for _, row in tqdm(df.iterrows(), total=len(df), desc="Extracting frames"):
    frames = extract_frames(row["video_path"])
    X_list.append(frames)
    y_list.append(row["label"])

X = np.array(X_list, dtype=np.float32)   # (N, 10, 64, 64, 3)
y = np.array(y_list)

print(f"\nX shape: {X.shape}")
print(f"y shape: {y.shape}")

# ----------------------------------------------------------------
# STEP 6 — LABEL ENCODING & TRAIN/TEST SPLIT
# ----------------------------------------------------------------
le = LabelEncoder()
y_enc = le.fit_transform(y)
NUM_CLASSES = len(le.classes_)
print(f"\nClasses ({NUM_CLASSES}): {le.classes_.tolist()}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc,
    test_size=0.2,
    random_state=42,
    stratify=y_enc,
)
print(f"Train samples: {len(X_train)}")
print(f"Test  samples: {len(X_test)}")

# ----------------------------------------------------------------
# STEP 7 — PYTORCH DATASET & DATALOADER
# ----------------------------------------------------------------
class MoSLDataset(Dataset):
    """
    Input  X: (N, frames, H, W, C) float32
    Output  : tensor (C, frames, H, W) = (3, 10, 64, 64)
    """
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        # (frames, H, W, C) -> (C, frames, H, W)
        x = self.X[idx].permute(3, 0, 1, 2)
        return x, self.y[idx]


BATCH_SIZE = 32

train_ds = MoSLDataset(X_train, y_train)
test_ds  = MoSLDataset(X_test,  y_test)
train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
test_dl  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"\nTrain batches: {len(train_dl)}")
print(f"Test  batches: {len(test_dl)}")

# ----------------------------------------------------------------
# STEP 8 — CNN MODEL ARCHITECTURE
# ----------------------------------------------------------------
class MoSLClassifier(nn.Module):
    """
    2D CNN that treats (C * frames) as input channels.
    Input  : (B, 3, frames, H, W)
    Reshape: (B, 3*frames, H, W) = (B, 30, 64, 64)
    """
    def __init__(self, num_classes, in_ch=3 * FRAMES_PER_VIDEO):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_ch, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64 * 8 * 8, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        B, C, F, H, W = x.shape
        x = x.reshape(B, C * F, H, W)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        return self.head(x)


model = MoSLClassifier(num_classes=NUM_CLASSES).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\nModel parameters: {n_params:,}")

# ----------------------------------------------------------------
# STEP 9 — TRAINING LOOP (20 epochs)
# ----------------------------------------------------------------
EPOCHS    = 20
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

train_acc_history = []
test_acc_history  = []
best_test_acc     = 0.0
best_model_path   = os.path.join(OUTPUT_DIR, "best_model.pth")


def run_epoch(loader, train=True):
    if train:
        model.train()
    else:
        model.eval()

    total_loss, correct, total = 0.0, 0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()

    with ctx:
        for inputs, labels in loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            if train:
                optimizer.zero_grad()
            outputs = model(inputs)
            loss    = criterion(outputs, labels)
            if train:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * inputs.size(0)
            correct    += outputs.argmax(1).eq(labels).sum().item()
            total      += inputs.size(0)

    return total_loss / total, correct / total


print("\n=== Training ===")
for epoch in range(1, EPOCHS + 1):
    train_loss, train_acc = run_epoch(train_dl, train=True)
    test_loss,  test_acc  = run_epoch(test_dl,  train=False)

    train_acc_history.append(train_acc)
    test_acc_history.append(test_acc)

    if test_acc > best_test_acc:
        best_test_acc = test_acc
        torch.save(model.state_dict(), best_model_path)

    if epoch % 5 == 0 or epoch == 1:
        print(
            f"  Epoch {epoch:2d}/{EPOCHS} | "
            f"Train Loss {train_loss:.4f} Acc {train_acc:.4f} | "
            f"Test  Loss {test_loss:.4f} Acc {test_acc:.4f}"
        )

print(f"\nBest test accuracy: {best_test_acc:.4f}")

# ----------------------------------------------------------------
# STEP 10 — EVALUATION METRICS
# ----------------------------------------------------------------
model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))
model.eval()

all_preds, all_labels = [], []
with torch.no_grad():
    for inputs, labels in test_dl:
        inputs = inputs.to(DEVICE)
        preds  = model(inputs).argmax(1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

all_preds  = np.array(all_preds)
all_labels = np.array(all_labels)

final_test_acc = (all_preds == all_labels).mean()
print(f"\nFinal Test Accuracy: {final_test_acc:.4f} ({final_test_acc*100:.2f}%)")

print("\n=== Classification Report ===")
print(classification_report(
    all_labels, all_preds,
    target_names=le.classes_,
    zero_division=0,
))

cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(max(8, NUM_CLASSES // 2), max(6, NUM_CLASSES // 2)))
sns.heatmap(
    cm, annot=(NUM_CLASSES <= 20), fmt="d", cmap="Blues",
    xticklabels=le.classes_, yticklabels=le.classes_,
)
plt.title("Confusion Matrix — MoSL")
plt.ylabel("True label")
plt.xlabel("Predicted label")
plt.xticks(rotation=45, ha="right", fontsize=7)
plt.yticks(rotation=0, fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=150)
plt.close()
print(f"Saved: {os.path.join(OUTPUT_DIR, 'confusion_matrix.png')}")

# ----------------------------------------------------------------
# STEP 11 — TRAINING CURVES
# ----------------------------------------------------------------
plt.figure(figsize=(9, 5))
plt.plot(range(1, EPOCHS + 1), train_acc_history, label="Train Accuracy", color="steelblue", linewidth=2)
plt.plot(range(1, EPOCHS + 1), test_acc_history,  label="Test Accuracy",  color="tomato",    linewidth=2)
plt.title("Accuracy vs Epoch — MoSL CNN")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "training_curves.png"), dpi=150)
plt.close()
print(f"Saved: {os.path.join(OUTPUT_DIR, 'training_curves.png')}")
print(f"Final test accuracy: {final_test_acc:.4f}")

# ----------------------------------------------------------------
# STEP 12 — SAVE MODEL & RESULTS
# ----------------------------------------------------------------
torch.save(
    {
        "model_state_dict":       model.state_dict(),
        "label_encoder":          le,
        "classes":                le.classes_.tolist(),
        "test_accuracy":          float(final_test_acc),
        "train_accuracy_history": train_acc_history,
        "test_accuracy_history":  test_acc_history,
    },
    os.path.join(OUTPUT_DIR, "mosl_checkpoint.pth"),
)
print(f"Saved: {os.path.join(OUTPUT_DIR, 'mosl_checkpoint.pth')}")

results_df = pd.DataFrame({
    "true_label":      le.inverse_transform(all_labels),
    "predicted_label": le.inverse_transform(all_preds),
    "correct":         (all_preds == all_labels).astype(int),
})
results_df.to_csv(os.path.join(OUTPUT_DIR, "test_results.csv"), index=False)
print(f"Saved: {os.path.join(OUTPUT_DIR, 'test_results.csv')}")
print(f"\nSummary:")
print(f"  Total test samples: {len(results_df)}")
print(f"  Correct           : {results_df['correct'].sum()}")
print(f"  Test accuracy     : {final_test_acc*100:.2f}%")

print("\nProject completed successfully!")
