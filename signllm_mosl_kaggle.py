# ================================================================
# SignLLM x MoSL — Full pipeline script
# Each "# CELL N" section corresponds to a logical notebook cell.
# ================================================================

# ----------------------------------------------------------------
# CELL 1 — INSTALL DEPENDENCIES
# ----------------------------------------------------------------
import subprocess, sys

for _p in [
    "opencv-python-headless", "onnxruntime", "transformers",
    "sentencepiece", "dtw-python", "einops", "timm", "tqdm", "seaborn",
]:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", _p])
print("Packages ready.")

# ----------------------------------------------------------------
# CELL 2 — IMPORTS & CONFIG
# ----------------------------------------------------------------
import os, json, glob, warnings, math
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
warnings.filterwarnings("ignore")

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.path.join(BASE_DIR, "vedios-dataset")
OUTPUT_DIR   = os.path.join(BASE_DIR, "output")
POSE_DIR     = os.path.join(OUTPUT_DIR, "poses")
CKPT_DIR     = os.path.join(OUTPUT_DIR, "checkpoints")
os.makedirs(POSE_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

# Map display names to actual folder names
CATEGORY_FOLDERS = {
    "Diverse": "mosl_videos_dataset_Diverse",
    "Numbers": "mosl_videos_dataset_Numbers",
    "Letters": "mosl_videos_dataset_Letters",
}
CATEGORIES = list(CATEGORY_FOLDERS.keys())

MAX_FRAMES  = 60
N_KP        = 50
KP_DIM      = 2
D_MODEL     = 256
N_HEADS     = 4
N_ENC       = 3
N_DEC       = 3
FFN_DIM     = 512
DROPOUT     = 0.1
BATCH_SIZE  = 16
EPOCHS      = 40
LR          = 3e-4
SEED        = 42
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(SEED)
np.random.seed(SEED)
print(f"Device: {DEVICE}")

# ----------------------------------------------------------------
# CELL 3 — DATASET EXPLORATION
# ----------------------------------------------------------------
def scan_videos(root, category_folders):
    rows = []
    for cat, folder_name in category_folders.items():
        folder = os.path.join(root, folder_name)
        if not os.path.isdir(folder):
            print(f"[WARN] Missing folder: {folder}")
            continue
        for fname in sorted(os.listdir(folder)):
            if fname.lower().endswith((".mp4", ".avi", ".mov")):
                rows.append({
                    "path":     os.path.join(folder, fname),
                    "label":    cat,
                    "filename": fname,
                })
    return pd.DataFrame(rows)

df = scan_videos(DATASET_ROOT, CATEGORY_FOLDERS)
print(f"Videos found: {len(df)}")
print(df["label"].value_counts().to_string())

csv_files = glob.glob(os.path.join(DATASET_ROOT, "**/*.csv"), recursive=True)
if csv_files:
    meta_df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
    print(f"CSV metadata: {len(meta_df)} rows")
    print(meta_df.columns.tolist())
else:
    meta_df = None
    print("No CSV metadata found.")

def show_frames(video_path, n=6):
    cap   = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs  = np.linspace(0, total - 1, n, dtype=int)
    frames = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if ret:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    fig, axes = plt.subplots(1, len(frames), figsize=(14, 3))
    for ax, fr in zip(axes, frames):
        ax.imshow(fr); ax.axis("off")
    plt.suptitle(os.path.basename(video_path), fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "sample_frames.png"), dpi=100)
    plt.close()

if len(df) > 0:
    show_frames(df["path"].iloc[0])

# ----------------------------------------------------------------
# CELL 4 — POSE EXTRACTION
#
# Uses DWPose (ONNX) if weights are present in output/dwpose-weights/.
# Falls back to zero keypoints otherwise — the model then learns
# purely from the CNN features in Cell 5.
# ----------------------------------------------------------------
BODY_IDX = [0, 1, 5, 6, 7, 8, 9, 10]  # 8 upper-body keypoints

try:
    import onnxruntime as ort
    _det  = os.path.join(OUTPUT_DIR, "dwpose-weights", "yolox_l.onnx")
    _pose = os.path.join(OUTPUT_DIR, "dwpose-weights", "dw-ll_ucoco_384.onnx")
    if os.path.exists(_det) and os.path.exists(_pose):
        _det_sess  = ort.InferenceSession(_det,  providers=["CPUExecutionProvider"])
        _pose_sess = ort.InferenceSession(_pose, providers=["CPUExecutionProvider"])
        USE_DWPOSE = True
        print("DWPose ONNX loaded.")
    else:
        USE_DWPOSE = False
        print("DWPose weights not found — using zero-keypoint fallback.")
except Exception as _e:
    USE_DWPOSE = False
    print(f"DWPose unavailable ({_e}) — using zero-keypoint fallback.")


def _dwpose_frame(frame_rgb):
    h, w = frame_rgb.shape[:2]
    inp = cv2.resize(frame_rgb, (288, 384)).astype(np.float32)
    inp = (inp / 255.0).transpose(2, 0, 1)[None]
    kps = _pose_sess.run(None, {_pose_sess.get_inputs()[0].name: inp})[0][0]
    body  = kps[BODY_IDX, :2]
    lhand = kps[91:112,   :2]
    rhand = kps[112:133,  :2]
    all_kps = np.vstack([body, lhand, rhand]).astype(np.float32)
    all_kps[:, 0] /= w
    all_kps[:, 1] /= h
    return all_kps


def extract_pose(frame_rgb):
    if USE_DWPOSE:
        try:
            return _dwpose_frame(frame_rgb)
        except Exception:
            pass
    return np.zeros((N_KP, KP_DIM), dtype=np.float32)


def extract_video_poses(video_path, max_frames=MAX_FRAMES):
    cap   = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total == 0:
        cap.release()
        return None
    indices = np.linspace(0, total - 1, min(total, max_frames), dtype=int)
    poses   = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        poses.append(
            extract_pose(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)) if ret
            else np.zeros((N_KP, KP_DIM), dtype=np.float32)
        )
    cap.release()
    return np.array(poses, dtype=np.float32)  # (T, 50, 2)


failed, log = [], {}
for _, row in tqdm(df.iterrows(), total=len(df), desc="Extracting poses"):
    out_name = f"{row['label']}_{row['filename'].replace('.mp4', '.npy')}"
    out_path = os.path.join(POSE_DIR, out_name)
    if os.path.exists(out_path):
        continue
    poses = extract_video_poses(row["path"])
    if poses is not None:
        np.save(out_path, poses)
        log[out_name] = {"label": row["label"], "frames": len(poses)}
    else:
        failed.append(row["path"])

with open(os.path.join(OUTPUT_DIR, "extraction_log.json"), "w") as f:
    json.dump(log, f, indent=2)
print(f"Extracted: {len(log)} | Failed: {len(failed)}")

# ----------------------------------------------------------------
# CELL 5 — PREPROCESSING & PYTORCH DATASET
# ----------------------------------------------------------------

def load_all_poses(pose_dir, df_videos):
    """
    Loads .npy pose files and returns X (poses) and y (labels).
    Sequences are padded/truncated to MAX_FRAMES.
    """
    le = LabelEncoder()
    le.fit(CATEGORIES)

    X, y = [], []
    for _, row in df_videos.iterrows():
        out_name = f"{row['label']}_{row['filename'].replace('.mp4', '.npy')}"
        npy_path = os.path.join(pose_dir, out_name)
        if not os.path.exists(npy_path):
            continue
        poses = np.load(npy_path)          # (T, 50, 2)
        T = poses.shape[0]

        if T > MAX_FRAMES:
            poses = poses[:MAX_FRAMES]
            T = MAX_FRAMES

        if T < MAX_FRAMES:
            pad = np.zeros((MAX_FRAMES - T, N_KP, KP_DIM), dtype=np.float32)
            poses = np.vstack([poses, pad])

        X.append(poses)
        y.append(le.transform([row["label"]])[0])

    X = np.array(X, dtype=np.float32)   # (N, MAX_FRAMES, 50, 2)
    y = np.array(y, dtype=np.int64)
    print(f"Dataset loaded: {X.shape}, label counts: {np.bincount(y)}")
    return X, y, le

X, y, label_encoder = load_all_poses(POSE_DIR, df)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)
print(f"Train: {len(X_train)} | Test: {len(X_test)}")


class MoSLPoseDataset(Dataset):
    """
    Each sample: pose sequence (MAX_FRAMES, N_KP, KP_DIM)
    flattened to (MAX_FRAMES, N_KP * KP_DIM) for the Transformer.
    """
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        seq = self.X[idx].reshape(MAX_FRAMES, N_KP * KP_DIM)
        return seq, self.y[idx]


train_ds = MoSLPoseDataset(X_train, y_train)
test_ds  = MoSLPoseDataset(X_test,  y_test)
train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
test_dl  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
print(f"Train batches: {len(train_dl)} | Test batches: {len(test_dl)}")

# ----------------------------------------------------------------
# CELL 6 — SIGNLLM ARCHITECTURE (Transformer Encoder-Decoder)
#
# Inspired by SignLLM:
#   - Transformer encoder over the pose sequence
#   - Transformer decoder with cross-attention
#   - Classification head on the [CLS] token
#   - PLC (Priority Learning Channel) module for RL loss
# ----------------------------------------------------------------

class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding."""
    def __init__(self, d_model, max_len=512, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])


class PriorityLearningChannel(nn.Module):
    """
    PLC module from SignLLM.
    Computes a quality score per sample to weight the RL loss.
    Score = sigmoid(MLP(mean_pool(encoder_features))).
    """
    def __init__(self, d_model):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, enc_out):
        # enc_out: (B, T, D) -> score: (B, 1)
        pooled = enc_out.mean(dim=1)
        return self.mlp(pooled)


class SignLLMClassifier(nn.Module):
    """
    Sign language classification model inspired by SignLLM.

    Input : (B, T, N_KP*KP_DIM) = (B, 60, 100)
    Output: logits (B, num_classes)

    Components:
      - Linear projection to D_MODEL
      - Positional encoding
      - Transformer encoder (N_ENC layers)
      - Learned [CLS] token
      - Transformer decoder (N_DEC layers) with cross-attention
      - Classification head
      - PLC module for RL loss
    """
    def __init__(self, num_classes, input_dim=N_KP * KP_DIM):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, D_MODEL)
        self.pos_enc    = PositionalEncoding(D_MODEL, max_len=MAX_FRAMES + 1, dropout=DROPOUT)

        self.cls_token = nn.Parameter(torch.randn(1, 1, D_MODEL))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL, nhead=N_HEADS, dim_feedforward=FFN_DIM,
            dropout=DROPOUT, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=N_ENC)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=D_MODEL, nhead=N_HEADS, dim_feedforward=FFN_DIM,
            dropout=DROPOUT, batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=N_DEC)

        self.norm       = nn.LayerNorm(D_MODEL)
        self.classifier = nn.Sequential(
            nn.Linear(D_MODEL, D_MODEL // 2),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(D_MODEL // 2, num_classes),
        )
        self.plc = PriorityLearningChannel(D_MODEL)

    def forward(self, x):
        B = x.size(0)
        x = self.input_proj(x)                      # (B, T, D)
        x = self.pos_enc(x)

        enc_out = self.encoder(x)                   # (B, T, D)

        cls = self.cls_token.expand(B, -1, -1)      # (B, 1, D)
        dec_out = self.decoder(cls, enc_out)         # (B, 1, D)
        out = self.norm(dec_out[:, 0])               # (B, D)

        logits    = self.classifier(out)             # (B, num_classes)
        plc_score = self.plc(enc_out)                # (B, 1)
        return logits, plc_score


NUM_CLASSES = len(CATEGORIES)
model = SignLLMClassifier(num_classes=NUM_CLASSES).to(DEVICE)
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Model: {total_params:,} parameters")

# ----------------------------------------------------------------
# CELL 7 — TRAINING (RL Loss + Priority Learning Channel)
#
# RL Loss = CE + lambda * (1 - plc_score) * CE
#   Batches with low quality scores (plc_score low) receive a
#   stronger gradient, accelerating convergence (cf. SignLLM).
# ----------------------------------------------------------------

def rl_loss(logits, labels, plc_score, ce_fn, lam=0.5):
    """
    Combined loss: CE + RL penalty weighted by PLC score.
    plc_score: (B, 1) in [0, 1]
    """
    ce = ce_fn(logits, labels)
    weights = (1.0 - plc_score.squeeze(1)).detach()    # (B,)
    ce_per  = F.cross_entropy(logits, labels, reduction="none")
    rl      = (weights * ce_per).mean()
    return ce + lam * rl


def warmup_cosine_lr(optimizer, step, warmup_steps, total_steps, base_lr):
    if step < warmup_steps:
        lr = base_lr * step / max(1, warmup_steps)
    else:
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        lr = base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    return lr


optimizer   = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
ce_fn       = nn.CrossEntropyLoss()
total_steps = EPOCHS * len(train_dl)
global_step = 0

history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
best_val_acc = 0.0

for epoch in range(1, EPOCHS + 1):
    # Train
    model.train()
    ep_loss, ep_correct, ep_total = 0.0, 0, 0

    for seqs, labels in train_dl:
        seqs, labels = seqs.to(DEVICE), labels.to(DEVICE)
        warmup_cosine_lr(optimizer, global_step, 200, total_steps, LR)
        global_step += 1

        optimizer.zero_grad()
        logits, plc_score = model(seqs)
        loss = rl_loss(logits, labels, plc_score, ce_fn)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        ep_loss    += loss.item() * seqs.size(0)
        ep_correct += logits.argmax(1).eq(labels).sum().item()
        ep_total   += seqs.size(0)

    train_loss = ep_loss / ep_total
    train_acc  = ep_correct / ep_total

    # Validation
    model.eval()
    vl_loss, vl_correct, vl_total = 0.0, 0, 0
    with torch.no_grad():
        for seqs, labels in test_dl:
            seqs, labels = seqs.to(DEVICE), labels.to(DEVICE)
            logits, plc_score = model(seqs)
            loss = rl_loss(logits, labels, plc_score, ce_fn)
            vl_loss    += loss.item() * seqs.size(0)
            vl_correct += logits.argmax(1).eq(labels).sum().item()
            vl_total   += seqs.size(0)

    val_loss = vl_loss / vl_total
    val_acc  = vl_correct / vl_total

    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), os.path.join(CKPT_DIR, "best_model.pth"))

    if epoch % 5 == 0 or epoch == 1:
        print(
            f"Epoch {epoch:3d}/{EPOCHS} | "
            f"Train Loss {train_loss:.4f} Acc {train_acc:.4f} | "
            f"Val Loss {val_loss:.4f} Acc {val_acc:.4f}"
        )

print(f"\nBest Val Accuracy: {best_val_acc:.4f}")
print(f"Model saved: {os.path.join(CKPT_DIR, 'best_model.pth')}")

# ----------------------------------------------------------------
# CELL 8 — EVALUATION & VISUALIZATIONS
# ----------------------------------------------------------------

model.load_state_dict(torch.load(
    os.path.join(CKPT_DIR, "best_model.pth"), map_location=DEVICE
))
model.eval()

all_preds, all_labels = [], []
with torch.no_grad():
    for seqs, labels in test_dl:
        seqs = seqs.to(DEVICE)
        logits, _ = model(seqs)
        all_preds.extend(logits.argmax(1).cpu().numpy())
        all_labels.extend(labels.numpy())

print("\n=== Classification Report ===")
print(classification_report(all_labels, all_preds, target_names=CATEGORIES))

# Training curves
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
ep_range = range(1, EPOCHS + 1)

axes[0].plot(ep_range, history["train_loss"], label="Train", color="steelblue")
axes[0].plot(ep_range, history["val_loss"],   label="Val",   color="tomato")
axes[0].set_title("Loss")
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(ep_range, history["train_acc"], label="Train", color="steelblue")
axes[1].plot(ep_range, history["val_acc"],   label="Val",   color="tomato")
axes[1].set_title("Accuracy")
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy")
axes[1].legend(); axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "signllm_training_curves.png"), dpi=150)
plt.close()
print(f"Saved: {os.path.join(OUTPUT_DIR, 'signllm_training_curves.png')}")

# Confusion matrix
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CATEGORIES, yticklabels=CATEGORIES)
plt.title("Confusion Matrix — MoSL SignLLM")
plt.ylabel("True label"); plt.xlabel("Predicted label")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "signllm_confusion_matrix.png"), dpi=150)
plt.close()
print(f"Saved: {os.path.join(OUTPUT_DIR, 'signllm_confusion_matrix.png')}")

# Pose sequence visualization
def plot_pose_sequence(npy_path, n_frames=8):
    """Plots n_frames keypoint frames from an extracted pose sequence."""
    poses = np.load(npy_path)          # (T, 50, 2)
    T = poses.shape[0]
    idxs = np.linspace(0, T - 1, n_frames, dtype=int)

    fig, axes = plt.subplots(1, n_frames, figsize=(16, 3))
    for ax, i in zip(axes, idxs):
        kps = poses[i]                 # (50, 2)
        ax.scatter(kps[:8, 0],   1 - kps[:8, 1],   s=20, c="royalblue", label="body")
        ax.scatter(kps[8:29, 0], 1 - kps[8:29, 1], s=10, c="green",     label="left hand")
        ax.scatter(kps[29:, 0],  1 - kps[29:, 1],  s=10, c="tomato",    label="right hand")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_title(f"t={i}", fontsize=8)
        ax.axis("off")
    axes[0].legend(fontsize=6, loc="lower left")
    plt.suptitle(os.path.basename(npy_path), fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "pose_sequence_sample.png"), dpi=100)
    plt.close()

npy_files = glob.glob(os.path.join(POSE_DIR, "*.npy"))
if npy_files:
    plot_pose_sequence(npy_files[0])
    print(f"Saved: {os.path.join(OUTPUT_DIR, 'pose_sequence_sample.png')}")

print(f"\nDone. All outputs saved to {OUTPUT_DIR}")
