# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a **Sign Language Production (SLP) research project** implementing the [SignLLM architecture](https://arxiv.org/abs/2405.10718) adapted for **Moroccan Sign Language (MoSL)**. The goal is a system that converts Arabic/French text into MoSL skeletal pose sequences.

The project runs in **Google Colab or Kaggle** (GPU: T4 recommended). There is no traditional build system — all implementation follows `SignLLM_MoSL_Guide.md` (1600+ lines, the primary reference). All path references assume Google Drive mounted at `/content/drive/MyDrive/SignLLM_MoSL/`.

## Pipeline Architecture

```
Arabic/French Text
    ↓
TextEncoder (AraBERT + linear projection → 512D)
    ↓
PoseDecoder (6-layer Transformer, 8 heads, 2048 FFN dim)
    ↓
Compressed Keypoint Sequence (150D pose vectors, .skels format)
    ↓
Skeletal Pose Video
```

### Core Model Components

| Class | Role |
|---|---|
| `TextEncoder` | AraBERT with linear projection to 512D hidden dim |
| `PoseDecoder` | Transformer decoder with causal masking, teacher forcing during training |
| `PositionalEncoding` | Standard sinusoidal encoding |
| `PriorityLearningChannel (PLC)` | RL-based quality estimation network for importance sampling |
| `RLLoss` | Weighted MSE + quality regularization loss (λ controls RL weight) |
| `SignLLM_MoSL` | End-to-end model combining all components |

**Key hyperparameters:** hidden dim 512, 6 decoder layers, 8 attention heads, 2048 FFN dim, pose dim 150 (50 keypoints × 3 coords), max sequence length 150 frames, dropout 0.1.

### Pose Representation

DWPose extracts **50 keypoints/frame** (8 upper body + 21 left hand + 21 right hand). Normalized and compressed to 150D vectors via Prompt2Sign tools, stored as `.skels` files.

## Dataset

Located in `vedios-dataset/` (~216 MB, ~2,200 MP4 files):

| Folder | Contents |
|---|---|
| `mosl_videos_dataset_Letters/` | Arabic letter signs (~70 videos) |
| `mosl_videos_dataset_Numbers/` | Number signs 0–1000 (~130 videos) |
| `mosl_videos_dataset_Pronouns/` | Pronoun signs (~15 videos) |
| `mosl_videos_dataset_days_months_seasons/` | Temporal vocabulary (~60 videos) |
| `mosl_videos_dataset_Diverse/` | General vocabulary and phrases (~1,900 videos) |

Dataset reference: Ben Zaid Fatima et al., *Data in Brief* 64, 2026.

## Data Processing Pipeline

1. **Pose Extraction** — DWPose ONNX on each MP4 → 50 keypoints/frame
2. **Normalization** — Shoulder-width normalization, root-joint centering, linear interpolation for missing detections (flag videos with >20% zero-detection frames for manual review)
3. **Compression** — Prompt2Sign tools → 150D vectors/frame
4. **Dataset Building** — Pair text/gloss labels with `.skels` keypoint sequences
5. **Training** — Seq2Seq with teacher forcing + RL-weighted loss
6. **Inference** — Autoregressive decoding from text input

**Evaluation metrics:** DTW distance (lower is better) and BLEU-1/2/3/4 scores.

## Guide Navigation (`SignLLM_MoSL_Guide.md`)

| Section | Topic |
|---|---|
| §2 | Environment setup, Drive mounting, dependency install |
| §3 | Dataset exploration and CSV metadata loading |
| §4 | DWPose ONNX extraction (`fast_dwpose`, model weights from HuggingFace) |
| §5 | Keypoint normalization and Prompt2Sign compression |
| §6 | Building `.skels` dataset (label pairing, train/val split) |
| §7 | Model architecture (`TextEncoder`, `PoseDecoder`, `PLC`, `RLLoss`) |
| §8 | Training loop (teacher forcing, checkpoint saving to Drive) |
| §9 | Evaluation (DTW, BLEU) |
| §10 | Inference and demo video rendering |
| §11 | **Common Errors & Fixes** — DWPose ONNX loading, AraBERT tokenization, CUDA OOM |
| §12 | Expected final file structure |

## Specialized Agents

Four agents in `.claude/agents/` handle distinct pipeline stages. Claude routes to them automatically based on context:

| Agent | Trigger | Key capability |
|---|---|---|
| `pose-pipeline-agent` | Raw videos → `.skels` needed | DWPose ONNX, normalization, dataset validation, per-category stats |
| `training-monitor` | Training running or crashed | MSE/RL loss tracking, NaN detection, checkpoint restore, λ tuning |
| `inference-demo-agent` | Checkpoint ready for evaluation | Autoregressive decoding, DTW/BLEU metrics, pose video rendering |
| `git-sync-agent` | Saving progress or tagging milestones | Commit/push (keeps videos and `.pt` weights out of Git), version tagging |

See `AGENTS_GUIDE.md` for invocation examples and expected output format for each agent.

### Branch Strategy (enforced by git-sync-agent)

```
main                    ← stable, runs end-to-end
├── exp/rl-loss-tuning
├── exp/dwpose-fix
└── exp/arabert-ft
```

Merge into `main` only on confirmed improvement. Milestone tags: `v1-baseline`, `v2-rl-loss`, `defense-final`.

## Runtime Dependencies

```bash
# In Colab — install once per session
!pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
!pip install numpy pandas matplotlib seaborn scikit-learn
!pip install opencv-python-headless moviepy imageio
!pip install onnxruntime-gpu transformers sentencepiece tokenizers
!pip install h5py tqdm einops timm dtw-python

# Pose extraction
!git clone https://github.com/FangSen9000/fast_dwpose.git /content/fast_dwpose
# Weights: dw-ll_ucoco_384.onnx and yolox_l.onnx from HuggingFace yzd-v/DWPose
```

## Key Reference Files

- **`SignLLM_MoSL_Guide.md`** — Complete implementation guide. Always consult first.
- **`AGENTS_GUIDE.md`** — How to invoke and interpret output from the four specialized agents.
- **`SignLLM- Sign Language.pdf`** — Original SignLLM paper (arXiv:2405.10718)
- **`A dataset for Moroccan sign language recognition and translation.pdf`** — MoSL dataset paper
