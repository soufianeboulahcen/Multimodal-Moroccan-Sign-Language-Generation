# MoSL SignLLM Project

Adaptation of the SignLLM architecture (Fang et al., 2024) for **Moroccan Sign Language (MoSL)** production from text.

## 1. Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt')"
```

A CUDA-enabled GPU is detected automatically by TensorFlow; CPU also works but is much slower.

## 2. Dataset layout

```
vedios-dataset/
├── alif.mp4
├── beh.mp4
├── salam.mp4
├── shukran.mp4
└── ... (one video per sign; label = filename without extension)
```

Point `data.dataset_root` in `config.yaml` to this folder (relative or absolute).

## 3. Project structure

```
signllm_mosl_project/
├── config.yaml                 # central configuration
├── requirements.txt
├── mosl_utils.py               # MediaPipe, 2D->3D compression, metrics
├── mosl_model.py               # Transformer, MLSF, Prompt2LangGloss
├── mosl_rl_loss.py             # RL loss + Priority Learning Channel
├── run_pipeline.py             # CLI driver
└── notebooks/
    ├── 01_analyze_dataset.ipynb
    ├── 02_preprocess_landmarks.ipynb
    ├── 03_compress_3d_poses.ipynb
    ├── 04_build_model.ipynb
    ├── 05_train_model.ipynb
    ├── 06_evaluate_model.ipynb
    ├── 07_inference_demo.ipynb
    └── 08_full_pipeline.ipynb
```

## 4. Usage

### Notebooks (recommended for interactive work)

Run in order:

1. `01_analyze_dataset.ipynb` — scans the dataset and writes `outputs/dataset_info.json`.
2. `02_preprocess_landmarks.ipynb` — MediaPipe Holistic → `outputs/landmarks/*.npy`.
3. `03_compress_3d_poses.ipynb` — SignLLM 2D→3D compression + 70/15/15 splits.
4. `04_build_model.ipynb` — build the Transformer, sanity-check forward pass.
5. `05_train_model.ipynb` — training with RL loss + PLC + early stopping.
6. `06_evaluate_model.ipynb` — DTW, BLEU-1..4, ROUGE on the test split.
7. `07_inference_demo.ipynb` — text → pose video, interactive widget.
8. `08_full_pipeline.ipynb` — re-runs all 7 stages end-to-end.

### CLI

```bash
python run_pipeline.py --mode all
python run_pipeline.py --mode preprocess
python run_pipeline.py --mode train
python run_pipeline.py --mode evaluate
python run_pipeline.py --mode inference --text "salam"
```

## 5. Expected outputs

```
outputs/
├── dataset_info.json
├── class_distribution.png
├── sample_frames.png
├── landmarks/*.npy
├── compressed_poses/*.npy
├── splits.json
├── checkpoints/best.h5
├── training_curves.png
├── training_history.json
├── evaluation_report.json
└── demo_videos/*.mp4
```

Typical metric ranges on a small MoSL dataset: **DTW < 2.0**, **BLEU-1 > 0.25**.

## 6. Troubleshooting

| Symptom | Fix |
|---|---|
| `FileNotFoundError: config.yaml` | Run notebooks from `notebooks/` or set `cwd` to the project root. |
| `The least populated class in y has only 1 member` | Stratified split requires ≥2 samples per class — either drop singletons or disable `stratify`. |
| MediaPipe returns all zeros | Lower `min_detection_confidence` to 0.3 or set `model_complexity: 2`. |
| CUDA OOM during training | Reduce `model.embedding_dim` to 128 or `training.batch_size` to 4. |
| `ModuleNotFoundError: mosl_utils` | The notebook bootstrap adds the project root to `sys.path` — make sure the notebook is under `notebooks/`. |
| Video writer fails | `pip install imageio-ffmpeg` and retry. |

## 7. References

- Fang et al., *SignLLM: Sign Language Production Large Language Model*, arXiv:2405.10718 (2024).
- Ben Zaid et al., *A MoSL dataset*, Data in Brief 64 (2026).
