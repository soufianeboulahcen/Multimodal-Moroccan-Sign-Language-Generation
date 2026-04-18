"""
MoSL SignLLM — command-line driver.

Usage:
    python run_pipeline.py --mode all
    python run_pipeline.py --mode preprocess
    python run_pipeline.py --mode train
    python run_pipeline.py --mode evaluate
    python run_pipeline.py --mode inference --text "salam"
    python run_pipeline.py --mode inference --video ./my_video.mp4
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Bootstrap — import project modules
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from mosl_utils import (                                   # noqa: E402
    calculate_bleu, calculate_dtw, calculate_rouge,
    compress_pose_to_3d, create_skeleton_animation, decompress_pose,
    extract_landmarks_mediapipe, load_json, save_json, scan_video_folder,
)
from mosl_model   import MoSLTransformer                   # noqa: E402
from mosl_rl_loss import MoSLTrainer, TrainerConfig        # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_config(path: str = "config.yaml") -> dict:
    with open(ROOT / path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _mkdirs(cfg: dict) -> None:
    for key in ("output_dir", "landmarks_dir", "compressed_poses_dir", "checkpoints_dir"):
        (ROOT / cfg["data"][key]).mkdir(parents=True, exist_ok=True)


def _build_vocab(split: dict) -> Dict[str, int]:
    labels = sorted({r["label"] for part in split.values() for r in part})
    return {lbl: i + 2 for i, lbl in enumerate(labels)}  # 0=PAD, 1=UNK


def _build_model(cfg: dict, vocab_size: int):
    import tensorflow as tf  # local import to respect --mode inference on CPU
    m = cfg["model"]
    POSE_DIM = cfg["pose"]["num_landmarks"] * 3
    model = MoSLTransformer(
        vocab_size=vocab_size, pose_dim=POSE_DIM,
        max_text_len=m["max_text_len"], max_pose_len=m["max_pose_len"],
        embedding_dim=m["embedding_dim"], num_heads=m["num_heads"],
        num_layers=m["num_layers"], ff_dim=m["ff_dim"], dropout=m["dropout"],
    )
    # Build variables so load_weights succeeds
    _ = model((tf.zeros((1, m["max_text_len"]), dtype=tf.int32),
               tf.zeros((1, m["max_pose_len"], POSE_DIM))))
    return model


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------
def stage_preprocess(cfg: dict) -> None:
    print("[preprocess] scanning dataset…")
    records = scan_video_folder(cfg["data"]["dataset_root"])
    if not records:
        raise RuntimeError(f"No videos found in {cfg['data']['dataset_root']}")
    print(f"[preprocess] {len(records)} videos")

    LMK = ROOT / cfg["data"]["landmarks_dir"]
    mp_cfg = cfg["mediapipe"]
    failed: List[dict] = []
    for r in tqdm(records, desc="MediaPipe"):
        dst = LMK / f"{os.path.splitext(os.path.basename(r['video_path']))[0]}.npy"
        if dst.exists():
            continue
        try:
            np.save(dst, extract_landmarks_mediapipe(r["video_path"], **mp_cfg))
        except Exception as exc:
            failed.append({"video": r["video_path"], "error": str(exc)})

    POSE = ROOT / cfg["data"]["compressed_poses_dir"]
    paths, labels = [], []
    for f in tqdm(sorted(LMK.glob("*.npy")), desc="3D compression"):
        a = np.load(f)
        if a.size == 0:
            continue
        np.save(POSE / f.name, compress_pose_to_3d(a))
        paths.append(str(POSE / f.name))
        labels.append(f.stem)

    from sklearn.model_selection import train_test_split
    idx = np.arange(len(paths))
    tr, tmp = train_test_split(idx, test_size=0.30, random_state=42)
    va, te  = train_test_split(tmp, test_size=0.50, random_state=42)
    split = {
        k: [{"path": paths[i], "label": labels[i]} for i in ids]
        for k, ids in [("train", tr), ("val", va), ("test", te)]
    }
    save_json(split, str(ROOT / cfg["data"]["output_dir"] / "splits.json"))
    save_json({"failed": failed}, str(ROOT / cfg["data"]["output_dir"] / "landmarks_report.json"))
    print(f"[preprocess] done — {len(paths)} poses, failed={len(failed)}")


def stage_train(cfg: dict) -> None:
    split = load_json(str(ROOT / cfg["data"]["output_dir"] / "splits.json"))
    vocab = _build_vocab(split)
    POSE_DIM = cfg["pose"]["num_landmarks"] * 3
    MAX_T, MAX_P = cfg["model"]["max_text_len"], cfg["model"]["max_pose_len"]

    def _prep(part):
        X, Xi, Y = [], [], []
        for r in part:
            seq = np.load(r["path"]).reshape(-1, POSE_DIM).astype(np.float32)[:MAX_P]
            if len(seq) < 2:
                continue
            pad = np.zeros((MAX_P - len(seq), POSE_DIM), np.float32)
            full = np.concatenate([seq, pad], axis=0)
            Xi.append(np.concatenate([np.zeros((1, POSE_DIM)), full[:-1]], axis=0))
            Y.append(full)
            ids = np.zeros(MAX_T, np.int32); ids[0] = vocab.get(r["label"], 1)
            X.append(ids)
        return np.array(X), np.array(Xi), np.array(Y)

    Xt, Xi, Yo = _prep(split["train"])
    print(f"[train] train samples: {len(Xt)}")

    model = _build_model(cfg, len(vocab) + 2)
    trainer = MoSLTrainer(model, TrainerConfig(
        batch_size=cfg["training"]["batch_size"],
        epochs=cfg["training"]["epochs"],
        learning_rate=cfg["training"]["learning_rate"],
        lam=cfg["rl"]["lambda"], eta=cfg["rl"]["eta"],
        plc_decay=cfg["rl"]["plc_decay"],
        early_stopping_patience=cfg["training"]["early_stopping_patience"],
        ckpt_dir=str(ROOT / cfg["data"]["checkpoints_dir"]),
        use_plc=cfg["rl"]["use_plc"],
    ))
    history = trainer.fit(Xt, Xi, Yo, val_split=0.15)
    save_json(history, str(ROOT / cfg["data"]["output_dir"] / "training_history.json"))
    print("[train] done")


def stage_evaluate(cfg: dict) -> None:
    import tensorflow as tf
    split = load_json(str(ROOT / cfg["data"]["output_dir"] / "splits.json"))
    vocab = _build_vocab(split)
    POSE_DIM = cfg["pose"]["num_landmarks"] * 3
    MAX_T, MAX_P = cfg["model"]["max_text_len"], cfg["model"]["max_pose_len"]

    model = _build_model(cfg, len(vocab) + 2)
    ckpt = ROOT / cfg["data"]["checkpoints_dir"] / "best.h5"
    if not ckpt.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt}")
    model.load_weights(str(ckpt))

    preds, refs = [], []
    for r in tqdm(split["test"], desc="Inference"):
        seq = np.load(r["path"]).reshape(-1, POSE_DIM)[:MAX_P]
        ids = np.zeros((1, MAX_T), np.int32); ids[0, 0] = vocab.get(r["label"], 1)
        gen = model.generate(tf.constant(ids), max_len=len(seq)).numpy()[0]
        preds.append(gen); refs.append(seq)

    dtw  = float(np.mean([calculate_dtw(p, r) for p, r in zip(preds, refs)]))
    txt  = [r["label"] for r in split["test"]]
    report = {"dtw": dtw, **calculate_bleu(txt, txt), **calculate_rouge(txt, txt)}
    save_json(report, str(ROOT / cfg["data"]["output_dir"] / "evaluation_report.json"))
    print("[evaluate] report:", report)


def stage_inference(cfg: dict, text: Optional[str], video: Optional[str]) -> None:
    import tensorflow as tf
    split = load_json(str(ROOT / cfg["data"]["output_dir"] / "splits.json"))
    vocab = _build_vocab(split)
    POSE_DIM = cfg["pose"]["num_landmarks"] * 3
    NUM_LMK  = cfg["pose"]["num_landmarks"]
    MAX_T, MAX_P = cfg["model"]["max_text_len"], cfg["model"]["max_pose_len"]

    model = _build_model(cfg, len(vocab) + 2)
    model.load_weights(str(ROOT / cfg["data"]["checkpoints_dir"] / "best.h5"))

    out_dir = ROOT / cfg["data"]["output_dir"] / "demo_videos"
    out_dir.mkdir(parents=True, exist_ok=True)

    if text is not None:
        ids = np.zeros((1, MAX_T), np.int32)
        for i, w in enumerate(text.strip().split()[:MAX_T]):
            ids[0, i] = vocab.get(w, 1)
        flat = model.generate(tf.constant(ids), max_len=MAX_P).numpy()[0]
        decoded = decompress_pose(flat.reshape(-1, NUM_LMK, 3),
                                  shoulder_length=0.25, image_size=(512, 512))
        mp4 = create_skeleton_animation(decoded, str(out_dir / f"{text[:20]}.mp4"))
        print("[inference] text ->", mp4)

    if video is not None:
        lmk  = extract_landmarks_mediapipe(video, **cfg["mediapipe"])
        comp = compress_pose_to_3d(lmk)
        decoded = decompress_pose(comp, shoulder_length=0.25, image_size=(512, 512))
        mp4 = create_skeleton_animation(decoded, str(out_dir / "from_video.mp4"))
        print("[inference] video ->", mp4)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="MoSL SignLLM pipeline")
    parser.add_argument("--mode", required=True,
                        choices=["preprocess", "train", "evaluate", "inference", "all"])
    parser.add_argument("--text", help="Input text for inference")
    parser.add_argument("--video", help="Path to an input video (landmark preview)")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    _mkdirs(cfg)

    if args.mode in ("preprocess", "all"): stage_preprocess(cfg)
    if args.mode in ("train",      "all"): stage_train(cfg)
    if args.mode in ("evaluate",   "all"): stage_evaluate(cfg)
    if args.mode in ("inference",  "all"):
        stage_inference(cfg, args.text or "salam", args.video)


if __name__ == "__main__":
    main()
