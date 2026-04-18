"""
MoSL utility module.

Provides landmark extraction (MediaPipe Holistic), 2D->3D compression
following the SignLLM paper (Fang et al., 2024), visualization helpers,
and evaluation metrics (BLEU, ROUGE, DTW) for Moroccan Sign Language
production.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple

import cv2
import imageio
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
from tqdm import tqdm


# Number of MediaPipe Holistic landmarks per source
NUM_POSE_LMK  = 33
NUM_HAND_LMK  = 21
NUM_FACE_LMK  = 468
TOTAL_LMK     = NUM_POSE_LMK + 2 * NUM_HAND_LMK + NUM_FACE_LMK  # 543


# ---------------------------------------------------------------------------
# Landmark extraction
# ---------------------------------------------------------------------------
def extract_landmarks_mediapipe(
    video_path: str,
    static_image_mode: bool = False,
    model_complexity: int = 1,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
    max_frames: Optional[int] = None,
) -> np.ndarray:
    """
    Run MediaPipe Holistic on a video and return a landmark tensor.

    Args:
        video_path: path to the .mp4/.avi file
        static_image_mode: MediaPipe flag (False = track across frames)
        model_complexity: 0, 1 or 2 (2 is slowest/most accurate)
        min_detection_confidence: threshold for person detection
        min_tracking_confidence: threshold for landmark tracking
        max_frames: optional cap on number of frames processed

    Returns:
        ndarray of shape (T, 543, 3) with (x, y, z). Missing detections
        are filled with zeros. x, y are normalised to [0, 1] by MediaPipe.

    Raises:
        FileNotFoundError: if video_path does not exist
        RuntimeError: if cv2 cannot open the file
    """
    if not os.path.isfile(video_path):
        raise FileNotFoundError(video_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"cv2.VideoCapture failed to open {video_path}")

    holistic = mp.solutions.holistic.Holistic(
        static_image_mode=static_image_mode,
        model_complexity=model_complexity,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )

    frames_landmarks: List[np.ndarray] = []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if max_frames is not None and frame_idx >= max_frames:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(rgb)
        frames_landmarks.append(_pack_holistic_result(results))
        frame_idx += 1

    cap.release()
    holistic.close()

    if not frames_landmarks:
        return np.zeros((0, TOTAL_LMK, 3), dtype=np.float32)
    return np.stack(frames_landmarks, axis=0).astype(np.float32)


def _pack_holistic_result(results) -> np.ndarray:
    """Flatten MediaPipe Holistic result into (543, 3) with zero fill."""
    out = np.zeros((TOTAL_LMK, 3), dtype=np.float32)

    def _fill(lmks, offset: int, count: int) -> None:
        if lmks is None:
            return
        for i, lm in enumerate(lmks.landmark[:count]):
            out[offset + i] = (lm.x, lm.y, getattr(lm, "z", 0.0))

    _fill(results.pose_landmarks, 0, NUM_POSE_LMK)
    _fill(results.left_hand_landmarks,  NUM_POSE_LMK, NUM_HAND_LMK)
    _fill(results.right_hand_landmarks, NUM_POSE_LMK + NUM_HAND_LMK, NUM_HAND_LMK)
    _fill(results.face_landmarks, NUM_POSE_LMK + 2 * NUM_HAND_LMK, NUM_FACE_LMK)
    return out


# ---------------------------------------------------------------------------
# 2D -> 3D compression (SignLLM section 3.2 adaptation)
# ---------------------------------------------------------------------------
# SignLLM compresses a 2D landmark sequence into a normalised 3D representation
# by using an anatomical reference length L = sqrt((ax-bx)^2 + (ay-by)^2) where
# (a, b) are two stable joints (here: shoulders). The representation is
# (x, y, z) with z derived from relative motion and scaled by 1/L to make
# the representation invariant to distance/zoom.


def _shoulder_length(frame_lmk: np.ndarray) -> float:
    """Distance between left (11) and right (12) pose landmarks."""
    a, b = frame_lmk[11, :2], frame_lmk[12, :2]
    return float(np.linalg.norm(a - b) + 1e-6)


def compress_pose_to_3d(landmarks_2d: np.ndarray) -> np.ndarray:
    """
    Compress a raw landmark sequence to the SignLLM-style 3D representation.

    Args:
        landmarks_2d: ndarray (T, 543, 3) from MediaPipe.

    Returns:
        ndarray (T, 543, 3) normalised such that:
            * origin = shoulder midpoint (pose idx 11/12)
            * unit  = inter-shoulder distance L
            * z uses MediaPipe's relative depth (kept, rescaled by 1/L).
    """
    if landmarks_2d.ndim != 3 or landmarks_2d.shape[1] != TOTAL_LMK:
        raise ValueError(f"Expected shape (T, {TOTAL_LMK}, 3), got {landmarks_2d.shape}")

    out = np.zeros_like(landmarks_2d, dtype=np.float32)
    for t in range(landmarks_2d.shape[0]):
        frame = landmarks_2d[t]
        L = _shoulder_length(frame)
        mid = 0.5 * (frame[11] + frame[12])
        centred = frame - mid
        out[t] = centred / L
    return out


def decompress_pose(
    compressed_pose: np.ndarray,
    shoulder_length: float = 0.25,
    image_size: Tuple[int, int] = (512, 512),
) -> np.ndarray:
    """
    Invert compress_pose_to_3d() for visualisation.

    Args:
        compressed_pose: (T, 543, 3)
        shoulder_length: scale factor L to re-apply (0.25 = ~25% of image width)
        image_size: (H, W) used to place the skeleton at the centre

    Returns:
        (T, 543, 3) in absolute pixel coordinates.
    """
    H, W = image_size
    centre = np.array([0.5, 0.5, 0.0], dtype=np.float32)
    denorm = compressed_pose * shoulder_length + centre
    denorm[..., 0] *= W
    denorm[..., 1] *= H
    return denorm


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------
# Simple skeleton connections for rendering (subset of MediaPipe edges)
POSE_EDGES = [(11, 13), (13, 15), (12, 14), (14, 16), (11, 12), (23, 24),
              (11, 23), (12, 24)]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4),        # thumb
              (0, 5), (5, 6), (6, 7), (7, 8),        # index
              (5, 9), (9, 10), (10, 11), (11, 12),   # middle
              (9, 13), (13, 14), (14, 15), (15, 16), # ring
              (13, 17), (17, 18), (18, 19), (19, 20),# pinky
              (0, 17)]


def visualize_landmarks_on_frame(
    frame: np.ndarray,
    landmarks: np.ndarray,
    color: Tuple[int, int, int] = (0, 255, 0),
    radius: int = 2,
) -> np.ndarray:
    """
    Draw landmarks over a BGR frame.

    Args:
        frame: (H, W, 3) BGR uint8
        landmarks: (543, 3) with x, y in [0, 1] or pixel coords
        color: BGR tuple
        radius: circle radius in pixels

    Returns:
        Frame with landmarks drawn (a copy).
    """
    out = frame.copy()
    H, W = out.shape[:2]
    max_xy = float(landmarks[:, :2].max()) if landmarks.size else 0.0
    for p in landmarks:
        x, y = p[0], p[1]
        if max_xy <= 1.0:  # normalised
            x, y = int(x * W), int(y * H)
        else:
            x, y = int(x), int(y)
        if 0 <= x < W and 0 <= y < H:
            cv2.circle(out, (x, y), radius, color, -1)
    return out


def create_skeleton_animation(
    pose_sequence: np.ndarray,
    output_path: str,
    fps: int = 25,
    canvas_size: Tuple[int, int] = (512, 512),
) -> str:
    """
    Render a (T, 543, 3) sequence as an mp4 of a wire-frame skeleton.

    Args:
        pose_sequence: landmark sequence (already decompressed to pixels).
        output_path: destination .mp4 path
        fps: playback frames per second
        canvas_size: (H, W) of the output video

    Returns:
        The output path (for chaining).
    """
    H, W = canvas_size
    writer = imageio.get_writer(output_path, fps=fps, codec="libx264")
    try:
        for frame_lmk in pose_sequence:
            canvas = np.zeros((H, W, 3), dtype=np.uint8)
            _draw_skeleton(canvas, frame_lmk)
            writer.append_data(canvas[:, :, ::-1])  # BGR -> RGB for imageio
    finally:
        writer.close()
    return output_path


def _draw_skeleton(canvas: np.ndarray, lmk: np.ndarray) -> None:
    H, W = canvas.shape[:2]

    def _xy(i: int) -> Tuple[int, int]:
        x, y = lmk[i, 0], lmk[i, 1]
        if float(lmk[:, :2].max()) <= 1.0:
            x, y = x * W, y * H
        return int(x), int(y)

    for a, b in POSE_EDGES:
        cv2.line(canvas, _xy(a), _xy(b), (200, 200, 200), 2)
    for base, edges in [(NUM_POSE_LMK, HAND_EDGES),
                        (NUM_POSE_LMK + NUM_HAND_LMK, HAND_EDGES)]:
        for a, b in edges:
            cv2.line(canvas, _xy(base + a), _xy(base + b), (0, 200, 255), 1)
    for p in lmk:
        x, y = int(p[0] * W) if p[:2].max() <= 1.0 else int(p[0]), \
               int(p[1] * H) if p[:2].max() <= 1.0 else int(p[1])
        if 0 <= x < W and 0 <= y < H:
            cv2.circle(canvas, (x, y), 2, (0, 255, 0), -1)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def calculate_bleu(
    pred: List[str],
    true: List[str],
    max_n: int = 4,
) -> Dict[str, float]:
    """
    Corpus-level BLEU-1..BLEU-n using NLTK.

    Args:
        pred: list of predicted strings (whitespace-tokenised internally)
        true: list of reference strings
        max_n: max n-gram order (default 4)

    Returns:
        dict {"bleu_1": .., "bleu_2": .., ...}
    """
    from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
    refs = [[s.split()] for s in true]
    hyps = [s.split() for s in pred]
    sf = SmoothingFunction().method1
    out: Dict[str, float] = {}
    for n in range(1, max_n + 1):
        weights = tuple([1.0 / n] * n + [0.0] * (max_n - n))
        out[f"bleu_{n}"] = float(corpus_bleu(refs, hyps, weights=weights,
                                             smoothing_function=sf))
    return out


def calculate_rouge(pred: List[str], true: List[str]) -> Dict[str, float]:
    """
    Average ROUGE-1, ROUGE-2, ROUGE-L F-scores with rouge_score.

    Returns dict with keys {'rouge1', 'rouge2', 'rougeL'}.
    """
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    agg = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    n = max(len(pred), 1)
    for p, t in zip(pred, true):
        s = scorer.score(t, p)
        for k in agg:
            agg[k] += s[k].fmeasure
    return {k: v / n for k, v in agg.items()}


def calculate_dtw(pred: np.ndarray, true: np.ndarray) -> float:
    """
    Dynamic Time Warping distance between two pose sequences.

    Args:
        pred: (T1, D) predicted sequence
        true: (T2, D) reference sequence

    Returns:
        Normalised DTW distance (lower is better).
    """
    from dtw import dtw
    p = np.asarray(pred).reshape(len(pred), -1)
    t = np.asarray(true).reshape(len(true), -1)
    alignment = dtw(p, t, keep_internals=False, distance_only=True)
    return float(alignment.distance) / max(len(p), len(t))


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------
def scan_video_folder(
    root: str,
    extensions: Tuple[str, ...] = (".mp4", ".avi", ".mov"),
) -> List[Dict[str, str]]:
    """
    Scan a folder recursively and return {video_path, label} pairs.

    The label is taken as the filename without extension.
    """
    out: List[Dict[str, str]] = []
    for dirpath, _, files in os.walk(root):
        for f in sorted(files):
            if f.lower().endswith(extensions):
                out.append({
                    "video_path": os.path.join(dirpath, f),
                    "label": os.path.splitext(f)[0],
                })
    return out


def save_json(obj, path: str) -> None:
    """Dump an object as pretty-printed JSON (UTF-8)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def get_device() -> str:
    """Return 'cuda' if a CUDA GPU is visible to TensorFlow, else 'cpu'."""
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices("GPU")
        return "cuda" if gpus else "cpu"
    except Exception:
        return "cpu"


if __name__ == "__main__":  # pragma: no cover
    print("mosl_utils module — device:", get_device())
