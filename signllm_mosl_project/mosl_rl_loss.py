"""
Reinforcement Learning loss and Priority Learning Channel (PLC) for MoSL.

Implements the training machinery described in SignLLM (Fang et al., 2024):
    * RLLoss - reward-weighted MSE
    * PriorityLearningChannel - importance sampling probabilities
    * MoSLTrainer - glue layer that combines both with a tf.keras.Model

Formulas (paper adaptation):
    reward(i)    = -1/N * Σ_n (y_n - ŷ_n)²
    P(i)         = r(i)^η / Σ_j r(j)^η        with η = 0.7
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Reward helpers
# ---------------------------------------------------------------------------
def compute_reward(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    """
    Per-sample reward = -mean squared error across time / pose dims.

    Args:
        y_true: (B, T, D)
        y_pred: (B, T, D)

    Returns:
        (B,) tensor of rewards. Higher is better (reward = -MSE).
    """
    mse = tf.reduce_mean(tf.square(y_true - y_pred), axis=[1, 2])
    return -mse


def compute_sampling_probabilities(rewards: np.ndarray, eta: float = 0.7) -> np.ndarray:
    """
    Priority-Learning-Channel sampling probabilities.

    P(i) = r(i)^η / Σ_j r(j)^η

    Rewards are shifted to be non-negative before exponentiation so the
    formula is well-defined (paper applies it on an already-positive
    transformed reward).
    """
    r = np.asarray(rewards, dtype=np.float64)
    r = r - r.min() + 1e-8
    pr = np.power(r, eta)
    total = pr.sum()
    if total <= 0 or not np.isfinite(total):
        return np.full_like(r, 1.0 / max(len(r), 1))
    return (pr / total).astype(np.float64)


# ---------------------------------------------------------------------------
# RL Loss
# ---------------------------------------------------------------------------
class RLLoss(tf.keras.losses.Loss):
    """
    Reward-weighted MSE.

    loss = Σ w_i * MSE(y_true_i, y_pred_i)

    where w_i = softmax(reward_i * λ) can be supplied externally (via the
    `sample_weight` kwarg of fit/train_on_batch) or computed on the fly
    from the current prediction.
    """

    def __init__(self, lam: float = 1.0, name: str = "rl_loss", **kwargs):
        super().__init__(name=name, **kwargs)
        self.lam = float(lam)

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        per_sample_mse = tf.reduce_mean(tf.square(y_true - y_pred), axis=[1, 2])
        reward = -per_sample_mse                          # higher = better
        w = tf.nn.softmax(reward * self.lam)              # differentiable weights
        return tf.reduce_sum(w * per_sample_mse)


# ---------------------------------------------------------------------------
# Priority Learning Channel
# ---------------------------------------------------------------------------
@dataclass
class PriorityLearningChannel:
    """
    Keeps a running reward per sample and produces sampling probabilities.

    Attributes:
        num_samples: dataset size
        eta: exponent η in P(i) = r(i)^η / Σ r(j)^η
        decay: EMA decay for the stored rewards
    """
    num_samples: int
    eta: float = 0.7
    decay: float = 0.9
    rewards: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.rewards = np.zeros(self.num_samples, dtype=np.float64)

    # -- reward management -----------------------------------------------------
    def update(self, indices: np.ndarray, new_rewards: np.ndarray) -> None:
        """EMA update for the stored rewards of the given sample indices."""
        indices     = np.asarray(indices)
        new_rewards = np.asarray(new_rewards, dtype=np.float64)
        self.rewards[indices] = (
            self.decay * self.rewards[indices] + (1.0 - self.decay) * new_rewards
        )

    def probabilities(self) -> np.ndarray:
        return compute_sampling_probabilities(self.rewards, self.eta)

    # -- sampling --------------------------------------------------------------
    def sample_batch(self, batch_size: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        rng = rng or np.random.default_rng()
        p = self.probabilities()
        return rng.choice(self.num_samples, size=batch_size, replace=False, p=p)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------
@dataclass
class TrainerConfig:
    batch_size: int      = 8
    epochs: int          = 50
    learning_rate: float = 1e-4
    lam: float           = 1.0
    eta: float           = 0.7
    plc_decay: float     = 0.9
    early_stopping_patience: int = 5
    ckpt_dir: str        = "checkpoints"
    use_plc: bool        = True


class MoSLTrainer:
    """
    Orchestrates training with RL loss + PLC sampling + early stopping.

    Usage:
        trainer = MoSLTrainer(model, config)
        history = trainer.fit(X_text, X_pose_in, Y_pose_out, val_split=0.15)
    """

    def __init__(self, model: tf.keras.Model, config: TrainerConfig) -> None:
        self.model = model
        self.cfg   = config
        self.loss_fn = RLLoss(lam=config.lam)
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=config.learning_rate)
        self.history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}
        os.makedirs(config.ckpt_dir, exist_ok=True)

    # -- single step -----------------------------------------------------------
    @tf.function
    def _train_step(self, text_ids, pose_in, pose_out):
        with tf.GradientTape() as tape:
            y_pred = self.model((text_ids, pose_in), training=True)
            loss = self.loss_fn(pose_out, y_pred)
        grads = tape.gradient(loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))
        per_sample_mse = tf.reduce_mean(tf.square(pose_out - y_pred), axis=[1, 2])
        return loss, per_sample_mse

    @tf.function
    def _eval_step(self, text_ids, pose_in, pose_out):
        y_pred = self.model((text_ids, pose_in), training=False)
        return self.loss_fn(pose_out, y_pred)

    # -- training loop ---------------------------------------------------------
    def fit(
        self,
        text_ids: np.ndarray,
        pose_in: np.ndarray,
        pose_out: np.ndarray,
        val_split: float = 0.15,
        shuffle: bool = True,
    ) -> Dict[str, List[float]]:
        n = len(text_ids)
        idx = np.arange(n)
        if shuffle:
            np.random.shuffle(idx)
        split = int(n * (1.0 - val_split))
        train_idx, val_idx = idx[:split], idx[split:]

        plc = PriorityLearningChannel(
            num_samples=len(train_idx),
            eta=self.cfg.eta,
            decay=self.cfg.plc_decay,
        )
        rng = np.random.default_rng(42)

        best_val = float("inf")
        patience = 0

        for ep in range(1, self.cfg.epochs + 1):
            # -- train
            if self.cfg.use_plc:
                perm = plc.sample_batch(len(train_idx), rng)
                order = train_idx[perm]
            else:
                order = rng.permutation(train_idx)

            losses: List[float] = []
            for s in tqdm(range(0, len(order), self.cfg.batch_size),
                          desc=f"Epoch {ep}/{self.cfg.epochs}",
                          leave=False):
                batch_idx_local = perm[s:s + self.cfg.batch_size] if self.cfg.use_plc \
                                  else np.arange(s, min(s + self.cfg.batch_size, len(order)))
                batch_idx = order[s:s + self.cfg.batch_size]
                loss, mse_vec = self._train_step(
                    tf.constant(text_ids[batch_idx]),
                    tf.constant(pose_in[batch_idx]),
                    tf.constant(pose_out[batch_idx]),
                )
                losses.append(float(loss))
                if self.cfg.use_plc:
                    plc.update(batch_idx_local, -mse_vec.numpy())

            train_loss = float(np.mean(losses)) if losses else float("nan")

            # -- val
            vls: List[float] = []
            for s in range(0, len(val_idx), self.cfg.batch_size):
                b = val_idx[s:s + self.cfg.batch_size]
                vls.append(float(self._eval_step(
                    tf.constant(text_ids[b]),
                    tf.constant(pose_in[b]),
                    tf.constant(pose_out[b]),
                )))
            val_loss = float(np.mean(vls)) if vls else float("nan")

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            print(f"[Epoch {ep}] train={train_loss:.5f}  val={val_loss:.5f}")

            # -- early stopping
            if val_loss < best_val:
                best_val = val_loss
                patience = 0
                self.model.save_weights(os.path.join(self.cfg.ckpt_dir, "best.h5"))
            else:
                patience += 1
                if patience >= self.cfg.early_stopping_patience:
                    print(f"Early stopping at epoch {ep} (patience={patience}).")
                    break

        return self.history


if __name__ == "__main__":  # pragma: no cover
    print(compute_sampling_probabilities(np.array([-1.0, -0.5, -0.1, -0.3])))
