"""
Transformer Text-to-Pose model for Moroccan Sign Language production.

Implements:
  * PositionalEncoding, TransformerEncoder, TransformerDecoder
  * MoSLTransformer           - seq2seq text -> pose
  * MLSF_MoSL                 - Multi-Language Switching Framework
  * Prompt2LangGloss_MoSL     - Prompt -> gloss -> pose branch
  * save_model / load_model helpers

All classes are implemented in TensorFlow / Keras to match the project
requirements.
"""

from __future__ import annotations

import json
import os
from typing import Dict, Optional, Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers


# ---------------------------------------------------------------------------
# Positional encoding
# ---------------------------------------------------------------------------
class PositionalEncoding(layers.Layer):
    """Sinusoidal positional encoding (Vaswani et al., 2017)."""

    def __init__(self, max_len: int, d_model: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self.max_len = max_len
        self.d_model = d_model
        pe = np.zeros((max_len, d_model), dtype=np.float32)
        position = np.arange(max_len)[:, None]
        div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))
        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term)
        self.pe = tf.constant(pe[None, :, :])

    def call(self, x: tf.Tensor) -> tf.Tensor:
        return x + self.pe[:, : tf.shape(x)[1], :]

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"max_len": self.max_len, "d_model": self.d_model})
        return cfg


# ---------------------------------------------------------------------------
# Encoder / Decoder blocks
# ---------------------------------------------------------------------------
class TransformerEncoder(layers.Layer):
    """Standard post-LN Transformer encoder block."""

    def __init__(self, d_model: int, num_heads: int, ff_dim: int,
                 dropout: float = 0.1, **kwargs) -> None:
        super().__init__(**kwargs)
        self.mha = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model)
        self.ffn = tf.keras.Sequential([
            layers.Dense(ff_dim, activation="relu"),
            layers.Dense(d_model),
        ])
        self.ln1 = layers.LayerNormalization(epsilon=1e-6)
        self.ln2 = layers.LayerNormalization(epsilon=1e-6)
        self.drop1 = layers.Dropout(dropout)
        self.drop2 = layers.Dropout(dropout)

    def call(self, x, training=False, mask=None):
        attn = self.mha(x, x, attention_mask=mask, training=training)
        x = self.ln1(x + self.drop1(attn, training=training))
        ffn = self.ffn(x, training=training)
        return self.ln2(x + self.drop2(ffn, training=training))


class TransformerDecoder(layers.Layer):
    """Decoder block with self-attn + cross-attn to the encoder memory."""

    def __init__(self, d_model: int, num_heads: int, ff_dim: int,
                 dropout: float = 0.1, **kwargs) -> None:
        super().__init__(**kwargs)
        self.mha_self  = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model)
        self.mha_cross = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model)
        self.ffn = tf.keras.Sequential([
            layers.Dense(ff_dim, activation="relu"),
            layers.Dense(d_model),
        ])
        self.ln1 = layers.LayerNormalization(epsilon=1e-6)
        self.ln2 = layers.LayerNormalization(epsilon=1e-6)
        self.ln3 = layers.LayerNormalization(epsilon=1e-6)
        self.drop1 = layers.Dropout(dropout)
        self.drop2 = layers.Dropout(dropout)
        self.drop3 = layers.Dropout(dropout)

    def call(self, x, enc_out, training=False, causal_mask=None, padding_mask=None):
        a = self.mha_self(x, x, attention_mask=causal_mask, training=training)
        x = self.ln1(x + self.drop1(a, training=training))
        c = self.mha_cross(x, enc_out, attention_mask=padding_mask, training=training)
        x = self.ln2(x + self.drop2(c, training=training))
        f = self.ffn(x, training=training)
        return self.ln3(x + self.drop3(f, training=training))


def _causal_mask(size: int) -> tf.Tensor:
    m = 1 - tf.linalg.band_part(tf.ones((size, size)), -1, 0)
    return tf.cast(m == 0, tf.bool)


# ---------------------------------------------------------------------------
# Main MoSL Transformer
# ---------------------------------------------------------------------------
class MoSLTransformer(tf.keras.Model):
    """
    Text -> Pose Transformer for MoSL.

    The encoder consumes tokenised text (token ids), the decoder regresses a
    pose sequence of shape (T, pose_dim) where pose_dim = 543 * 3.
    """

    def __init__(
        self,
        vocab_size: int,
        pose_dim: int = 543 * 3,
        max_text_len: int = 64,
        max_pose_len: int = 150,
        embedding_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 4,
        ff_dim: int = 1024,
        dropout: float = 0.1,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.vocab_size   = vocab_size
        self.pose_dim     = pose_dim
        self.max_text_len = max_text_len
        self.max_pose_len = max_pose_len
        self.d_model      = embedding_dim

        self.text_emb   = layers.Embedding(vocab_size, embedding_dim, mask_zero=True)
        self.text_pe    = PositionalEncoding(max_text_len, embedding_dim)
        self.pose_proj  = layers.Dense(embedding_dim)
        self.pose_pe    = PositionalEncoding(max_pose_len, embedding_dim)

        self.encoders = [TransformerEncoder(embedding_dim, num_heads, ff_dim, dropout)
                         for _ in range(num_layers)]
        self.decoders = [TransformerDecoder(embedding_dim, num_heads, ff_dim, dropout)
                         for _ in range(num_layers)]
        self.out_proj = layers.Dense(pose_dim)

    # ---- forward ---------------------------------------------------------
    def encode(self, text_ids: tf.Tensor, training: bool = False) -> tf.Tensor:
        x = self.text_emb(text_ids)
        x = self.text_pe(x)
        for enc in self.encoders:
            x = enc(x, training=training)
        return x

    def decode(self, pose_in: tf.Tensor, enc_out: tf.Tensor,
               training: bool = False) -> tf.Tensor:
        x = self.pose_proj(pose_in)
        x = self.pose_pe(x)
        cmask = _causal_mask(tf.shape(x)[1])
        for dec in self.decoders:
            x = dec(x, enc_out, training=training, causal_mask=cmask)
        return self.out_proj(x)

    def call(self, inputs, training: bool = False):
        text_ids, pose_in = inputs
        enc_out = self.encode(text_ids, training=training)
        return self.decode(pose_in, enc_out, training=training)

    # ---- autoregressive inference ---------------------------------------
    def generate(self, text_ids: tf.Tensor, max_len: Optional[int] = None) -> tf.Tensor:
        max_len = max_len or self.max_pose_len
        enc_out = self.encode(text_ids, training=False)
        B = tf.shape(text_ids)[0]
        seq = tf.zeros((B, 1, self.pose_dim), dtype=tf.float32)
        for _ in range(max_len):
            out = self.decode(seq, enc_out, training=False)
            seq = tf.concat([seq, out[:, -1:, :]], axis=1)
        return seq[:, 1:, :]


# ---------------------------------------------------------------------------
# Multi-Language Switching Framework (MLSF)
# ---------------------------------------------------------------------------
class MLSF_MoSL(tf.keras.Model):
    """
    Multi-Language Switching Framework.

    Routes the input sentence through a language-specific Transformer then
    projects to the shared pose space. For a mono-lingual MoSL setup we keep
    a single branch; additional branches can be added via `add_branch`.
    """

    def __init__(self, default_lang: str = "mosl", **kwargs) -> None:
        super().__init__(**kwargs)
        self.default_lang: str = default_lang
        self.branches: Dict[str, MoSLTransformer] = {}

    def add_branch(self, lang: str, model: MoSLTransformer) -> None:
        self.branches[lang] = model

    def call(self, inputs, lang: Optional[str] = None, training: bool = False):
        lang = lang or self.default_lang
        if lang not in self.branches:
            raise KeyError(f"Unknown lang '{lang}'. Available: {list(self.branches)}")
        return self.branches[lang](inputs, training=training)


# ---------------------------------------------------------------------------
# Prompt2LangGloss branch
# ---------------------------------------------------------------------------
class Prompt2LangGloss_MoSL(tf.keras.Model):
    """
    Prompt -> Gloss -> Pose pipeline, MoSL variant.

    Attributes:
        MoSL: language identifier tag used by MLSF when routing.
    """

    MoSL = "mosl"

    def __init__(
        self,
        vocab_size: int,
        gloss_vocab_size: int,
        pose_dim: int = 543 * 3,
        max_prompt_len: int = 64,
        max_gloss_len: int = 32,
        max_pose_len: int = 150,
        embedding_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 4,
        ff_dim: int = 1024,
        dropout: float = 0.1,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        # Prompt -> gloss (text classifier/seq2seq head)
        self.prompt_encoder = tf.keras.Sequential([
            layers.Embedding(vocab_size, embedding_dim, mask_zero=True),
            PositionalEncoding(max_prompt_len, embedding_dim),
        ])
        self.prompt_stack = [TransformerEncoder(embedding_dim, num_heads, ff_dim, dropout)
                             for _ in range(num_layers)]
        self.gloss_head = layers.Dense(gloss_vocab_size)

        # Gloss -> pose (mini seq2seq)
        self.text_to_pose = MoSLTransformer(
            vocab_size=gloss_vocab_size,
            pose_dim=pose_dim,
            max_text_len=max_gloss_len,
            max_pose_len=max_pose_len,
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            ff_dim=ff_dim,
            dropout=dropout,
        )

    def call(self, inputs, training: bool = False):
        prompt_ids, gloss_ids, pose_in = inputs
        x = self.prompt_encoder(prompt_ids)
        for blk in self.prompt_stack:
            x = blk(x, training=training)
        gloss_logits = self.gloss_head(x)  # (B, L_prompt, V_gloss)
        pose_pred = self.text_to_pose((gloss_ids, pose_in), training=training)
        return gloss_logits, pose_pred


# ---------------------------------------------------------------------------
# Save / load helpers
# ---------------------------------------------------------------------------
def save_model(model: tf.keras.Model, path: str, meta: Optional[dict] = None) -> None:
    """Persist weights + metadata (optimizer state is not saved)."""
    os.makedirs(path, exist_ok=True)
    model.save_weights(os.path.join(path, "weights.h5"))
    if meta is not None:
        with open(os.path.join(path, "meta.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=2)


def load_model(model: tf.keras.Model, path: str) -> Tuple[tf.keras.Model, dict]:
    """
    Load previously saved weights. The caller must pass an already-built model
    instance with matching architecture. Returns (model, meta).
    """
    model.load_weights(os.path.join(path, "weights.h5"))
    meta_path = os.path.join(path, "meta.json")
    meta = {}
    if os.path.isfile(meta_path):
        with open(meta_path, encoding="utf-8") as fh:
            meta = json.load(fh)
    return model, meta


if __name__ == "__main__":  # pragma: no cover — tiny sanity check
    tf.keras.utils.set_random_seed(0)
    m = MoSLTransformer(vocab_size=100, pose_dim=30, max_text_len=16, max_pose_len=24,
                        embedding_dim=32, num_heads=4, num_layers=2, ff_dim=64)
    txt = tf.constant([[1, 2, 3, 4, 0, 0]], dtype=tf.int32)
    pose = tf.zeros((1, 10, 30))
    print(m((txt, pose), training=False).shape)
