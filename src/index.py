"""Builds the E5 embedding cache the first time a corpus is used.

The vectors are too large to commit, so a fresh clone starts without them. Encoding matches
the research notebooks (same prefixes, 512-token window, L2-normalised, BEIR load order).
Work is saved in parts, so an interrupted build picks up where it stopped.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
from typing import Callable, List, Optional

import numpy as np

E5_MODEL = "intfloat/e5-base-v2"
EMB_TAG = "E5-base-v2"
PART_SIZE = 2048

Progress = Callable[[int, int], None]
EncodeFn = Callable[[List[str]], np.ndarray]


def pick_device() -> str:
    """``EMBED_DEVICE`` if set, otherwise the fastest device torch can see."""
    forced = os.environ.get("EMBED_DEVICE")
    if forced:
        return forced
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_encoder(device: Optional[str] = None):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(E5_MODEL, device=device or pick_device())
    model.max_seq_length = 512
    return model


def _e5_encode_fn() -> EncodeFn:
    device = pick_device()
    model = load_encoder(device)
    if device != "cpu":
        model.half()  # about 3x faster on a GPU, with near-identical vectors

    def encode(texts: List[str]) -> np.ndarray:
        return model.encode(texts, batch_size=64, normalize_embeddings=True,
                            convert_to_numpy=True, show_progress_bar=False)
    return encode


def _write_atomic(path: str, write: Callable[[str], None]) -> None:
    tmp = path + ".tmp"
    write(tmp)
    os.replace(tmp, path)


def _save_npy(path: str, arr: np.ndarray) -> None:
    def write(tmp: str) -> None:
        with open(tmp, "wb") as f:
            np.save(f, arr)
    _write_atomic(path, write)


def save_ids(path: str, ids: List[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)

    def write(tmp: str) -> None:
        with open(tmp, "w") as f:
            json.dump(ids, f)
    _write_atomic(path, write)


def ensure_embeddings(path: str, texts: List[str], prefix: str,
                      progress: Optional[Progress] = None,
                      encode: Optional[EncodeFn] = None) -> np.ndarray:
    """Return the vectors cached at ``path``, encoding ``texts`` into it if they are missing."""
    if os.path.exists(path):
        cached = np.load(path).astype("float32")
        if len(cached) != len(texts):
            raise ValueError(f"{path} holds {len(cached)} vectors for {len(texts)} texts. "
                             f"Delete it to rebuild.")
        return cached

    device = "" if encode else pick_device()
    digest = hashlib.md5("\0".join([E5_MODEL, device, prefix, *texts]).encode()).hexdigest()[:12]
    parts_dir = f"{path}.parts-{digest}"
    os.makedirs(parts_dir, exist_ok=True)

    parts = []
    if progress:
        progress(0, len(texts))
    for start in range(0, len(texts), PART_SIZE):
        part_path = os.path.join(parts_dir, f"{start:08d}.npy")
        if os.path.exists(part_path):
            part = np.load(part_path)
        else:
            encode = encode or _e5_encode_fn()
            part = encode([prefix + t for t in texts[start:start + PART_SIZE]]).astype("float32")
            if not np.isfinite(part).all():
                raise RuntimeError("The encoder produced invalid vectors. "
                                   "Set EMBED_DEVICE=cpu and run again.")
            _save_npy(part_path, part)
        parts.append(part)
        if progress:
            progress(min(start + PART_SIZE, len(texts)), len(texts))

    vectors = np.concatenate(parts)
    _save_npy(path, vectors)
    for finished in glob.glob(f"{glob.escape(path)}.parts-*"):
        shutil.rmtree(finished)
    return vectors
