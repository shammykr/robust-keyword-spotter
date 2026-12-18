"""Google Speech Commands v2 loading.

The dataset is reduced to the six keywords plus `_unknown_` (sampled from the
other 29 words) and `_silence_` (1 s crops of the background-noise recordings).
Splits follow the official validation_list.txt / testing_list.txt. Each split
is decoded once and cached as an int16 array so CPU training stays fast.
"""

import os
import random

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

from . import config as C

NOISE_DIR = "_background_noise_"


def _read_clip(path: str) -> np.ndarray:
    audio, sr = sf.read(path, dtype="int16")
    assert sr == C.SAMPLE_RATE, f"{path}: expected {C.SAMPLE_RATE} Hz, got {sr}"
    out = np.zeros(C.CLIP_SAMPLES, dtype=np.int16)
    out[: min(len(audio), C.CLIP_SAMPLES)] = audio[: C.CLIP_SAMPLES]
    return out


def load_noise(root: str) -> list[np.ndarray]:
    noise_dir = os.path.join(root, NOISE_DIR)
    clips = []
    for name in sorted(os.listdir(noise_dir)):
        if name.endswith(".wav"):
            audio, _ = sf.read(os.path.join(noise_dir, name), dtype="float32")
            clips.append(audio)
    return clips


def _split_files(root: str) -> dict[str, list[str]]:
    def read_list(name):
        with open(os.path.join(root, name)) as f:
            return set(line.strip() for line in f if line.strip())

    val, test = read_list("validation_list.txt"), read_list("testing_list.txt")
    splits = {"train": [], "val": [], "test": []}
    for word in sorted(os.listdir(root)):
        word_dir = os.path.join(root, word)
        if word.startswith("_") or not os.path.isdir(word_dir):
            continue
        for name in sorted(os.listdir(word_dir)):
            rel = f"{word}/{name}"
            split = "val" if rel in val else "test" if rel in test else "train"
            splits[split].append(rel)
    return splits


def build_split(root: str, split: str, max_per_class: int | None, seed: int = 0):
    """Return (waveforms int16 [N, 16000], labels int64 [N])."""
    rng = random.Random(seed + {"train": 0, "val": 1, "test": 2}[split])
    files = _split_files(root)[split]

    by_label: dict[str, list[str]] = {label: [] for label in C.LABELS}
    for rel in files:
        word = rel.split("/")[0]
        by_label[word if word in C.KEYWORDS else C.UNKNOWN].append(rel)

    keyword_counts = [len(by_label[k]) for k in C.KEYWORDS]
    per_class = int(np.mean(keyword_counts))
    if max_per_class:
        per_class = min(per_class, max_per_class)

    waves, labels = [], []
    for idx, label in enumerate(C.LABELS):
        if label == C.SILENCE:
            continue
        chosen = by_label[label]
        rng.shuffle(chosen)
        for rel in chosen[:per_class]:
            waves.append(_read_clip(os.path.join(root, rel)))
            labels.append(idx)

    # Silence: random 1 s crops of background noise at a random gain.
    noise = load_noise(root)
    silence_idx = C.LABELS.index(C.SILENCE)
    for _ in range(per_class):
        clip = noise[rng.randrange(len(noise))]
        start = rng.randrange(len(clip) - C.CLIP_SAMPLES)
        crop = clip[start : start + C.CLIP_SAMPLES] * rng.uniform(0.0, 0.5)
        waves.append((crop * 32767).astype(np.int16))
        labels.append(silence_idx)

    return np.stack(waves), np.array(labels, dtype=np.int64)


def load_split(root: str, split: str, cache_dir: str, max_per_class: int | None = None):
    os.makedirs(cache_dir, exist_ok=True)
    tag = f"{split}_{max_per_class or 'all'}.npz"
    path = os.path.join(cache_dir, tag)
    if not os.path.exists(path):
        print(f"building {split} split cache -> {path}")
        x, y = build_split(root, split, max_per_class)
        np.savez(path, x=x, y=y)
    data = np.load(path)
    return data["x"], data["y"]


class ClipDataset(Dataset):
    def __init__(self, waves: np.ndarray, labels: np.ndarray):
        self.waves = waves
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        wav = torch.from_numpy(self.waves[i].astype(np.float32) / 32768.0)
        return wav, int(self.labels[i])


def augment(wav: torch.Tensor, noise: list[torch.Tensor], shift: int = 1600) -> torch.Tensor:
    """Random time shift (+-100 ms) and low-level background noise, on a batch."""
    batch = wav.shape[0]
    padded = torch.nn.functional.pad(wav, (shift, shift))
    starts = torch.randint(0, 2 * shift + 1, (batch,)).tolist()
    wav = torch.stack([p[s : s + C.CLIP_SAMPLES] for p, s in zip(padded, starts)])
    mix = []
    for _ in range(batch):
        clip = noise[random.randrange(len(noise))]
        start = random.randrange(len(clip) - C.CLIP_SAMPLES)
        mix.append(clip[start : start + C.CLIP_SAMPLES])
    gains = torch.rand(batch, 1) * 0.1 * (torch.rand(batch, 1) < 0.8)
    return (wav + gains * torch.stack(mix)).clamp(-1.0, 1.0)
