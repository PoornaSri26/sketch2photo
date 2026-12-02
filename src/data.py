"""Synthetic sketch<->photo corpus, identity-disjoint repeated k-fold splits, pair dataset.

Real data contract
------------------
CUFS (CUHK Face Sketch): 606 pairs in three subsets (CUHK 188, AR 123, XM2VTS 295), sketches
drawn **while viewing the photo**, frontal pose. CUFSF is harder (lighting/pose variation,
forensic-like artefacts). Some subsets are not freely redistributable -- check before use.

Expected manifest columns (both CSVs live in `data.root`):

    identities.csv: identity_id, role            # role in {identity, distractor}
    images.csv:     image_id, identity_id, modality, style, array, row

`array` names a `.npy` stack of uint8 (H, W) faces; `row` indexes into it. Gallery images are
`modality=photo`; queries are `modality=sketch` with a `style` label.

The generator below makes the structural point the plan cares about: sketches here are
*degraded, style-shifted* renderings of the same identity latent, and the `forensic` style
adds geometric distortion plus occlusion to imitate a witness drawing. It is still far easier
than a real witness sketch.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .utils import save_json, sha1_file, write_csv

STYLES = ("pencil", "charcoal", "forensic")
IMAGE_SIZE = 64


# ---------------------------------------------------------------------------
# synthetic generator
# ---------------------------------------------------------------------------


def _coords(size: int):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / (size - 1) * 2 - 1
    return yy, xx


def _ellipse(yy, xx, cy, cx, ry, rx):
    return ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0


def _latent(rng: np.random.Generator) -> Dict[str, float]:
    return {
        "face_w": float(rng.uniform(0.55, 0.68)),
        "jaw": float(rng.uniform(0.45, 0.60)),
        "eye_sep": float(rng.uniform(0.22, 0.32)),
        "eye_size": float(rng.uniform(0.8, 1.25)),
        "brow": float(rng.uniform(-0.02, 0.06)),
        "nose_len": float(rng.uniform(0.16, 0.30)),
        "nose_w": float(rng.uniform(0.05, 0.10)),
        "mouth_w": float(rng.uniform(0.16, 0.26)),
        "mouth_h": float(rng.uniform(0.03, 0.07)),
        "chin": float(rng.uniform(0.10, 0.22)),
        "hair": float(rng.uniform(0.0, 1.0)),
        "skin": float(rng.uniform(0.45, 0.80)),
    }


def render_photo(z: Dict[str, float], size: int, rng: np.random.Generator) -> np.ndarray:
    yy, xx = _coords(size)
    img = np.full((size, size), 0.12, dtype=np.float32)
    head = _ellipse(yy, xx, 0.02, 0.0, 0.92, z["face_w"])
    jaw = _ellipse(yy, xx, 0.55, 0.0, z["chin"] + 0.35, z["jaw"])
    face = head | jaw
    img = np.where(face, z["skin"], img)

    # hair cap
    hair_line = -0.45 + 0.25 * z["hair"]
    img = np.where(face & (yy < hair_line), z["skin"] * 0.35, img)

    # brows
    for sx in (-1, 1):
        brow = _ellipse(yy, xx, -0.22 + z["brow"], sx * z["eye_sep"], 0.035, 0.14)
        img = np.where(brow, z["skin"] * 0.30, img)
    # eyes (sclera + iris)
    for sx in (-1, 1):
        eye = _ellipse(yy, xx, -0.10, sx * z["eye_sep"], 0.075 * z["eye_size"], 0.13 * z["eye_size"])
        iris = _ellipse(yy, xx, -0.10, sx * z["eye_sep"], 0.045 * z["eye_size"], 0.055 * z["eye_size"])
        img = np.where(eye, 0.92, img)
        img = np.where(iris, 0.22, img)
    # nose
    nose = (np.abs(xx) < z["nose_w"]) & (yy > -0.05) & (yy < z["nose_len"])
    img = np.where(nose, z["skin"] * 0.72, img)
    # mouth
    mouth = _ellipse(yy, xx, 0.33, 0.0, z["mouth_h"], z["mouth_w"])
    img = np.where(mouth, 0.35, img)

    img *= float(rng.uniform(0.92, 1.06))
    img += rng.normal(0.0, 0.015, img.shape).astype(np.float32)
    return np.clip(img, 0.0, 1.0)


def _edges(img: np.ndarray) -> np.ndarray:
    gx = np.abs(np.diff(img, axis=1, prepend=img[:, :1]))
    gy = np.abs(np.diff(img, axis=0, prepend=img[:1, :]))
    e = gx + gy
    return e / (e.max() + 1e-6)


def _box_blur(img: np.ndarray, k: int = 3) -> np.ndarray:
    pad = k // 2
    p = np.pad(img, pad, mode="edge")
    acc = np.zeros_like(img)
    for dy in range(k):
        for dx in range(k):
            acc += p[dy : dy + img.shape[0], dx : dx + img.shape[1]]
    return acc / (k * k)


def _warp_width(img: np.ndarray, factor: float) -> np.ndarray:
    size = img.shape[1]
    xs = (np.arange(size) - size / 2) / factor + size / 2
    idx = np.clip(xs.astype(int), 0, size - 1)
    return img[:, idx]


def render_sketch(photo: np.ndarray, style: str, rng: np.random.Generator) -> np.ndarray:
    img = photo
    if style == "forensic":
        # witness-memory artefacts: distorted proportions + a missing region
        img = _warp_width(img, float(rng.uniform(0.85, 1.18)))
        if rng.random() < 0.5:
            shift = int(rng.integers(-4, 5))
            img = np.roll(img, shift, axis=1)
    e = _edges(img)
    if style == "pencil":
        sketch = 1.0 - np.clip(e ** 0.55 * 1.6, 0, 1)
    elif style == "charcoal":
        sketch = 1.0 - np.clip(_box_blur(e, 3) * 2.4, 0, 1)
    else:
        sketch = 1.0 - np.clip(e ** 0.4 * 1.8, 0, 1)
        # occlusion: drop one quadrant, as if part of the face was never described
        qy, qx = rng.integers(0, 2, 2)
        h, w = sketch.shape
        sketch[qy * h // 2 : (qy + 1) * h // 2, qx * w // 2 : (qx + 1) * w // 2] = 0.95
    sketch = sketch + rng.normal(0.0, 0.03, sketch.shape)
    return np.clip(sketch, 0.0, 1.0)


def build_synthetic(
    root: str | Path,
    *,
    n_identities: int = 80,
    n_distractors: int = 160,
    size: int = IMAGE_SIZE,
    seed: int = 0,
) -> None:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n_total = n_identities + n_distractors
    photos = np.zeros((n_total, size, size), dtype=np.uint8)
    sketches = {s: np.zeros((n_identities, size, size), dtype=np.uint8) for s in STYLES}

    identity_rows, image_rows = [], []
    for i in range(n_total):
        z = _latent(rng)
        photo = render_photo(z, size, rng)
        photos[i] = (photo * 255).astype(np.uint8)
        role = "identity" if i < n_identities else "distractor"
        identity_rows.append({"identity_id": f"id{i:04d}", "role": role})
        image_rows.append(
            {"image_id": f"p{i:04d}", "identity_id": f"id{i:04d}", "modality": "photo",
             "style": "photo", "array": "photos", "row": i}
        )
        if role == "identity":
            for s in STYLES:
                sketches[s][i] = (render_sketch(photo, s, rng) * 255).astype(np.uint8)
                image_rows.append(
                    {"image_id": f"s{i:04d}_{s}", "identity_id": f"id{i:04d}",
                     "modality": "sketch", "style": s, "array": f"sketches_{s}", "row": i}
                )

    np.save(root / "photos.npy", photos)
    for s in STYLES:
        np.save(root / f"sketches_{s}.npy", sketches[s])
    write_csv(identity_rows, root / "identities.csv")
    write_csv(image_rows, root / "images.csv")
    save_json({"n_identities": n_identities, "n_distractors": n_distractors,
               "styles": list(STYLES), "size": size, "seed": seed}, root / "meta.json")


def ensure_data(cfg: dict) -> Dict:
    root = Path(cfg["data"]["root"])
    if not (root / "images.csv").exists():
        print(f"[data] no manifest at {root} -> generating synthetic sketch/photo corpus")
        build_synthetic(
            root,
            n_identities=int(cfg["data"].get("n_identities", 80)),
            n_distractors=int(cfg["data"].get("n_distractors", 160)),
            seed=int(cfg["data"].get("seed", 0)),
        )
    return load_manifest(root)


def load_manifest(root: str | Path) -> Dict:
    root = Path(root)
    with open(root / "images.csv", "r", encoding="utf-8", newline="") as fh:
        images = list(csv.DictReader(fh))
    with open(root / "identities.csv", "r", encoding="utf-8", newline="") as fh:
        identities = list(csv.DictReader(fh))
    for r in images:
        r["row"] = int(r["row"])
    return {
        "root": root,
        "images": images,
        "identities": identities,
        "arrays": {p.stem: np.load(p, mmap_mode="r") for p in root.glob("*.npy")},
    }


# ---------------------------------------------------------------------------
# splits: identity-disjoint repeated k-fold
# ---------------------------------------------------------------------------


def make_folds(manifest: Dict, cfg: dict, out_dir: str | Path) -> List[Dict]:
    """Every identity is tested exactly once per repeat; validation identities are nested
    inside the training identities so nothing is selected on a test fold."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = [r["identity_id"] for r in manifest["identities"] if r["role"] == "identity"]
    if len(ids) < 5:
        raise ValueError("need at least 5 identities for repeated k-fold")
    n_folds = int(cfg.get("folds", 5))
    repeats = int(cfg.get("repeats", 2))
    seed = int(cfg.get("seed", 0))

    folds = []
    for rep in range(repeats):
        order = list(ids)
        random.Random(seed + rep).shuffle(order)
        chunks = np.array_split(np.array(order, dtype=object), n_folds)
        for k, chunk in enumerate(chunks):
            test_ids = sorted(map(str, chunk))
            rest = [i for i in order if i not in set(test_ids)]
            n_val = max(1, len(rest) // 6)
            val_ids = sorted(rest[:n_val])
            train_ids = sorted(rest[n_val:])
            assert not (set(train_ids) & set(test_ids))
            assert not (set(train_ids) & set(val_ids))
            folds.append({"repeat": rep, "fold": k, "train": train_ids, "val": val_ids,
                          "test": test_ids})
    payload = {"folds": folds, "n_folds": n_folds, "repeats": repeats, "seed": seed,
               "distractors": [r["identity_id"] for r in manifest["identities"]
                               if r["role"] == "distractor"]}
    for i, f in enumerate(folds):
        write_csv([{"identity_id": x, "split": "train"} for x in f["train"]]
                  + [{"identity_id": x, "split": "val"} for x in f["val"]]
                  + [{"identity_id": x, "split": "test"} for x in f["test"]],
                  out_dir / f"fold{i:02d}.csv")
    payload["hash"] = sha1_file(out_dir / "fold00.csv") if folds else None
    save_json(payload, out_dir / "folds.json")
    return folds


# ---------------------------------------------------------------------------
# datasets
# ---------------------------------------------------------------------------


def _to_tensor(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(arr.astype(np.float32) / 255.0).unsqueeze(0)


class PairDataset(Dataset):
    """Index space = (identity, image) pairs restricted to a set of identities.

    Items carry identity and modality so a batch sampler can build identity-balanced batches
    and the loss can pull photo/sketch of the same person together.
    """

    def __init__(self, manifest: Dict, identity_ids: Sequence[str], *,
                 styles: Sequence[str] | None = None, modalities: Sequence[str] = ("photo", "sketch"),
                 augment: bool = False):
        keep = set(identity_ids)
        self.root = manifest["root"]
        self.arrays = manifest["arrays"]
        self.items = [
            r for r in manifest["images"]
            if r["identity_id"] in keep
            and r["modality"] in modalities
            and (styles is None or r["style"] in styles or r["modality"] == "photo")
        ]
        self.identity_index = {i: n for n, i in enumerate(sorted(keep))}
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        r = self.items[i]
        img = self.arrays[r["array"]][r["row"]]
        t = _to_tensor(img)
        if self.augment and torch.rand(1).item() < 0.5:
            t = torch.flip(t, dims=[2])
        return {
            "image": t,
            "identity": self.identity_index[r["identity_id"]],
            "identity_id": r["identity_id"],
            "modality": r["modality"],
            "style": r["style"],
        }


class IdentityBatchSampler(torch.utils.data.Sampler):
    """P identities x K samples per batch, so batch-hard triplet mining always has positives."""

    def __init__(self, dataset: PairDataset, p: int, k: int, n_batches: int, seed: int = 0):
        self.p, self.k, self.n_batches = p, k, n_batches
        by_identity: Dict[int, List[int]] = {}
        for idx, item in enumerate(dataset.items):
            by_identity.setdefault(dataset.identity_index[item["identity_id"]], []).append(idx)
        self.by_identity = {i: v for i, v in by_identity.items() if len(v) >= 2}
        if len(self.by_identity) < p:
            raise ValueError(f"only {len(self.by_identity)} usable identities for p={p}")
        self.rng = random.Random(seed)

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        ids = list(self.by_identity)
        for _ in range(self.n_batches):
            chosen = self.rng.sample(ids, self.p)
            batch = []
            for ident in chosen:
                pool = self.by_identity[ident]
                if len(pool) >= self.k:
                    batch.extend(self.rng.sample(pool, self.k))
                else:
                    batch.extend(self.rng.choices(pool, k=self.k))
            yield batch


def gallery_and_queries(manifest: Dict, fold: Dict, *, styles: Sequence[str] | None = None):
    """Gallery = photos of the test identities plus every distractor photo.

    The distractor enlargement is not cosmetic: rank-1 on a 19-identity gallery is nearly
    meaningless, and CUFS-CUHK only has 188 identities in total.
    """
    test_ids = set(fold["test"])
    distractors = set(
        r["identity_id"] for r in manifest["identities"] if r["role"] == "distractor"
    )
    gallery_ids = sorted(test_ids | distractors)
    gallery = [r for r in manifest["images"]
               if r["modality"] == "photo" and r["identity_id"] in set(gallery_ids)]
    queries = [r for r in manifest["images"]
               if r["modality"] == "sketch" and r["identity_id"] in test_ids
               and (styles is None or r["style"] in styles)]
    return gallery, queries
