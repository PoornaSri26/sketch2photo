"""Per-style evaluation, score calibration and occlusion explanation for one trained fold.

`python -m src.eval --run reports/runs/cufs_repeated_cv --checkpoint checkpoints/cufs_repeated_cv/fold00_seed0.pt`

Reports:
* CMC / mAP / AUC / TAR@FAR **per sketch style**, because "held-out style" is the honest
  proxy for the real domain gap (CUFS sketches are drawn from the photo; witness sketches are
  not);
* Platt-scaled shortlist with an abstain band and its ECE;
* region occlusion attribution for the top candidates (eyebrow/eye/nose/lip/chin style).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .data import STYLES, PairDataset, ensure_data, gallery_and_queries, make_folds
from .metrics import (
    apply_platt,
    cmc,
    expected_calibration_error,
    fit_platt,
    mean_average_precision,
    roc_auc,
    score_matrix,
    tar_at_far,
    verification_pairs,
)
from .model import build_model
from .train import embed_rows
from .utils import load_config, save_json, set_seed, torch_device, write_csv

REGION_NAMES = ["forehead", "eyes", "nose", "mouth", "chin", "left", "right", "whole"]
# coarse 3x3 grid over the face; names map onto the grid cells that examiners talk about
GRID_NAMES = [
    ["hair-left", "forehead", "hair-right"],
    ["cheek-left", "eyes-nose", "cheek-right"],
    ["jaw-left", "mouth-chin", "jaw-right"],
]


def occlusion_map(model, sketch: torch.Tensor, photo: torch.Tensor, device, grid: int = 3):
    """Zero out each grid cell of the sketch and record the drop in similarity."""
    model.eval()
    with torch.no_grad():
        base = (model(sketch.unsqueeze(0).to(device), "sketch")
                @ model(photo.unsqueeze(0).to(device), "photo").T).item()
        rows = []
        h, w = sketch.shape[-2:]
        for gy in range(grid):
            for gx in range(grid):
                occluded = sketch.clone()
                occluded[:, gy * h // grid : (gy + 1) * h // grid,
                         gx * w // grid : (gx + 1) * w // grid] = 0.5
                s = (model(occluded.unsqueeze(0).to(device), "sketch")
                     @ model(photo.unsqueeze(0).to(device), "photo").T).item()
                rows.append({"cell": GRID_NAMES[gy][gx], "drop": float(base - s)})
    return base, rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--checkpoint", required=True, help="checkpoints/<run>/fold00_seed0.pt")
    ap.add_argument("--fold", type=int, default=0)
    args = ap.parse_args()

    run_dir = Path(args.run)
    cfg = load_config(str(run_dir / "config.yaml"))
    set_seed(0)
    device = torch_device()
    manifest = ensure_data(cfg)
    folds = make_folds(manifest, cfg.get("split", {}), Path("splits"))
    fold = folds[args.fold]

    model = build_model(cfg).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    per_style = {}
    all_rows = []
    for style in STYLES:
        gallery, queries = gallery_and_queries(manifest, fold, styles=[style])
        ids = sorted({r["identity_id"] for r in gallery})
        ds = PairDataset(manifest, ids, modalities=("photo", "sketch"))
        key = {(r["array"], r["row"], r["modality"]): i for i, r in enumerate(ds.items)}
        g_idx = [key[(r["array"], r["row"], "photo")] for r in gallery]
        q_idx = [key[(r["array"], r["row"], "sketch")] for r in queries]
        scores = score_matrix(embed_rows(model, ds, q_idx, device), embed_rows(model, ds, g_idx, device))
        q_ids = [r["identity_id"] for r in queries]
        g_ids = [r["identity_id"] for r in gallery]
        genuine, impostor = verification_pairs(scores, q_ids, g_ids, np.random.default_rng(0))
        row = {
            "style": style,
            **cmc(scores, q_ids, g_ids),
            "mAP": mean_average_precision(scores, q_ids, g_ids),
            "auc": roc_auc(genuine, impostor) if impostor.size else float("nan"),
            "tar@far1e-2": tar_at_far(genuine, impostor, 1e-2),
            "tar@far1e-3": tar_at_far(genuine, impostor, 1e-3),
            "n_gallery": len(gallery),
        }
        per_style[style] = row
        all_rows.append(row)

        calib = fit_platt(genuine, impostor)
        probs = apply_platt(impostor, calib)
        ece = expected_calibration_error(probs, np.zeros_like(probs))
        per_style[style]["ece_impostors"] = ece["ece"]
        per_style[style]["platt"] = calib
        print(f"[{style}] rank1 {row['rank1']:.3f} mAP {row['mAP']:.3f} "
              f"AUC {row['auc']:.3f} TAR@1e-2 {row['tar@far1e-2']:.3f}")

    # occlusion explanation for the top-5 gallery matches of the first query
    gallery, queries = gallery_and_queries(manifest, fold, styles=["forensic"])
    ids = sorted({r["identity_id"] for r in gallery})
    ds = PairDataset(manifest, ids, modalities=("photo", "sketch"))
    key = {(r["array"], r["row"], r["modality"]): i for i, r in enumerate(ds.items)}
    g_idx = [key[(r["array"], r["row"], "photo")] for r in gallery]
    q = queries[0]
    q_t = ds[key[(q["array"], q["row"], "sketch")]]["image"]
    g_ids = [r["identity_id"] for r in gallery]
    with torch.no_grad():
        q_emb = model(q_t.unsqueeze(0).to(device), "sketch")
        g_emb = model(torch.stack([ds[i]["image"] for i in g_idx]).to(device), "photo")
        scores = (q_emb @ g_emb.T).squeeze(0).cpu().numpy()
    top = np.argsort(-scores)[:5]
    explain_rows = []
    for rank, j in enumerate(top, start=1):
        base, rows = occlusion_map(model, q_t, ds[g_idx[j]]["image"], device)
        for r in rows:
            explain_rows.append({"rank": rank, "candidate": g_ids[j], "base_score": base, **r,
                                 "true_identity": q["identity_id"]})
    write_csv(explain_rows, run_dir / "occlusion_top5.csv")
    save_json({"fold": args.fold, "per_style": per_style,
               "note": "held-out style is a proxy for the real sketch gap, not a substitute"},
              run_dir / "style_report.json")
    write_csv(all_rows, run_dir / "per_style.csv")
    print(f"wrote {run_dir/'style_report.json'} and occlusion_top5.csv")


if __name__ == "__main__":
    main()
