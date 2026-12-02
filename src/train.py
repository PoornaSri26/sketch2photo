"""Identity-disjoint, repeated k-fold training with mean ± std reporting.

`python -m src.train --config configs/cufs_repeated_cv.yaml`

Rules this enforces:
* every identity is tested exactly once per repeat, so no split is a lucky 19-pair draw;
* validation identities are nested inside the training identities -- epoch selection never
  touches a test identity;
* the gallery is enlarged with distractor photos, because rank-1 on a 19-identity gallery is
  meaningless;
* metrics are aggregated across folds/repeats/seeds as mean ± std.
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import IdentityBatchSampler, PairDataset, ensure_data, gallery_and_queries, make_folds
from .metrics import cmc, fit_platt, mean_average_precision, roc_auc, score_matrix, tar_at_far, verification_pairs
from .model import arcface_logits, batch_hard_triplet_loss, build_model
from .utils import (
    git_commit,
    load_config,
    mean_std,
    save_json,
    set_seed,
    sha1_file,
    torch_device,
    write_csv,
)


@torch.no_grad()
def embed_rows(model, dataset: PairDataset, indices, device, batch: int = 32) -> np.ndarray:
    model.eval()
    out = []
    for start in range(0, len(indices), batch):
        chunk = indices[start : start + batch]
        imgs = torch.stack([dataset[i]["image"] for i in chunk]).to(device)
        modalities = [dataset[i]["modality"] for i in chunk]
        buf = None
        for mod in ("photo", "sketch"):
            sel = [j for j, m in enumerate(modalities) if m == mod]
            if not sel:
                continue
            e = model(imgs[sel], mod).cpu()
            if buf is None:
                buf = torch.zeros(len(chunk), e.shape[1])
            buf[sel] = e                       # embedding width comes from the model, not a literal
        out.append(buf.numpy())
    return np.concatenate(out)


def train_styles_of(cfg):
    """Validation queries use only the styles seen in training; the held-out style is
    reserved for the honest domain-gap number in `src/eval.py`."""
    return cfg.get("data", {}).get("train_styles", None)


def evaluate_fold(model, manifest, fold, device, cfg, styles=None, rng=None) -> dict:
    gallery, queries = gallery_and_queries(manifest, fold, styles=styles)
    all_ids = sorted({r["identity_id"] for r in gallery} | {r["identity_id"] for r in queries})
    ds = PairDataset(manifest, all_ids, modalities=("photo", "sketch"))
    # map (array,row) -> dataset index
    key_to_idx = {(r["array"], r["row"], r["modality"]): i for i, r in enumerate(ds.items)}
    g_idx = [key_to_idx[(r["array"], r["row"], "photo")] for r in gallery]
    q_idx = [key_to_idx[(r["array"], r["row"], "sketch")] for r in queries]
    g_emb = embed_rows(model, ds, g_idx, device)
    q_emb = embed_rows(model, ds, q_idx, device)
    scores = score_matrix(q_emb, g_emb)
    q_ids = [r["identity_id"] for r in queries]
    g_ids = [r["identity_id"] for r in gallery]

    rng = rng or np.random.default_rng(0)
    genuine, impostor = verification_pairs(scores, q_ids, g_ids, rng)
    return {
        "cmc": cmc(scores, q_ids, g_ids),
        "mAP": mean_average_precision(scores, q_ids, g_ids),
        "auc": roc_auc(genuine, impostor) if impostor.size else float("nan"),
        "tar@far1e-2": tar_at_far(genuine, impostor, 1e-2),
        "tar@far1e-3": tar_at_far(genuine, impostor, 1e-3),
        "n_gallery": len(gallery),
        "n_queries": len(queries),
        "genuine": genuine,
        "impostor": impostor,
    }


def train_fold(cfg, manifest, fold, seed: int, device, ckpt_path: Path | None = None) -> dict:
    set_seed(seed)
    t = cfg["train"]
    styles = cfg.get("data", {}).get("train_styles", None)
    train_ds = PairDataset(manifest, fold["train"], styles=styles, augment=True)
    val_ds = PairDataset(manifest, fold["train"], styles=styles)
    p, k = int(t.get("identities_per_batch", 8)), int(t.get("samples_per_identity", 4))
    steps = int(t.get("steps_per_epoch", 30))
    sampler = IdentityBatchSampler(train_ds, p=p, k=k, n_batches=steps, seed=seed)

    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(
        [p_ for p_ in model.parameters() if p_.requires_grad],
        lr=float(t.get("lr", 1e-3)), weight_decay=float(t.get("weight_decay", 1e-2)),
    )
    epochs = int(t.get("epochs", 20))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=float(t.get("lr", 1e-3)),
                                                total_steps=epochs * steps)
    arcface_w = None
    if bool(t.get("use_arcface", True)):
        arcface_w = torch.nn.Parameter(torch.randn(len(fold["train"]), int(cfg["model"]["dim"])).to(device))

    val_fold = {"test": fold["val"]}
    best = {"rank1": -1.0, "epoch": -1, "state": None}
    for epoch in range(1, epochs + 1):
        model.train()
        for batch_idx in sampler:
            batch = [train_ds[i] for i in batch_idx]
            imgs = torch.stack([b["image"] for b in batch]).to(device)
            ids = torch.tensor([b["identity"] for b in batch], device=device)
            mods = [b["modality"] for b in batch]
            emb = torch.zeros(len(batch), int(cfg["model"]["dim"]), device=device)
            for mod in ("photo", "sketch"):
                sel = [j for j, m in enumerate(mods) if m == mod]
                if sel:
                    emb[sel] = model(imgs[sel], mod)
            loss = batch_hard_triplet_loss(emb, ids, margin=float(t.get("triplet_margin", 0.3)))
            if arcface_w is not None:
                remap = {ident: n for n, ident in enumerate(fold["train"])}
                local = torch.tensor([remap[b["identity_id"]] for b in batch], device=device)
                loss = loss + float(t.get("arcface_weight", 0.5)) * F.cross_entropy(
                    arcface_logits(emb, arcface_w, local), local
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()

        val = evaluate_fold(model, manifest, val_fold, device, cfg, styles=train_styles_of(cfg))
        if val["cmc"]["rank1"] > best["rank1"]:
            best = {"rank1": val["cmc"]["rank1"], "epoch": epoch,
                    "state": {k2: v.detach().cpu().clone() for k2, v in model.state_dict().items()}}

    model.load_state_dict(best["state"])
    result = evaluate_fold(model, manifest, fold, device, cfg, styles=None)
    result["best_epoch"] = best["epoch"]
    result["best_val_rank1"] = best["rank1"]
    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ckpt_path)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--folds", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.folds is not None:
        cfg.setdefault("split", {})["folds"] = args.folds
    if args.repeats is not None:
        cfg.setdefault("split", {})["repeats"] = args.repeats
    if args.epochs is not None:
        cfg.setdefault("train", {})["epochs"] = args.epochs
    seeds = args.seeds or cfg.get("seeds", [0])

    device = torch_device()
    manifest = ensure_data(cfg)
    folds = make_folds(manifest, cfg.get("split", {}), Path("splits"))
    run_id = args.run_name or Path(cfg["_config_path"]).stem
    run_dir = Path("reports") / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cfg["_config_path"], run_dir / "config.yaml")
    started = time.time()

    rows = []
    for seed in seeds:
        for i, fold in enumerate(folds):
            res = train_fold(
                cfg, manifest, fold, seed, device,
                ckpt_path=Path("checkpoints") / run_id / f"fold{fold['fold']:02d}_seed{seed}.pt",
            )
            rows.append({
                "seed": seed, "repeat": fold["repeat"], "fold": fold["fold"],
                "n_test_ids": len(fold["test"]), "n_gallery": res["n_gallery"],
                "rank1": res["cmc"]["rank1"], "rank5": res["cmc"]["rank5"],
                "rank10": res["cmc"]["rank10"], "rank20": res["cmc"]["rank20"],
                "mAP": res["mAP"], "auc": res["auc"],
                "tar@far1e-2": res["tar@far1e-2"], "tar@far1e-3": res["tar@far1e-3"],
                "best_epoch": res["best_epoch"], "best_val_rank1": res["best_val_rank1"],
            })
            print(f"[{run_id}] seed {seed} fold {fold['fold']} "
                  f"rank1 {res['cmc']['rank1']:.3f} mAP {res['mAP']:.3f} auc {res['auc']:.3f}")

    write_csv(rows, run_dir / "folds.csv")
    keys = ["rank1", "rank5", "rank10", "rank20", "mAP", "auc", "tar@far1e-2", "tar@far1e-3"]
    summary = {
        "run_id": run_id,
        "config": cfg["_config_path"],
        "git_commit": git_commit(),
        "split_hash": sha1_file(Path("splits") / "folds.json"),
        "protocol": "identity-disjoint repeated k-fold, enlarged gallery with distractors",
        "n_folds": cfg.get("split", {}).get("folds", 5),
        "repeats": cfg.get("split", {}).get("repeats", 2),
        "seeds": seeds,
        "metrics": {k: mean_std(r[k] for r in rows) for k in keys},
        "n_rows": len(rows),
        "wall_seconds": round(time.time() - started, 1),
        "caveat": "synthetic sanity data unless data.root holds CUFS/CUFSF",
    }
    save_json(summary, run_dir / "summary.json")
    print(f"[{run_id}] rank1 {summary['metrics']['rank1']['mean']:.3f} "
          f"+- {summary['metrics']['rank1']['std']:.3f} | "
          f"AUC {summary['metrics']['auc']['mean']:.3f} | "
          f"TAR@1e-2 {summary['metrics']['tar@far1e-2']['mean']:.3f}")


if __name__ == "__main__":
    main()
