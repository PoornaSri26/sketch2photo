# Project 3 — Match a police sketch to a suspect photo

CUFS / CUFSF protocol implemented literally: identity-disjoint repeated k-fold, enlarged
gallery, both retrieval and verification metrics, calibrated shortlist with abstain.

```
python -m src.train --config configs/cufs_repeated_cv.yaml
python -m src.eval  --run reports/runs/cufs_repeated_cv \
                    --checkpoint checkpoints/cufs_repeated_cv/fold00_seed0.pt
```

First run generates a synthetic corpus (80 identities + 160 distractor photos, three sketch
styles) and `splits/folds.json` + `splits/foldNN.csv` with hashes.

## Layout

```
src/data.py     synthetic faces/sketches, identity-disjoint repeated k-fold, pair dataset,
                P-identities x K-samples batch sampler, distractor-enlarged gallery
src/model.py    conv trunk + per-modality low-rank adapter + cosine embedding,
                batch-hard triplet, ArcFace auxiliary head
src/metrics.py  CMC, mAP, ROC-AUC, TAR@FAR (1e-2/1e-3), Platt calibration, ECE, shortlist
src/train.py    per-fold training, epoch chosen on nested validation identities,
                folds.csv + summary.json with mean ± std
src/eval.py     per-style report (held-out style = domain-gap proxy), occlusion attribution
```

## Real data

**CUFS** (CUHK Face Sketch): 606 pairs in three subsets (CUHK 188, AR 123, XM2VTS 295);
sketches drawn while viewing the photo, frontal. **CUFSF** is harder (lighting/pose variation,
forensic-like artefacts). Some subsets are not freely redistributable — check the licence
before you build a manifest. Manifests are two CSVs (`identities.csv`, `images.csv`) documented
in `src/data.py`; gallery images are `modality=photo`, queries are `modality=sketch`.

Distractor photos: LFW / CelebA / FFHQ, licence permitting, to push the gallery past 10k.
Rank-1 on 188 identities is not a result; rank-1 on 10k+ is at least interpretable.

## Protocol (this is most of the work)

1. Identity-disjoint k-fold (k = 5–10), repeated, so every identity is tested; report
   mean ± std across folds and seeds. No hyperparameter peeking at the test fold.
2. Gallery = test-identity photos + distractor photos. State the gallery size with every rank.
3. Model: pretrained ArcFace/AdaFace trunk, **adapters or a small projection head** instead of
   full fine-tuning (188 identities overfit instantly). Loss: batch-hard triplet + ArcFace
   auxiliary.
4. Synthetic data to attack data insufficiency: photo→sketch in several styles (edge/pencil/
   charcoal, optionally diffusion style transfer), mixed so the model cannot key on one style.
   Hold one style out entirely and report it separately: that is the domain-gap column.
5. Forensic-realism augmentation: feature distortion, partial sketches, blur. Documented as an
   approximation of witness error, **not** a substitute for real forensic sketches.
6. Metrics: CMC (1/5/10/20), mAP, **and** verification TAR@FAR=1e-2 and 1e-3 plus ROC-AUC.
   Retrieval ≠ verification: SPOT-Face reports R@1 88.4% with ROC-AUC 0.65 on CUFS.
7. Explainability: `src/eval.py` writes `occlusion_top5.csv` — per-region similarity evidence
   for the top candidates, the shape of explanation a forensic reviewer can actually check.
8. Bias audit: report by gender / skin tone where metadata allows; if the dataset lacks it,
   say the audit could not be done.
9. Decision rule: ranked shortlist with calibrated probability, never one "this is the
   suspect".

## Reference points

- Pretrained embeddings + triplet fine-tune: AUC ≈ 0.92 (CUFS), ≈ 0.85 (CUFSF).
- SPOT-Face: R@1 88.4% on CUFS (188 pairs, 70/20/10), ROC-AUC 0.65 — retrieval-tuned.
- Klare/Jain/Polon: data insufficiency is the central problem, not architecture.

## Responsible use

A false match sends suspicion at an innocent person, and demographic disparities in face
recognition are well documented. Do not deploy; do not present a rank-1 as identification; say
plainly that CUFS sketches differ from witness-drawn sketches.
