# Model card — sketch → photo shortlist (project 3)

## Intended use
Research system that ranks gallery photographs against a police sketch, with a calibrated
probability per candidate and an explicit "inconclusive" outcome. Intended for benchmark work
on CUFS/CUFSF and for studying cross-modal verification, calibration and bias.

## Not intended for
- Identifying a suspect, generating leads in a live investigation, or any court-facing claim.
- Comparing against witness-drawn sketches without re-validation: CUFS sketches were drawn
  **while looking at the photograph**, so models tuned on CUFS overstate real performance.
- Demographic groups absent from the gallery.

## Training data
Shipped default: procedurally generated faces and three sketch styles (`pencil`, `charcoal`,
`forensic` with geometric distortion + occlusion) over 80 identities plus 160 distractor
photos — a harness only. Real use: CUFS (606 pairs; CUHK 188 / AR 123 / XM2VTS 295), CUFSF,
WildSketch, IIIT-D sketch; distractors from LFW/CelebA/FFHQ where licences permit.

## Architecture
Shared convolutional trunk + **per-modality low-rank adapter** (LoRA-style, identity-initialised)
+ cosine embedding, trained with batch-hard triplet loss and an ArcFace auxiliary head.
Swap the trunk for ArcFace/AdaFace when the real data arrives; the adapter stack is unchanged.

## Metrics reported
CMC (rank 1/5/10/20), mAP, ROC-AUC, **TAR@FAR = 1e-2 and 1e-3**, per-style table, per-fold and
per-seed mean ± std, Platt-scaled shortlist with ECE, occlusion attribution for the top 5.

## Known limitations
1. **Tiny data.** CUFS-CUHK is 188 identities; a 10% test split is ~19. Repeated
   identity-disjoint k-fold is the minimum honest protocol, and variance must be reported.
2. **Retrieval ≠ verification.** SPOT-Face reports R@1 88.4% on CUFS with ROC-AUC 0.65. A
   ranked list is not an identity decision; both numbers are reported here.
3. **Viewed sketches ≠ forensic sketches.** Witness sketches come from memory, with distortion
   and exaggeration. The `forensic` style approximates this; it is not a substitute.
4. **Narrow gallery.** 188 identities is far from a mugshot database; the distractor-enlarged
   gallery is the mitigation, and the gallery size is printed with every rank.
5. **Style shortcutting.** A model can key on drawing style instead of identity. Holding one
   style out entirely and reporting it separately is how this is caught.
6. **Hyperparameters on test** are a known problem in this literature; only nested validation
   identities select epochs here.
7. **Bias.** Face recognition has documented demographic disparities. Report subgroup results
   where metadata exists, and state plainly when the audit cannot be done.

## Confidence
`fit_platt` maps scores to probabilities on held-out pairs; ECE is reported. The shortlist
abstains when the top probability is below 0.5. Neither the probability nor the shortlist is
an identification.

## Ethical notes
A false match directs suspicion at an innocent person. Do not deploy. Do not present a
shortlist as a finding. State the CUFS-vs-witness-sketch gap in every report.
