# Goal 6 — Downstream Utility

## Objective
Measure whether restoration helps the tasks the images are restored *for*: recognising faces and reading plates. This is the core result of the study (RQ2) and the input for the quality-vs-utility analysis (RQ1, Gap C).

## What was done
- Notebook: `NB4_utility.ipynb`, GPU Tesla T4. ArcFace = insightface `buffalo_l` recognition model (ResNet-50, WebFace600K), run on CPU in batches of 64; EasyOCR on GPU.
- **TinyFace identification:** all probes, gallery images and distractors restored with the same method; whole crop resized to 112×112 (faces are too small for landmark detection); cosine similarity; rank-1 / rank-5.
- **LFW verification:** both images of each of the 500 official pairs restored with the same method; faces aligned with the landmarks detected on the clean image (so detection never differs between methods); 10-fold accuracy with the threshold chosen on the other 9 folds (identical folds for every method); ROC-AUC.
- **Identity preservation:** cosine similarity between the ArcFace embedding of each restored LFW face and that of its clean original.
- **Plates:** EasyOCR (English, allow-list A–Z without I/O, 0–9) on each restored plate crop; the last 6 characters are compared with the ground truth (province character excluded).
- Statistics: bootstrap 95% CIs (2,000 resamples); paired tests vs. bicubic — exact McNemar for binary outcomes (rank-1, verification, exact plate), Wilcoxon signed-rank for continuous ones; Holm-corrected across the four methods.
- Files: `results/utility.csv` (per probe / pair / image), `results/utility_summary.csv`, `results/embeddings/*.npz` (for Goal 7), `figures/goal6_utility.png` / `.pdf`.

## Results
**Bold** = best method; ↑ / ↓ = significantly better / worse than bicubic (Holm-corrected p < 0.05).

| Method | TinyFace rank-1 | TinyFace rank-5 | LFW verif. | Identity sim. | Plate real char | Plate real exact | Plate syn char | Plate syn exact |
|---|---|---|---|---|---|---|---|---|
| Bicubic | **0.540** | **0.620** | **0.958** | **0.496** | 0.250 | 0.010 | 0.617 | 0.162 |
| Real-ESRGAN | 0.427↓ | 0.540↓ | 0.842↓ | 0.290↓ | 0.440↑ | 0.060↑ | 0.650↑ | 0.186 |
| SwinIR-M | 0.403↓ | 0.517↓ | 0.882↓ | 0.331↓ | 0.391↑ | 0.040↑ | 0.580↓ | 0.152 |
| MambaIR | 0.413↓ | 0.547↓ | 0.874↓ | 0.306↓ | **0.548**↑ | **0.128**↑ | **0.670**↑ | **0.238**↑ |
| ResShift v3 | 0.413↓ | 0.537↓ | 0.882↓ | 0.316↓ | 0.412↑ | 0.042↑ | 0.664↑ | 0.228↑ |
| *Clean HR (upper bound)* | — | — | 0.996 | 1.000 | — | — | 0.739 | 0.298 |

LFW verification ROC-AUC: Bicubic 0.992, *Clean HR (upper bound)* 1.000, MambaIR 0.941, Real-ESRGAN 0.929, ResShift v3 0.947, SwinIR-M 0.948.

### Change against bicubic (percentage points; identity similarity in cosine units)
- **TinyFace rank-1** vs. bicubic: MambaIR -12.7 pts (significant); Real-ESRGAN -11.3 pts (significant); ResShift v3 -12.7 pts (significant); SwinIR-M -13.7 pts (significant).
- **LFW verification** vs. bicubic: MambaIR -8.4 pts (significant); Real-ESRGAN -11.6 pts (significant); ResShift v3 -7.6 pts (significant); SwinIR-M -7.6 pts (significant).
- **Identity similarity** vs. bicubic: MambaIR -0.2 (significant); Real-ESRGAN -0.2 (significant); ResShift v3 -0.2 (significant); SwinIR-M -0.2 (significant).
- **Real plate character accuracy** vs. bicubic: MambaIR +29.8 pts (significant); Real-ESRGAN +19.0 pts (significant); ResShift v3 +16.2 pts (significant); SwinIR-M +14.1 pts (significant).
- **Synthetic plate character accuracy** vs. bicubic: MambaIR +5.3 pts (significant); Real-ESRGAN +3.3 pts (significant); ResShift v3 +4.7 pts (significant); SwinIR-M -3.7 pts (significant).

### Do the metrics that like an image also predict its usefulness? (preview of Gap C, full analysis in Goal 8)
| Subset | Best by MUSIQ | Best by utility | Kendall τ (MUSIQ vs utility, 5 methods) |
|---|---|---|---|
| face_real | MambaIR | Bicubic | -0.32 |
| face_syn | Real-ESRGAN | Bicubic | -0.95 |
| plate_real | MambaIR | MambaIR | 0.80 |
| plate_syn | MambaIR | MambaIR | 0.40 |

Figure: `figures/goal6_utility.png`.

## Problems and decisions
- (fill in after reading the results)

## Paper-ready text
**Downstream utility.** (Write from the table: which method helps face identification, verification and plate reading, by how much, and whether the method that looks best is the method that helps most.)

## Open items → Goal 7
- Trust: distribution of identity drift (low-similarity tail), restoration-induced OCR errors (plates read correctly with bicubic but wrongly after restoration), exploratory fake-detector flag rate.
