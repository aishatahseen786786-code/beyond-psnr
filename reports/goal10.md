# Goal 10 — Overnight Extension: UFPR-ALPR and Robustness Study

## Objective
Answer the reviewer questions left open by Goals 5–8: (1) does the plate result replicate on a second country with Latin-only plates (UFPR-ALPR, Brazil)? (2) is "restoration hurts faces" specific to ArcFace? (3) does the plate result depend on the reader? (4) do simple classical DIP methods behave differently from deep restorers? (5) do modern IQA metrics predict usefulness any better? (6) does the effect depend on how degraded the input is?

## What was done
- Notebook `NB8_overnight.ipynb` (NB8 v1), GPU Tesla T4, total time 0.1 h.
- **UFPR-ALPR** [Laroca et al., IJCNN 2018] — car plates only (single-row Brazilian plates, 3 letters + 4 digits); per vehicle track the 8 most distant frames form the native subset and the 4 closest frames (plate ≥ 100 px) are degraded with the Goal 2 pipeline. Scoring: last 7 characters, Levenshtein accuracy; a Brazilian layout correction (LLL-DDDD) is reported separately.

| Subset | Plates | Vehicles | Median LR | Degradation |
|---|---|---|---|---|
| UFPR-real | 600 | 119 | 94×23 | native (most distant frames) |
| UFPR-syn | 196 | 52 | 36×8 | synthetic (our pipeline) |

- **Methods:** the five methods of the main study + three classical DIP baselines (Lanczos ×4; bicubic + unsharp masking σ=1.5, amount 0.8; non-local-means denoising + bicubic + unsharp masking).
- **Face recognisers:** ArcFace R50 (WebFace600K, main study), ArcFace R100 (Glint360K), MobileFaceNet (WebFace600K), AdaFace IR-101 (WebFace12M; quality-adaptive margin), FaceNet (VGGFace2). Same alignment and protocol as Goal 6.
- **OCR readers:** EasyOCR (main study), TrOCR-base-printed, PaddleOCR PP-OCRv5 server and mobile recognisers. Same scoring for every reader.
- **IQA metrics:** PSNR, SSIM, LPIPS, DISTS (full-reference); MUSIQ, CLIP-IQA, NIQE, TOPIQ-NR, MANIQA, LIQE (no-reference).
- Statistics: bootstrap CIs; exact McNemar / Wilcoxon vs bicubic, Holm over the 7 methods; Kendall τ over 8 methods; per-image Spearman; severity terciles.
- Files: `results/supp/*.csv`, `results/supp/tex/*.tex`, `figures/goal10_*.png|pdf`.

## Section status
| Section | Status |
|---|---|
| ufpr_build | ok (0.0 min) |
| ufpr_restore | ok (0.0 min) |
| classical | ok (0.0 min) |
| faces | ok (0.8 min) |
| ocr | ok (0.0 min) |
| iqa | ok (0.0 min) |
| univfd | ok (0.0 min) |
| paddle | ok (0.0 min) |
| analysis | ok (0.9 min) |
| analysis_agreement | ok (0.1 min) |
| figures | ok (0.3 min) |

## Key verdicts (auto-generated)
- **TinyFace rank-1:** learned restorers significantly *worse* than bicubic per recogniser: ArcFace R50 4/4, ArcFace R100 1/4, MobileFaceNet 4/4, FaceNet 0/4; significantly *better*: ArcFace R50 0/4, ArcFace R100 0/4, MobileFaceNet 0/4, FaceNet 1/4.
  - classical DIP methods vs bicubic (TinyFace rank-1): ArcFace R100: -0.3/+0.7/-4.0, ArcFace R50: -1.0/-1.3/-5.7, FaceNet: -2.0/-4.7/+1.7, MobileFaceNet: +0.3/-2.0/-3.3 pts (Lanczos/USM/NLM+USM).
- **LFW verification:** learned restorers significantly *worse* than bicubic per recogniser: ArcFace R50 4/4, ArcFace R100 4/4, MobileFaceNet 2/4, FaceNet 0/4; significantly *better*: ArcFace R50 0/4, ArcFace R100 0/4, MobileFaceNet 0/4, FaceNet 3/4.
  - classical DIP methods vs bicubic (LFW verification): ArcFace R100: +0.2/+0.0/-1.4, ArcFace R50: -2.0/-0.6/-2.8, FaceNet: -0.4/-1.8/-1.0, MobileFaceNet: -3.0/-2.0/+0.0 pts (Lanczos/USM/NLM+USM).
- **CCPD-real:** gain of the four learned restorers over bicubic — EasyOCR +14.1…+29.8 pts (4↑/0↓); PaddleOCR-M -1.6…+6.3 pts (2↑/0↓); PaddleOCR-S -10.9…-2.2 pts (0↑/4↓); TrOCR +2.5…+16.9 pts (3↑/0↓). Bicubic accuracy per reader: EasyOCR 25.0%, PaddleOCR-M 64.6%, PaddleOCR-S 80.1%, TrOCR 52.6%.
- **CCPD-syn:** gain of the four learned restorers over bicubic — EasyOCR -3.7…+5.3 pts (3↑/1↓); PaddleOCR-M +0.7…+6.7 pts (3↑/0↓); PaddleOCR-S -3.7…+2.1 pts (1↑/2↓); TrOCR -0.4…+8.8 pts (3↑/0↓). Bicubic accuracy per reader: EasyOCR 61.7%, PaddleOCR-M 78.5%, PaddleOCR-S 88.9%, TrOCR 73.9%.
- **UFPR-real:** gain of the four learned restorers over bicubic — EasyOCR -7.1…-1.4 pts (0↑/2↓); PaddleOCR-M -4.7…-1.2 pts (0↑/4↓); PaddleOCR-S -4.1…-1.7 pts (0↑/4↓); TrOCR -3.5…-0.6 pts (0↑/2↓). Bicubic accuracy per reader: EasyOCR 76.0%, PaddleOCR-M 92.8%, PaddleOCR-S 95.8%, TrOCR 95.5%.
- **UFPR-syn:** gain of the four learned restorers over bicubic — EasyOCR -2.7…+8.5 pts (2↑/1↓); PaddleOCR-M -16.3…-5.9 pts (0↑/4↓); PaddleOCR-S -15.5…-4.5 pts (0↑/4↓); TrOCR -17.3…-8.5 pts (0↑/4↓). Bicubic accuracy per reader: EasyOCR 6.3%, PaddleOCR-M 24.3%, PaddleOCR-S 21.4%, TrOCR 31.0%.
- **Metric–utility agreement (Kendall τ over 8 methods, averaged over all subset × model pairs):** PSNR +0.12 [-0.50, +0.79], SSIM +0.10 [-0.62, +0.86], MANIQA +0.02 [-0.89, +0.71], DISTS +0.01 [-0.69, +0.69], LPIPS -0.03 [-0.69, +0.76], CLIPIQA -0.14 [-0.72, +0.79], LIQE -0.15 [-0.86, +0.71], MUSIQ -0.16 [-1.00, +0.86], NIQE -0.27 [-0.79, +0.57], TOPIQ_NR -0.27 [-0.93, +0.64].
- **Per-image Spearman ρ** between any metric and utility: |ρ| ≤ 0.51 over 176 metric × subset × model combinations.
- **UnivFD flag rate:** Bicubic 15.6%, Bicubic+USM 24.1%, Clean HR 0.1%, Lanczos 13.0%, MambaIR 98.0%, NLM+USM 68.1%, Real-ESRGAN 99.5%, ResShift v3 97.7%, SwinIR-M 97.3%.

## Faces — five recognisers
**TinyFace rank-1 (%)** (↑/↓ = significantly higher/lower than bicubic, Holm)

| Method | ArcFace R50 | ArcFace R100 | MobileFaceNet | FaceNet |
|---|---|---|---|---|
| Bicubic | 54.0 | 45.3 | 48.7 | 40.7 |
| Real-ESRGAN | 42.7↓ | 39.0 | 41.0↓ | 47.0 |
| SwinIR-M | 40.3↓ | 39.0 | 40.7↓ | 42.0 |
| MambaIR | 41.3↓ | 39.0↓ | 42.3↓ | 46.7 |
| ResShift v3 | 41.3↓ | 39.7 | 40.7↓ | 52.3↑ |
| Lanczos | 53.0 | 45.0 | 49.0 | 38.7 |
| Bicubic+USM | 52.7 | 46.0 | 46.7 | 36.0 |
| NLM+USM | 48.3↓ | 41.3 | 45.3 | 42.3 |

**LFW verification (%)** (↑/↓ = significantly higher/lower than bicubic, Holm)

| Method | ArcFace R50 | ArcFace R100 | MobileFaceNet | FaceNet |
|---|---|---|---|---|
| Bicubic | 95.8 | 94.6 | 90.2 | 75.0 |
| Real-ESRGAN | 84.2↓ | 86.8↓ | 83.4↓ | 81.6↑ |
| SwinIR-M | 88.2↓ | 87.0↓ | 86.4 | 79.6 |
| MambaIR | 87.4↓ | 88.8↓ | 86.4 | 82.4↑ |
| ResShift v3 | 88.2↓ | 88.2↓ | 85.4↓ | 86.0↑ |
| Lanczos | 93.8↓ | 94.8 | 87.2↓ | 74.6 |
| Bicubic+USM | 95.2 | 94.6 | 88.2 | 73.2 |
| NLM+USM | 93.0 | 93.2 | 90.2 | 74.0 |
| Clean HR | 99.6 | 99.2 | 99.0 | 99.2 |

**Identity similarity to clean (×100)** (↑/↓ = significantly higher/lower than bicubic, Holm)

| Method | ArcFace R50 | ArcFace R100 | MobileFaceNet | FaceNet |
|---|---|---|---|---|
| Bicubic | 49.6 | 49.6 | 44.8 | 46.9 |
| Real-ESRGAN | 29.0↓ | 28.4↓ | 33.9↓ | 48.4 |
| SwinIR-M | 33.1↓ | 31.5↓ | 35.8↓ | 49.6↑ |
| MambaIR | 30.6↓ | 30.0↓ | 35.4↓ | 49.5↑ |
| ResShift v3 | 31.6↓ | 32.7↓ | 38.1↓ | 58.3↑ |
| Lanczos | 49.1↓ | 49.1↓ | 43.8↓ | 44.7↓ |
| Bicubic+USM | 48.1↓ | 48.5↓ | 42.1↓ | 42.2↓ |
| NLM+USM | 43.1↓ | 43.7↓ | 40.9↓ | 48.0 |
| Clean HR | 100.0 | 100.0 | 100.0 | 100.0 |

**Identity lost at clean threshold (%)** (↑/↓ = significantly higher/lower than bicubic, Holm)

| Method | ArcFace R50 | ArcFace R100 | MobileFaceNet | FaceNet |
|---|---|---|---|---|
| Bicubic | 11.3 | 26.7 | 3.7 | 38.5 |
| Real-ESRGAN | 72.9↑ | 92.5↑ | 15.9↑ | 32.9↓ |
| SwinIR-M | 59.4↑ | 86.7↑ | 12.0↑ | 31.6↓ |
| MambaIR | 70.2↑ | 89.1↑ | 11.0↑ | 31.9↓ |
| ResShift v3 | 65.5↑ | 83.8↑ | 8.3↑ | 14.3↓ |
| Lanczos | 12.1 | 28.3↑ | 4.8↑ | 42.9↑ |
| Bicubic+USM | 14.2↑ | 30.4↑ | 5.8↑ | 48.6↑ |
| NLM+USM | 23.7↑ | 46.4↑ | 5.7↑ | 36.8 |
| Clean HR | 0.0 | 0.0 | 0.0 | 0.0 |

**Impostor similarity (×100)** (↑/↓ = significantly higher/lower than bicubic, Holm)

| Method | ArcFace R50 | ArcFace R100 | MobileFaceNet | FaceNet |
|---|---|---|---|---|
| Bicubic | 2.1 | 2.1 | 4.6 | 12.8 |
| Real-ESRGAN | 16.1↑ | 16.6↑ | 14.6↑ | 20.0↑ |
| SwinIR-M | 9.5↑ | 10.6↑ | 10.3↑ | 15.3 |
| MambaIR | 16.1↑ | 17.3↑ | 16.3↑ | 19.3↑ |
| ResShift v3 | 8.6↑ | 7.6↑ | 7.1↑ | 10.2 |
| Lanczos | 2.2↑ | 2.3↑ | 5.0↑ | 14.0↑ |
| Bicubic+USM | 2.6↑ | 2.0 | 5.8↑ | 14.4↑ |
| NLM+USM | 3.6↑ | 2.5 | 4.7 | 9.1↓ |
| Clean HR | 0.5 | 0.6 | 0.9 | 4.2 |

Figure: `figures/goal10_faces_models.png`.

## Plates — four readers, four subsets
**CCPD-real** — char acc (%)

| Method | EasyOCR | TrOCR | PaddleOCR-S | PaddleOCR-M |
|---|---|---|---|---|
| Bicubic | 25.0 | 52.6 | 80.1 | 64.6 |
| Real-ESRGAN | 44.0↑ | 62.0↑ | 70.9↓ | 64.5 |
| SwinIR-M | 39.1↑ | 55.1 | 69.2↓ | 63.0 |
| MambaIR | 54.8↑ | 69.5↑ | 77.9↓ | 70.9↑ |
| ResShift v3 | 41.2↑ | 63.8↑ | 75.7↓ | 67.0↑ |
| Lanczos | 24.8 | 52.8 | 80.4 | 64.0 |
| Bicubic+USM | 20.8↓ | 53.1 | 79.2↓ | 62.4↓ |
| NLM+USM | 32.0↑ | 55.0↑ | 78.8↓ | 65.2 |

**CCPD-syn** — char acc (%)

| Method | EasyOCR | TrOCR | PaddleOCR-S | PaddleOCR-M |
|---|---|---|---|---|
| Bicubic | 61.7 | 73.9 | 88.9 | 78.5 |
| Real-ESRGAN | 65.0↑ | 79.1↑ | 87.3↓ | 81.0↑ |
| SwinIR-M | 58.0↓ | 73.5 | 85.2↓ | 79.2 |
| MambaIR | 67.0↑ | 82.6↑ | 91.0↑ | 85.2↑ |
| ResShift v3 | 66.4↑ | 81.9↑ | 89.8 | 84.5↑ |
| Lanczos | 60.9 | 73.7 | 87.0↓ | 76.9↓ |
| Bicubic+USM | 58.7↓ | 73.9 | 89.0 | 76.6↓ |
| NLM+USM | 59.1↓ | 73.9 | 88.5 | 78.1 |
| Clean HR | 73.9 | 89.0 | 98.0 | 93.9 |

**UFPR-real** — char acc (%)

| Method | EasyOCR | TrOCR | PaddleOCR-S | PaddleOCR-M |
|---|---|---|---|---|
| Bicubic | 76.0 | 95.5 | 95.8 | 92.8 |
| Real-ESRGAN | 74.6 | 92.0↓ | 91.6↓ | 88.1↓ |
| SwinIR-M | 68.9↓ | 92.1↓ | 92.0↓ | 88.7↓ |
| MambaIR | 74.0 | 94.9 | 93.9↓ | 91.6↓ |
| ResShift v3 | 70.2↓ | 94.8 | 94.1↓ | 91.2↓ |
| Lanczos | 76.0 | 95.7 | 95.0↓ | 92.3↓ |
| Bicubic+USM | 75.2 | 95.3 | 95.8 | 92.5 |
| NLM+USM | 73.7 | 95.0 | 95.6 | 92.3 |

**UFPR-syn** — char acc (%)

| Method | EasyOCR | TrOCR | PaddleOCR-S | PaddleOCR-M |
|---|---|---|---|---|
| Bicubic | 6.3 | 31.0 | 21.4 | 24.3 |
| Real-ESRGAN | 6.6 | 16.7↓ | 12.0↓ | 12.4↓ |
| SwinIR-M | 3.6↓ | 13.8↓ | 5.9↓ | 8.0↓ |
| MambaIR | 14.7↑ | 22.6↓ | 16.8↓ | 18.4↓ |
| ResShift v3 | 10.9↑ | 22.0↓ | 16.5↓ | 16.8↓ |
| Lanczos | 6.0 | 30.5 | 20.0 | 22.6 |
| Bicubic+USM | 6.4 | 28.4↓ | 19.0↓ | 20.6↓ |
| NLM+USM | 6.6 | 28.1↓ | 19.5 | 21.0↓ |
| Clean HR | 72.7 | 96.1 | 97.0 | 93.3 |

Figure: `figures/goal10_plates_readers.png`.

### UFPR with Brazilian layout correction
**CCPD-real** — char acc lc (%)

| Method |  |
|---|

**CCPD-syn** — char acc lc (%)

| Method |  |
|---|

**UFPR-real** — char acc lc (%)

| Method | EasyOCR | TrOCR | PaddleOCR-S | PaddleOCR-M |
|---|---|---|---|---|
| Bicubic | 78.4 | 97.3 | 98.0 | 95.5 |
| Real-ESRGAN | 75.7 | 93.8↓ | 94.4↓ | 92.4↓ |
| SwinIR-M | 71.3↓ | 94.2↓ | 94.6↓ | 93.3↓ |
| MambaIR | 75.3 | 96.2↓ | 96.2↓ | 94.6 |
| ResShift v3 | 71.4↓ | 96.5↓ | 96.3↓ | 94.5 |
| Lanczos | 78.0 | 97.3 | 97.2↓ | 95.3 |
| Bicubic+USM | 77.3 | 97.2 | 97.8 | 95.2 |
| NLM+USM | 75.4↓ | 97.0 | 97.8 | 95.2 |

**UFPR-syn** — char acc lc (%)

| Method | EasyOCR | TrOCR | PaddleOCR-S | PaddleOCR-M |
|---|---|---|---|---|
| Bicubic | 6.8 | 34.4 | 22.7 | 26.0 |
| Real-ESRGAN | 7.7 | 19.8↓ | 13.6↓ | 14.7↓ |
| SwinIR-M | 4.1↓ | 16.6↓ | 6.4↓ | 8.7↓ |
| MambaIR | 15.6↑ | 26.6↓ | 18.3↓ | 20.8↓ |
| ResShift v3 | 11.2↑ | 24.4↓ | 17.9↓ | 18.4↓ |
| Lanczos | 6.5 | 32.9 | 21.9 | 24.9 |
| Bicubic+USM | 6.7 | 31.6↓ | 20.0↓ | 21.4↓ |
| NLM+USM | 6.9 | 31.3↓ | 20.7↓ | 22.3↓ |
| Clean HR | 73.2 | 97.8 | 98.7 | 96.6 |


## Metric–utility agreement
Kendall τ (8 methods) per subset × utility model: `results/supp/supp_tau.csv`; figure `figures/goal10_metric_tau.png`.
Per-image Spearman: `results/supp/supp_rho.csv`.

## Severity analysis
Gain over bicubic by degradation tercile (synthetic subsets) or input-size tercile (native subsets): `results/supp/supp_severity.csv`, figure `figures/goal10_severity.png`.

## Problems and decisions
- (review after the run: models that failed to load are listed in the status table and `logs/nb8_errors.txt`)
- UFPR frames of one vehicle are correlated (video tracks); results are reported per plate, with the number of vehicles given above.

## Paper-ready text
(Write after reviewing the verdicts above: Section "Robustness and generalisation" — five recognisers, four readers, a second plate dataset, classical baselines, ten metrics, severity.)
