# Goal 6b — OCR Robustness Check: EasyOCR vs. PaddleOCR

## Objective
The plate findings in Goals 6–8 rest on one OCR engine, EasyOCR, which was fixed in the protocol. This check asks whether those findings are a property of the restored images or a quirk of that one reader. EasyOCR **remains the primary engine**: replacing it after the results were known would be selective reporting. PaddleOCR is reported as a pre-specified robustness check.

## What was done
- Notebook `NB7_ocr_compare.ipynb` (NB7 v2).
  - PaddlePaddle 3.2.2 on cpu, PaddleOCR 3.7.0.
  - Models: `PP-OCRv5_server_rec` recogniser and `PP-OCRv5_mobile_det` detector (PP-OCRv5).
- Three readers on the same 500 real and 500 synthetic CCPD plates, for every restoration method (and the clean HR image on the synthetic subset):
  - **EasyOCR**: detector + recogniser, English allow-list (primary; NB4 results reused);
  - **Paddle rec**: PP-OCRv5 recogniser only, on the plate crop;
  - **Paddle det+rec**: the full PP-OCRv5 pipeline, with document orientation, unwarping and text-line orientation disabled.
- Identical scoring for every engine:
  - keep A–Z and 0–9 (O→0 and I→1 for Paddle, which has no allow-list);
  - take the last 6 characters;
  - Levenshtein character accuracy and exact match.
  - Paddle also reads the Chinese province character, so its full 7-character accuracy is given too.
- Statistics, the same as in Goal 6:
  - bootstrap 95% CIs;
  - Wilcoxon signed-rank (character accuracy) and exact McNemar (exact match) against bicubic, Holm-corrected over the four methods within each engine × subset;
  - Kendall τ of the method rankings between engines.
- Files:
  - `results/ocr_compare.csv` (per plate, engine and method);
  - `results/ocr_compare_summary.csv`;
  - `results/ocr_compare_pbw.csv`;
  - `figures/goal6b_ocr_compare.png` / `.pdf`.

## Results
### 1. Accuracy of each engine (%; ↑ / ↓ = significantly better / worse than bicubic, Holm p < 0.05)
| Subset | Method | EasyOCR char | Paddle rec char | Paddle det+rec char | EasyOCR exact | Paddle rec exact | Paddle det+rec exact |
|---|---|---|---|---|---|---|---|
| plate_real | Bicubic | 25.0 | 80.1 | 73.5 | 1.0 | 45.4 | 45.0 |
| plate_real | Real-ESRGAN | 44.0↑ | 70.9↓ | 67.9↓ | 6.0↑ | 36.2↓ | 30.6↓ |
| plate_real | SwinIR-M | 39.1↑ | 69.2↓ | 71.7↓ | 4.0↑ | 34.4↓ | 35.4↓ |
| plate_real | MambaIR | 54.8↑ | 77.9↓ | 74.4 | 12.8↑ | 44.6 | 43.8 |
| plate_real | ResShift v3 | 41.2↑ | 75.7↓ | 70.5↓ | 4.2↑ | 40.2↓ | 35.0↓ |
| plate_syn | Bicubic | 61.7 | 88.9 | 84.4 | 16.2 | 69.2 | 69.2 |
| plate_syn | Real-ESRGAN | 65.0↑ | 87.3↓ | 87.2 | 18.6 | 64.6 | 65.2 |
| plate_syn | SwinIR-M | 58.0↓ | 85.2↓ | 85.4 | 15.2 | 65.6 | 66.4 |
| plate_syn | MambaIR | 67.0↑ | 91.0↑ | 89.3↑ | 23.8↑ | 73.4 | 70.2 |
| plate_syn | ResShift v3 | 66.4↑ | 89.8 | 89.1↑ | 22.8↑ | 71.2 | 70.8 |
| plate_syn | *Clean HR* | 73.9 | 98.0 | 99.0 | 29.8 | 93.4 | 96.4 |

Difference between Paddle rec and EasyOCR, in character-accuracy points (paired Wilcoxon, Holm):
- bicubic real plates: +55.1 (p = 3e-77);
- clean synthetic plates: +24.2 (p = 4.3e-56).

**PaddleOCR is the significantly stronger plate reader on these data.**

### 2. Does the plate conclusion depend on the OCR engine?
| Subset | Method | EasyOCR gain | Paddle rec gain | Paddle det+rec gain | Same verdict? |
|---|---|---|---|---|---|
| plate_real | Real-ESRGAN | +19.0 ↑ | -9.1 ↓ | -5.6 ↓ | **no** |
| plate_real | SwinIR-M | +14.1 ↑ | -10.9 ↓ | -1.8 ↓ | **no** |
| plate_real | MambaIR | +29.8 ↑ | -2.2 ↓ | +0.9 = | **no** |
| plate_real | ResShift v3 | +16.2 ↑ | -4.3 ↓ | -3.0 ↓ | **no** |
| plate_syn | Real-ESRGAN | +3.3 ↑ | -1.6 ↓ | +2.8 = | **no** |
| plate_syn | SwinIR-M | -3.7 ↓ | -3.7 ↓ | +1.0 = | **no** |
| plate_syn | MambaIR | +5.3 ↑ | +2.1 ↑ | +5.0 ↑ | yes |
| plate_syn | ResShift v3 | +4.7 ↑ | +0.9 = | +4.7 ↑ | **no** |

**1 of 8** method × subset cells receive the same verdict (better / no difference / worse than bicubic) under all three readers.

Method ranking agreement: plate_real easyocr vs paddle_rec: τ = 0.00 (best: MambaIR vs Bicubic); plate_real easyocr vs paddle_pipe: τ = -0.20 (best: MambaIR vs MambaIR); plate_syn easyocr vs paddle_rec: τ = 0.80 (best: MambaIR vs MambaIR); plate_syn easyocr vs paddle_pipe: τ = 0.80 (best: MambaIR vs MambaIR).

Real-plate gain from restoration, by reader (character-accuracy points):
- EasyOCR +14.1 to +29.8, best method MambaIR;
- Paddle rec -10.9 to -2.2, best method Bicubic;
- Paddle det+rec -5.6 to +0.9, best method MambaIR.

### 3. EasyOCR's plausible-but-wrong reads: reader error or invented characters?
For every restored plate that EasyOCR read as a complete but wrong 6-character plate, we checked what PaddleOCR (rec) read.
- If Paddle reads it **correctly**, the image was legible and the error was EasyOCR's.
- If Paddle reads the **same wrong plate**, two independent readers agree on characters that are not on the real plate. That is strong evidence that restoration *wrote* those characters into the image.

(Bicubic and clean-HR rows are reference points; the summary below uses restored plates only.)

| Subset | Method | EasyOCR plausible-but-wrong (n) | Paddle reads it **correctly** | Paddle reads the **same wrong plate** | Paddle reads something else |
|---|---|---|---|---|---|
| plate_real | Bicubic | 76 | 59.2 % | 1.3 % | 39.5 % |
| plate_real | MambaIR | 357 | 44.8 % | 4.5 % | 50.7 % |
| plate_real | Real-ESRGAN | 241 | 47.7 % | 3.3 % | 49.0 % |
| plate_real | ResShift v3 | 223 | 51.1 % | 3.1 % | 45.7 % |
| plate_real | SwinIR-M | 213 | 46.9 % | 2.3 % | 50.7 % |
| plate_syn | Bicubic | 291 | 77.0 % | 1.4 % | 21.6 % |
| plate_syn | *Clean HR* | 334 | 91.9 % | 0.9 % | 7.2 % |
| plate_syn | MambaIR | 350 | 70.3 % | 3.1 % | 26.6 % |
| plate_syn | Real-ESRGAN | 339 | 62.5 % | 2.1 % | 35.4 % |
| plate_syn | ResShift v3 | 345 | 70.4 % | 2.0 % | 27.5 % |
| plate_syn | SwinIR-M | 301 | 73.8 % | 3.0 % | 23.3 % |

Over all restored plates:
- 59.6 % of EasyOCR's plausible-but-wrong reads are read correctly by Paddle. This is a lower bound on reader-induced errors.
- 3.0 % are read as the identical wrong plate. This is the best estimate of restoration-induced hallucination that we can make without human labels.

### 4. Per-plate agreement of the two readers
| Subset | Method | Identical reading | Both exact | Either exact | Spearman ρ (char-acc) |
|---|---|---|---|---|---|
| plate_real | Bicubic | 4.8 % | 1.0 % | 45.4 % | 0.47 |
| plate_real | MambaIR | 14.4 % | 10.6 % | 46.8 % | 0.50 |
| plate_real | Real-ESRGAN | 9.2 % | 5.6 % | 36.6 % | 0.59 |
| plate_real | ResShift v3 | 7.2 % | 3.8 % | 40.6 % | 0.55 |
| plate_real | SwinIR-M | 8.6 % | 3.8 % | 34.6 % | 0.57 |
| plate_syn | Bicubic | 17.8 % | 15.4 % | 70.0 % | 0.52 |
| plate_syn | *Clean HR* | 30.0 % | 29.4 % | 93.8 % | 0.21 |
| plate_syn | MambaIR | 25.2 % | 22.6 % | 74.6 % | 0.37 |
| plate_syn | Real-ESRGAN | 19.0 % | 17.4 % | 65.8 % | 0.47 |
| plate_syn | ResShift v3 | 23.0 % | 21.2 % | 72.8 % | 0.40 |
| plate_syn | SwinIR-M | 19.6 % | 14.4 % | 66.4 % | 0.56 |

### 5. Full plate including the Chinese province character (Paddle rec, exact %)
| Subset | Bicubic | Real-ESRGAN | SwinIR-M | MambaIR | ResShift v3 | *Clean HR* |
|---|---|---|---|---|---|---|
| plate_real | 16.8 | 4.8 | 6.2 | 7.0 | 11.4 | — |
| plate_syn | 45.4 | 20.2 | 24.2 | 25.2 | 32.0 | 88.0 |

Figure: `figures/goal6b_ocr_compare.png`.

## Decision
- **EasyOCR stays the primary plate reader in the paper**, as fixed in the protocol (Goal 2). All main tables keep EasyOCR numbers.
- PaddleOCR is reported as a robustness check, in one paragraph and one figure, and possibly a supplementary table.
- The plate conclusion "restoration helps real low-quality plates; the gain is far smaller on synthetic degradations" is **only partly robust to the choice of reader — the cells marked **no** above must be discussed**.
- The plausible-but-wrong analysis in Goal 7 is refined: part of what looked like hallucination is reader error, and the "same wrong plate" share is the stricter estimate. It complements the optional human audit (NB6 `AUDIT_MODE`).

## Paper-ready text
**Robustness to the OCR engine.** Because plate accuracy is measured through a recogniser, the plate findings could reflect the reader rather than the restored image. We therefore repeated the plate evaluation with PaddleOCR (PP-OCRv5), both as a recogniser on the plate crop and as a full detection–recognition pipeline, under identical scoring. On unrestored real plates PaddleOCR differed from EasyOCR by +55.1 character-accuracy points (Holm-corrected p = 3e-77). Of the 8 method–subset comparisons against bicubic, 1 reached the same verdict under all three readers. On real plates the restoration gain ranged from +14.1 to +29.8 points with EasyOCR and from -10.9 to -2.2 points with PaddleOCR. Among restored plates that EasyOCR read as a complete but wrong plate, PaddleOCR read 59.6 % correctly, so those errors are attributable to the reader. It returned exactly the same wrong string for 3.0 %, which indicates characters invented by the restoration model rather than misread.
