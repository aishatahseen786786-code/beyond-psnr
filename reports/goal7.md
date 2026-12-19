# Goal 7 — Trust

## Objective
Show *how* restoration fails, not only how often: whether it changes a person's identity, creates false matches, invents plate characters, and makes images look machine-generated (Gap B — fidelity vs. hallucination).

## What was done
- Notebook: `NB5_trust.ipynb`, GPU Tesla T4. Re-analysis of the Goal 6 per-image results; only the fake detector is new computation.
- **Deployment threshold:** the ArcFace verification threshold that maximises accuracy on the *clean* LFW pairs (cosine ≥ 0.356), i.e. a system calibrated on normal images and then fed restored ones.
- **Identity lost:** a restored face whose similarity to its own clean photo is below that threshold — it would no longer be verified as the same person.
- **Plausible-but-wrong plate:** EasyOCR returns a complete 6-character plate that does not match the ground truth (the dangerous error: it looks valid). *New* plausible-but-wrong = bicubic gave an incomplete read, restoration turned it into a complete wrong one.
- **Fake detector (exploratory):** UnivFD (Ojha et al., CVPR 2023; CLIP ViT-L/14 + linear probe, official weights, commit `030495aea330`), applied to the 963 LFW faces (224×224 centre crop, no resizing), with the clean originals as the false-positive baseline.
- Tests: exact McNemar vs. bicubic on paired binary outcomes, Holm-corrected across the four methods († = p < 0.05).
- Files: `results/trust_faces.csv`, `trust_tinyface_flips.csv`, `trust_plates.csv`, `trust_plate_substitutions.csv`, `trust_fake_detector.csv`; figures `goal7_trust.png/.pdf`, `goal7_faces_failures.png`, `goal7_plate_failures.png`.

## Results
### Faces — identity (LFW, 963 faces / 500 pairs)
| Method | Identity sim. (mean) | 10th pct. | Identity lost | Worse than bicubic | FNMR | FMR |
|---|---|---|---|---|---|---|
| Bicubic | 0.496 | 0.347 | 11.3% | — | 53.6% | 0.0% |
| Real-ESRGAN | 0.290 | 0.155 | 72.9% † | 98.8% | 36.8% † | 1.6% |
| SwinIR-M | 0.331 | 0.192 | 59.4% † | 97.2% | 58.4% | 0.8% |
| MambaIR | 0.306 | 0.170 | 70.2% † | 98.7% | 38.4% † | 1.2% |
| ResShift v3 | 0.316 | 0.182 | 65.5% † | 98.3% | 79.2% † | 0.0% |
| Clean HR | 1.000 | 1.000 | 0.0% | — | 0.4% | 0.0% |

### Faces — which TinyFace probes break or get fixed (vs. bicubic, 300 probes)
| Method | Probes lost (✓→✗) | Probes gained (✗→✓) | Net | Mean top-1 similarity of *wrong* matches |
|---|---|---|---|---|
| Real-ESRGAN | 14.7% | 3.3% | -11.3 pts † | 0.531 |
| SwinIR-M | 17.7% | 4.0% | -13.7 pts † | 0.514 |
| MambaIR | 16.3% | 3.7% | -12.7 pts † | 0.525 |
| ResShift v3 | 15.3% | 2.7% | -12.7 pts † | 0.454 |

### Plates — invented characters (500 plates per subset)
| Subset | Method | Helped | Harmed | Plausible-but-wrong | New plausible-but-wrong | Exact lost | Exact gained |
|---|---|---|---|---|---|---|---|
| plate_real | Bicubic | — | — | 15.2% | — | — | — |
| plate_real | Real-ESRGAN | 58.6% | 11.0% | 48.2% † | 35.2% | 0.2% | 5.2% |
| plate_real | SwinIR-M | 49.8% | 14.4% | 42.6% † | 30.8% | 0.8% | 3.8% |
| plate_real | MambaIR | 74.0% | 8.2% | 71.4% † | 58.0% | 0.2% | 12.0% |
| plate_real | ResShift v3 | 56.2% | 9.2% | 44.6% † | 31.0% | 0.8% | 4.0% |
| plate_syn | Bicubic | — | — | 58.2% | — | — | — |
| plate_syn | Real-ESRGAN | 39.2% | 32.2% | 67.8% † | 14.0% | 7.6% | 10.0% |
| plate_syn | SwinIR-M | 27.8% | 37.0% | 60.2% | 8.6% | 8.2% | 7.2% |
| plate_syn | MambaIR | 43.0% | 28.8% | 70.0% † | 18.0% | 6.4% | 14.0% |
| plate_syn | ResShift v3 | 40.4% | 26.2% | 69.0% † | 15.8% | 6.4% | 13.0% |
| plate_syn | Clean HR | — | — | 66.8% | — | — | — |

Most frequent substitutions on complete reads (true → read): Bicubic: A→4 (50), A→0 (31), G→6 (19), 1→L (15), D→0 (15); MambaIR: A→4 (45), A→0 (41), 8→0 (39), G→6 (34), 8→B (31); Real-ESRGAN: A→0 (43), A→4 (36), 5→6 (31), 1→L (24), 5→1 (23); ResShift v3: A→4 (54), A→0 (33), 5→1 (25), Q→0 (25), G→6 (23); SwinIR-M: A→4 (38), 6→1 (28), 1→L (27), 8→B (26), A→0 (23).

### Fake detector on LFW faces (exploratory)
| Images | Mean P(fake) | Flagged as fake (p > 0.5) |
|---|---|---|
| Bicubic | 0.206 | 15.6% [13.3, 18.0] |
| Real-ESRGAN | 0.982 | 99.5% [99.0, 99.9] † |
| SwinIR-M | 0.953 | 97.3% [96.3, 98.2] † |
| MambaIR | 0.949 | 98.0% [97.1, 98.9] † |
| ResShift v3 | 0.950 | 97.7% [96.8, 98.5] † |
| Clean HR | 0.012 | 0.1% [0.0, 0.3] |


## Problems and decisions
- (fill in after reading the results)

## Paper-ready text
**Trustworthiness.** (Write from the tables: how often restoration loses identity at a clean-calibrated threshold, whether it causes false matches, how often it produces complete-but-wrong plates, and what the fake detector shows — labelled exploratory.)

## Open items → Goal 8
- Correlate per-image quality scores (Goal 5) with per-image utility (Goal 6) and trust (Goal 7); accept/reject H1–H4; list the gaps discovered.
