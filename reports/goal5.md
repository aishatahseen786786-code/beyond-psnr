# Goal 5 — Image-Quality Metrics

## Objective
Measure how good every restored image *looks* and how close it is to the original, with the standard metrics used in restoration papers, so that Goals 6–8 can test whether these scores predict downstream usefulness (Gap C).

## What was done
- Notebook: `NB3_quality.ipynb`, GPU Tesla T4, pyiqa 0.1.16.
- Full-reference metrics (PSNR, SSIM, LPIPS) on the two synthetic subsets, where the clean image is known; no-reference metrics (MUSIQ, CLIP-IQA, NIQE) on all four subsets. The clean HR images of the synthetic subsets were also scored with the no-reference metrics as an upper reference.
- Per-image scores: `results/quality.csv`; means with bootstrap 95% CIs and paired tests: `results/quality_summary.csv`; rankings: `results/quality_ranks.csv`; metric agreement: `results/quality_metric_agreement.csv`; figure: `figures/goal5_quality.png` / `.pdf`.

## Settings
| Setting | Value |
|---|---|
| PSNR / SSIM | Y channel of YCbCr, 4-pixel border cropped (standard SR protocol) |
| LPIPS | AlexNet, v0.1 |
| MUSIQ | KonIQ-10k weights |
| CLIP-IQA | default (RN50 prompt pair) |
| NIQE | original parameters; counted only for images with ≥ 4 blocks of 96×96 px (coverage: face_real 0/10315, face_syn 4815/4815, plate_real 2470/2500, plate_syn 475/2500) |
| Confidence intervals | 2,000 bootstrap resamples of the image mean |
| Significance | paired Wilcoxon signed-rank test vs. bicubic on the same images, Holm-corrected per subset × metric; † = p < 0.05 |

## Results
Means over all images; **bold** = best learned method or baseline; † = significantly different from bicubic.

### face_real (TinyFace, native low resolution)
| Method | MUSIQ ↑ | CLIPIQA ↑ | NIQE ↓ |
|---|---|---|---|
| Bicubic | 16.3 | 0.447 | — |
| Real-ESRGAN | 24.7† | 0.537† | — |
| SwinIR-M | 23.8† | **0.539**† | — |
| MambaIR | **26.7**† | 0.521† | — |
| ResShift v3 | 22.3† | 0.522† | — |

### face_syn (LFW, synthetic degradation)
| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | MUSIQ ↑ | CLIPIQA ↑ | NIQE ↓ |
|---|---|---|---|---|---|---|
| Bicubic | 26.91 | 0.738 | 0.455 | 18.5 | 0.480 | 8.64 |
| Real-ESRGAN | 25.73† | 0.786† | 0.227† | **58.6**† | 0.538† | **5.64**† |
| SwinIR-M | 26.01† | 0.783† | 0.248† | 48.7† | 0.538† | 6.12† |
| MambaIR | 27.07† | 0.805† | **0.194**† | 52.5† | 0.477 | 6.08† |
| ResShift v3 | **27.51**† | **0.806**† | 0.195† | 49.9† | **0.601**† | 7.09† |
| *Clean HR (reference)* | — | — | — | 48.7 | 0.489 | 5.53 |

### plate_real (CCPD blur + far, native)
| Method | MUSIQ ↑ | CLIPIQA ↑ | NIQE ↓ |
|---|---|---|---|
| Bicubic | 18.9 | 0.271 | 10.95 |
| Real-ESRGAN | 59.7† | 0.518† | **6.98**† |
| SwinIR-M | 51.6† | 0.497† | 7.17† |
| MambaIR | **61.2**† | **0.557**† | 8.14† |
| ResShift v3 | 44.0† | 0.379† | 8.32† |

### plate_syn (CCPD base, synthetic degradation)
| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | MUSIQ ↑ | CLIPIQA ↑ | NIQE ↓ |
|---|---|---|---|---|---|---|
| Bicubic | **24.83** | 0.681 | 0.398 | 20.3 | 0.535 | 8.81 |
| Real-ESRGAN | 21.30† | 0.679 | 0.205† | 53.3† | 0.623† | **8.52** |
| SwinIR-M | 21.59† | 0.683 | 0.205† | 48.1† | 0.615† | 8.96 |
| MambaIR | 21.03† | 0.679 | 0.208† | **55.0**† | **0.654**† | 9.10 |
| ResShift v3 | 24.40† | **0.724**† | **0.177**† | 42.9† | 0.616† | 11.21† |
| *Clean HR (reference)* | — | — | — | 29.3 | 0.389 | 10.50 |

### Do the metrics agree with each other?
Kendall τ compares how two metrics *rank the five methods* (1 = same order, −1 = reversed); Spearman ρ correlates the two metrics over all individual restored images. Signs are aligned so that higher always means better.

| Subset | Metric pair | Kendall τ (methods) | Spearman ρ (images) |
|---|---|---|---|
| face_real | MUSIQ vs CLIPIQA | 0.20 | 0.41 |
| face_syn | PSNR vs SSIM | 0.40 | 0.69 |
| face_syn | PSNR vs LPIPS | 0.20 | 0.25 |
| face_syn | PSNR vs MUSIQ | -0.20 | -0.22 |
| face_syn | PSNR vs CLIPIQA | 0.00 | -0.15 |
| face_syn | PSNR vs NIQE | -0.40 | -0.37 |
| face_syn | SSIM vs LPIPS | 0.80 | 0.63 |
| face_syn | SSIM vs MUSIQ | 0.40 | 0.14 |
| face_syn | SSIM vs CLIPIQA | 0.20 | -0.04 |
| face_syn | SSIM vs NIQE | 0.20 | -0.12 |
| face_syn | LPIPS vs MUSIQ | 0.60 | 0.48 |
| face_syn | LPIPS vs CLIPIQA | 0.00 | 0.11 |
| face_syn | LPIPS vs NIQE | 0.40 | 0.25 |
| face_syn | MUSIQ vs CLIPIQA | 0.00 | 0.35 |
| face_syn | MUSIQ vs NIQE | 0.80 | 0.62 |
| face_syn | CLIPIQA vs NIQE | -0.20 | 0.16 |
| plate_real | MUSIQ vs CLIPIQA | 1.00 | 0.76 |
| plate_real | MUSIQ vs NIQE | 0.60 | 0.50 |
| plate_real | CLIPIQA vs NIQE | 0.60 | 0.36 |
| plate_syn | PSNR vs SSIM | 0.60 | 0.59 |
| plate_syn | PSNR vs LPIPS | 0.20 | -0.25 |
| plate_syn | PSNR vs MUSIQ | -1.00 | -0.37 |
| plate_syn | PSNR vs CLIPIQA | -0.80 | -0.29 |
| plate_syn | PSNR vs NIQE | 0.00 | -0.16 |
| plate_syn | SSIM vs LPIPS | 0.60 | 0.28 |
| plate_syn | SSIM vs MUSIQ | -0.60 | 0.16 |
| plate_syn | SSIM vs CLIPIQA | -0.40 | 0.04 |
| plate_syn | SSIM vs NIQE | -0.40 | -0.29 |
| plate_syn | LPIPS vs MUSIQ | -0.20 | 0.37 |
| plate_syn | LPIPS vs CLIPIQA | 0.00 | 0.25 |
| plate_syn | LPIPS vs NIQE | -0.40 | -0.28 |
| plate_syn | MUSIQ vs CLIPIQA | 0.80 | 0.50 |
| plate_syn | MUSIQ vs NIQE | 0.00 | 0.14 |
| plate_syn | CLIPIQA vs NIQE | -0.20 | -0.04 |

### Automatic findings
- **face_syn:** best PSNR = ResShift v3 (27.51 dB), best SSIM = ResShift v3, best LPIPS = MambaIR, best MUSIQ = Real-ESRGAN, best CLIP-IQA = ResShift v3. Learned methods with *lower* PSNR than bicubic: Real-ESRGAN, SwinIR-M.
- **plate_syn:** best PSNR = Bicubic (24.83 dB), best SSIM = ResShift v3, best LPIPS = ResShift v3, best MUSIQ = MambaIR, best CLIP-IQA = MambaIR. Learned methods with *lower* PSNR than bicubic: MambaIR, Real-ESRGAN, ResShift v3, SwinIR-M.
- **face_real:** MUSIQ ranks the methods MambaIR > Real-ESRGAN > SwinIR-M > ResShift v3 > Bicubic.
- **face_syn:** MUSIQ ranks the methods Real-ESRGAN > MambaIR > ResShift v3 > SwinIR-M > Bicubic.
- **plate_real:** MUSIQ ranks the methods MambaIR > Real-ESRGAN > SwinIR-M > ResShift v3 > Bicubic.
- **plate_syn:** MUSIQ ranks the methods MambaIR > Real-ESRGAN > SwinIR-M > ResShift v3 > Bicubic.
- **face_syn:** agreement between PSNR and MUSIQ — method ranking Kendall τ = -0.20, image-level Spearman ρ = -0.22.
- **plate_syn:** agreement between PSNR and MUSIQ — method ranking Kendall τ = -1.00, image-level Spearman ρ = -0.37.

## Problems and decisions
- NIQE is unreliable on small images (it fits statistics over 96×96 blocks), so it is reported only where an image has at least 4 blocks; on TinyFace almost no restored face is large enough. MUSIQ and CLIP-IQA are therefore the main no-reference metrics.
- No-reference metrics on the clean HR images give an upper reference, not a target: a restoration can score *above* the clean image on MUSIQ/CLIP-IQA by adding artificial sharpness.
- (add anything else that failed or changed)

## Paper-ready text
**Image quality.** Table X reports full-reference fidelity (PSNR, SSIM, LPIPS) on the synthetic subsets and no-reference perceptual quality (MUSIQ, CLIP-IQA, NIQE) on all subsets. (Write 3–4 sentences from the automatic findings above: which method is most faithful, which looks best to no-reference metrics, and whether those are the same method. The agreement table gives the evidence for the claim that fidelity and perceptual metrics disagree.)

## Open items → Goal 6
- Downstream utility: ArcFace identification on face_real, verification on face_syn, EasyOCR on both plate subsets — for every method.
