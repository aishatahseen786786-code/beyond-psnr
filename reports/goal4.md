# Goal 4 — Restoration Run

## Objective
Restore every evaluation image once with every method and store the outputs for Goals 5–7.

## What was done
- Notebook: `NB2_restore.ipynb`, `MODE = 'full'`, GPU NVIDIA A100-SXM4-40GB (42.4 GB).
- Outputs stored as `outputs/<subset>/<method>.zip` (PNG, ×4). Timing per image in `results/timing_full.csv`.

## Results
**Images restored**
| Method | face_real (2063) | face_syn (963) | plate_real (500) | plate_syn (500) |
|---|---|---|---|---|
| Bicubic | 2063 | 963 | 500 | 500 |
| Real-ESRGAN | 2063 | 963 | 500 | 500 |
| SwinIR-M (real-world ×4) | 2063 | 963 | 500 | 500 |
| MambaIR (real-world SR) | 2063 | 963 | 500 | 500 |
| ResShift v3 | 2063 | 963 | 500 | 500 |

**Speed (median ms per image) and peak GPU memory**
| Method | face_real | face_syn | plate_real | plate_syn | Peak VRAM (MB) | Est. total (min) |
|---|---|---|---|---|---|---|
| Bicubic | 0 | 0 | 0 | 0 | 1 | 0 |
| Real-ESRGAN | 39 | 39 | 54 | 56 | 297 | 3 |
| SwinIR-M (real-world ×4) | 52 | 33 | 88 | 64 | 282 | 4 |
| MambaIR (real-world SR) | 62 | 164 | 301 | 102 | 982 | 8 |
| ResShift v3 | 247 | 251 | 299 | 278 | 5014 | 17 |

Measured GPU time per method (min): Bicubic 0.0, Real-ESRGAN 3.0, SwinIR-M (real-world ×4) 3.6, MambaIR (real-world SR) 8.3, ResShift v3 17.5.

Figures: `figures/goal4_<subset>_grid.png`.

## Problems and decisions
- (fill in: disconnects, failed images, anything re-run)

## Paper-ready text
**Computational cost.** Table X reports the median inference time per image and the peak GPU memory of each method on a single NVIDIA A100-SXM4-40GB. (Fill in the main observation, e.g. how much slower the diffusion model is than the one-pass models.)

## Open items → Goal 5
- Compute quality metrics: PSNR/SSIM/LPIPS on face_syn and plate_syn; MUSIQ/CLIP-IQA/NIQE on all subsets.
