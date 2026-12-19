# Goal 3 — Model Setup and Pilot

## Objective
Install the four restoration models with their official pretrained weights, confirm each one produces valid ×4 output on every subset, measure speed and memory, and check that the downstream evaluators (EasyOCR, ArcFace) are usable before the full run.

## What was done
- Notebook: `NB2_restore.ipynb`, `MODE = 'pilot'`, 10 images per subset (TinyFace: probes only), seed 2026.
- GPU: Tesla T4 (15.6 GB), PyTorch 2.11.0+cu130, Python 3.13.15.
- Real-ESRGAN and SwinIR loaded with `spandrel`; MambaIR from the official v1 architecture file; ResShift from the official repository (commit `bb03b7d21614`).
- MambaIR's selective scan: triton (max relative error vs. the sequential reference: 1.1e-07).

## Settings
| Method | Family | Checkpoint | Params (M) |
|---|---|---|---|
| Bicubic | Baseline | `—` | 0.0 |
| Real-ESRGAN | GAN | `RealESRGAN_x4plus.pth` | 16.7 |
| SwinIR-M (real-world ×4) | Transformer | `003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth` | 11.72 |
| MambaIR (real-world SR) | State-space | `MambaIR_real.pth` | 20.57 |
| ResShift v3 | Diffusion | `resshift_realsrx4_s4_v3.pth` | 173.92 |

MambaIR configuration read from the checkpoint: {"upscale": 4, "in_chans": 3, "img_size": 64, "img_range": 1.0, "embed_dim": 180, "depths": [6, 6, 6, 6, 6, 6], "d_state": 16, "mlp_ratio": 2.0, "upsampler": "pixelshuffle", "resi_connection": "1conv"}.
ResShift: 4 sampling steps, fp16 autocast, input padded to a multiple of 64, fixed seed per image.

## Results
**Speed (median ms per image) and peak GPU memory**
| Method | face_real | face_syn | plate_real | plate_syn | Peak VRAM (MB) | Est. full run (min) |
|---|---|---|---|---|---|---|
| Bicubic | 0 | 0 | 0 | 0 | 1 | 0 |
| Real-ESRGAN | 62 | 134 | 262 | 82 | 145 | 7 |
| SwinIR-M (real-world ×4) | 60 | 72 | 192 | 96 | 189 | 6 |
| MambaIR (real-world SR) | 82 | 276 | 540 | 157 | 646 | 13 |
| ResShift v3 | 345 | 342 | 760 | 492 | 2776 | 28 |

**Pilot PSNR vs. ground truth (dB, 10 images; indicative only)**
| Method | face_syn | plate_syn |
|---|---|---|
| Bicubic | 23.97 | 20.76 |
| Real-ESRGAN | 24.42 | 19.14 |
| SwinIR-M (real-world ×4) | 24.53 | 19.0 |
| MambaIR (real-world SR) | 25.63 | 19.13 |
| ResShift v3 | 25.58 | 21.06 |

**OCR pilot.** Clean HR crops: **75.3%** character accuracy, 32.0% exact plates (n = 50). Bicubic-upscaled LR: 74.3% character accuracy. **Decision: KEEP EasyOCR.**

**ArcFace floor check.** LFW verification (500 pairs, 10-fold): clean HR **99.6%**, bicubic-upscaled LR **95.8%**. TinyFace rank-1 with bicubic: **54.0%** (chance 0.06%). Faces without a detected landmark set in LFW HR: 0. **Decision: OK — no floor effect.**

Figures: `figures/goal3_<subset>_grid.png`. Raw logs: `results/timing_pilot.csv`, `results/goal3_ocr_pilot.csv`, `results/goal3_face_floor.json`, `logs/goal3_models.json`.

## Problems and decisions
- Restormer (Cycle 1) has no super-resolution checkpoint, so SwinIR represents the Transformer family (decided in Goal 1).
- The public SwinIR real-world ×4 model is GAN-trained, like Real-ESRGAN; the two therefore differ in architecture (CNN vs. Transformer) but share an adversarial training objective. This is stated in the paper.
- MambaIR's official selective-scan CUDA package (`mamba_ssm`) must be compiled on Colab; the same operation was implemented as a small Triton GPU kernel (with an exact PyTorch fallback) and checked against the sequential reference (relative error above). It affects speed only, not outputs.
- (add anything else that failed or changed)

## Paper-ready text
**Implementation details.** All restoration models are used with their official pretrained weights and no fine-tuning, at ×4 scale: Real-ESRGAN (RRDBNet, `RealESRGAN_x4plus`), SwinIR-M trained for real-world ×4 super-resolution with BSRGAN degradations, MambaIR trained for real-world super-resolution, and ResShift (v3, 4 sampling steps). Bicubic interpolation serves as the no-restoration baseline. Every method receives the identical low-quality input and produces an output of exactly 4× its size; inputs that do not satisfy a model's size constraint are padded and the padding is removed from the output. ResShift is run with a fixed random seed per image. Experiments were run on a single Tesla T4 GPU.

## Open items → Goal 4
- Set `MODE = 'full'` in NB2 and run all (estimated total: about 54 min of GPU time).
- Look at the pilot grids for any method that fails visibly (colour shift, blank output) before the full run.
