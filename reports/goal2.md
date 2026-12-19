# Goal 2 — Data Preparation

## Objective
Build four fixed, reproducible evaluation subsets (real and synthetic degradation for faces and license plates) and store them on Google Drive with manifests, so every later goal reads exactly the same images.

## What was done
- Notebook: `NB1_data_prep_v2.ipynb` (CPU runtime). Seed = 2026.
- TinyFace test set → `face_real`; LFW + official pairs → `face_syn`; CCPD2019 (`ccpd_blur`, `ccpd_fn`, `ccpd_base`) → `plate_real` and `plate_syn`.
- CCPD was streamed once with reservoir sampling; the archive was never stored on Drive.
- Each subset saved as `data/<subset>.zip` (uncompressed zip of PNGs) with `data/manifests/manifest_<subset>.csv`.

## Settings
| Setting | Value |
|---|---|
| Upscaling factor | ×4 |
| Degradation (synthetic subsets) | Gaussian blur σ∈[0.5, 2.0] → bicubic ↓4 → Gaussian noise σ∈[5.0, 25.0] → JPEG q∈[30, 70]; per-image parameters logged |
| TinyFace sampling | 300 probes, all gallery matches of their identities, 1000 distractors |
| LFW sampling | 250 same + 250 different pairs from the official 6,000; HR = centre crop to 248×248 |
| Plate crop | CCPD box + 10% horizontal / 15% vertical margin |
| plate_real filter | `ccpd_blur` and `ccpd_fn` plates ≤ 120 px wide (genuinely low-resolution) |
| plate_syn filter | `ccpd_base` plates ≥ 140 px wide (LR ≥ 35 px) |
| OCR target | 6 alphanumeric characters after the province character |

## Results
| Subset | Source | Degradation | Images | LR size (median w×h) | HR | Downstream unit |
|---|---|---|---|---|---|---|
| face_real | TinyFace | native | 2063 | 26×32 | — | 300 probes / 763 gallery / 1000 distractors, 276 identities |
| face_syn | LFW | synthetic | 963 | 62×62 | 248×248 | 500 pairs (250 same) |
| plate_real | CCPD blur + fn | native | 500 | 125×56 | — | 250 blur + 250 fn plates |
| plate_syn | CCPD base | synthetic | 500 | 76×30 | 304×120 | plates |

Previews: `figures/goal2_<subset>_samples.png`. Full statistics: `results/goal2_dataset_stats.json`.

## Problems and decisions
- **plate_real width cap (v2).** In the first run, `ccpd_blur` was sampled without a size filter; those crops were mostly 250–370 px wide, i.e. blurred but not low-resolution, which does not fit a ×4 super-resolution benchmark (outputs would be >1,000 px wide). plate_real was rebuilt keeping only plates ≤ 120 px wide in both `ccpd_blur` and `ccpd_fn`; `ccpd_fn` tops up if `ccpd_blur` has fewer than 250 such plates.
- **Very small TinyFace images** (down to about 6×9 px) are kept, because they are part of the native distribution; they are expected to be unrecognisable for every method.
- CCPD2019 archive was about 13 GB; it was downloaded to Colab's local disk and streamed once (about 20 minutes on a 2-CPU runtime), never stored on Drive.
- In the v2 run, 1,904 `ccpd_blur` and 7,210 `ccpd_fn` plates met the ≤ 120 px cap, so no top-up was needed (250 + 250).
- The plate_real median crop (125×56) is slightly wider than the 120 px cap because the crop adds a 10% margin on each side of the plate box.
- plate_real inputs (median 125×56) are larger than plate_syn inputs (median 76×30) but are motion-blurred and compressed; the two subsets therefore differ in degradation type as well as source, which is noted when comparing them.

## Paper-ready text
**Datasets.** We evaluate restoration on four subsets covering two content types and two degradation sources. *Native degradation:* for faces we use the TinyFace test set [Cheng et al., ACCV 2018], whose faces are natively low-resolution (median 26×32 pixels in our sample); we sample 300 probe images, all 763 gallery images of the corresponding 276 identities and 1000 distractors for a 1:N identification test. For license plates we use the CCPD-Blur and CCPD-FN subsets of CCPD [Xu et al., ECCV 2018], keeping only plates whose bounding box is at most 120 px wide so that the inputs are genuinely low-resolution, for a total of 500 plate crops (250 from CCPD-Blur and 250 from CCPD-FN). *Synthetic degradation:* we sample 500 verification pairs from the official LFW protocol [Huang et al., 2007] (963 unique images) and 500 plates from CCPD-Base, and degrade the clean images with Gaussian blur, ×4 bicubic downsampling, Gaussian noise and JPEG compression, with parameters sampled per image and logged for reproducibility.

**Protocol.** All restoration methods receive the same low-quality input and produce a ×4 output. Plates are cropped using the ground-truth CCPD bounding boxes so that plate detection errors do not affect the comparison, and recognition is scored on the six alphanumeric characters following the province character. All sampling uses a fixed random seed (2026).

## Open items → Goal 3
- Install the four restoration models and run each on 10 images per subset.
- OCR pilot on 50 clean `plate_syn` HR crops (target ≈ 70% character accuracy); if lower, switch to a CCPD-trained recognizer.
- Check the degradation strength on `face_syn` with ArcFace (avoid a floor effect).
