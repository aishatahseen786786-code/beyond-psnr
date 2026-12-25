# Beyond PSNR: Task Utility and Forensic Trust of Image Restoration in Surveillance Imagery

Code, sampling manifests and per-image results for the paper

> **Beyond PSNR: Task Utility and Forensic Trust of Image Restoration in Surveillance Imagery**
> Aisha Tahseen, Riaz Ahmed Shaikh, Hidayatullah Shaikh, Taimoor Hassan, Muhammad Nadeem Ali and Byung-Seo Kim
> Computers, Materials & Continua (CMC), 2026. DOI: [10.32604/cmc.2026.084949](https://doi.org/10.32604/cmc.2026.084949)

The study asks whether restoring a low-quality face or licence-plate image makes it more useful to a
downstream recogniser, and whether the restored image can still be trusted. One public real-world ×4
restorer per family (Real-ESRGAN, SwinIR, ResShift, MambaIR) is compared with bicubic interpolation on
natively and synthetically degraded faces (TinyFace, LFW) and plates (CCPD, UFPR-ALPR). Every output is
scored for image quality, downstream utility (face recognition, OCR) and trust (identity drift,
impostor similarity, invented characters, fake-image detectors).

Everything in the paper can be reproduced from this repository and the public datasets.

---

## Repository layout

```
notebooks/            Ten Google Colab notebooks (NB1–NB10), run in order
data/manifests/       Which images were sampled, and the logged degradation parameters
results/main/         Per-image and summary results of the main study (NB2–NB7)
results/robustness_nb8/   Robustness study: 4 face recognisers, 4 OCR readers, classical DIP, 10 metrics, UFPR
results/revision_nb9/     Revision study: AdaFace, GFPGAN/CodeFormer, second checkpoints, seeds,
                          4 fake detectors, resolution/alignment controls, threshold calibration
results/revision_nb10/    Second revision: task-aware (identity-loss) restorer and control, detectors
                          calibrated on restored images, gate transfer, hashes, statistical power
analysis/             Two small scripts: plates matched on width and height; chance match rate of hashes
reports/              Run reports written by the notebooks (goal2.md … goal12.md)
logs/                 Model versions and run status files
```

## Notebooks

| Notebook | What it does | Runtime |
|---|---|---|
| `NB1_data_prep.ipynb` | Downloads TinyFace, LFW and CCPD, samples the four subsets (seed 2026), applies the synthetic degradation (Algorithm 1) and writes the manifests | CPU |
| `NB2_restore.ipynb` | Restores every input with bicubic, Real-ESRGAN, SwinIR-M, ResShift v3 and MambaIR (×4); includes the Triton selective-scan kernel used for MambaIR | GPU (A100 or T4) |
| `NB3_quality.ipynb` | PSNR, SSIM, LPIPS, MUSIQ, CLIP-IQA, NIQE with `pyiqa` | GPU |
| `NB4_utility.ipynb` | ArcFace R50 identification (TinyFace) and verification (LFW); EasyOCR plate reading (CCPD) | GPU |
| `NB5_trust.ipynb` | Identity drift, impostor similarity, plate substitutions, UnivFD fake detector | GPU |
| `NB6_analysis.ipynb` | Statistics (bootstrap CIs, McNemar/Wilcoxon + Holm), Kendall τ, Spearman ρ, figures | CPU |
| `NB7_ocr_compare.ipynb` | PaddleOCR (PP-OCRv5) re-read and cross-reader decomposition of plate errors | CPU/GPU |
| `NB8_robustness.ipynb` | Robustness study: ArcFace R100, MobileFaceNet, FaceNet; TrOCR, PaddleOCR mobile/server; Lanczos, Bicubic+USM, NLM+USM; DISTS, TOPIQ, MANIQA, LIQE; UFPR-ALPR | GPU |
| `NB9_revision.ipynb` | Revision experiments: AdaFace IR-101, GFPGAN v1.4, CodeFormer (w = 0.5 / 0.9), Real-ESRNet, SwinIR-L, SwinIR-M (L1), MambaIR (bicubic), ResShift v2 (15 steps) and 3 seeds, NPR + 2 Hugging Face fake detectors, LFW-tight (32×32, no alignment), blind alignment, per-restorer thresholds | GPU (one T4 is enough; resumable) |
| `NB10_round2.ipynb` | Second revision: Real-ESRGAN fine-tuned with an identity loss and an L1-only control (training identities disjoint from the test set, see `data/manifests/nb10_train_pool.json`), fake detectors calibrated on restored authentic images, gate transfer between domains, SHA-256 / pHash / dHash test, statistical power, runtime fallback checks | GPU (1.3 h on an A100; resumable) |

Notebook outputs were cleared to keep the repository small; the numbers they print are in `reports/`
and `results/`.

## How to reproduce

1. Open the notebooks in Google Colab (or Kaggle).
2. The notebooks keep all data under one folder, by default
   `MyDrive/research_aisha/` on Google Drive. To use another location, set the environment variable
   `RA_ROOT` before running, e.g. `os.environ['RA_ROOT'] = '/content/drive/MyDrive/my_folder'`.
3. Run NB1 → NB10 in order. Each notebook installs its own packages, downloads the official model
   weights, and is resumable: if the session disconnects, run it again and it continues where it stopped.
4. Every sampled image, every degradation parameter and every random seed is recorded in
   `data/manifests/`, so the same inputs are produced on every run.

Main software versions: Python 3.12–3.13, PyTorch 2.x, `pyiqa` 0.1.16, `insightface` (buffalo_l),
`easyocr`, `paddleocr` 3.7.0 with `paddlepaddle` 3.2.2, `spandrel`, `transformers`. See
`requirements.txt` and `logs/goal3_models.json`, `logs/goal4_models.json` for the exact model files.
The full environment of the NB10 run is in `logs/pip_freeze_nb10.txt`; it is newer than the environment of the
main study (for example `pyiqa` 0.1.17 instead of 0.1.16).

### Notes on the NB10 run

- **ArcFace provider.** All ArcFace embeddings of the study were computed with ONNX Runtime's CPU provider.
  In the NB10 run the CUDA provider was not available either, so the row "CUDA vs CPU provider" in
  `nb10_fallbacks.csv` compares CPU with CPU and is **not** evidence about GPU results.
- **NPR detector.** The source file of NPR could not be downloaded during the NB10 run, so NPR scores are missing for
  the two fine-tuned models (`realesrgan_ftl1`, `realesrgan_ftid`). Running the notebook again computes them.

## Datasets

The datasets are **not** redistributed here. Download them from their official sources:

| Dataset | Used for | Source / licence |
|---|---|---|
| TinyFace | native low-resolution faces | Cheng, Zhu & Gong, ACCV 2018 (QMUL), research use |
| LFW | synthetic face degradation | Huang et al., UMass Amherst, 2007 |
| CCPD 2019 | native (Blur, FN) and synthetic (Base) plates | Xu et al., ECCV 2018, GitHub `detectRecog/CCPD` |
| UFPR-ALPR | second plate dataset (robustness) | Laroca et al., IJCNN 2018; available on request from the authors for academic use |

`data/manifests/` lists, for every image used, its source file in the original dataset, its crop and
size, and the degradation parameters (`blur_sigma`, `noise_sigma`, `jpeg_q`). Because the UFPR-ALPR
licence does not allow redistribution, the plate labels are **removed** from the two UFPR manifests;
they are restored automatically from the dataset's own annotation files when NB8 is run.

## Main result files

| File | Content |
|---|---|
| `results/main/quality.csv` | one row per image × method × metric (`subset, method, id, metric, value`) |
| `results/main/utility.csv` | one row per image × method: rank-1/rank-5 (TinyFace), pair similarity and correctness (LFW), OCR prediction and character accuracy (CCPD) |
| `results/main/trust_*.csv` | identity drift, impostor similarity, plate substitutions, UnivFD flag rates |
| `results/main/ocr_compare*.csv` | EasyOCR vs. PaddleOCR reads and the cross-reader decomposition |
| `results/main/final_*.csv` | the summary tables used in the paper (main table, τ, ρ, hypothesis verdicts) |
| `results/robustness_nb8/supp_*.csv` | robustness summaries (recognisers, readers, quality, τ, ρ, severity) |
| `results/revision_nb9/nb9_*.csv` | revision results: faces, threshold calibration, fake detectors, OCR, quality, seeds |
| `results/revision_nb10/nb10_*.csv` | second revision: task-aware baseline and paired tests, detector calibration on restored images, gate transfer, hashes, power |
| `results/revision_nb10/plate_width_height_match.csv` | plates matched on width and height (39 pairs, 200 random matchings) |

Method keys used in the files: `bicubic`, `realesrgan`, `swinir`, `resshift`, `mambair`, `lanczos`,
`bicubic_usm`, `nlm_usm`, `realesrnet`, `swinir_l`, `swinir_psnr` (SwinIR-M, L1), `mambair_classic`
(bicubic-trained), `resshift_s15`, `resshift_seed1`, `resshift_seed2`, `gfpgan`, `codeformer_w05`,
`codeformer_w09`, `realesrgan_ftl1` (fine-tuned, L1 only), `realesrgan_ftid` (fine-tuned, L1 + identity loss),
and `hr` (clean ground truth).

## Citation

If you use this code or these results, please cite the paper (details will be updated after
publication) and this archive; see `CITATION.cff`.

## Licence

Code (notebooks): MIT licence, see `LICENSE`.
Manifests and results: Creative Commons Attribution 4.0 (CC BY 4.0), see `LICENSE-DATA`.
The original datasets and pretrained models keep their own licences.
