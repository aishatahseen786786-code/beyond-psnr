# Goal 8 — Analysis and Gap Discovery

## Objective
Combine image quality (Goal 5), downstream utility (Goal 6) and trust (Goal 7): test whether quality metrics predict usefulness (RQ1, Gap C), compare synthetic with native degradation (RQ3, Gap A), give a verdict on H1–H4, and list the gaps this study discovered.

## What was done
- Notebook: `NB6_analysis.ipynb` (CPU).
- Per-image Spearman correlation between each quality metric and the per-image downstream outcome — TinyFace: reciprocal rank of the true identity; LFW: ArcFace similarity to the clean face; plates: character accuracy — over all restored images (bootstrap 95% CIs in `results/final_quality_utility_correlation.csv`). Also the *gain* version: quality gain over bicubic vs. utility gain over bicubic for the same image.
- Method-level Kendall τ between each metric's ranking of the five methods and the downstream ranking.
- Final tables: `results/final_table_main.{csv,md,tex}`, `final_hypotheses.csv`, `final_method_rank_agreement.csv`. Figures: `goal8_quality_vs_utility.png/.pdf`, `goal8_correlation_heatmap.png/.pdf`, `goal8_faces_failures.png`, `goal8_plate_failures.png`.

## Results
### Main table (paper Table 1)
| Method      |   PSNR face_syn |   LPIPS face_syn |   MUSIQ face_syn |   PSNR plate_syn |   MUSIQ plate_real |   TinyFace rank-1 (%) |   LFW verif. (%) |   Identity sim. |   Identity lost (%) |   Plate char real (%) |   Plate char syn (%) |   Flagged fake (%) |
|:------------|----------------:|-----------------:|-----------------:|-----------------:|-------------------:|----------------------:|-----------------:|----------------:|--------------------:|----------------------:|---------------------:|-------------------:|
| Bicubic     |           26.91 |            0.455 |             18.5 |            24.83 |               18.9 |                  54   |             95.8 |           0.496 |                11.3 |                  25   |                 61.7 |               15.6 |
| Real-ESRGAN |           25.73 |            0.227 |             58.6 |            21.3  |               59.7 |                  42.7 |             84.2 |           0.29  |                72.9 |                  44   |                 65   |               99.5 |
| SwinIR-M    |           26.01 |            0.248 |             48.7 |            21.59 |               51.6 |                  40.3 |             88.2 |           0.331 |                59.4 |                  39.1 |                 58   |               97.3 |
| MambaIR     |           27.07 |            0.194 |             52.5 |            21.03 |               61.2 |                  41.3 |             87.4 |           0.306 |                70.2 |                  54.8 |                 67   |               98   |
| ResShift v3 |           27.51 |            0.195 |             49.9 |            24.4  |               44   |                  41.3 |             88.2 |           0.316 |                65.5 |                  41.2 |                 66.4 |               97.7 |

### Per-image correlation: quality score vs. usefulness (restored images; signs aligned so + = "better quality, more useful")
| Metric | face_real | face_syn | plate_real | plate_syn |
|---|---|---|---|---|
| PSNR | — | +0.20 | — | +0.07 |
| SSIM | — | +0.25 | — | +0.25 |
| LPIPS | — | +0.17 | — | +0.13 |
| MUSIQ | +0.12 | -0.15 | +0.25 | +0.25 |
| CLIPIQA | -0.00 | +0.04 | +0.35 | +0.17 |
| NIQE | — | -0.11 | -0.10 | -0.01 |

### Per-image correlation of *gains* over bicubic
| Metric | face_real | face_syn | plate_real | plate_syn |
|---|---|---|---|---|
| PSNR | — | +0.20 | — | +0.03 |
| SSIM | — | +0.19 | — | -0.01 |
| LPIPS | — | +0.09 | — | +0.02 |
| MUSIQ | +0.06 | -0.22 | +0.08 | -0.08 |
| CLIPIQA | -0.00 | -0.08 | +0.15 | -0.03 |
| NIQE | — | -0.13 | -0.05 | +0.06 |

### Method-level agreement (Kendall τ, 5 methods)
| Metric | face_real | face_syn | plate_real | plate_syn |
|---|---|---|---|---|
| PSNR | — | +0.32 | — | -0.40 |
| SSIM | — | -0.32 | — | -0.40 |
| LPIPS | — | -0.53 | — | +0.00 |
| MUSIQ | -0.32 | -0.95 | +0.80 | +0.40 |
| CLIPIQA | -0.53 | +0.11 | +0.80 | +0.60 |
| NIQE | — | -0.95 | +0.40 | -0.20 |

### Hypotheses
| Hypothesis | Verdict | Evidence |
|---|---|---|
| **H1** — Method rankings by PSNR/SSIM do not match rankings by downstream accuracy. | Supported | face_syn: τ(PSNR, utility) = +0.32, τ(SSIM, utility) = -0.32; plate_syn: τ(PSNR, utility) = -0.40, τ(SSIM, utility) = -0.40 |
| **H2** — Generative methods obtain the best no-reference scores but the largest identity drift and the most restoration-induced OCR errors. | Partly supported: holds for Real-ESRGAN, not for the diffusion model; identity drift is large for *all* learned methods | best MUSIQ: face_real MambaIR, face_syn Real-ESRGAN, plate_real MambaIR, plate_syn MambaIR; largest identity drift: Real-ESRGAN; most plates harmed: plate_real SwinIR-M, plate_syn SwinIR-M |
| **H3** — Downstream gains observed on synthetic degradation shrink or reverse on native degradation. | Not supported: for plates the gains are ~5× *larger* on real data; for faces both lose. The synthetic benchmark misjudges the size of the effect, in both directions | faces: synthetic -11.6 to -7.6 pts, real -13.7 to -11.3 pts; plates: synthetic -3.7 to +5.3 pts, real +14.1 to +29.8 pts |
| **H4** — Restored real images are flagged as manipulated more often than unrestored ones (exploratory). | Supported (exploratory) | UnivFD flag rate: clean 0.1%, bicubic 15.6%, restored 97.3–99.5% |

### Plate audit (blind manual labelling of complete-but-wrong readings)
Not done yet (run NB6 with `AUDIT_MODE = True`).

## Discovered gaps
1. **No standard quality metric predicts usefulness at the image level.** Across 12,778 restored images, the per-image Spearman correlation between any of the six metrics and the downstream outcome stays at |ρ| ≤ 0.35, and the correlation of *gains* over bicubic is |ρ| ≤ 0.22. MUSIQ gains even correlate *negatively* with identity gains on LFW (ρ = −0.22): the images that improve most in "perceived quality" lose most identity. → Gap: **task-aware restoration metrics** that predict recognisability, not appearance.
2. **The sign of the quality–utility relationship depends on the content.** No-reference metrics rank methods almost perfectly for plates (MUSIQ and CLIP-IQA τ = +0.80 on real plates) but almost perfectly *backwards* for faces (MUSIQ and NIQE τ = −0.95 on LFW). → Gap: restoration must be **evaluated and selected per task**. A single "best restorer" does not exist, and a gate that decides *whether* to restore each image is unexplored.
3. **General-purpose restorers erase identity and make faces converge.** All four learned models lower identity similarity (0.29–0.33 vs. 0.50), and impostor similarity rises 4–8×. → Gap: **identity-preserving restoration** for surveillance. Face-specific SR with identity losses exists, but the general real-world models people actually deploy have no such constraint and are not evaluated at fixed operating thresholds.
4. **Synthetic benchmarks misjudge real benefits.** Plate gains are about 5× larger on natively degraded plates (+14 to +30 points) than on synthetically degraded ones (−4 to +5). For faces, both lose. → Gap: **native-degradation benchmarks**; results on simulated degradation alone are not reliable evidence of real-world value (this extends Cycle-1 Gap A).
5. **Restored images are out of distribution for downstream models.** The fake detector flags 97–99.5% of restored real faces. EasyOCR misreads many restored plates that are visibly legible (goal8 plate grid). ArcFace loses identity on restored faces. → Gap: **recognisers and detectors robust to restored inputs**, and **provenance labelling** of restored evidence. Restored footage of real people is indistinguishable from synthetic content for a modern detector.
6. **Pipeline-level errors change type.** Restoration turns unreadable plates into complete but wrong readings, which an operator would not notice. → Gap: restoration pipelines should report **uncertainty**, and evaluation should count *plausible-but-wrong* outputs separately from visible failures.

## Problems and decisions
- Per-image utility proxies: TinyFace = reciprocal rank of the true identity; LFW = ArcFace similarity to the clean face (verification is pair-level and cannot be split per image); plates = character accuracy. Correlations pool the four learned methods. Method-level τ uses only five points, so it is reported as a ranking agreement, not a significance test.
- Not every metric applies everywhere: full-reference metrics need the clean image (synthetic subsets only), and NIQE is limited to large images (see goal5.md).
- **Plate failure grid** (`goal8_plate_failures.png`, plates read *exactly* right with bicubic): most restored plates are clearly legible and EasyOCR is the one failing (e.g. MambaIR "A 69L98" read as "JJJUBU"). Only a few show real glyph changes (e.g. SwinIR turning "0" into "D" in "LF066"). This confirms the Goal 7 caveat and point 5 above. The **blind audit** of 200 sampled plates (`AUDIT_MODE = True`) is the planned way to quantify it and is still pending.
- Face failure grid: four different people, one per method. The ResShift example turns an older woman into a much younger-looking face (identity similarity 0.02). This is the strongest single illustration of hallucination.

## Paper-ready text
**Discussion.** Our results answer the question in the title with "it depends on what the image is for". For license plates, all four restoration models made natively degraded plates substantially more readable (character accuracy +14 to +30 points over bicubic). The model that no-reference metrics rated best (MambaIR) was also the most useful one. For faces, the same models consistently made recognition worse: TinyFace rank-1 −11 to −14 points, LFW verification −8 to −12 points. The models that looked best to MUSIQ and NIQE were among the least useful, a near-perfect inversion of the ranking (τ = −0.95). The trust analysis explains why. Restoration replaces person-specific detail with plausible but generic facial structure, so a restored face is less similar to the real person than the blurry input is (for 97–99% of faces), while different people become more similar to each other. Plate characters, in contrast, come from a small, fixed glyph set, so sharpening them mostly helps. Even then, the sharper output can mislead the recogniser into complete but wrong readings. This content dependence is why no standard quality metric, full-reference or no-reference, predicts usefulness at the level of individual images (|ρ| ≤ 0.35). It is also why the perception–distortion trade-off [Blau and Michaeli, 2018] is not the whole story: the relevant third axis is *task fidelity*. Finally, the size of the benefit measured on synthetic degradation differed by a factor of about five from that on native degradation, so evaluations on simulated data alone can misjudge real-world value.

**Limitations.** We used one recogniser per task (ArcFace and EasyOCR), one checkpoint per restoration family, a single random seed for the diffusion model, and one fake detector; the Transformer model (SwinIR) is GAN-trained, so architecture and training objective are partly confounded. The plate trust measure describes the restoration-plus-OCR pipeline; the blind audit separates the two causes.

**Conclusion.** Restoration is not a neutral pre-processing step for surveillance imagery. Off-the-shelf super-resolution models helped plate reading but harmed face recognition, removed identity information, made different people look more alike, and made real faces look machine-generated to a forensic detector, while standard image-quality metrics rewarded exactly those outputs. Restoration for recognition should therefore be evaluated with the downstream task and on natively degraded data, and in identity-critical settings the safest default is not to restore.

## Open items → Goal 9
- Optional: run the blind plate audit (`AUDIT_MODE = True`).
- Assemble goal1–goal8 into the paper template (structure, tables, figures, references).
