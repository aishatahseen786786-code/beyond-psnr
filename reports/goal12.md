# Goal 12 — Round-2 revision experiments (NB10)

Run: NB10 (round-2 revision), GPU NVIDIA A100-SXM4-40GB, 2026-12-25 17:35, 1.27 h. Training: {"iters": 5000, "bs": 16, "lr": 2e-05, "w_l1": 1.0, "hr": 248, "max_imgs": 6000, "n_val": 200, "ckpt_every": 500, "log_every": 50}, identity weight 0.5.

## Section status
```
{
  "tight": "switched off",
  "versions": "ok (3.0 min)",
  "train_ftl1": "ok (19.0 min)",
  "train_ftid": "ok (24.3 min)",
  "restore10": "ok (5.8 min)",
  "faces10": "ok (10.3 min)",
  "fake10": "ok (1.4 min)",
  "iqa10": "ok (6.6 min)",
  "tables_ft": "ok (1.6 min)",
  "calib": "ok (0.0 min)",
  "gate": "ok (0.2 min)",
  "phash": "ok (3.2 min)",
  "power": "ok (0.0 min)"
}
```

## A. Versions and fallbacks (R4-1)
```
{
  "python": "3.13.18",
  "gpu": "NVIDIA A100-SXM4-40GB",
  "cuda": "13.0",
  "cudnn": 92400,
  "torch": "2.14.1+cu130",
  "torchvision": "0.29.1+cu130",
  "numpy": "2.4.6",
  "opencv-python": "5.1.0.95",
  "opencv-python-headless": "5.1.0.95",
  "onnxruntime": "1.32.0",
  "onnxruntime-gpu": "1.32.0",
  "insightface": "2.2",
  "pyiqa": "0.1.17",
  "spandrel": "0.4.2",
  "easyocr": "1.7.2",
  "triton": "3.8.0",
  "timm": "1.0.32",
  "transformers": "5.24.1",
  "openai-clip": "1.0.1",
  "scikit-learn": "1.6.1",
  "scipy": "1.16.3",
  "imagehash": "5.0.3",
  "omegaconf": "2.4.0",
  "huggingface-hub": "1.33.0",
  "onnxruntime_providers": [
    "AzureExecutionProvider",
    "CPUExecutionProvider"
  ]
}
```
| check                                   |    n | providers                                    | metric                                     |   min |   mean | note                                                                                                                                                                                                                                         |
|:----------------------------------------|-----:|:---------------------------------------------|:-------------------------------------------|------:|-------:|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| ArcFace R50: CUDA vs CPU provider       |  256 | CPUExecutionProvider vs CPUExecutionProvider | cosine between embeddings                  |     1 |  1     | verification decisions identical                                                                                                                                                                                                             |
| MambaIR scan: Triton vs chunked PyTorch |   32 | triton vs pytorch-chunked                    | max abs pixel difference (0-255) / PSNR dB |     1 | 68.575 | self-test rel. error < 1e-4; chunk=32                                                                                                                                                                                                        |
| CLIP-IQA on TinyFace (x4 outputs)       | 2063 | pyiqa clipiqa                                | images without a score                     |   131 |  1     | no score iff restored short side < 32 px (input short side < 8 px): missing max short side 28, scored min short side 32 | 28x28 test: RuntimeError: Given input size: (512x1x1). Calculated output size: (512x0x0). Output size is too small |

## B. Fine-tuning curves (validation on 200 held-out training identities' images)
|   it |   val_facenet_cos |   val_l1 | model           |
|-----:|------------------:|---------:|:----------------|
|    0 |             0.491 |    0.043 | realesrgan_ftl1 |
|  500 |             0.628 |    0.03  | realesrgan_ftl1 |
| 1000 |             0.634 |    0.029 | realesrgan_ftl1 |
| 1500 |             0.635 |    0.029 | realesrgan_ftl1 |
| 2000 |             0.636 |    0.029 | realesrgan_ftl1 |
| 2500 |             0.638 |    0.029 | realesrgan_ftl1 |
| 3000 |             0.64  |    0.029 | realesrgan_ftl1 |
| 3500 |             0.639 |    0.029 | realesrgan_ftl1 |
| 4000 |             0.64  |    0.029 | realesrgan_ftl1 |
| 4500 |             0.639 |    0.029 | realesrgan_ftl1 |
| 5000 |             0.64  |    0.029 | realesrgan_ftl1 |
|    0 |             0.491 |    0.043 | realesrgan_ftid |
|  500 |             0.672 |    0.032 | realesrgan_ftid |
| 1000 |             0.679 |    0.032 | realesrgan_ftid |
| 1500 |             0.689 |    0.032 | realesrgan_ftid |
| 2000 |             0.693 |    0.032 | realesrgan_ftid |
| 2500 |             0.695 |    0.032 | realesrgan_ftid |
| 3000 |             0.695 |    0.031 | realesrgan_ftid |
| 3500 |             0.698 |    0.031 | realesrgan_ftid |
| 4000 |             0.701 |    0.031 | realesrgan_ftid |
| 4500 |             0.701 |    0.031 | realesrgan_ftid |
| 5000 |             0.7   |    0.031 | realesrgan_ftid |

## C. Task-aware baseline: face recognition (R4-2)
| model         | protocol                      | method          | label                          |   n | metric       |   value | auc   | eer   | id_sim   |   delta | p_holm   |
|:--------------|:------------------------------|:----------------|:-------------------------------|----:|:-------------|--------:|:------|:------|:---------|--------:|:---------|
| arcface_r50   | TinyFace (native)             | bicubic         | Bicubic                        | 300 | rank-1       |   0.54  |       |       |          |   0     |          |
| arcface_r50   | TinyFace (native)             | codeformer_w05  | CodeFormer w=0.5               | 300 | rank-1       |   0.187 |       |       |          |  -0.353 | 5.66e-26 |
| arcface_r50   | TinyFace (native)             | codeformer_w09  | CodeFormer w=0.9               | 300 | rank-1       |   0.203 |       |       |          |  -0.337 | 4.03e-26 |
| arcface_r50   | TinyFace (native)             | gfpgan          | GFPGAN v1.4                    | 300 | rank-1       |   0.177 |       |       |          |  -0.363 | 4.57e-26 |
| arcface_r50   | TinyFace (native)             | realesrgan      | Real-ESRGAN                    | 300 | rank-1       |   0.427 |       |       |          |  -0.113 | 3.05e-05 |
| arcface_r50   | TinyFace (native)             | realesrgan_ftid | Real-ESRGAN FT + identity loss | 300 | rank-1       |   0.503 |       |       |          |  -0.037 | 0.354    |
| arcface_r50   | TinyFace (native)             | realesrgan_ftl1 | Real-ESRGAN FT (L1, control)   | 300 | rank-1       |   0.51  |       |       |          |  -0.03  | 0.544    |
| arcface_r50   | TinyFace (native)             | realesrnet      | Real-ESRNet                    | 300 | rank-1       |   0.477 |       |       |          |  -0.063 | 0.030    |
| arcface_r50   | LFW (clean landmarks)         | bicubic         | Bicubic                        | 500 | verification |   0.958 | 0.992 | 0.052 | 0.496    |   0     |          |
| arcface_r50   | LFW (clean landmarks)         | codeformer_w05  | CodeFormer w=0.5               | 500 | verification |   0.852 | 0.934 | 0.136 | 0.356    |  -0.106 | 1.17e-09 |
| arcface_r50   | LFW (clean landmarks)         | codeformer_w09  | CodeFormer w=0.9               | 500 | verification |   0.866 | 0.933 | 0.132 | 0.355    |  -0.092 | 2.39e-08 |
| arcface_r50   | LFW (clean landmarks)         | gfpgan          | GFPGAN v1.4                    | 500 | verification |   0.866 | 0.943 | 0.124 | 0.361    |  -0.092 | 8.97e-08 |
| arcface_r50   | LFW (clean landmarks)         | hr              | Clean HR                       | 500 | verification |   0.996 | 1.000 | 0.004 | 1.000    |   0.038 |          |
| arcface_r50   | LFW (clean landmarks)         | realesrgan      | Real-ESRGAN                    | 500 | verification |   0.842 | 0.929 | 0.144 | 0.290    |  -0.116 | 4.4e-12  |
| arcface_r50   | LFW (clean landmarks)         | realesrgan_ftid | Real-ESRGAN FT + identity loss | 500 | verification |   0.934 | 0.984 | 0.068 | 0.467    |  -0.024 | 0.086    |
| arcface_r50   | LFW (clean landmarks)         | realesrgan_ftl1 | Real-ESRGAN FT (L1, control)   | 500 | verification |   0.914 | 0.974 | 0.076 | 0.439    |  -0.044 | 0.003    |
| arcface_r50   | LFW (clean landmarks)         | realesrnet      | Real-ESRNet                    | 500 | verification |   0.93  | 0.978 | 0.068 | 0.424    |  -0.028 | 0.063    |
| arcface_r50   | LFW-tight 32px (no alignment) | bicubic         | Bicubic                        | 500 | verification |   0.946 | 0.988 | 0.060 | 0.466    |   0     |          |
| arcface_r50   | LFW-tight 32px (no alignment) | codeformer_w05  | CodeFormer w=0.5               | 500 | verification |   0.722 | 0.800 | 0.272 | 0.202    |  -0.224 | 2.32e-23 |
| arcface_r50   | LFW-tight 32px (no alignment) | codeformer_w09  | CodeFormer w=0.9               | 500 | verification |   0.744 | 0.839 | 0.244 | 0.219    |  -0.202 | 1.57e-20 |
| arcface_r50   | LFW-tight 32px (no alignment) | gfpgan          | GFPGAN v1.4                    | 500 | verification |   0.754 | 0.813 | 0.252 | 0.170    |  -0.192 | 1.87e-18 |
| arcface_r50   | LFW-tight 32px (no alignment) | hr              | Clean HR                       | 500 | verification |   0.996 | 1.000 | 0.004 | 1.000    |   0.05  |          |
| arcface_r50   | LFW-tight 32px (no alignment) | realesrgan      | Real-ESRGAN                    | 500 | verification |   0.794 | 0.904 | 0.188 | 0.253    |  -0.152 | 1.21e-14 |
| arcface_r50   | LFW-tight 32px (no alignment) | realesrgan_ftid | Real-ESRGAN FT + identity loss | 500 | verification |   0.926 | 0.981 | 0.072 | 0.435    |  -0.02  | 0.265    |
| arcface_r50   | LFW-tight 32px (no alignment) | realesrgan_ftl1 | Real-ESRGAN FT (L1, control)   | 500 | verification |   0.916 | 0.963 | 0.084 | 0.398    |  -0.03  | 0.158    |
| arcface_r50   | LFW-tight 32px (no alignment) | realesrnet      | Real-ESRNet                    | 500 | verification |   0.9   | 0.967 | 0.100 | 0.389    |  -0.046 | 0.005    |
| arcface_r50   | LFW (blind alignment)         | bicubic         | Bicubic                        | 500 | verification |   0.932 | 0.976 | 0.072 | 0.476    |   0     |          |
| arcface_r50   | LFW (blind alignment)         | codeformer_w05  | CodeFormer w=0.5               | 500 | verification |   0.844 | 0.926 | 0.148 | 0.352    |  -0.088 | 5.1e-06  |
| arcface_r50   | LFW (blind alignment)         | codeformer_w09  | CodeFormer w=0.9               | 500 | verification |   0.846 | 0.912 | 0.152 | 0.350    |  -0.086 | 1.46e-05 |
| arcface_r50   | LFW (blind alignment)         | gfpgan          | GFPGAN v1.4                    | 500 | verification |   0.848 | 0.914 | 0.144 | 0.357    |  -0.084 | 7.74e-06 |
| arcface_r50   | LFW (blind alignment)         | hr              | Clean HR                       | 500 | verification |   0.966 | 0.979 | 0.044 | 1.000    |   0.034 |          |
| arcface_r50   | LFW (blind alignment)         | realesrgan      | Real-ESRGAN                    | 500 | verification |   0.812 | 0.894 | 0.180 | 0.279    |  -0.12  | 1.09e-10 |
| arcface_r50   | LFW (blind alignment)         | realesrnet      | Real-ESRNet                    | 500 | verification |   0.92  | 0.950 | 0.100 | 0.415    |  -0.012 | 0.810    |
| adaface_ir101 | TinyFace (native)             | bicubic         | Bicubic                        | 300 | rank-1       |   0.497 |       |       |          |   0     |          |
| adaface_ir101 | TinyFace (native)             | codeformer_w05  | CodeFormer w=0.5               | 300 | rank-1       |   0.203 |       |       |          |  -0.293 | 2.59e-23 |
| adaface_ir101 | TinyFace (native)             | codeformer_w09  | CodeFormer w=0.9               | 300 | rank-1       |   0.23  |       |       |          |  -0.267 | 5.17e-21 |
| adaface_ir101 | TinyFace (native)             | gfpgan          | GFPGAN v1.4                    | 300 | rank-1       |   0.137 |       |       |          |  -0.36  | 3.81e-28 |
| adaface_ir101 | TinyFace (native)             | realesrgan      | Real-ESRGAN                    | 300 | rank-1       |   0.397 |       |       |          |  -0.1   | 0.002    |
| adaface_ir101 | TinyFace (native)             | realesrgan_ftid | Real-ESRGAN FT + identity loss | 300 | rank-1       |   0.49  |       |       |          |  -0.007 | 1.000    |
| adaface_ir101 | TinyFace (native)             | realesrgan_ftl1 | Real-ESRGAN FT (L1, control)   | 300 | rank-1       |   0.457 |       |       |          |  -0.04  | 0.403    |
| adaface_ir101 | TinyFace (native)             | realesrnet      | Real-ESRNet                    | 300 | rank-1       |   0.437 |       |       |          |  -0.06  | 0.079    |
| adaface_ir101 | LFW (clean landmarks)         | bicubic         | Bicubic                        | 500 | verification |   0.962 | 0.992 | 0.036 | 0.506    |   0     |          |
| adaface_ir101 | LFW (clean landmarks)         | codeformer_w05  | CodeFormer w=0.5               | 500 | verification |   0.858 | 0.927 | 0.148 | 0.328    |  -0.104 | 4.57e-09 |
| adaface_ir101 | LFW (clean landmarks)         | codeformer_w09  | CodeFormer w=0.9               | 500 | verification |   0.862 | 0.932 | 0.148 | 0.326    |  -0.1   | 1.28e-08 |
| adaface_ir101 | LFW (clean landmarks)         | gfpgan          | GFPGAN v1.4                    | 500 | verification |   0.858 | 0.933 | 0.132 | 0.333    |  -0.104 | 1.03e-09 |
| adaface_ir101 | LFW (clean landmarks)         | hr              | Clean HR                       | 500 | verification |   0.996 | 1.000 | 0.004 | 1.000    |   0.034 |          |
| adaface_ir101 | LFW (clean landmarks)         | realesrgan      | Real-ESRGAN                    | 500 | verification |   0.88  | 0.936 | 0.140 | 0.287    |  -0.082 | 3.34e-06 |
| adaface_ir101 | LFW (clean landmarks)         | realesrgan_ftid | Real-ESRGAN FT + identity loss | 500 | verification |   0.94  | 0.986 | 0.064 | 0.458    |  -0.022 | 0.212    |
| adaface_ir101 | LFW (clean landmarks)         | realesrgan_ftl1 | Real-ESRGAN FT (L1, control)   | 500 | verification |   0.916 | 0.974 | 0.076 | 0.411    |  -0.046 | 0.000701 |
| adaface_ir101 | LFW (clean landmarks)         | realesrnet      | Real-ESRNet                    | 500 | verification |   0.932 | 0.975 | 0.072 | 0.416    |  -0.03  | 0.054    |
| adaface_ir101 | LFW-tight 32px (no alignment) | bicubic         | Bicubic                        | 500 | verification |   0.934 | 0.990 | 0.052 | 0.481    |   0     |          |
| adaface_ir101 | LFW-tight 32px (no alignment) | codeformer_w05  | CodeFormer w=0.5               | 500 | verification |   0.7   | 0.808 | 0.284 | 0.178    |  -0.234 | 3.52e-25 |
| adaface_ir101 | LFW-tight 32px (no alignment) | codeformer_w09  | CodeFormer w=0.9               | 500 | verification |   0.734 | 0.835 | 0.256 | 0.202    |  -0.2   | 4.56e-19 |
| adaface_ir101 | LFW-tight 32px (no alignment) | gfpgan          | GFPGAN v1.4                    | 500 | verification |   0.73  | 0.795 | 0.264 | 0.143    |  -0.204 | 6.19e-20 |
| adaface_ir101 | LFW-tight 32px (no alignment) | hr              | Clean HR                       | 500 | verification |   0.996 | 1.000 | 0.004 | 1.000    |   0.062 |          |
| adaface_ir101 | LFW-tight 32px (no alignment) | realesrgan      | Real-ESRGAN                    | 500 | verification |   0.824 | 0.906 | 0.176 | 0.247    |  -0.11  | 4.12e-08 |
| adaface_ir101 | LFW-tight 32px (no alignment) | realesrgan_ftid | Real-ESRGAN FT + identity loss | 500 | verification |   0.942 | 0.986 | 0.068 | 0.428    |   0.008 | 1.000    |
| adaface_ir101 | LFW-tight 32px (no alignment) | realesrgan_ftl1 | Real-ESRGAN FT (L1, control)   | 500 | verification |   0.918 | 0.960 | 0.100 | 0.370    |  -0.016 | 1.000    |
| adaface_ir101 | LFW-tight 32px (no alignment) | realesrnet      | Real-ESRNet                    | 500 | verification |   0.906 | 0.966 | 0.100 | 0.378    |  -0.028 | 0.433    |
| adaface_ir101 | LFW (blind alignment)         | bicubic         | Bicubic                        | 500 | verification |   0.936 | 0.973 | 0.072 | 0.486    |   0     |          |
| adaface_ir101 | LFW (blind alignment)         | codeformer_w05  | CodeFormer w=0.5               | 500 | verification |   0.858 | 0.912 | 0.160 | 0.324    |  -0.078 | 2.09e-05 |
| adaface_ir101 | LFW (blind alignment)         | codeformer_w09  | CodeFormer w=0.9               | 500 | verification |   0.84  | 0.908 | 0.168 | 0.322    |  -0.096 | 4.87e-07 |
| adaface_ir101 | LFW (blind alignment)         | gfpgan          | GFPGAN v1.4                    | 500 | verification |   0.838 | 0.909 | 0.148 | 0.330    |  -0.098 | 7.68e-08 |
| adaface_ir101 | LFW (blind alignment)         | hr              | Clean HR                       | 500 | verification |   0.968 | 0.985 | 0.044 | 1.000    |   0.032 |          |
| adaface_ir101 | LFW (blind alignment)         | realesrgan      | Real-ESRGAN                    | 500 | verification |   0.854 | 0.904 | 0.172 | 0.276    |  -0.082 | 6.92e-06 |
| adaface_ir101 | LFW (blind alignment)         | realesrnet      | Real-ESRNet                    | 500 | verification |   0.908 | 0.944 | 0.104 | 0.407    |  -0.028 | 0.101    |

### Paired tests (identity-loss model vs references)
| model         | task                                        | comparison                            |   acc_ftid |   acc_ref |   delta |         p |    p_holm |
|:--------------|:--------------------------------------------|:--------------------------------------|-----------:|----------:|--------:|----------:|----------:|
| arcface_r50   | TinyFace rank-1                             | FT+ID vs Bicubic                      |      0.503 |     0.54  |  -0.037 | 0.071     | 0.778     |
| arcface_r50   | TinyFace rank-1                             | FT+ID vs Real-ESRGAN                  |      0.503 |     0.427 |   0.077 | 0.002     | 0.028     |
| arcface_r50   | TinyFace rank-1                             | FT+ID vs Real-ESRGAN FT (L1, control) |      0.503 |     0.51  |  -0.007 | 0.845     | 1         |
| arcface_r50   | LFW verification                            | FT+ID vs Bicubic                      |      0.934 |     0.958 |  -0.024 | 0.029     | 0.348     |
| arcface_r50   | LFW verification                            | FT+ID vs Real-ESRGAN                  |      0.934 |     0.842 |   0.092 | 1.51e-07  | 2.42e-06  |
| arcface_r50   | LFW verification                            | FT+ID vs Real-ESRGAN FT (L1, control) |      0.934 |     0.914 |   0.02  | 0.143     | 0.795     |
| arcface_r50   | LFW-tight verification                      | FT+ID vs Bicubic                      |      0.926 |     0.946 |  -0.02  | 0.132     | 0.795     |
| arcface_r50   | LFW-tight verification                      | FT+ID vs Real-ESRGAN                  |      0.926 |     0.794 |   0.132 | 7.38e-12  | 1.33e-10  |
| arcface_r50   | LFW-tight verification                      | FT+ID vs Real-ESRGAN FT (L1, control) |      0.926 |     0.916 |   0.01  | 0.56      | 1         |
| arcface_r50   | LFW identity similarity (restored vs clean) | FT+ID vs Bicubic                      |      0.467 |     0.496 |  -0.029 | 7.06e-53  | 1.41e-51  |
| arcface_r50   | LFW identity similarity (restored vs clean) | FT+ID vs Real-ESRGAN                  |      0.467 |     0.29  |   0.177 | 2.83e-158 | 6.52e-157 |
| arcface_r50   | LFW identity similarity (restored vs clean) | FT+ID vs Real-ESRGAN FT (L1, control) |      0.467 |     0.439 |   0.028 | 8.4e-53   | 1.6e-51   |
| adaface_ir101 | TinyFace rank-1                             | FT+ID vs Bicubic                      |      0.49  |     0.497 |  -0.007 | 0.845     | 1         |
| adaface_ir101 | TinyFace rank-1                             | FT+ID vs Real-ESRGAN                  |      0.49  |     0.397 |   0.093 | 0.000128  | 0.002     |
| adaface_ir101 | TinyFace rank-1                             | FT+ID vs Real-ESRGAN FT (L1, control) |      0.49  |     0.457 |   0.033 | 0.11      | 0.778     |
| adaface_ir101 | LFW verification                            | FT+ID vs Bicubic                      |      0.94  |     0.962 |  -0.022 | 0.071     | 0.778     |
| adaface_ir101 | LFW verification                            | FT+ID vs Real-ESRGAN                  |      0.94  |     0.88  |   0.06  | 0.000358  | 0.005     |
| adaface_ir101 | LFW verification                            | FT+ID vs Real-ESRGAN FT (L1, control) |      0.94  |     0.916 |   0.024 | 0.081     | 0.778     |
| adaface_ir101 | LFW-tight verification                      | FT+ID vs Bicubic                      |      0.942 |     0.934 |   0.008 | 0.608     | 1         |
| adaface_ir101 | LFW-tight verification                      | FT+ID vs Real-ESRGAN                  |      0.942 |     0.824 |   0.118 | 2.39e-11  | 4.07e-10  |
| adaface_ir101 | LFW-tight verification                      | FT+ID vs Real-ESRGAN FT (L1, control) |      0.942 |     0.918 |   0.024 | 0.081     | 0.778     |
| adaface_ir101 | LFW identity similarity (restored vs clean) | FT+ID vs Bicubic                      |      0.458 |     0.506 |  -0.048 | 3.79e-95  | 8.34e-94  |
| adaface_ir101 | LFW identity similarity (restored vs clean) | FT+ID vs Real-ESRGAN                  |      0.458 |     0.287 |   0.171 | 2.66e-158 | 6.39e-157 |
| adaface_ir101 | LFW identity similarity (restored vs clean) | FT+ID vs Real-ESRGAN FT (L1, control) |      0.458 |     0.411 |   0.046 | 4.31e-88  | 9.05e-87  |

### Calibrated thresholds
| model         | protocol                      | method          |   EER |   FNMR_clean |   FMR_clean |   FNMR_cal_eer |   FMR_cal_eer |
|:--------------|:------------------------------|:----------------|------:|-------------:|------------:|---------------:|--------------:|
| arcface_r50   | LFW (clean landmarks)         | bicubic         | 0.052 |        0.536 |       0     |          0.048 |         0.048 |
| arcface_r50   | LFW (clean landmarks)         | codeformer_w05  | 0.136 |        0.88  |       0     |          0.14  |         0.14  |
| arcface_r50   | LFW (clean landmarks)         | codeformer_w09  | 0.132 |        0.908 |       0     |          0.132 |         0.132 |
| arcface_r50   | LFW (clean landmarks)         | gfpgan          | 0.124 |        0.896 |       0     |          0.128 |         0.124 |
| arcface_r50   | LFW (clean landmarks)         | hr              | 0.004 |        0.004 |       0     |          0.004 |         0.004 |
| arcface_r50   | LFW (clean landmarks)         | realesrgan      | 0.144 |        0.368 |       0.016 |          0.144 |         0.148 |
| arcface_r50   | LFW (clean landmarks)         | realesrgan_ftid | 0.068 |        0.656 |       0     |          0.072 |         0.064 |
| arcface_r50   | LFW (clean landmarks)         | realesrgan_ftl1 | 0.076 |        0.616 |       0     |          0.076 |         0.076 |
| arcface_r50   | LFW (clean landmarks)         | realesrnet      | 0.068 |        0.664 |       0     |          0.072 |         0.072 |
| arcface_r50   | LFW-tight 32px (no alignment) | bicubic         | 0.06  |        0.436 |       0     |          0.06  |         0.06  |
| arcface_r50   | LFW-tight 32px (no alignment) | codeformer_w05  | 0.272 |        0.812 |       0.012 |          0.276 |         0.276 |
| arcface_r50   | LFW-tight 32px (no alignment) | codeformer_w09  | 0.244 |        0.72  |       0.012 |          0.244 |         0.24  |
| arcface_r50   | LFW-tight 32px (no alignment) | gfpgan          | 0.252 |        0.832 |       0.004 |          0.256 |         0.248 |
| arcface_r50   | LFW-tight 32px (no alignment) | hr              | 0.004 |        0.004 |       0     |          0.004 |         0.004 |
| arcface_r50   | LFW-tight 32px (no alignment) | realesrgan      | 0.188 |        0.296 |       0.056 |          0.192 |         0.184 |
| arcface_r50   | LFW-tight 32px (no alignment) | realesrgan_ftid | 0.072 |        0.468 |       0     |          0.072 |         0.076 |
| arcface_r50   | LFW-tight 32px (no alignment) | realesrgan_ftl1 | 0.084 |        0.476 |       0.004 |          0.092 |         0.088 |
| arcface_r50   | LFW-tight 32px (no alignment) | realesrnet      | 0.1   |        0.548 |       0     |          0.1   |         0.104 |
| arcface_r50   | LFW (blind alignment)         | bicubic         | 0.072 |        0.584 |       0     |          0.076 |         0.068 |
| arcface_r50   | LFW (blind alignment)         | codeformer_w05  | 0.148 |        0.908 |       0     |          0.144 |         0.152 |
| arcface_r50   | LFW (blind alignment)         | codeformer_w09  | 0.152 |        0.936 |       0     |          0.148 |         0.152 |
| arcface_r50   | LFW (blind alignment)         | gfpgan          | 0.144 |        0.896 |       0     |          0.148 |         0.14  |
| arcface_r50   | LFW (blind alignment)         | hr              | 0.044 |        0.052 |       0     |          0.044 |         0.044 |
| arcface_r50   | LFW (blind alignment)         | realesrgan      | 0.18  |        0.456 |       0.008 |          0.176 |         0.172 |
| arcface_r50   | LFW (blind alignment)         | realesrnet      | 0.1   |        0.72  |       0     |          0.104 |         0.1   |
| adaface_ir101 | LFW (clean landmarks)         | bicubic         | 0.036 |        0.524 |       0     |          0.04  |         0.04  |
| adaface_ir101 | LFW (clean landmarks)         | codeformer_w05  | 0.148 |        0.868 |       0     |          0.156 |         0.152 |
| adaface_ir101 | LFW (clean landmarks)         | codeformer_w09  | 0.148 |        0.916 |       0     |          0.148 |         0.14  |
| adaface_ir101 | LFW (clean landmarks)         | gfpgan          | 0.132 |        0.884 |       0     |          0.136 |         0.132 |
| adaface_ir101 | LFW (clean landmarks)         | hr              | 0.004 |        0.004 |       0     |          0.004 |         0.004 |
| adaface_ir101 | LFW (clean landmarks)         | realesrgan      | 0.14  |        0.404 |       0.008 |          0.148 |         0.14  |
| adaface_ir101 | LFW (clean landmarks)         | realesrgan_ftid | 0.064 |        0.616 |       0     |          0.068 |         0.068 |
| adaface_ir101 | LFW (clean landmarks)         | realesrgan_ftl1 | 0.076 |        0.648 |       0     |          0.076 |         0.076 |
| adaface_ir101 | LFW (clean landmarks)         | realesrnet      | 0.072 |        0.692 |       0     |          0.072 |         0.068 |
| adaface_ir101 | LFW-tight 32px (no alignment) | bicubic         | 0.052 |        0.528 |       0     |          0.056 |         0.052 |
| adaface_ir101 | LFW-tight 32px (no alignment) | codeformer_w05  | 0.284 |        0.908 |       0     |          0.288 |         0.284 |
| adaface_ir101 | LFW-tight 32px (no alignment) | codeformer_w09  | 0.256 |        0.86  |       0.004 |          0.256 |         0.256 |
| adaface_ir101 | LFW-tight 32px (no alignment) | gfpgan          | 0.264 |        0.948 |       0     |          0.264 |         0.264 |
| adaface_ir101 | LFW-tight 32px (no alignment) | hr              | 0.004 |        0.004 |       0     |          0.004 |         0.004 |
| adaface_ir101 | LFW-tight 32px (no alignment) | realesrgan      | 0.176 |        0.456 |       0.004 |          0.176 |         0.176 |
| adaface_ir101 | LFW-tight 32px (no alignment) | realesrgan_ftid | 0.068 |        0.644 |       0     |          0.068 |         0.06  |
| adaface_ir101 | LFW-tight 32px (no alignment) | realesrgan_ftl1 | 0.1   |        0.656 |       0     |          0.1   |         0.1   |
| adaface_ir101 | LFW-tight 32px (no alignment) | realesrnet      | 0.1   |        0.696 |       0     |          0.1   |         0.096 |
| adaface_ir101 | LFW (blind alignment)         | bicubic         | 0.072 |        0.64  |       0     |          0.076 |         0.072 |
| adaface_ir101 | LFW (blind alignment)         | codeformer_w05  | 0.16  |        0.924 |       0     |          0.16  |         0.16  |
| adaface_ir101 | LFW (blind alignment)         | codeformer_w09  | 0.168 |        0.956 |       0     |          0.172 |         0.168 |
| adaface_ir101 | LFW (blind alignment)         | gfpgan          | 0.148 |        0.928 |       0     |          0.152 |         0.156 |
| adaface_ir101 | LFW (blind alignment)         | hr              | 0.044 |        0.052 |       0     |          0.044 |         0.04  |
| adaface_ir101 | LFW (blind alignment)         | realesrgan      | 0.172 |        0.536 |       0     |          0.176 |         0.176 |
| adaface_ir101 | LFW (blind alignment)         | realesrnet      | 0.104 |        0.804 |       0     |          0.104 |         0.1   |

### Fake detectors (clean-calibrated threshold, as NB9)
| detector   | method          | label                          |   flag_05 |   flag_cal |   auc_vs_clean | p_holm    |
|:-----------|:----------------|:-------------------------------|----------:|-----------:|---------------:|:----------|
| hf_aiimage | bicubic         | Bicubic                        |     0.842 |      0.01  |          0.469 |           |
| hf_aiimage | codeformer_w05  | CodeFormer w=0.5               |     0.8   |      0.006 |          0.449 | 1.000     |
| hf_aiimage | codeformer_w09  | CodeFormer w=0.9               |     0.817 |      0.01  |          0.471 | 1.000     |
| hf_aiimage | gfpgan          | GFPGAN v1.4                    |     0.801 |      0.008 |          0.451 | 1.000     |
| hf_aiimage | hr              | Clean HR                       |     0.868 |      0.01  |          0.5   |           |
| hf_aiimage | realesrgan      | Real-ESRGAN                    |     0.617 |      0.008 |          0.354 | 1.000     |
| hf_aiimage | realesrgan_ftid | Real-ESRGAN FT + identity loss |     0.752 |      0.007 |          0.432 | 1.000     |
| hf_aiimage | realesrgan_ftl1 | Real-ESRGAN FT (L1, control)   |     0.814 |      0.004 |          0.434 | 1.000     |
| hf_aiimage | realesrnet      | Real-ESRNet                    |     0.74  |      0.003 |          0.388 | 0.981     |
| hf_sdxl    | bicubic         | Bicubic                        |     0     |      0     |          0.41  |           |
| hf_sdxl    | codeformer_w05  | CodeFormer w=0.5               |     0.002 |      0.002 |          0.303 | 1.000     |
| hf_sdxl    | codeformer_w09  | CodeFormer w=0.9               |     0.001 |      0.002 |          0.253 | 1.000     |
| hf_sdxl    | gfpgan          | GFPGAN v1.4                    |     0.005 |      0.006 |          0.422 | 0.188     |
| hf_sdxl    | hr              | Clean HR                       |     0.008 |      0.01  |          0.5   |           |
| hf_sdxl    | realesrgan      | Real-ESRGAN                    |     0.007 |      0.007 |          0.3   | 0.109     |
| hf_sdxl    | realesrgan_ftid | Real-ESRGAN FT + identity loss |     0.067 |      0.078 |          0.692 | 7.41e-22  |
| hf_sdxl    | realesrgan_ftl1 | Real-ESRGAN FT (L1, control)   |     0.873 |      0.891 |          0.993 | 1.77e-257 |
| hf_sdxl    | realesrnet      | Real-ESRNet                    |     0.948 |      0.952 |          0.996 | 3.43e-275 |
| npr        | bicubic         | Bicubic                        |     1     |      1     |          1     |           |
| npr        | codeformer_w05  | CodeFormer w=0.5               |     1     |      1     |          1     | 1.000     |
| npr        | codeformer_w09  | CodeFormer w=0.9               |     1     |      1     |          1     | 1.000     |
| npr        | gfpgan          | GFPGAN v1.4                    |     0.999 |      1     |          1     | 1.000     |
| npr        | hr              | Clean HR                       |     0     |      0.01  |          0.5   |           |
| npr        | realesrgan      | Real-ESRGAN                    |     0.732 |      1     |          1     | 1.000     |
| npr        | realesrnet      | Real-ESRNet                    |     1     |      1     |          1     | 1.000     |
| univfd     | bicubic         | Bicubic                        |     0.156 |      0.316 |          0.879 |           |
| univfd     | codeformer_w05  | CodeFormer w=0.5               |     0.897 |      0.956 |          0.998 | 5.13e-183 |
| univfd     | codeformer_w09  | CodeFormer w=0.9               |     0.939 |      0.979 |          0.999 | 9.64e-192 |
| univfd     | gfpgan          | GFPGAN v1.4                    |     0.864 |      0.953 |          0.998 | 3.63e-182 |
| univfd     | hr              | Clean HR                       |     0.001 |      0.01  |          0.5   |           |
| univfd     | realesrgan      | Real-ESRGAN                    |     0.995 |      1     |          1     | 1.59e-197 |
| univfd     | realesrgan_ftid | Real-ESRGAN FT + identity loss |     0.8   |      0.894 |          0.993 | 1.18e-161 |
| univfd     | realesrgan_ftl1 | Real-ESRGAN FT (L1, control)   |     0.42  |      0.559 |          0.927 | 4.73e-36  |
| univfd     | realesrnet      | Real-ESRNet                    |     0.907 |      0.961 |          0.998 | 3.59e-184 |

### Quality
| subset         | method          |   clipiqa | lpips   |   musiq | niqe   | psnr   | ssim   |
|:---------------|:----------------|----------:|:--------|--------:|:-------|:-------|:-------|
| face_real      | bicubic         |     0.447 |         |  16.257 |        |        |        |
| face_real      | codeformer_w05  |     0.593 |         |  24.22  |        |        |        |
| face_real      | codeformer_w09  |     0.593 |         |  22.664 |        |        |        |
| face_real      | gfpgan          |     0.607 |         |  32.594 |        |        |        |
| face_real      | realesrgan      |     0.537 |         |  24.709 |        |        |        |
| face_real      | realesrgan_ftid |     0.393 |         |  17.274 |        |        |        |
| face_real      | realesrgan_ftl1 |     0.405 |         |  19.24  |        |        |        |
| face_real      | realesrnet      |     0.421 |         |  19.952 |        |        |        |
| face_syn       | bicubic         |     0.48  | 0.455   |  18.547 | 8.636  | 26.910 | 0.738  |
| face_syn       | codeformer_w05  |     0.683 | 0.359   |  57.002 |        | 26.116 | 0.705  |
| face_syn       | codeformer_w09  |     0.673 | 0.369   |  55.171 |        | 25.839 | 0.690  |
| face_syn       | gfpgan          |     0.664 | 0.321   |  58.887 |        | 26.221 | 0.737  |
| face_syn       | hr              |     0.489 |         |  48.74  | 5.532  |        |        |
| face_syn       | realesrgan      |     0.538 | 0.227   |  58.57  | 5.642  | 25.733 | 0.786  |
| face_syn       | realesrgan_ftid |     0.293 | 0.210   |  26.269 |        | 28.837 | 0.833  |
| face_syn       | realesrgan_ftl1 |     0.354 | 0.239   |  30.621 |        | 29.455 | 0.848  |
| face_syn       | realesrnet      |     0.355 | 0.264   |  35.246 |        | 28.018 | 0.834  |
| face_syn_tight | bicubic         |     0.501 | 0.414   |  16.156 |        | 26.843 | 0.720  |
| face_syn_tight | codeformer_w05  |     0.701 | 0.338   |  28.189 |        | 23.438 | 0.548  |
| face_syn_tight | codeformer_w09  |     0.673 | 0.363   |  23.65  |        | 22.913 | 0.522  |
| face_syn_tight | gfpgan          |     0.683 | 0.213   |  41.743 |        | 24.287 | 0.658  |
| face_syn_tight | hr              |     0.504 |         |  30.938 |        |        |        |
| face_syn_tight | realesrgan      |     0.555 | 0.214   |  35.336 |        | 24.623 | 0.718  |
| face_syn_tight | realesrgan_ftid |     0.315 | 0.192   |  17.71  |        | 27.834 | 0.783  |
| face_syn_tight | realesrgan_ftl1 |     0.382 | 0.240   |  21.82  |        | 28.384 | 0.806  |
| face_syn_tight | realesrnet      |     0.423 | 0.292   |  21.96  |        | 26.977 | 0.783  |
| plate_real     | realesrnet      |     0.337 |         |  38.361 |        |        |        |
| plate_syn      | realesrnet      |     0.457 | 0.190   |  42.887 |        | 23.536 | 0.754  |

## D. Detectors calibrated on restored authentic images (R4-2)
| detector   | label                          | family     |   flag_clean_thr |   auc_vs_clean |   flag_lofo |   clean_flag_lofo |   flag_pooled_test |   clean_flag_pooled |
|:-----------|:-------------------------------|:-----------|-----------------:|---------------:|------------:|------------------:|-------------------:|--------------------:|
| hf_aiimage | Bicubic                        | classical  |            0.01  |          0.469 |       0.011 |             0.011 |              0.017 |               0.015 |
| hf_aiimage | Bicubic+USM                    | classical  |            0.008 |          0.481 |       0.009 |             0.011 |              0.015 |               0.015 |
| hf_aiimage | CodeFormer w=0.5               | codeformer |            0.006 |          0.449 |       0.009 |             0.011 |              0.015 |               0.015 |
| hf_aiimage | CodeFormer w=0.9               | codeformer |            0.01  |          0.471 |       0.012 |             0.011 |              0.023 |               0.015 |
| hf_aiimage | GFPGAN v1.4                    | gfpgan     |            0.008 |          0.451 |       0.015 |             0.011 |              0.025 |               0.015 |
| hf_aiimage | Lanczos                        | classical  |            0.011 |          0.463 |       0.012 |             0.011 |              0.015 |               0.015 |
| hf_aiimage | MambaIR (real)                 | mambair    |            0.024 |          0.436 |       0.029 |             0.012 |              0.039 |               0.015 |
| hf_aiimage | MambaIR (bicubic)              | mambair    |            0.005 |          0.265 |       0.005 |             0.012 |              0.006 |               0.015 |
| hf_aiimage | NLM+USM                        | classical  |            0.004 |          0.345 |       0.004 |             0.011 |              0.01  |               0.015 |
| hf_aiimage | Real-ESRGAN                    | rrdb       |            0.008 |          0.354 |       0.009 |             0.011 |              0.017 |               0.015 |
| hf_aiimage | Real-ESRGAN FT + identity loss | rrdb       |            0.007 |          0.432 |       0.008 |             0.011 |              0.019 |               0.015 |
| hf_aiimage | Real-ESRGAN FT (L1, control)   | rrdb       |            0.004 |          0.434 |       0.005 |             0.011 |              0.015 |               0.015 |
| hf_aiimage | Real-ESRNet                    | rrdb       |            0.003 |          0.388 |       0.003 |             0.011 |              0.012 |               0.015 |
| hf_aiimage | ResShift v3                    | resshift   |            0.005 |          0.296 |       0.005 |             0.01  |              0.01  |               0.015 |
| hf_aiimage | ResShift v2 (15 steps)         | resshift   |            0.004 |          0.267 |       0.004 |             0.01  |              0.006 |               0.015 |
| hf_aiimage | ResShift v3, seed 2            | resshift   |            0.002 |          0.295 |       0.002 |             0.01  |              0.004 |               0.015 |
| hf_aiimage | ResShift v3, seed 3            | resshift   |            0.002 |          0.297 |       0.003 |             0.01  |              0.008 |               0.015 |
| hf_aiimage | SwinIR-M (GAN)                 | swinir     |            0.033 |          0.47  |       0.043 |             0.012 |              0.048 |               0.015 |
| hf_aiimage | SwinIR-L (GAN)                 | swinir     |            0.008 |          0.307 |       0.009 |             0.012 |              0.006 |               0.015 |
| hf_aiimage | SwinIR-M (PSNR)                | swinir     |            0.005 |          0.353 |       0.006 |             0.012 |              0.008 |               0.015 |
| hf_sdxl    | Bicubic                        | classical  |            0     |          0.41  |       0     |             0     |              0     |               0     |
| hf_sdxl    | Bicubic+USM                    | classical  |            0     |          0.414 |       0     |             0     |              0     |               0     |
| hf_sdxl    | CodeFormer w=0.5               | codeformer |            0.002 |          0.303 |       0     |             0     |              0     |               0     |
| hf_sdxl    | CodeFormer w=0.9               | codeformer |            0.002 |          0.253 |       0     |             0     |              0     |               0     |
| hf_sdxl    | GFPGAN v1.4                    | gfpgan     |            0.006 |          0.422 |       0     |             0     |              0     |               0     |
| hf_sdxl    | Lanczos                        | classical  |            0     |          0.41  |       0     |             0     |              0     |               0     |
| hf_sdxl    | MambaIR (real)                 | mambair    |            0.038 |          0.443 |       0     |             0     |              0     |               0     |
| hf_sdxl    | MambaIR (bicubic)              | mambair    |            0     |          0.339 |       0     |             0     |              0     |               0     |
| hf_sdxl    | NLM+USM                        | classical  |            0.01  |          0.488 |       0     |             0     |              0     |               0     |
| hf_sdxl    | Real-ESRGAN                    | rrdb       |            0.007 |          0.3   |       0     |             0     |              0     |               0     |
| hf_sdxl    | Real-ESRGAN FT + identity loss | rrdb       |            0.078 |          0.692 |       0     |             0     |              0     |               0     |
| hf_sdxl    | Real-ESRGAN FT (L1, control)   | rrdb       |            0.891 |          0.993 |       0.062 |             0     |              0.023 |               0     |
| hf_sdxl    | Real-ESRNet                    | rrdb       |            0.952 |          0.996 |       0.15  |             0     |              0.073 |               0     |
| hf_sdxl    | ResShift v3                    | resshift   |            0.013 |          0.436 |       0     |             0     |              0     |               0     |
| hf_sdxl    | ResShift v2 (15 steps)         | resshift   |            0.207 |          0.621 |       0.01  |             0     |              0.008 |               0     |
| hf_sdxl    | ResShift v3, seed 2            | resshift   |            0.021 |          0.441 |       0     |             0     |              0     |               0     |
| hf_sdxl    | ResShift v3, seed 3            | resshift   |            0.013 |          0.442 |       0     |             0     |              0     |               0     |
| hf_sdxl    | SwinIR-M (GAN)                 | swinir     |            0.013 |          0.241 |       0     |             0     |              0     |               0     |
| hf_sdxl    | SwinIR-L (GAN)                 | swinir     |            0.109 |          0.62  |       0.002 |             0     |              0.002 |               0     |
| hf_sdxl    | SwinIR-M (PSNR)                | swinir     |            0.92  |          0.994 |       0.094 |             0     |              0.054 |               0     |
| npr        | Bicubic                        | classical  |            1     |          1     |       0     |             0     |              0     |               0     |
| npr        | Bicubic+USM                    | classical  |            0.44  |          0.981 |       0     |             0     |              0     |               0     |
| npr        | CodeFormer w=0.5               | codeformer |            1     |          1     |       0     |             0     |              0     |               0     |
| npr        | CodeFormer w=0.9               | codeformer |            1     |          1     |       0     |             0     |              0     |               0     |
| npr        | GFPGAN v1.4                    | gfpgan     |            1     |          1     |       0     |             0     |              0     |               0     |
| npr        | Lanczos                        | classical  |            1     |          1     |       0     |             0     |              0     |               0     |
| npr        | MambaIR (real)                 | mambair    |            1     |          1     |       0     |             0     |              0     |               0     |
| npr        | MambaIR (bicubic)              | mambair    |            1     |          1     |       0     |             0     |              0     |               0     |
| npr        | NLM+USM                        | classical  |            0.707 |          0.983 |       0     |             0     |              0     |               0     |
| npr        | Real-ESRGAN                    | rrdb       |            1     |          1     |       0     |             0     |              0     |               0     |
| npr        | Real-ESRNet                    | rrdb       |            1     |          1     |       0     |             0     |              0     |               0     |
| npr        | ResShift v3                    | resshift   |            1     |          1     |       0     |             0     |              0     |               0     |
| npr        | ResShift v2 (15 steps)         | resshift   |            1     |          1     |       0     |             0     |              0     |               0     |
| npr        | ResShift v3, seed 2            | resshift   |            1     |          1     |       0     |             0     |              0     |               0     |
| npr        | ResShift v3, seed 3            | resshift   |            1     |          1     |       0     |             0     |              0     |               0     |
| npr        | SwinIR-M (GAN)                 | swinir     |            0.978 |          0.998 |       0     |             0     |              0     |               0     |
| npr        | SwinIR-L (GAN)                 | swinir     |            0.995 |          0.999 |       0     |             0     |              0     |               0     |
| npr        | SwinIR-M (PSNR)                | swinir     |            1     |          1     |       0     |             0     |              0     |               0     |
| univfd     | Bicubic                        | classical  |            0.316 |          0.879 |       0     |             0     |              0     |               0     |
| univfd     | Bicubic+USM                    | classical  |            0.4   |          0.909 |       0     |             0     |              0     |               0     |
| univfd     | CodeFormer w=0.5               | codeformer |            0.956 |          0.998 |       0.008 |             0     |              0.01  |               0     |
| univfd     | CodeFormer w=0.9               | codeformer |            0.979 |          0.999 |       0.011 |             0     |              0.01  |               0     |
| univfd     | GFPGAN v1.4                    | gfpgan     |            0.953 |          0.998 |       0.005 |             0     |              0.006 |               0     |
| univfd     | Lanczos                        | classical  |            0.26  |          0.859 |       0     |             0     |              0     |               0     |
| univfd     | MambaIR (real)                 | mambair    |            0.996 |          1     |       0.004 |             0     |              0     |               0     |
| univfd     | MambaIR (bicubic)              | mambair    |            0.769 |          0.984 |       0     |             0     |              0     |               0     |
| univfd     | NLM+USM                        | classical  |            0.831 |          0.987 |       0     |             0     |              0     |               0     |
| univfd     | Real-ESRGAN                    | rrdb       |            1     |          1     |       0.028 |             0     |              0.037 |               0     |
| univfd     | Real-ESRGAN FT + identity loss | rrdb       |            0.894 |          0.993 |       0     |             0     |              0     |               0     |
| univfd     | Real-ESRGAN FT (L1, control)   | rrdb       |            0.559 |          0.927 |       0     |             0     |              0     |               0     |
| univfd     | Real-ESRNet                    | rrdb       |            0.961 |          0.998 |       0.004 |             0     |              0.002 |               0     |
| univfd     | ResShift v3                    | resshift   |            0.996 |          1     |       0.044 |             0     |              0.029 |               0     |
| univfd     | ResShift v2 (15 steps)         | resshift   |            0.994 |          1     |       0.036 |             0     |              0.029 |               0     |
| univfd     | ResShift v3, seed 2            | resshift   |            0.997 |          1     |       0.024 |             0     |              0.017 |               0     |
| univfd     | ResShift v3, seed 3            | resshift   |            0.99  |          1     |       0.023 |             0     |              0.021 |               0     |
| univfd     | SwinIR-M (GAN)                 | swinir     |            0.993 |          0.999 |       0.017 |             0     |              0.021 |               0     |
| univfd     | SwinIR-L (GAN)                 | swinir     |            0.998 |          1     |       0.029 |             0     |              0.029 |               0     |
| univfd     | SwinIR-M (PSNR)                | swinir     |            0.933 |          0.995 |       0.001 |             0     |              0     |               0     |

## E. Gate across domains (R4-2)
| train      | test       | reader        | features   |   auc_in_domain |   auc_cross |   util_never |   util_always |   util_gate_in |   util_gate_cross |   util_oracle |   restore_rate_cross |
|:-----------|:-----------|:--------------|:-----------|----------------:|------------:|-------------:|--------------:|---------------:|------------------:|--------------:|---------------------:|
| face_real  | face_syn   | arcface       | NR         |           0.626 |       0.53  |        0.496 |         0.311 |          0.437 |             0.311 |         0.497 |                1     |
| face_syn   | face_real  | arcface       | NR         |           0.496 |       0.509 |        0.583 |         0.471 |          0.533 |             0.498 |         0.623 |                0.752 |
| plate_real | plate_syn  | easyocr       | NR         |           0.567 |       0.477 |        0.617 |         0.641 |          0.645 |             0.619 |         0.731 |                0.118 |
| plate_real | plate_syn  | easyocr       | NR+task    |           0.732 |       0.713 |        0.617 |         0.641 |          0.657 |             0.645 |         0.731 |                0.146 |
| plate_real | plate_syn  | paddle_server | NR         |           0.705 |       0.628 |        0.889 |         0.883 |          0.889 |             0.894 |         0.92  |                0.127 |
| plate_real | plate_syn  | paddle_server | NR+task    |           0.921 |       0.927 |        0.889 |         0.883 |          0.89  |             0.899 |         0.92  |                0.205 |
| plate_syn  | plate_real | easyocr       | NR         |           0.58  |       0.468 |        0.252 |         0.448 |          0.377 |             0.397 |         0.476 |                0.791 |
| plate_syn  | plate_real | easyocr       | NR+task    |           0.778 |       0.772 |        0.252 |         0.448 |          0.419 |             0.447 |         0.476 |                0.814 |
| plate_syn  | plate_real | paddle_server | NR         |           0.584 |       0.561 |        0.801 |         0.734 |          0.767 |             0.767 |         0.839 |                0.366 |
| plate_syn  | plate_real | paddle_server | NR+task    |           0.862 |       0.85  |        0.801 |         0.734 |          0.79  |             0.781 |         0.839 |                0.439 |

## F. Perceptual and cryptographic hashes (R4-5)
| subset     | label                          | reference   | hash   |    n |   mean_bits |   median_bits |   match_rate |   sha256_identical |
|:-----------|:-------------------------------|:------------|:-------|-----:|------------:|--------------:|-------------:|-------------------:|
| face_real  | Real-ESRGAN                    | Bicubic     | phash  | 2063 |       5.891 |             4 |        0.861 |                  0 |
| face_real  | Real-ESRGAN                    | Bicubic     | dhash  | 2063 |       5.651 |             4 |        0.854 |                  0 |
| face_real  | SwinIR-M (GAN)                 | Bicubic     | phash  | 2063 |       6.102 |             4 |        0.854 |                  0 |
| face_real  | SwinIR-M (GAN)                 | Bicubic     | dhash  | 2063 |       6.217 |             4 |        0.811 |                  0 |
| face_real  | MambaIR (real)                 | Bicubic     | phash  | 2063 |       6.316 |             4 |        0.823 |                  0 |
| face_real  | MambaIR (real)                 | Bicubic     | dhash  | 2063 |       6.894 |             4 |        0.77  |                  0 |
| face_real  | ResShift v3                    | Bicubic     | phash  | 2063 |       4.556 |             2 |        0.882 |                  0 |
| face_real  | ResShift v3                    | Bicubic     | dhash  | 2063 |       4.482 |             3 |        0.888 |                  0 |
| face_real  | Real-ESRGAN FT + identity loss | Bicubic     | phash  | 2063 |       4.638 |             2 |        0.876 |                  0 |
| face_real  | Real-ESRGAN FT + identity loss | Bicubic     | dhash  | 2063 |       3.908 |             3 |        0.917 |                  0 |
| face_syn   | Real-ESRGAN                    | Bicubic     | phash  |  963 |       1.963 |             2 |        1     |                  0 |
| face_syn   | Real-ESRGAN                    | Bicubic     | dhash  |  963 |       2.617 |             2 |        0.999 |                  0 |
| face_syn   | SwinIR-M (GAN)                 | Bicubic     | phash  |  963 |       1.907 |             2 |        1     |                  0 |
| face_syn   | SwinIR-M (GAN)                 | Bicubic     | dhash  |  963 |       2.294 |             2 |        0.999 |                  0 |
| face_syn   | MambaIR (real)                 | Bicubic     | phash  |  963 |       1.566 |             2 |        1     |                  0 |
| face_syn   | MambaIR (real)                 | Bicubic     | dhash  |  963 |       1.968 |             2 |        0.999 |                  0 |
| face_syn   | ResShift v3                    | Bicubic     | phash  |  963 |       1.192 |             2 |        1     |                  0 |
| face_syn   | ResShift v3                    | Bicubic     | dhash  |  963 |       1.666 |             1 |        1     |                  0 |
| face_syn   | Real-ESRGAN FT + identity loss | Bicubic     | phash  |  963 |       0.953 |             0 |        1     |                  0 |
| face_syn   | Real-ESRGAN FT + identity loss | Bicubic     | dhash  |  963 |       1.304 |             1 |        1     |                  0 |
| face_syn   | Clean HR                       | Bicubic     | phash  |  963 |       1.209 |             2 |        1     |                  0 |
| face_syn   | Clean HR                       | Bicubic     | dhash  |  963 |       1.835 |             2 |        0.999 |                  0 |
| face_syn   | Bicubic                        | Clean HR    | phash  |  963 |       1.209 |             2 |        1     |                  0 |
| face_syn   | Bicubic                        | Clean HR    | dhash  |  963 |       1.835 |             2 |        0.999 |                  0 |
| face_syn   | Real-ESRGAN                    | Clean HR    | phash  |  963 |       2.152 |             2 |        1     |                  0 |
| face_syn   | Real-ESRGAN                    | Clean HR    | dhash  |  963 |       2.643 |             2 |        1     |                  0 |
| face_syn   | SwinIR-M (GAN)                 | Clean HR    | phash  |  963 |       2.098 |             2 |        1     |                  0 |
| face_syn   | SwinIR-M (GAN)                 | Clean HR    | dhash  |  963 |       2.449 |             2 |        0.999 |                  0 |
| face_syn   | MambaIR (real)                 | Clean HR    | phash  |  963 |       1.749 |             2 |        1     |                  0 |
| face_syn   | MambaIR (real)                 | Clean HR    | dhash  |  963 |       2.141 |             2 |        0.999 |                  0 |
| face_syn   | ResShift v3                    | Clean HR    | phash  |  963 |       1.518 |             2 |        1     |                  0 |
| face_syn   | ResShift v3                    | Clean HR    | dhash  |  963 |       2.038 |             2 |        1     |                  0 |
| face_syn   | Real-ESRGAN FT + identity loss | Clean HR    | phash  |  963 |       1.317 |             2 |        1     |                  0 |
| face_syn   | Real-ESRGAN FT + identity loss | Clean HR    | dhash  |  963 |       1.756 |             2 |        1     |                  0 |
| plate_real | Real-ESRGAN                    | Bicubic     | phash  |  500 |       4.58  |             4 |        0.966 |                  0 |
| plate_real | Real-ESRGAN                    | Bicubic     | dhash  |  500 |       6.388 |             6 |        0.88  |                  0 |
| plate_real | SwinIR-M (GAN)                 | Bicubic     | phash  |  500 |       4.724 |             4 |        0.972 |                  0 |
| plate_real | SwinIR-M (GAN)                 | Bicubic     | dhash  |  500 |       6.112 |             6 |        0.894 |                  0 |
| plate_real | MambaIR (real)                 | Bicubic     | phash  |  500 |       3.668 |             4 |        0.994 |                  0 |
| plate_real | MambaIR (real)                 | Bicubic     | dhash  |  500 |       4.856 |             5 |        0.978 |                  0 |
| plate_real | ResShift v3                    | Bicubic     | phash  |  500 |       2.4   |             2 |        1     |                  0 |
| plate_real | ResShift v3                    | Bicubic     | dhash  |  500 |       3.272 |             3 |        0.996 |                  0 |
| plate_syn  | Real-ESRGAN                    | Bicubic     | phash  |  500 |       3.888 |             4 |        0.996 |                  0 |
| plate_syn  | Real-ESRGAN                    | Bicubic     | dhash  |  500 |       4.816 |             4 |        0.96  |                  0 |
| plate_syn  | SwinIR-M (GAN)                 | Bicubic     | phash  |  500 |       3.836 |             4 |        0.992 |                  0 |
| plate_syn  | SwinIR-M (GAN)                 | Bicubic     | dhash  |  500 |       4.566 |             4 |        0.97  |                  0 |
| plate_syn  | MambaIR (real)                 | Bicubic     | phash  |  500 |       3.428 |             4 |        0.992 |                  0 |
| plate_syn  | MambaIR (real)                 | Bicubic     | dhash  |  500 |       4.314 |             4 |        0.966 |                  0 |
| plate_syn  | ResShift v3                    | Bicubic     | phash  |  500 |       2.708 |             2 |        1     |                  0 |
| plate_syn  | ResShift v3                    | Bicubic     | dhash  |  500 |       3.188 |             3 |        1     |                  0 |
| plate_syn  | Clean HR                       | Bicubic     | phash  |  500 |       3.016 |             2 |        0.998 |                  0 |
| plate_syn  | Clean HR                       | Bicubic     | dhash  |  500 |       3.828 |             3 |        0.972 |                  0 |
| plate_syn  | Bicubic                        | Clean HR    | phash  |  500 |       3.016 |             2 |        0.998 |                  0 |
| plate_syn  | Bicubic                        | Clean HR    | dhash  |  500 |       3.828 |             3 |        0.972 |                  0 |
| plate_syn  | Real-ESRGAN                    | Clean HR    | phash  |  500 |       4.14  |             4 |        0.984 |                  0 |
| plate_syn  | Real-ESRGAN                    | Clean HR    | dhash  |  500 |       4.936 |             5 |        0.956 |                  0 |
| plate_syn  | SwinIR-M (GAN)                 | Clean HR    | phash  |  500 |       4.304 |             4 |        0.98  |                  0 |
| plate_syn  | SwinIR-M (GAN)                 | Clean HR    | dhash  |  500 |       4.95  |             4 |        0.946 |                  0 |
| plate_syn  | MambaIR (real)                 | Clean HR    | phash  |  500 |       3.752 |             4 |        0.986 |                  0 |
| plate_syn  | MambaIR (real)                 | Clean HR    | dhash  |  500 |       4.522 |             4 |        0.958 |                  0 |
| plate_syn  | ResShift v3                    | Clean HR    | phash  |  500 |       3.448 |             4 |        0.992 |                  0 |
| plate_syn  | ResShift v3                    | Clean HR    | dhash  |  500 |       4.46  |             4 |        0.966 |                  0 |

## G. Statistical power (R4-3)
| model         | label                          |   false_matches |   FMR |   FMR_lo |   FMR_hi | discordance   | mde_accuracy   | observed_delta   | mde_FMR   |
|:--------------|:-------------------------------|----------------:|------:|---------:|---------:|:--------------|:---------------|:-----------------|:----------|
| arcface_r50   | Bicubic                        |               0 | 0     |  0       |    0.015 |               |                |                  |           |
| arcface_r50   | Bicubic+USM                    |               0 | 0     |  0       |    0.015 | 0.026         | 0.020          | -0.006           |           |
| arcface_r50   | CodeFormer w=0.5               |               0 | 0     |  0       |    0.015 | 0.142         | 0.047          | -0.106           |           |
| arcface_r50   | CodeFormer w=0.9               |               0 | 0     |  0       |    0.015 | 0.124         | 0.044          | -0.092           |           |
| arcface_r50   | GFPGAN v1.4                    |               0 | 0     |  0       |    0.015 | 0.132         | 0.045          | -0.092           |           |
| arcface_r50   | Clean HR                       |               0 | 0     |  0       |    0.015 | 0.038         | 0.024          | 0.038            |           |
| arcface_r50   | Lanczos                        |               0 | 0     |  0       |    0.015 | 0.028         | 0.021          | -0.020           |           |
| arcface_r50   | MambaIR (real)                 |               3 | 0.012 |  0.002   |    0.035 | 0.104         | 0.040          | -0.084           |           |
| arcface_r50   | MambaIR (bicubic)              |               0 | 0     |  0       |    0.015 | 0.072         | 0.034          | -0.044           |           |
| arcface_r50   | NLM+USM                        |               0 | 0     |  0       |    0.015 | 0.072         | 0.034          | -0.028           |           |
| arcface_r50   | Real-ESRGAN                    |               4 | 0.016 |  0.004   |    0.04  | 0.140         | 0.047          | -0.116           |           |
| arcface_r50   | Real-ESRGAN FT + identity loss |               0 | 0     |  0       |    0.015 | 0.052         | 0.029          | -0.024           |           |
| arcface_r50   | Real-ESRGAN FT (L1, control)   |               0 | 0     |  0       |    0.015 | 0.076         | 0.034          | -0.044           |           |
| arcface_r50   | Real-ESRNet                    |               0 | 0     |  0       |    0.015 | 0.056         | 0.030          | -0.028           |           |
| arcface_r50   | ResShift v3                    |               0 | 0     |  0       |    0.015 | 0.116         | 0.043          | -0.076           |           |
| arcface_r50   | ResShift v2 (15 steps)         |               0 | 0     |  0       |    0.015 | 0.164         | 0.051          | -0.132           |           |
| arcface_r50   | ResShift v3, seed 2            |               0 | 0     |  0       |    0.015 | 0.130         | 0.045          | -0.082           |           |
| arcface_r50   | ResShift v3, seed 3            |               0 | 0     |  0       |    0.015 | 0.100         | 0.040          | -0.088           |           |
| arcface_r50   | SwinIR-M (GAN)                 |               2 | 0.008 |  0.00097 |    0.029 | 0.096         | 0.039          | -0.076           |           |
| arcface_r50   | SwinIR-L (GAN)                 |               6 | 0.024 |  0.009   |    0.052 | 0.116         | 0.043          | -0.084           |           |
| arcface_r50   | SwinIR-M (PSNR)                |               0 | 0     |  0       |    0.015 | 0.074         | 0.034          | -0.038           |           |
| adaface_ir101 | Bicubic                        |               0 | 0     |  0       |    0.015 |               |                |                  |           |
| adaface_ir101 | Bicubic+USM                    |               0 | 0     |  0       |    0.015 | 0.010         |                | -0.006           |           |
| adaface_ir101 | CodeFormer w=0.5               |               0 | 0     |  0       |    0.015 | 0.144         | 0.047          | -0.104           |           |
| adaface_ir101 | CodeFormer w=0.9               |               0 | 0     |  0       |    0.015 | 0.140         | 0.047          | -0.100           |           |
| adaface_ir101 | GFPGAN v1.4                    |               0 | 0     |  0       |    0.015 | 0.136         | 0.046          | -0.104           |           |
| adaface_ir101 | Clean HR                       |               0 | 0     |  0       |    0.015 | 0.034         | 0.023          | 0.034            |           |
| adaface_ir101 | Lanczos                        |               0 | 0     |  0       |    0.015 | 0.020         | 0.018          | 0.000            |           |
| adaface_ir101 | MambaIR (real)                 |               4 | 0.016 |  0.004   |    0.04  | 0.114         | 0.042          | -0.074           |           |
| adaface_ir101 | MambaIR (bicubic)              |               0 | 0     |  0       |    0.015 | 0.042         | 0.026          | -0.026           |           |
| adaface_ir101 | NLM+USM                        |               0 | 0     |  0       |    0.015 | 0.076         | 0.034          | -0.052           |           |
| adaface_ir101 | Real-ESRGAN                    |               2 | 0.008 |  0.00097 |    0.029 | 0.130         | 0.045          | -0.082           |           |
| adaface_ir101 | Real-ESRGAN FT + identity loss |               0 | 0     |  0       |    0.015 | 0.062         | 0.031          | -0.022           |           |
| adaface_ir101 | Real-ESRGAN FT (L1, control)   |               0 | 0     |  0       |    0.015 | 0.070         | 0.033          | -0.046           |           |
| adaface_ir101 | Real-ESRNet                    |               0 | 0     |  0       |    0.015 | 0.066         | 0.032          | -0.030           |           |
| adaface_ir101 | ResShift v3                    |               0 | 0     |  0       |    0.015 | 0.112         | 0.042          | -0.072           |           |
| adaface_ir101 | ResShift v2 (15 steps)         |               0 | 0     |  0       |    0.015 | 0.140         | 0.047          | -0.100           |           |
| adaface_ir101 | ResShift v3, seed 2            |               0 | 0     |  0       |    0.015 | 0.116         | 0.043          | -0.068           |           |
| adaface_ir101 | ResShift v3, seed 3            |               0 | 0     |  0       |    0.015 | 0.146         | 0.048          | -0.114           |           |
| adaface_ir101 | SwinIR-M (GAN)                 |               0 | 0     |  0       |    0.015 | 0.108         | 0.041          | -0.072           |           |
| adaface_ir101 | SwinIR-L (GAN)                 |               7 | 0.028 |  0.011   |    0.057 | 0.128         | 0.045          | -0.092           |           |
| adaface_ir101 | SwinIR-M (PSNR)                |               0 | 0     |  0       |    0.015 | 0.086         | 0.037          | -0.066           |           |

|   tau |   n_perm_as_extreme |   p_two_sided |
|------:|--------------------:|--------------:|
|  -1   |                   2 |         0.017 |
|  -0.8 |                  10 |         0.083 |
|  -0.6 |                  28 |         0.233 |
|  -0.4 |                  58 |         0.483 |
|  -0.2 |                  98 |         0.817 |
|   0   |                 120 |         1     |
|   0.2 |                  98 |         0.817 |
|   0.4 |                  58 |         0.483 |
|   0.6 |                  28 |         0.233 |
|   0.8 |                  10 |         0.083 |
|   1   |                   2 |         0.017 |

