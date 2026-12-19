# Goal 11 — Revision experiments (NB9)

Run: NB9 v2 (T4), GPU Tesla T4, 2026-12-19 14:01, 0.70 h.

## Section status
```
{
  "tight": "ok (0.0 min)",
  "restore": "ok (0.0 min)",
  "faces": "ok (0.7 min)",
  "blind": "ok (0.0 min)",
  "fake": "ok (0.0 min)",
  "ocr": "ok (0.0 min)",
  "paddle": "ok (32.5 min)",
  "iqa": "ok (0.0 min)",
  "restore#2": "ok (0.0 min)",
  "faces#2": "ok (0.1 min)",
  "fake#2": "ok (0.0 min)",
  "ocr#2": "ok (0.0 min)",
  "paddle#2": "ok (0.0 min)",
  "iqa#2": "ok (0.0 min)",
  "analysis": "ok (2.3 min)",
  "goal11": "ok (0.0 min)",
  "report": "/content/drive/MyDrive/research_aisha/goals/goal11.md",
  "last_session_end": "2026-12-19 09:47:16",
  "complete": true
}
```

## Face recognition (all protocols)
| model         | protocol                      | method          |   n | metric       |   value | rank5   | auc   | eer   | id_sim   | detect_rate   |   delta | p_holm   |
|:--------------|:------------------------------|:----------------|----:|:-------------|--------:|:--------|:------|:------|:---------|:--------------|--------:|:---------|
| arcface_r50   | TinyFace (native)             | bicubic         | 300 | rank-1       |   0.54  | 0.620   |       |       |          |               |   0     |          |
| arcface_r50   | TinyFace (native)             | bicubic_usm     | 300 | rank-1       |   0.527 | 0.617   |       |       |          |               |  -0.013 | 0.775    |
| arcface_r50   | TinyFace (native)             | codeformer_w05  | 300 | rank-1       |   0.187 | 0.290   |       |       |          |               |  -0.353 | 4.85e-26 |
| arcface_r50   | TinyFace (native)             | codeformer_w09  | 300 | rank-1       |   0.203 | 0.333   |       |       |          |               |  -0.337 | 3.52e-26 |
| arcface_r50   | TinyFace (native)             | gfpgan          | 300 | rank-1       |   0.177 | 0.277   |       |       |          |               |  -0.363 | 3.96e-26 |
| arcface_r50   | TinyFace (native)             | lanczos         | 300 | rank-1       |   0.53  | 0.620   |       |       |          |               |  -0.01  | 0.775    |
| arcface_r50   | TinyFace (native)             | mambair         | 300 | rank-1       |   0.413 | 0.547   |       |       |          |               |  -0.127 | 6.81e-06 |
| arcface_r50   | TinyFace (native)             | mambair_classic | 300 | rank-1       |   0.517 | 0.600   |       |       |          |               |  -0.023 | 0.743    |
| arcface_r50   | TinyFace (native)             | nlm_usm         | 300 | rank-1       |   0.483 | 0.597   |       |       |          |               |  -0.057 | 0.031    |
| arcface_r50   | TinyFace (native)             | realesrgan      | 300 | rank-1       |   0.427 | 0.540   |       |       |          |               |  -0.113 | 2.37e-05 |
| arcface_r50   | TinyFace (native)             | realesrnet      | 300 | rank-1       |   0.477 | 0.567   |       |       |          |               |  -0.063 | 0.022    |
| arcface_r50   | TinyFace (native)             | resshift        | 300 | rank-1       |   0.413 | 0.537   |       |       |          |               |  -0.127 | 1.52e-06 |
| arcface_r50   | TinyFace (native)             | swinir          | 300 | rank-1       |   0.403 | 0.517   |       |       |          |               |  -0.137 | 2.79e-06 |
| arcface_r50   | TinyFace (native)             | swinir_l        | 300 | rank-1       |   0.427 | 0.557   |       |       |          |               |  -0.113 | 1.63e-05 |
| arcface_r50   | TinyFace (native)             | swinir_psnr     | 300 | rank-1       |   0.467 | 0.553   |       |       |          |               |  -0.073 | 0.002    |
| arcface_r50   | LFW (clean landmarks)         | bicubic         | 500 | verification |   0.958 |         | 0.992 | 0.052 | 0.496    |               |   0     |          |
| arcface_r50   | LFW (clean landmarks)         | bicubic_usm     | 500 | verification |   0.952 |         | 0.991 | 0.048 | 0.481    |               |  -0.006 | 0.581    |
| arcface_r50   | LFW (clean landmarks)         | codeformer_w05  | 500 | verification |   0.852 |         | 0.934 | 0.136 | 0.356    |               |  -0.106 | 1.03e-09 |
| arcface_r50   | LFW (clean landmarks)         | codeformer_w09  | 500 | verification |   0.866 |         | 0.933 | 0.132 | 0.355    |               |  -0.092 | 2.05e-08 |
| arcface_r50   | LFW (clean landmarks)         | gfpgan          | 500 | verification |   0.866 |         | 0.943 | 0.124 | 0.361    |               |  -0.092 | 7.59e-08 |
| arcface_r50   | LFW (clean landmarks)         | hr              | 500 | verification |   0.996 |         | 1.000 | 0.004 | 1.000    |               |   0.038 |          |
| arcface_r50   | LFW (clean landmarks)         | lanczos         | 500 | verification |   0.938 |         | 0.992 | 0.052 | 0.491    |               |  -0.02  | 0.050    |
| arcface_r50   | LFW (clean landmarks)         | mambair         | 500 | verification |   0.874 |         | 0.941 | 0.112 | 0.306    |               |  -0.084 | 1.67e-08 |
| arcface_r50   | LFW (clean landmarks)         | mambair_classic | 500 | verification |   0.914 |         | 0.977 | 0.088 | 0.428    |               |  -0.044 | 0.002    |
| arcface_r50   | LFW (clean landmarks)         | nlm_usm         | 500 | verification |   0.93  |         | 0.982 | 0.064 | 0.431    |               |  -0.028 | 0.058    |
| arcface_r50   | LFW (clean landmarks)         | realesrgan      | 500 | verification |   0.842 |         | 0.929 | 0.144 | 0.290    |               |  -0.116 | 3.91e-12 |
| arcface_r50   | LFW (clean landmarks)         | realesrnet      | 500 | verification |   0.93  |         | 0.978 | 0.068 | 0.424    |               |  -0.028 | 0.050    |
| arcface_r50   | LFW (clean landmarks)         | resshift        | 500 | verification |   0.882 |         | 0.947 | 0.120 | 0.316    |               |  -0.076 | 3.16e-06 |
| arcface_r50   | LFW (clean landmarks)         | resshift_s15    | 500 | verification |   0.826 |         | 0.911 | 0.160 | 0.272    |               |  -0.132 | 2.8e-13  |
| arcface_r50   | LFW (clean landmarks)         | resshift_seed1  | 500 | verification |   0.876 |         | 0.950 | 0.116 | 0.317    |               |  -0.082 | 2.23e-06 |
| arcface_r50   | LFW (clean landmarks)         | resshift_seed2  | 500 | verification |   0.87  |         | 0.942 | 0.128 | 0.318    |               |  -0.088 | 5.56e-10 |
| arcface_r50   | LFW (clean landmarks)         | swinir          | 500 | verification |   0.882 |         | 0.948 | 0.120 | 0.331    |               |  -0.076 | 1.37e-07 |
| arcface_r50   | LFW (clean landmarks)         | swinir_l        | 500 | verification |   0.874 |         | 0.935 | 0.124 | 0.287    |               |  -0.084 | 1.41e-07 |
| arcface_r50   | LFW (clean landmarks)         | swinir_psnr     | 500 | verification |   0.92  |         | 0.980 | 0.064 | 0.428    |               |  -0.038 | 0.013    |
| arcface_r50   | LFW-tight 32px (no alignment) | bicubic         | 500 | verification |   0.946 |         | 0.988 | 0.060 | 0.466    |               |   0     |          |
| arcface_r50   | LFW-tight 32px (no alignment) | bicubic_usm     | 500 | verification |   0.926 |         | 0.986 | 0.068 | 0.449    |               |  -0.02  | 0.124    |
| arcface_r50   | LFW-tight 32px (no alignment) | codeformer_w05  | 500 | verification |   0.722 |         | 0.800 | 0.272 | 0.202    |               |  -0.224 | 2.06e-23 |
| arcface_r50   | LFW-tight 32px (no alignment) | codeformer_w09  | 500 | verification |   0.744 |         | 0.839 | 0.244 | 0.219    |               |  -0.202 | 1.39e-20 |
| arcface_r50   | LFW-tight 32px (no alignment) | gfpgan          | 500 | verification |   0.754 |         | 0.813 | 0.252 | 0.170    |               |  -0.192 | 1.64e-18 |
| arcface_r50   | LFW-tight 32px (no alignment) | hr              | 500 | verification |   0.996 |         | 1.000 | 0.004 | 1.000    |               |   0.05  |          |
| arcface_r50   | LFW-tight 32px (no alignment) | lanczos         | 500 | verification |   0.942 |         | 0.987 | 0.056 | 0.460    |               |  -0.004 | 0.727    |
| arcface_r50   | LFW-tight 32px (no alignment) | mambair         | 500 | verification |   0.832 |         | 0.910 | 0.168 | 0.262    |               |  -0.114 | 2.43e-09 |
| arcface_r50   | LFW-tight 32px (no alignment) | mambair_classic | 500 | verification |   0.9   |         | 0.966 | 0.100 | 0.398    |               |  -0.046 | 0.000697 |
| arcface_r50   | LFW-tight 32px (no alignment) | nlm_usm         | 500 | verification |   0.898 |         | 0.966 | 0.096 | 0.396    |               |  -0.048 | 0.000697 |
| arcface_r50   | LFW-tight 32px (no alignment) | realesrgan      | 500 | verification |   0.794 |         | 0.904 | 0.188 | 0.253    |               |  -0.152 | 1.05e-14 |
| arcface_r50   | LFW-tight 32px (no alignment) | realesrnet      | 500 | verification |   0.9   |         | 0.967 | 0.100 | 0.389    |               |  -0.046 | 0.003    |
| arcface_r50   | LFW-tight 32px (no alignment) | resshift        | 500 | verification |   0.838 |         | 0.910 | 0.164 | 0.290    |               |  -0.108 | 1.74e-08 |
| arcface_r50   | LFW-tight 32px (no alignment) | resshift_s15    | 500 | verification |   0.812 |         | 0.905 | 0.180 | 0.260    |               |  -0.134 | 7.47e-12 |
| arcface_r50   | LFW-tight 32px (no alignment) | resshift_seed1  | 500 | verification |   0.828 |         | 0.916 | 0.160 | 0.287    |               |  -0.118 | 5.09e-10 |
| arcface_r50   | LFW-tight 32px (no alignment) | swinir          | 500 | verification |   0.868 |         | 0.938 | 0.140 | 0.290    |               |  -0.078 | 5.22e-06 |
| arcface_r50   | LFW-tight 32px (no alignment) | swinir_l        | 500 | verification |   0.858 |         | 0.943 | 0.148 | 0.265    |               |  -0.088 | 1.6e-07  |
| arcface_r50   | LFW-tight 32px (no alignment) | swinir_psnr     | 500 | verification |   0.922 |         | 0.969 | 0.084 | 0.395    |               |  -0.024 | 0.177    |
| arcface_r50   | LFW (blind alignment)         | bicubic         | 500 | verification |   0.932 |         | 0.976 | 0.072 | 0.476    | 0.991         |   0     |          |
| arcface_r50   | LFW (blind alignment)         | bicubic_usm     | 500 | verification |   0.91  |         | 0.962 | 0.104 | 0.452    | 0.977         |  -0.022 | 0.173    |
| arcface_r50   | LFW (blind alignment)         | codeformer_w05  | 500 | verification |   0.844 |         | 0.926 | 0.148 | 0.352    | 1.000         |  -0.088 | 5.1e-06  |
| arcface_r50   | LFW (blind alignment)         | codeformer_w09  | 500 | verification |   0.846 |         | 0.912 | 0.152 | 0.350    | 1.000         |  -0.086 | 1.46e-05 |
| arcface_r50   | LFW (blind alignment)         | gfpgan          | 500 | verification |   0.848 |         | 0.914 | 0.144 | 0.357    | 1.000         |  -0.084 | 7.74e-06 |
| arcface_r50   | LFW (blind alignment)         | hr              | 500 | verification |   0.966 |         | 0.979 | 0.044 | 1.000    | 1.000         |   0.034 |          |
| arcface_r50   | LFW (blind alignment)         | lanczos         | 500 | verification |   0.93  |         | 0.973 | 0.080 | 0.468    | 0.987         |  -0.002 | 1.000    |
| arcface_r50   | LFW (blind alignment)         | mambair         | 500 | verification |   0.848 |         | 0.915 | 0.140 | 0.298    | 1.000         |  -0.084 | 8e-07    |
| arcface_r50   | LFW (blind alignment)         | mambair_classic | 500 | verification |   0.834 |         | 0.901 | 0.164 | 0.370    | 0.892         |  -0.098 | 7.2e-08  |
| arcface_r50   | LFW (blind alignment)         | nlm_usm         | 500 | verification |   0.896 |         | 0.942 | 0.100 | 0.404    | 0.983         |  -0.036 | 0.077    |
| arcface_r50   | LFW (blind alignment)         | realesrgan      | 500 | verification |   0.812 |         | 0.894 | 0.180 | 0.279    | 0.998         |  -0.12  | 1.09e-10 |
| arcface_r50   | LFW (blind alignment)         | realesrnet      | 500 | verification |   0.92  |         | 0.950 | 0.100 | 0.415    | 0.999         |  -0.012 | 0.810    |
| arcface_r50   | LFW (blind alignment)         | resshift        | 500 | verification |   0.842 |         | 0.922 | 0.156 | 0.312    | 1.000         |  -0.09  | 1.32e-06 |
| arcface_r50   | LFW (blind alignment)         | resshift_s15    | 500 | verification |   0.776 |         | 0.885 | 0.188 | 0.267    | 1.000         |  -0.156 | 1.69e-15 |
| arcface_r50   | LFW (blind alignment)         | resshift_seed1  | 500 | verification |   0.838 |         | 0.924 | 0.148 | 0.312    | 1.000         |  -0.094 | 3.34e-06 |
| arcface_r50   | LFW (blind alignment)         | resshift_seed2  | 500 | verification |   0.856 |         | 0.908 | 0.160 | 0.314    | 1.000         |  -0.076 | 4.52e-06 |
| arcface_r50   | LFW (blind alignment)         | swinir          | 500 | verification |   0.86  |         | 0.924 | 0.152 | 0.321    | 0.993         |  -0.072 | 1.42e-05 |
| arcface_r50   | LFW (blind alignment)         | swinir_l        | 500 | verification |   0.85  |         | 0.902 | 0.156 | 0.280    | 1.000         |  -0.082 | 3.34e-06 |
| arcface_r50   | LFW (blind alignment)         | swinir_psnr     | 500 | verification |   0.916 |         | 0.947 | 0.104 | 0.418    | 0.999         |  -0.016 | 0.729    |
| adaface_ir101 | TinyFace (native)             | bicubic         | 300 | rank-1       |   0.497 | 0.600   |       |       |          |               |   0     |          |
| adaface_ir101 | TinyFace (native)             | bicubic_usm     | 300 | rank-1       |   0.497 | 0.610   |       |       |          |               |   0     | 1.000    |
| adaface_ir101 | TinyFace (native)             | codeformer_w05  | 300 | rank-1       |   0.203 | 0.287   |       |       |          |               |  -0.293 | 2.25e-23 |
| adaface_ir101 | TinyFace (native)             | codeformer_w09  | 300 | rank-1       |   0.23  | 0.317   |       |       |          |               |  -0.267 | 4.43e-21 |
| adaface_ir101 | TinyFace (native)             | gfpgan          | 300 | rank-1       |   0.137 | 0.230   |       |       |          |               |  -0.36  | 3.33e-28 |
| adaface_ir101 | TinyFace (native)             | lanczos         | 300 | rank-1       |   0.51  | 0.593   |       |       |          |               |   0.013 | 0.867    |
| adaface_ir101 | TinyFace (native)             | mambair         | 300 | rank-1       |   0.41  | 0.537   |       |       |          |               |  -0.087 | 0.005    |
| adaface_ir101 | TinyFace (native)             | mambair_classic | 300 | rank-1       |   0.457 | 0.560   |       |       |          |               |  -0.04  | 0.057    |
| adaface_ir101 | TinyFace (native)             | nlm_usm         | 300 | rank-1       |   0.48  | 0.553   |       |       |          |               |  -0.017 | 0.999    |
| adaface_ir101 | TinyFace (native)             | realesrgan      | 300 | rank-1       |   0.397 | 0.507   |       |       |          |               |  -0.1   | 0.001    |
| adaface_ir101 | TinyFace (native)             | realesrnet      | 300 | rank-1       |   0.437 | 0.540   |       |       |          |               |  -0.06  | 0.057    |
| adaface_ir101 | TinyFace (native)             | resshift        | 300 | rank-1       |   0.417 | 0.513   |       |       |          |               |  -0.08  | 0.002    |
| adaface_ir101 | TinyFace (native)             | swinir          | 300 | rank-1       |   0.413 | 0.497   |       |       |          |               |  -0.083 | 0.013    |
| adaface_ir101 | TinyFace (native)             | swinir_l        | 300 | rank-1       |   0.437 | 0.517   |       |       |          |               |  -0.06  | 0.047    |
| adaface_ir101 | TinyFace (native)             | swinir_psnr     | 300 | rank-1       |   0.42  | 0.513   |       |       |          |               |  -0.077 | 0.005    |
| adaface_ir101 | LFW (clean landmarks)         | bicubic         | 500 | verification |   0.962 |         | 0.992 | 0.036 | 0.506    |               |   0     |          |
| adaface_ir101 | LFW (clean landmarks)         | bicubic_usm     | 500 | verification |   0.956 |         | 0.991 | 0.040 | 0.498    |               |  -0.006 | 0.750    |
| adaface_ir101 | LFW (clean landmarks)         | codeformer_w05  | 500 | verification |   0.858 |         | 0.927 | 0.148 | 0.328    |               |  -0.104 | 4.03e-09 |
| adaface_ir101 | LFW (clean landmarks)         | codeformer_w09  | 500 | verification |   0.862 |         | 0.932 | 0.148 | 0.326    |               |  -0.1   | 1.12e-08 |
| adaface_ir101 | LFW (clean landmarks)         | gfpgan          | 500 | verification |   0.858 |         | 0.933 | 0.132 | 0.333    |               |  -0.104 | 9.2e-10  |
| adaface_ir101 | LFW (clean landmarks)         | hr              | 500 | verification |   0.996 |         | 1.000 | 0.004 | 1.000    |               |   0.034 |          |
| adaface_ir101 | LFW (clean landmarks)         | lanczos         | 500 | verification |   0.962 |         | 0.992 | 0.040 | 0.500    |               |   0     | 1.000    |
| adaface_ir101 | LFW (clean landmarks)         | mambair         | 500 | verification |   0.888 |         | 0.943 | 0.108 | 0.286    |               |  -0.074 | 6.56e-06 |
| adaface_ir101 | LFW (clean landmarks)         | mambair_classic | 500 | verification |   0.936 |         | 0.984 | 0.064 | 0.449    |               |  -0.026 | 0.029    |
| adaface_ir101 | LFW (clean landmarks)         | nlm_usm         | 500 | verification |   0.91  |         | 0.979 | 0.080 | 0.429    |               |  -0.052 | 0.000122 |
| adaface_ir101 | LFW (clean landmarks)         | realesrgan      | 500 | verification |   0.88  |         | 0.936 | 0.140 | 0.287    |               |  -0.082 | 2.79e-06 |
| adaface_ir101 | LFW (clean landmarks)         | realesrnet      | 500 | verification |   0.932 |         | 0.975 | 0.072 | 0.416    |               |  -0.03  | 0.041    |
| adaface_ir101 | LFW (clean landmarks)         | resshift        | 500 | verification |   0.89  |         | 0.959 | 0.108 | 0.300    |               |  -0.072 | 8.72e-06 |
| adaface_ir101 | LFW (clean landmarks)         | resshift_s15    | 500 | verification |   0.862 |         | 0.931 | 0.132 | 0.262    |               |  -0.1   | 1.12e-08 |
| adaface_ir101 | LFW (clean landmarks)         | resshift_seed1  | 500 | verification |   0.894 |         | 0.963 | 0.104 | 0.303    |               |  -0.068 | 4.93e-05 |
| adaface_ir101 | LFW (clean landmarks)         | resshift_seed2  | 500 | verification |   0.848 |         | 0.948 | 0.120 | 0.303    |               |  -0.114 | 5.49e-11 |
| adaface_ir101 | LFW (clean landmarks)         | swinir          | 500 | verification |   0.89  |         | 0.952 | 0.108 | 0.337    |               |  -0.072 | 6.56e-06 |
| adaface_ir101 | LFW (clean landmarks)         | swinir_l        | 500 | verification |   0.87  |         | 0.936 | 0.132 | 0.270    |               |  -0.092 | 4.25e-08 |
| adaface_ir101 | LFW (clean landmarks)         | swinir_psnr     | 500 | verification |   0.896 |         | 0.975 | 0.088 | 0.422    |               |  -0.066 | 2.75e-06 |
| adaface_ir101 | LFW-tight 32px (no alignment) | bicubic         | 500 | verification |   0.934 |         | 0.990 | 0.052 | 0.481    |               |   0     |          |
| adaface_ir101 | LFW-tight 32px (no alignment) | bicubic_usm     | 500 | verification |   0.932 |         | 0.991 | 0.048 | 0.473    |               |  -0.002 | 1.000    |
| adaface_ir101 | LFW-tight 32px (no alignment) | codeformer_w05  | 500 | verification |   0.7   |         | 0.808 | 0.284 | 0.178    |               |  -0.234 | 3.13e-25 |
| adaface_ir101 | LFW-tight 32px (no alignment) | codeformer_w09  | 500 | verification |   0.734 |         | 0.835 | 0.256 | 0.202    |               |  -0.2   | 3.99e-19 |
| adaface_ir101 | LFW-tight 32px (no alignment) | gfpgan          | 500 | verification |   0.73  |         | 0.795 | 0.264 | 0.143    |               |  -0.204 | 5.47e-20 |
| adaface_ir101 | LFW-tight 32px (no alignment) | hr              | 500 | verification |   0.996 |         | 1.000 | 0.004 | 1.000    |               |   0.062 |          |
| adaface_ir101 | LFW-tight 32px (no alignment) | lanczos         | 500 | verification |   0.938 |         | 0.990 | 0.056 | 0.475    |               |   0.004 | 1.000    |
| adaface_ir101 | LFW-tight 32px (no alignment) | mambair         | 500 | verification |   0.822 |         | 0.905 | 0.164 | 0.247    |               |  -0.112 | 1.43e-08 |
| adaface_ir101 | LFW-tight 32px (no alignment) | mambair_classic | 500 | verification |   0.938 |         | 0.981 | 0.064 | 0.428    |               |   0.004 | 1.000    |
| adaface_ir101 | LFW-tight 32px (no alignment) | nlm_usm         | 500 | verification |   0.91  |         | 0.968 | 0.100 | 0.391    |               |  -0.024 | 0.324    |
| adaface_ir101 | LFW-tight 32px (no alignment) | realesrgan      | 500 | verification |   0.824 |         | 0.906 | 0.176 | 0.247    |               |  -0.11  | 3.49e-08 |
| adaface_ir101 | LFW-tight 32px (no alignment) | realesrnet      | 500 | verification |   0.906 |         | 0.966 | 0.100 | 0.378    |               |  -0.028 | 0.324    |
| adaface_ir101 | LFW-tight 32px (no alignment) | resshift        | 500 | verification |   0.82  |         | 0.925 | 0.156 | 0.274    |               |  -0.114 | 9.41e-09 |
| adaface_ir101 | LFW-tight 32px (no alignment) | resshift_s15    | 500 | verification |   0.844 |         | 0.923 | 0.148 | 0.249    |               |  -0.09  | 2.42e-06 |
| adaface_ir101 | LFW-tight 32px (no alignment) | resshift_seed1  | 500 | verification |   0.858 |         | 0.926 | 0.152 | 0.272    |               |  -0.076 | 3.29e-05 |
| adaface_ir101 | LFW-tight 32px (no alignment) | swinir          | 500 | verification |   0.87  |         | 0.942 | 0.128 | 0.288    |               |  -0.064 | 0.000541 |
| adaface_ir101 | LFW-tight 32px (no alignment) | swinir_l        | 500 | verification |   0.846 |         | 0.937 | 0.152 | 0.247    |               |  -0.088 | 3.47e-06 |
| adaface_ir101 | LFW-tight 32px (no alignment) | swinir_psnr     | 500 | verification |   0.908 |         | 0.965 | 0.092 | 0.384    |               |  -0.026 | 0.324    |
| adaface_ir101 | LFW (blind alignment)         | bicubic         | 500 | verification |   0.936 |         | 0.973 | 0.072 | 0.486    | 0.991         |   0     |          |
| adaface_ir101 | LFW (blind alignment)         | bicubic_usm     | 500 | verification |   0.922 |         | 0.958 | 0.092 | 0.470    | 0.977         |  -0.014 | 0.378    |
| adaface_ir101 | LFW (blind alignment)         | codeformer_w05  | 500 | verification |   0.858 |         | 0.912 | 0.160 | 0.324    | 1.000         |  -0.078 | 2.09e-05 |
| adaface_ir101 | LFW (blind alignment)         | codeformer_w09  | 500 | verification |   0.84  |         | 0.908 | 0.168 | 0.322    | 1.000         |  -0.096 | 4.87e-07 |
| adaface_ir101 | LFW (blind alignment)         | gfpgan          | 500 | verification |   0.838 |         | 0.909 | 0.148 | 0.330    | 1.000         |  -0.098 | 7.68e-08 |
| adaface_ir101 | LFW (blind alignment)         | hr              | 500 | verification |   0.968 |         | 0.985 | 0.044 | 1.000    | 1.000         |   0.032 |          |
| adaface_ir101 | LFW (blind alignment)         | lanczos         | 500 | verification |   0.932 |         | 0.971 | 0.076 | 0.478    | 0.987         |  -0.004 | 0.727    |
| adaface_ir101 | LFW (blind alignment)         | mambair         | 500 | verification |   0.84  |         | 0.916 | 0.144 | 0.278    | 1.000         |  -0.096 | 1.21e-07 |
| adaface_ir101 | LFW (blind alignment)         | mambair_classic | 500 | verification |   0.816 |         | 0.901 | 0.176 | 0.389    | 0.892         |  -0.12  | 9.58e-12 |
| adaface_ir101 | LFW (blind alignment)         | nlm_usm         | 500 | verification |   0.872 |         | 0.938 | 0.124 | 0.402    | 0.983         |  -0.064 | 3.93e-05 |
| adaface_ir101 | LFW (blind alignment)         | realesrgan      | 500 | verification |   0.854 |         | 0.904 | 0.172 | 0.276    | 0.998         |  -0.082 | 6.92e-06 |
| adaface_ir101 | LFW (blind alignment)         | realesrnet      | 500 | verification |   0.908 |         | 0.944 | 0.104 | 0.407    | 0.999         |  -0.028 | 0.101    |
| adaface_ir101 | LFW (blind alignment)         | resshift        | 500 | verification |   0.876 |         | 0.939 | 0.120 | 0.297    | 1.000         |  -0.06  | 0.00044  |
| adaface_ir101 | LFW (blind alignment)         | resshift_s15    | 500 | verification |   0.836 |         | 0.906 | 0.156 | 0.258    | 1.000         |  -0.1   | 3.15e-07 |
| adaface_ir101 | LFW (blind alignment)         | resshift_seed1  | 500 | verification |   0.874 |         | 0.937 | 0.132 | 0.298    | 1.000         |  -0.062 | 0.000608 |
| adaface_ir101 | LFW (blind alignment)         | resshift_seed2  | 500 | verification |   0.858 |         | 0.916 | 0.160 | 0.298    | 1.000         |  -0.078 | 2.98e-06 |
| adaface_ir101 | LFW (blind alignment)         | swinir          | 500 | verification |   0.864 |         | 0.922 | 0.156 | 0.326    | 0.993         |  -0.072 | 1.12e-05 |
| adaface_ir101 | LFW (blind alignment)         | swinir_l        | 500 | verification |   0.854 |         | 0.909 | 0.168 | 0.263    | 1.000         |  -0.082 | 2.01e-06 |
| adaface_ir101 | LFW (blind alignment)         | swinir_psnr     | 500 | verification |   0.878 |         | 0.941 | 0.116 | 0.412    | 0.999         |  -0.058 | 0.00044  |

## Threshold calibration on LFW (R5-8)
| model         | protocol                      | method          |   thr_clean |   FNMR_clean |   FMR_clean |   EER |   thr_eer |   thr_eer_sd |   FNMR_cal_eer |   FMR_cal_eer |   thr_fmr1 |   FNMR_cal_fmr1 |   FMR_cal_fmr1 |
|:--------------|:------------------------------|:----------------|------------:|-------------:|------------:|------:|----------:|-------------:|---------------:|--------------:|-----------:|----------------:|---------------:|
| arcface_r50   | LFW (clean landmarks)         | bicubic         |       0.356 |        0.536 |       0     | 0.052 |     0.129 |     0.002    |          0.048 |         0.048 |      0.15  |           0.064 |          0.012 |
| arcface_r50   | LFW (clean landmarks)         | bicubic_usm     |       0.356 |        0.576 |       0     | 0.048 |     0.139 |     0.003    |          0.048 |         0.044 |      0.166 |           0.084 |          0.012 |
| arcface_r50   | LFW (clean landmarks)         | codeformer_w05  |       0.356 |        0.88  |       0     | 0.136 |     0.119 |     0.001    |          0.14  |         0.14  |      0.219 |           0.464 |          0.012 |
| arcface_r50   | LFW (clean landmarks)         | codeformer_w09  |       0.356 |        0.908 |       0     | 0.132 |     0.119 |     0.00051  |          0.132 |         0.132 |      0.199 |           0.388 |          0.016 |
| arcface_r50   | LFW (clean landmarks)         | gfpgan          |       0.356 |        0.896 |       0     | 0.124 |     0.112 |     0.002    |          0.128 |         0.124 |      0.178 |           0.32  |          0.016 |
| arcface_r50   | LFW (clean landmarks)         | hr              |       0.356 |        0.004 |       0     | 0.004 |     0.222 |     0.045    |          0.004 |         0.004 |      0.157 |           0.004 |          0.02  |
| arcface_r50   | LFW (clean landmarks)         | lanczos         |       0.356 |        0.544 |       0     | 0.052 |     0.132 |     0.002    |          0.052 |         0.052 |      0.16  |           0.08  |          0.012 |
| arcface_r50   | LFW (clean landmarks)         | mambair         |       0.356 |        0.384 |       0.012 | 0.112 |     0.261 |     0.003    |          0.112 |         0.104 |      0.355 |           0.376 |          0.012 |
| arcface_r50   | LFW (clean landmarks)         | mambair_classic |       0.356 |        0.652 |       0     | 0.088 |     0.138 |     0.003    |          0.1   |         0.088 |      0.2   |           0.216 |          0.012 |
| arcface_r50   | LFW (clean landmarks)         | nlm_usm         |       0.356 |        0.684 |       0     | 0.064 |     0.131 |     0.003    |          0.064 |         0.06  |      0.189 |           0.188 |          0.012 |
| arcface_r50   | LFW (clean landmarks)         | realesrgan      |       0.356 |        0.368 |       0.016 | 0.144 |     0.248 |     0.002    |          0.144 |         0.148 |      0.368 |           0.416 |          0.012 |
| arcface_r50   | LFW (clean landmarks)         | realesrnet      |       0.356 |        0.664 |       0     | 0.068 |     0.135 |     0.003    |          0.072 |         0.072 |      0.202 |           0.18  |          0.012 |
| arcface_r50   | LFW (clean landmarks)         | resshift        |       0.356 |        0.792 |       0     | 0.12  |     0.159 |     0.002    |          0.124 |         0.12  |      0.257 |           0.412 |          0.016 |
| arcface_r50   | LFW (clean landmarks)         | resshift_s15    |       0.356 |        0.924 |       0     | 0.16  |     0.138 |     0.000847 |          0.164 |         0.16  |      0.256 |           0.624 |          0.016 |
| arcface_r50   | LFW (clean landmarks)         | resshift_seed1  |       0.356 |        0.804 |       0     | 0.116 |     0.167 |     0.001    |          0.116 |         0.112 |      0.271 |           0.48  |          0.012 |
| arcface_r50   | LFW (clean landmarks)         | resshift_seed2  |       0.356 |        0.784 |       0     | 0.128 |     0.152 |     0.002    |          0.124 |         0.132 |      0.249 |           0.42  |          0.012 |
| arcface_r50   | LFW (clean landmarks)         | swinir          |       0.356 |        0.584 |       0.008 | 0.12  |     0.177 |     0.003    |          0.124 |         0.12  |      0.331 |           0.516 |          0.012 |
| arcface_r50   | LFW (clean landmarks)         | swinir_l        |       0.356 |        0.408 |       0.024 | 0.124 |     0.251 |     0.004    |          0.132 |         0.124 |      0.375 |           0.472 |          0.012 |
| arcface_r50   | LFW (clean landmarks)         | swinir_psnr     |       0.356 |        0.676 |       0     | 0.064 |     0.143 |     0.006    |          0.072 |         0.064 |      0.199 |           0.184 |          0.012 |
| arcface_r50   | LFW-tight 32px (no alignment) | bicubic         |       0.304 |        0.436 |       0     | 0.06  |     0.133 |     0.004    |          0.06  |         0.06  |      0.193 |           0.168 |          0.012 |
| arcface_r50   | LFW-tight 32px (no alignment) | bicubic_usm     |       0.304 |        0.464 |       0     | 0.068 |     0.138 |     0.002    |          0.068 |         0.068 |      0.203 |           0.188 |          0.012 |
| arcface_r50   | LFW-tight 32px (no alignment) | codeformer_w05  |       0.304 |        0.812 |       0.012 | 0.272 |     0.161 |     0.002    |          0.276 |         0.276 |      0.314 |           0.844 |          0.012 |
| arcface_r50   | LFW-tight 32px (no alignment) | codeformer_w09  |       0.304 |        0.72  |       0.012 | 0.244 |     0.183 |     0.001    |          0.244 |         0.24  |      0.305 |           0.724 |          0.012 |
| arcface_r50   | LFW-tight 32px (no alignment) | gfpgan          |       0.304 |        0.832 |       0.004 | 0.252 |     0.126 |     0.002    |          0.256 |         0.248 |      0.278 |           0.764 |          0.012 |
| arcface_r50   | LFW-tight 32px (no alignment) | hr              |       0.304 |        0.004 |       0     | 0.004 |     0.265 |     0.025    |          0.004 |         0.004 |      0.148 |           0.004 |          0.02  |
| arcface_r50   | LFW-tight 32px (no alignment) | lanczos         |       0.304 |        0.444 |       0     | 0.056 |     0.133 |     0.002    |          0.056 |         0.048 |      0.187 |           0.156 |          0.012 |
| arcface_r50   | LFW-tight 32px (no alignment) | mambair         |       0.304 |        0.34  |       0.06  | 0.168 |     0.252 |     0.002    |          0.176 |         0.16  |      0.338 |           0.444 |          0.016 |
| arcface_r50   | LFW-tight 32px (no alignment) | mambair_classic |       0.304 |        0.528 |       0     | 0.1   |     0.135 |     0.005    |          0.1   |         0.1   |      0.229 |           0.316 |          0.016 |
| arcface_r50   | LFW-tight 32px (no alignment) | nlm_usm         |       0.304 |        0.544 |       0     | 0.096 |     0.132 |     0.004    |          0.096 |         0.1   |      0.204 |           0.252 |          0.012 |
| arcface_r50   | LFW-tight 32px (no alignment) | realesrgan      |       0.304 |        0.296 |       0.056 | 0.188 |     0.254 |     0.003    |          0.192 |         0.184 |      0.36  |           0.42  |          0.012 |
| arcface_r50   | LFW-tight 32px (no alignment) | realesrnet      |       0.304 |        0.548 |       0     | 0.1   |     0.141 |     0.002    |          0.1   |         0.104 |      0.232 |           0.28  |          0.012 |
| arcface_r50   | LFW-tight 32px (no alignment) | resshift        |       0.304 |        0.684 |       0.004 | 0.164 |     0.156 |     0.001    |          0.16  |         0.156 |      0.267 |           0.548 |          0.012 |
| arcface_r50   | LFW-tight 32px (no alignment) | resshift_s15    |       0.304 |        0.792 |       0     | 0.18  |     0.145 |     0.002    |          0.184 |         0.18  |      0.25  |           0.584 |          0.016 |
| arcface_r50   | LFW-tight 32px (no alignment) | resshift_seed1  |       0.304 |        0.728 |       0     | 0.16  |     0.153 |     0.001    |          0.164 |         0.156 |      0.24  |           0.472 |          0.012 |
| arcface_r50   | LFW-tight 32px (no alignment) | swinir          |       0.304 |        0.556 |       0.004 | 0.14  |     0.186 |     0.005    |          0.14  |         0.14  |      0.284 |           0.432 |          0.012 |
| arcface_r50   | LFW-tight 32px (no alignment) | swinir_l        |       0.304 |        0.268 |       0.024 | 0.148 |     0.243 |     0.001    |          0.148 |         0.144 |      0.317 |           0.308 |          0.012 |
| arcface_r50   | LFW-tight 32px (no alignment) | swinir_psnr     |       0.304 |        0.564 |       0     | 0.084 |     0.14  |     0.004    |          0.084 |         0.084 |      0.214 |           0.24  |          0.016 |
| arcface_r50   | LFW (blind alignment)         | bicubic         |       0.365 |        0.584 |       0     | 0.072 |     0.116 |     0.003    |          0.076 |         0.068 |      0.163 |           0.104 |          0.016 |
| arcface_r50   | LFW (blind alignment)         | bicubic_usm     |       0.365 |        0.668 |       0     | 0.104 |     0.121 |     0.002    |          0.104 |         0.1   |      0.19  |           0.212 |          0.016 |
| arcface_r50   | LFW (blind alignment)         | codeformer_w05  |       0.365 |        0.908 |       0     | 0.148 |     0.119 |     0.002    |          0.144 |         0.152 |      0.212 |           0.428 |          0.012 |
| arcface_r50   | LFW (blind alignment)         | codeformer_w09  |       0.365 |        0.936 |       0     | 0.152 |     0.117 |     0.002    |          0.148 |         0.152 |      0.203 |           0.424 |          0.016 |
| arcface_r50   | LFW (blind alignment)         | gfpgan          |       0.365 |        0.896 |       0     | 0.144 |     0.104 |     0.002    |          0.148 |         0.14  |      0.192 |           0.376 |          0.012 |
| arcface_r50   | LFW (blind alignment)         | hr              |       0.365 |        0.052 |       0     | 0.044 |     0.11  |     0.007    |          0.044 |         0.044 |      0.153 |           0.052 |          0.02  |
| arcface_r50   | LFW (blind alignment)         | lanczos         |       0.365 |        0.608 |       0     | 0.08  |     0.117 |     0.003    |          0.08  |         0.084 |      0.167 |           0.136 |          0.016 |
| arcface_r50   | LFW (blind alignment)         | mambair         |       0.365 |        0.44  |       0.012 | 0.14  |     0.248 |     0.007    |          0.136 |         0.14  |      0.369 |           0.464 |          0.012 |
| arcface_r50   | LFW (blind alignment)         | mambair_classic |       0.365 |        0.768 |       0.004 | 0.164 |     0.103 |     0.004    |          0.164 |         0.168 |      0.264 |           0.54  |          0.012 |
| arcface_r50   | LFW (blind alignment)         | nlm_usm         |       0.365 |        0.78  |       0     | 0.1   |     0.12  |     0.003    |          0.112 |         0.104 |      0.211 |           0.336 |          0.012 |
| arcface_r50   | LFW (blind alignment)         | realesrgan      |       0.365 |        0.456 |       0.008 | 0.18  |     0.236 |     0.002    |          0.176 |         0.172 |      0.358 |           0.428 |          0.016 |
| arcface_r50   | LFW (blind alignment)         | realesrnet      |       0.365 |        0.72  |       0     | 0.1   |     0.13  |     0.001    |          0.104 |         0.1   |      0.201 |           0.224 |          0.012 |
| arcface_r50   | LFW (blind alignment)         | resshift        |       0.365 |        0.836 |       0     | 0.156 |     0.15  |     0.002    |          0.156 |         0.156 |      0.253 |           0.42  |          0.016 |
| arcface_r50   | LFW (blind alignment)         | resshift_s15    |       0.365 |        0.948 |       0     | 0.188 |     0.129 |     0.001    |          0.188 |         0.184 |      0.25  |           0.64  |          0.012 |
| arcface_r50   | LFW (blind alignment)         | resshift_seed1  |       0.365 |        0.832 |       0     | 0.148 |     0.158 |     0.002    |          0.156 |         0.144 |      0.266 |           0.464 |          0.012 |
| arcface_r50   | LFW (blind alignment)         | resshift_seed2  |       0.365 |        0.836 |       0     | 0.16  |     0.148 |     0.002    |          0.16  |         0.168 |      0.259 |           0.512 |          0.012 |
| arcface_r50   | LFW (blind alignment)         | swinir          |       0.365 |        0.636 |       0.004 | 0.152 |     0.169 |     0.002    |          0.152 |         0.152 |      0.3   |           0.428 |          0.016 |
| arcface_r50   | LFW (blind alignment)         | swinir_l        |       0.365 |        0.468 |       0.02  | 0.156 |     0.246 |     0.003    |          0.16  |         0.156 |      0.385 |           0.52  |          0.012 |
| arcface_r50   | LFW (blind alignment)         | swinir_psnr     |       0.365 |        0.712 |       0     | 0.104 |     0.119 |     0.003    |          0.104 |         0.108 |      0.209 |           0.26  |          0.012 |
| adaface_ir101 | LFW (clean landmarks)         | bicubic         |       0.356 |        0.524 |       0     | 0.036 |     0.124 |     0.004    |          0.04  |         0.04  |      0.164 |           0.092 |          0.012 |
| adaface_ir101 | LFW (clean landmarks)         | bicubic_usm     |       0.356 |        0.54  |       0     | 0.04  |     0.119 |     0.004    |          0.036 |         0.044 |      0.169 |           0.108 |          0.012 |
| adaface_ir101 | LFW (clean landmarks)         | codeformer_w05  |       0.356 |        0.868 |       0     | 0.148 |     0.112 |     0.004    |          0.156 |         0.152 |      0.201 |           0.388 |          0.012 |
| adaface_ir101 | LFW (clean landmarks)         | codeformer_w09  |       0.356 |        0.916 |       0     | 0.148 |     0.114 |     0.000792 |          0.148 |         0.14  |      0.192 |           0.42  |          0.012 |
| adaface_ir101 | LFW (clean landmarks)         | gfpgan          |       0.356 |        0.884 |       0     | 0.132 |     0.109 |     0.002    |          0.136 |         0.132 |      0.207 |           0.4   |          0.012 |
| adaface_ir101 | LFW (clean landmarks)         | hr              |       0.356 |        0.004 |       0     | 0.004 |     0.263 |     0.034    |          0.004 |         0.004 |      0.147 |           0.004 |          0.02  |
| adaface_ir101 | LFW (clean landmarks)         | lanczos         |       0.356 |        0.528 |       0     | 0.04  |     0.124 |     0.005    |          0.036 |         0.048 |      0.174 |           0.108 |          0.012 |
| adaface_ir101 | LFW (clean landmarks)         | mambair         |       0.356 |        0.324 |       0.016 | 0.108 |     0.278 |     0.002    |          0.112 |         0.104 |      0.39  |           0.408 |          0.012 |
| adaface_ir101 | LFW (clean landmarks)         | mambair_classic |       0.356 |        0.64  |       0     | 0.064 |     0.12  |     0.001    |          0.076 |         0.068 |      0.168 |           0.136 |          0.012 |
| adaface_ir101 | LFW (clean landmarks)         | nlm_usm         |       0.356 |        0.704 |       0     | 0.08  |     0.109 |     0.003    |          0.084 |         0.072 |      0.165 |           0.192 |          0.016 |
| adaface_ir101 | LFW (clean landmarks)         | realesrgan      |       0.356 |        0.404 |       0.008 | 0.14  |     0.24  |     0.004    |          0.148 |         0.14  |      0.347 |           0.372 |          0.012 |
| adaface_ir101 | LFW (clean landmarks)         | realesrnet      |       0.356 |        0.692 |       0     | 0.072 |     0.132 |     0.000465 |          0.072 |         0.068 |      0.19  |           0.16  |          0.016 |
| adaface_ir101 | LFW (clean landmarks)         | resshift        |       0.356 |        0.748 |       0     | 0.108 |     0.175 |     0.002    |          0.112 |         0.108 |      0.269 |           0.428 |          0.012 |
| adaface_ir101 | LFW (clean landmarks)         | resshift_s15    |       0.356 |        0.9   |       0     | 0.132 |     0.162 |     0.002    |          0.128 |         0.14  |      0.256 |           0.504 |          0.012 |
| adaface_ir101 | LFW (clean landmarks)         | resshift_seed1  |       0.356 |        0.74  |       0     | 0.104 |     0.175 |     0.003    |          0.112 |         0.108 |      0.232 |           0.252 |          0.012 |
| adaface_ir101 | LFW (clean landmarks)         | resshift_seed2  |       0.356 |        0.772 |       0     | 0.12  |     0.163 |     0.002    |          0.124 |         0.12  |      0.243 |           0.34  |          0.016 |
| adaface_ir101 | LFW (clean landmarks)         | swinir          |       0.356 |        0.628 |       0     | 0.108 |     0.161 |     0.002    |          0.104 |         0.104 |      0.287 |           0.388 |          0.012 |
| adaface_ir101 | LFW (clean landmarks)         | swinir_l        |       0.356 |        0.316 |       0.028 | 0.132 |     0.276 |     0.004    |          0.14  |         0.132 |      0.389 |           0.392 |          0.016 |
| adaface_ir101 | LFW (clean landmarks)         | swinir_psnr     |       0.356 |        0.672 |       0     | 0.088 |     0.138 |     0.004    |          0.092 |         0.088 |      0.194 |           0.184 |          0.012 |
| adaface_ir101 | LFW-tight 32px (no alignment) | bicubic         |       0.352 |        0.528 |       0     | 0.052 |     0.13  |     0.004    |          0.056 |         0.052 |      0.177 |           0.1   |          0.012 |
| adaface_ir101 | LFW-tight 32px (no alignment) | bicubic_usm     |       0.352 |        0.536 |       0     | 0.048 |     0.129 |     0.004    |          0.06  |         0.048 |      0.162 |           0.1   |          0.012 |
| adaface_ir101 | LFW-tight 32px (no alignment) | codeformer_w05  |       0.352 |        0.908 |       0     | 0.284 |     0.17  |     0.002    |          0.288 |         0.284 |      0.297 |           0.78  |          0.012 |
| adaface_ir101 | LFW-tight 32px (no alignment) | codeformer_w09  |       0.352 |        0.86  |       0.004 | 0.256 |     0.19  |     0.001    |          0.256 |         0.256 |      0.295 |           0.676 |          0.012 |
| adaface_ir101 | LFW-tight 32px (no alignment) | gfpgan          |       0.352 |        0.948 |       0     | 0.264 |     0.123 |     0.002    |          0.264 |         0.264 |      0.241 |           0.664 |          0.012 |
| adaface_ir101 | LFW-tight 32px (no alignment) | hr              |       0.352 |        0.004 |       0     | 0.004 |     0.281 |     0.034    |          0.004 |         0.004 |      0.152 |           0.004 |          0.02  |
| adaface_ir101 | LFW-tight 32px (no alignment) | lanczos         |       0.352 |        0.528 |       0     | 0.056 |     0.124 |     0.002    |          0.064 |         0.06  |      0.179 |           0.112 |          0.012 |
| adaface_ir101 | LFW-tight 32px (no alignment) | mambair         |       0.352 |        0.428 |       0.024 | 0.164 |     0.264 |     0.003    |          0.164 |         0.16  |      0.376 |           0.472 |          0.016 |
| adaface_ir101 | LFW-tight 32px (no alignment) | mambair_classic |       0.352 |        0.632 |       0     | 0.064 |     0.122 |     0.003    |          0.068 |         0.064 |      0.168 |           0.164 |          0.016 |
| adaface_ir101 | LFW-tight 32px (no alignment) | nlm_usm         |       0.352 |        0.728 |       0     | 0.1   |     0.107 |     0.002    |          0.104 |         0.092 |      0.179 |           0.24  |          0.012 |
| adaface_ir101 | LFW-tight 32px (no alignment) | realesrgan      |       0.352 |        0.456 |       0.004 | 0.176 |     0.252 |     0.004    |          0.176 |         0.176 |      0.348 |           0.44  |          0.012 |
| adaface_ir101 | LFW-tight 32px (no alignment) | realesrnet      |       0.352 |        0.696 |       0     | 0.1   |     0.148 |     0.002    |          0.1   |         0.096 |      0.196 |           0.232 |          0.012 |
| adaface_ir101 | LFW-tight 32px (no alignment) | resshift        |       0.352 |        0.82  |       0.004 | 0.156 |     0.166 |     0.002    |          0.152 |         0.156 |      0.265 |           0.484 |          0.012 |
| adaface_ir101 | LFW-tight 32px (no alignment) | resshift_s15    |       0.352 |        0.888 |       0     | 0.148 |     0.154 |     0.003    |          0.152 |         0.164 |      0.222 |           0.392 |          0.012 |
| adaface_ir101 | LFW-tight 32px (no alignment) | resshift_seed1  |       0.352 |        0.796 |       0     | 0.152 |     0.166 |     0.002    |          0.148 |         0.16  |      0.25  |           0.468 |          0.012 |
| adaface_ir101 | LFW-tight 32px (no alignment) | swinir          |       0.352 |        0.704 |       0     | 0.128 |     0.166 |     0.003    |          0.128 |         0.132 |      0.26  |           0.364 |          0.02  |
| adaface_ir101 | LFW-tight 32px (no alignment) | swinir_l        |       0.352 |        0.368 |       0.004 | 0.152 |     0.262 |     0.003    |          0.152 |         0.156 |      0.334 |           0.324 |          0.012 |
| adaface_ir101 | LFW-tight 32px (no alignment) | swinir_psnr     |       0.352 |        0.716 |       0     | 0.092 |     0.131 |     0.002    |          0.092 |         0.096 |      0.197 |           0.22  |          0.012 |
| adaface_ir101 | LFW (blind alignment)         | bicubic         |       0.389 |        0.64  |       0     | 0.072 |     0.106 |     0.004    |          0.076 |         0.072 |      0.156 |           0.112 |          0.012 |
| adaface_ir101 | LFW (blind alignment)         | bicubic_usm     |       0.389 |        0.68  |       0     | 0.092 |     0.101 |     0.003    |          0.092 |         0.092 |      0.179 |           0.188 |          0.012 |
| adaface_ir101 | LFW (blind alignment)         | codeformer_w05  |       0.389 |        0.924 |       0     | 0.16  |     0.106 |     0.002    |          0.16  |         0.16  |      0.209 |           0.424 |          0.012 |
| adaface_ir101 | LFW (blind alignment)         | codeformer_w09  |       0.389 |        0.956 |       0     | 0.168 |     0.106 |     0.003    |          0.172 |         0.168 |      0.192 |           0.444 |          0.012 |
| adaface_ir101 | LFW (blind alignment)         | gfpgan          |       0.389 |        0.928 |       0     | 0.148 |     0.104 |     0.002    |          0.152 |         0.156 |      0.212 |           0.432 |          0.012 |
| adaface_ir101 | LFW (blind alignment)         | hr              |       0.389 |        0.052 |       0     | 0.044 |     0.101 |     0.001    |          0.044 |         0.04  |      0.155 |           0.052 |          0.02  |
| adaface_ir101 | LFW (blind alignment)         | lanczos         |       0.389 |        0.664 |       0     | 0.076 |     0.101 |     0.001    |          0.084 |         0.072 |      0.158 |           0.132 |          0.012 |
| adaface_ir101 | LFW (blind alignment)         | mambair         |       0.389 |        0.448 |       0     | 0.144 |     0.269 |     0.003    |          0.148 |         0.144 |      0.379 |           0.428 |          0.012 |
| adaface_ir101 | LFW (blind alignment)         | mambair_classic |       0.389 |        0.772 |       0.004 | 0.176 |     0.092 |     0.003    |          0.172 |         0.176 |      0.265 |           0.508 |          0.012 |
| adaface_ir101 | LFW (blind alignment)         | nlm_usm         |       0.389 |        0.832 |       0.004 | 0.124 |     0.092 |     0.002    |          0.124 |         0.124 |      0.19  |           0.304 |          0.016 |
| adaface_ir101 | LFW (blind alignment)         | realesrgan      |       0.389 |        0.536 |       0     | 0.172 |     0.232 |     0.002    |          0.176 |         0.176 |      0.353 |           0.432 |          0.012 |
| adaface_ir101 | LFW (blind alignment)         | realesrnet      |       0.389 |        0.804 |       0     | 0.104 |     0.12  |     0.003    |          0.104 |         0.1   |      0.196 |           0.24  |          0.012 |
| adaface_ir101 | LFW (blind alignment)         | resshift        |       0.389 |        0.84  |       0     | 0.12  |     0.167 |     0.002    |          0.12  |         0.12  |      0.263 |           0.416 |          0.012 |
| adaface_ir101 | LFW (blind alignment)         | resshift_s15    |       0.389 |        0.936 |       0     | 0.156 |     0.152 |     0.002    |          0.156 |         0.16  |      0.255 |           0.544 |          0.012 |
| adaface_ir101 | LFW (blind alignment)         | resshift_seed1  |       0.389 |        0.836 |       0     | 0.132 |     0.164 |     0.002    |          0.132 |         0.136 |      0.239 |           0.308 |          0.012 |
| adaface_ir101 | LFW (blind alignment)         | resshift_seed2  |       0.389 |        0.872 |       0     | 0.16  |     0.153 |     0.003    |          0.156 |         0.16  |      0.25  |           0.416 |          0.016 |
| adaface_ir101 | LFW (blind alignment)         | swinir          |       0.389 |        0.752 |       0     | 0.156 |     0.15  |     0.003    |          0.156 |         0.148 |      0.294 |           0.444 |          0.012 |
| adaface_ir101 | LFW (blind alignment)         | swinir_l        |       0.389 |        0.432 |       0.016 | 0.168 |     0.264 |     0.002    |          0.168 |         0.164 |      0.393 |           0.456 |          0.016 |
| adaface_ir101 | LFW (blind alignment)         | swinir_psnr     |       0.389 |        0.784 |       0     | 0.116 |     0.113 |     0.002    |          0.116 |         0.116 |      0.2   |           0.252 |          0.012 |

## Fake detectors on LFW (R4-1, R5-5)
| detector   | method          |   n |   flag_05 |   thr_1pct |   flag_cal |   auc_vs_clean | p         | p_holm    |
|:-----------|:----------------|----:|----------:|-----------:|-----------:|---------------:|:----------|:----------|
| hf_aiimage | bicubic         | 963 |     0.842 |   0.979    |      0.01  |          0.469 |           |           |
| hf_aiimage | bicubic_usm     | 963 |     0.867 |   0.979    |      0.008 |          0.481 | 0.625     | 1.000     |
| hf_aiimage | codeformer_w05  | 963 |     0.8   |   0.979    |      0.006 |          0.449 | 0.388     | 1.000     |
| hf_aiimage | codeformer_w09  | 963 |     0.817 |   0.979    |      0.01  |          0.471 | 1.000     | 1.000     |
| hf_aiimage | gfpgan          | 963 |     0.801 |   0.979    |      0.008 |          0.451 | 0.804     | 1.000     |
| hf_aiimage | hr              | 963 |     0.868 |   0.979    |      0.01  |          0.5   |           |           |
| hf_aiimage | lanczos         | 963 |     0.835 |   0.979    |      0.011 |          0.463 | 1.000     | 1.000     |
| hf_aiimage | mambair         | 963 |     0.712 |   0.979    |      0.024 |          0.436 | 0.019     | 0.307     |
| hf_aiimage | mambair_classic | 963 |     0.542 |   0.979    |      0.005 |          0.265 | 0.227     | 1.000     |
| hf_aiimage | nlm_usm         | 963 |     0.711 |   0.979    |      0.004 |          0.345 | 0.109     | 1.000     |
| hf_aiimage | realesrgan      | 963 |     0.617 |   0.979    |      0.008 |          0.354 | 0.804     | 1.000     |
| hf_aiimage | realesrnet      | 963 |     0.74  |   0.979    |      0.003 |          0.388 | 0.065     | 0.851     |
| hf_aiimage | resshift        | 963 |     0.593 |   0.979    |      0.005 |          0.296 | 0.227     | 1.000     |
| hf_aiimage | resshift_s15    | 963 |     0.503 |   0.979    |      0.004 |          0.267 | 0.180     | 1.000     |
| hf_aiimage | resshift_seed1  | 963 |     0.591 |   0.979    |      0.002 |          0.295 | 0.039     | 0.579     |
| hf_aiimage | resshift_seed2  | 963 |     0.566 |   0.979    |      0.002 |          0.297 | 0.039     | 0.579     |
| hf_aiimage | swinir          | 963 |     0.72  |   0.979    |      0.033 |          0.47  | 0.000313  | 0.005     |
| hf_aiimage | swinir_l        | 963 |     0.572 |   0.979    |      0.008 |          0.307 | 0.815     | 1.000     |
| hf_aiimage | swinir_psnr     | 963 |     0.68  |   0.979    |      0.005 |          0.353 | 0.227     | 1.000     |
| hf_sdxl    | bicubic         | 963 |     0     |   0.417    |      0     |          0.41  |           |           |
| hf_sdxl    | bicubic_usm     | 963 |     0     |   0.417    |      0     |          0.414 | 1.000     | 1.000     |
| hf_sdxl    | codeformer_w05  | 963 |     0.002 |   0.417    |      0.002 |          0.303 | 0.500     | 1.000     |
| hf_sdxl    | codeformer_w09  | 963 |     0.001 |   0.417    |      0.002 |          0.253 | 0.500     | 1.000     |
| hf_sdxl    | gfpgan          | 963 |     0.005 |   0.417    |      0.006 |          0.422 | 0.031     | 0.188     |
| hf_sdxl    | hr              | 963 |     0.008 |   0.417    |      0.01  |          0.5   |           |           |
| hf_sdxl    | lanczos         | 963 |     0     |   0.417    |      0     |          0.41  | 1.000     | 1.000     |
| hf_sdxl    | mambair         | 963 |     0.033 |   0.417    |      0.038 |          0.443 | 1.46e-11  | 1.89e-10  |
| hf_sdxl    | mambair_classic | 963 |     0     |   0.417    |      0     |          0.339 | 1.000     | 1.000     |
| hf_sdxl    | nlm_usm         | 963 |     0.009 |   0.417    |      0.01  |          0.488 | 0.002     | 0.016     |
| hf_sdxl    | realesrgan      | 963 |     0.007 |   0.417    |      0.007 |          0.3   | 0.016     | 0.109     |
| hf_sdxl    | realesrnet      | 963 |     0.948 |   0.417    |      0.952 |          0.996 | 1.81e-276 | 3.07e-275 |
| hf_sdxl    | resshift        | 963 |     0.011 |   0.417    |      0.013 |          0.436 | 0.000244  | 0.003     |
| hf_sdxl    | resshift_s15    | 963 |     0.193 |   0.417    |      0.207 |          0.621 | 2.49e-60  | 3.73e-59  |
| hf_sdxl    | resshift_seed1  | 963 |     0.017 |   0.417    |      0.021 |          0.441 | 1.91e-06  | 2.29e-05  |
| hf_sdxl    | resshift_seed2  | 963 |     0.012 |   0.417    |      0.013 |          0.442 | 0.000244  | 0.003     |
| hf_sdxl    | swinir          | 963 |     0.012 |   0.417    |      0.013 |          0.241 | 0.000244  | 0.003     |
| hf_sdxl    | swinir_l        | 963 |     0.099 |   0.417    |      0.109 |          0.62  | 4.93e-32  | 6.9e-31   |
| hf_sdxl    | swinir_psnr     | 963 |     0.911 |   0.417    |      0.92  |          0.994 | 3.88e-267 | 6.2e-266  |
| npr        | bicubic         | 963 |     1     |   2.64e-11 |      1     |          1     |           |           |
| npr        | bicubic_usm     | 963 |     0.003 |   2.64e-11 |      0.44  |          0.981 | 1.11e-162 | 1.89e-161 |
| npr        | codeformer_w05  | 963 |     1     |   2.64e-11 |      1     |          1     | 1.000     | 1.000     |
| npr        | codeformer_w09  | 963 |     1     |   2.64e-11 |      1     |          1     | 1.000     | 1.000     |
| npr        | gfpgan          | 963 |     0.999 |   2.64e-11 |      1     |          1     | 1.000     | 1.000     |
| npr        | hr              | 963 |     0     |   2.64e-11 |      0.01  |          0.5   |           |           |
| npr        | lanczos         | 963 |     1     |   2.64e-11 |      1     |          1     | 1.000     | 1.000     |
| npr        | mambair         | 963 |     0.998 |   2.64e-11 |      1     |          1     | 1.000     | 1.000     |
| npr        | mambair_classic | 963 |     1     |   2.64e-11 |      1     |          1     | 1.000     | 1.000     |
| npr        | nlm_usm         | 963 |     0.056 |   2.64e-11 |      0.707 |          0.983 | 2.57e-85  | 4.12e-84  |
| npr        | realesrgan      | 963 |     0.732 |   2.64e-11 |      1     |          1     | 1.000     | 1.000     |
| npr        | realesrnet      | 963 |     1     |   2.64e-11 |      1     |          1     | 1.000     | 1.000     |
| npr        | resshift        | 963 |     0.699 |   2.64e-11 |      1     |          1     | 1.000     | 1.000     |
| npr        | resshift_s15    | 963 |     0.909 |   2.64e-11 |      1     |          1     | 1.000     | 1.000     |
| npr        | resshift_seed1  | 963 |     0.707 |   2.64e-11 |      1     |          1     | 1.000     | 1.000     |
| npr        | resshift_seed2  | 963 |     0.693 |   2.64e-11 |      1     |          1     | 1.000     | 1.000     |
| npr        | swinir          | 963 |     0.372 |   2.64e-11 |      0.978 |          0.998 | 9.54e-07  | 1.43e-05  |
| npr        | swinir_l        | 963 |     0.501 |   2.64e-11 |      0.995 |          0.999 | 0.062     | 0.875     |
| npr        | swinir_psnr     | 963 |     1     |   2.64e-11 |      1     |          1     | 1.000     | 1.000     |
| univfd     | bicubic         | 963 |     0.156 |   0.219    |      0.316 |          0.879 |           |           |
| univfd     | bicubic_usm     | 963 |     0.241 |   0.219    |      0.4   |          0.909 | 1.13e-12  | 2.27e-12  |
| univfd     | codeformer_w05  | 963 |     0.897 |   0.219    |      0.956 |          0.998 | 5.7e-184  | 3.99e-183 |
| univfd     | codeformer_w09  | 963 |     0.939 |   0.219    |      0.979 |          0.999 | 8.77e-193 | 7.89e-192 |
| univfd     | gfpgan          | 963 |     0.864 |   0.219    |      0.953 |          0.998 | 4.54e-183 | 2.72e-182 |
| univfd     | hr              | 963 |     0.001 |   0.219    |      0.01  |          0.5   |           |           |
| univfd     | lanczos         | 963 |     0.129 |   0.219    |      0.26  |          0.859 | 1.81e-10  | 1.81e-10  |
| univfd     | mambair         | 963 |     0.98  |   0.219    |      0.996 |          1     | 1.34e-197 | 1.87e-196 |
| univfd     | mambair_classic | 963 |     0.579 |   0.219    |      0.769 |          0.984 | 4.67e-119 | 1.4e-118  |
| univfd     | nlm_usm         | 963 |     0.682 |   0.219    |      0.831 |          0.987 | 2.61e-141 | 1.05e-140 |
| univfd     | realesrgan      | 963 |     0.995 |   0.219    |      1     |          1     | 8.36e-199 | 1.42e-197 |
| univfd     | realesrnet      | 963 |     0.907 |   0.219    |      0.961 |          0.998 | 3.59e-185 | 2.87e-184 |
| univfd     | resshift        | 963 |     0.977 |   0.219    |      0.996 |          1     | 1.34e-197 | 1.87e-196 |
| univfd     | resshift_s15    | 963 |     0.985 |   0.219    |      0.994 |          1     | 5.35e-197 | 6.42e-196 |
| univfd     | resshift_seed1  | 963 |     0.988 |   0.219    |      0.997 |          1     | 6.69e-198 | 1e-196    |
| univfd     | resshift_seed2  | 963 |     0.974 |   0.219    |      0.99  |          1     | 8.56e-196 | 9.42e-195 |
| univfd     | swinir          | 963 |     0.974 |   0.219    |      0.993 |          0.999 | 1.75e-194 | 1.75e-193 |
| univfd     | swinir_l        | 963 |     0.996 |   0.219    |      0.998 |          1     | 3.34e-198 | 5.35e-197 |
| univfd     | swinir_psnr     | 963 |     0.871 |   0.219    |      0.933 |          0.995 | 6.57e-172 | 3.29e-171 |

## Plate reading (R5-3)
| reader        | subset     | method          |   n |   char_acc |   exact |   complete |   delta | p        | p_holm   |
|:--------------|:-----------|:----------------|----:|-----------:|--------:|-----------:|--------:|:---------|:---------|
| easyocr       | plate_real | bicubic         | 500 |      0.252 |   0.01  |      0.162 |   0     |          |          |
| easyocr       | plate_real | mambair         | 500 |      0.547 |   0.126 |      0.842 |   0.295 | 8.94e-52 | 9.83e-51 |
| easyocr       | plate_real | mambair_classic | 500 |      0.143 |   0.002 |      0.142 |  -0.108 | 1.05e-27 | 4.18e-27 |
| easyocr       | plate_real | realesrgan      | 500 |      0.44  |   0.06  |      0.542 |   0.189 | 8.3e-35  | 5.81e-34 |
| easyocr       | plate_real | realesrnet      | 500 |      0.491 |   0.08  |      0.59  |   0.239 | 6.77e-49 | 6.09e-48 |
| easyocr       | plate_real | resshift        | 500 |      0.414 |   0.042 |      0.488 |   0.162 | 2.42e-33 | 1.45e-32 |
| easyocr       | plate_real | resshift_s15    | 500 |      0.33  |   0.028 |      0.388 |   0.079 | 1.18e-10 | 1.18e-10 |
| easyocr       | plate_real | resshift_seed1  | 500 |      0.416 |   0.05  |      0.51  |   0.164 | 4.56e-32 | 2.28e-31 |
| easyocr       | plate_real | resshift_seed2  | 500 |      0.384 |   0.044 |      0.53  |   0.132 | 3.91e-24 | 7.82e-24 |
| easyocr       | plate_real | swinir          | 500 |      0.392 |   0.042 |      0.466 |   0.14  | 6.69e-26 | 2.01e-25 |
| easyocr       | plate_real | swinir_l        | 500 |      0.447 |   0.068 |      0.586 |   0.195 | 7.29e-39 | 5.83e-38 |
| easyocr       | plate_real | swinir_psnr     | 500 |      0.506 |   0.074 |      0.604 |   0.255 | 2.25e-50 | 2.25e-49 |
| easyocr       | plate_syn  | bicubic         | 500 |      0.617 |   0.162 |      0.744 |   0     |          |          |
| easyocr       | plate_syn  | hr              | 500 |      0.74  |   0.298 |      0.966 |   0.122 |          |          |
| easyocr       | plate_syn  | mambair         | 500 |      0.672 |   0.24  |      0.938 |   0.054 | 7.86e-05 | 0.000628 |
| easyocr       | plate_syn  | mambair_classic | 500 |      0.445 |   0.072 |      0.576 |  -0.172 | 2.54e-37 | 2.8e-36  |
| easyocr       | plate_syn  | realesrgan      | 500 |      0.65  |   0.186 |      0.864 |   0.032 | 0.015    | 0.061    |
| easyocr       | plate_syn  | realesrnet      | 500 |      0.686 |   0.228 |      0.892 |   0.069 | 4.78e-08 | 4.78e-07 |
| easyocr       | plate_syn  | resshift        | 500 |      0.664 |   0.226 |      0.918 |   0.047 | 0.00015  | 0.001    |
| easyocr       | plate_syn  | resshift_s15    | 500 |      0.638 |   0.2   |      0.884 |   0.021 | 0.043    | 0.129    |
| easyocr       | plate_syn  | resshift_seed1  | 500 |      0.659 |   0.224 |      0.906 |   0.042 | 0.000528 | 0.003    |
| easyocr       | plate_syn  | resshift_seed2  | 500 |      0.669 |   0.222 |      0.908 |   0.052 | 7.1e-06  | 6.39e-05 |
| easyocr       | plate_syn  | swinir          | 500 |      0.58  |   0.152 |      0.754 |  -0.037 | 0.005    | 0.027    |
| easyocr       | plate_syn  | swinir_l        | 500 |      0.613 |   0.182 |      0.88  |  -0.005 | 0.944    | 0.944    |
| easyocr       | plate_syn  | swinir_psnr     | 500 |      0.643 |   0.204 |      0.826 |   0.025 | 0.068    | 0.135    |
| paddle_server | plate_real | bicubic         | 500 |      0.801 |   0.454 |      0.828 |   0     |          |          |
| paddle_server | plate_real | mambair         | 500 |      0.779 |   0.446 |      0.816 |  -0.022 | 0.004    | 0.009    |
| paddle_server | plate_real | mambair_classic | 500 |      0.771 |   0.428 |      0.8   |  -0.03  | 1.17e-05 | 4.7e-05  |
| paddle_server | plate_real | realesrgan      | 500 |      0.709 |   0.362 |      0.69  |  -0.091 | 3.91e-18 | 3.52e-17 |
| paddle_server | plate_real | realesrnet      | 500 |      0.769 |   0.426 |      0.764 |  -0.031 | 0.000583 | 0.002    |
| paddle_server | plate_real | resshift        | 500 |      0.757 |   0.402 |      0.814 |  -0.043 | 5.35e-07 | 3.21e-06 |
| paddle_server | plate_real | resshift_s15    | 500 |      0.709 |   0.36  |      0.746 |  -0.092 | 4e-19    | 4e-18    |
| paddle_server | plate_real | resshift_seed1  | 500 |      0.759 |   0.428 |      0.806 |  -0.042 | 4.79e-06 | 2.4e-05  |
| paddle_server | plate_real | resshift_seed2  | 500 |      0.749 |   0.388 |      0.794 |  -0.051 | 2.55e-07 | 1.79e-06 |
| paddle_server | plate_real | swinir          | 500 |      0.692 |   0.344 |      0.686 |  -0.109 | 6.45e-21 | 7.1e-20  |
| paddle_server | plate_real | swinir_l        | 500 |      0.709 |   0.356 |      0.668 |  -0.091 | 1.31e-17 | 1.05e-16 |
| paddle_server | plate_real | swinir_psnr     | 500 |      0.789 |   0.474 |      0.784 |  -0.012 | 0.126    | 0.126    |
| paddle_server | plate_syn  | bicubic         | 500 |      0.889 |   0.692 |      0.894 |   0     |          |          |
| paddle_server | plate_syn  | hr              | 500 |      0.98  |   0.934 |      0.984 |   0.091 |          |          |
| paddle_server | plate_syn  | mambair         | 500 |      0.91  |   0.734 |      0.922 |   0.021 | 0.004    | 0.029    |
| paddle_server | plate_syn  | mambair_classic | 500 |      0.834 |   0.62  |      0.854 |  -0.055 | 4.62e-15 | 5.08e-14 |
| paddle_server | plate_syn  | realesrgan      | 500 |      0.873 |   0.646 |      0.9   |  -0.016 | 0.010    | 0.061    |
| paddle_server | plate_syn  | realesrnet      | 500 |      0.913 |   0.744 |      0.922 |   0.024 | 0.000406 | 0.004    |
| paddle_server | plate_syn  | resshift        | 500 |      0.898 |   0.712 |      0.926 |   0.009 | 0.135    | 0.453    |
| paddle_server | plate_syn  | resshift_s15    | 500 |      0.882 |   0.674 |      0.902 |  -0.007 | 0.228    | 0.456    |
| paddle_server | plate_syn  | resshift_seed1  | 500 |      0.9   |   0.702 |      0.924 |   0.011 | 0.113    | 0.453    |
| paddle_server | plate_syn  | resshift_seed2  | 500 |      0.892 |   0.704 |      0.92  |   0.003 | 0.703    | 0.703    |
| paddle_server | plate_syn  | swinir          | 500 |      0.852 |   0.656 |      0.846 |  -0.037 | 2.94e-07 | 2.94e-06 |
| paddle_server | plate_syn  | swinir_l        | 500 |      0.871 |   0.65  |      0.882 |  -0.018 | 0.001    | 0.009    |
| paddle_server | plate_syn  | swinir_psnr     | 500 |      0.904 |   0.732 |      0.908 |   0.015 | 0.026    | 0.131    |

## ResShift seeds (R5-3)
| task                                  | metric                                        |   mean | sd    | range   |
|:--------------------------------------|:----------------------------------------------|-------:|:------|:--------|
| adaface_ir101 | LFW (blind alignment) | verification                                  |  0.869 | 0.010 | 0.018   |
| adaface_ir101 | LFW (clean landmarks) | verification                                  |  0.877 | 0.025 | 0.046   |
| arcface_r50 | LFW (blind alignment)   | verification                                  |  0.845 | 0.009 | 0.018   |
| arcface_r50 | LFW (clean landmarks)   | verification                                  |  0.876 | 0.006 | 0.012   |
| arcface_r50 | LFW                     | per-image SD of identity similarity           |  0.044 |       |         |
| adaface_ir101 | LFW                   | per-image SD of identity similarity           |  0.043 |       |         |
| easyocr | plate_real                  | char. accuracy                                |  0.405 | 0.018 | 0.032   |
| easyocr | plate_syn                   | char. accuracy                                |  0.664 | 0.005 | 0.010   |
| paddle_server | plate_real            | char. accuracy                                |  0.755 | 0.005 | 0.009   |
| paddle_server | plate_syn             | char. accuracy                                |  0.897 | 0.004 | 0.009   |
| easyocr | plate_real                  | share of plates read differently across seeds |  0.886 |       |         |
| easyocr | plate_syn                   | share of plates read differently across seeds |  0.79  |       |         |
| paddle_server | plate_real            | share of plates read differently across seeds |  0.664 |       |         |
| paddle_server | plate_syn             | share of plates read differently across seeds |  0.346 |       |         |

