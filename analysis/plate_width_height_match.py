"""Plates matched on input width AND height (R4 round 2, point 7).
Run from the root of the beyond-psnr repository. 8-px bins on both dimensions; 200 random matchings (seeds 0-199)."""
import numpy as np, pandas as pd
q = pd.read_csv('results/main/quality.csv'); o = pd.read_csv('results/main/ocr_compare.csv')
size = lambda s: q[(q.subset == s) & (q.method == 'bicubic') & (q.metric == 'musiq')].set_index('id')[['w', 'h']] / 4
R, S = size('plate_real'), size('plate_syn')
key = lambda d: d.floordiv(8).astype(int).astype(str).agg('_'.join, axis=1); kr, ks = key(R), key(S)
piv = {(e, s): o[(o.engine == e) & (o.subset == s)].pivot(index='id', columns='method', values='char_acc') for e in ('easyocr', 'paddle_rec') for s in ('plate_real', 'plate_syn')}
rows, med = [], []
for seed in range(200):
    g = np.random.default_rng(seed); A, B = [], []
    for k in sorted(set(kr) & set(ks)):
        a, b = kr.index[kr == k], ks.index[ks == k]; n = min(len(a), len(b)); A += list(g.choice(a, n, False)); B += list(g.choice(b, n, False))
    med.append(R.loc[A].median().tolist() + S.loc[B].median().tolist())
    for (e, s), t in piv.items():
        t = t.loc[A if s == 'plate_real' else B]
        for m in ('realesrgan', 'swinir', 'resshift', 'mambair'): rows.append(dict(seed=seed, reader=e, subset=s, method=m, n=len(t), bicubic=100 * t.bicubic.mean(), gain=100 * (t[m] - t.bicubic).mean()))
D = pd.DataFrame(rows); T = D.groupby(['reader', 'subset', 'method']).agg(n=('n', 'first'), bicubic=('bicubic', 'mean'), gain_mean=('gain', 'mean'), gain_min=('gain', 'min'), gain_max=('gain', 'max')).round(1)
print('median w,h native / w,h synthetic (mean over matchings):', np.mean(med, 0).round(1)); print(T.to_string()); T.to_csv('results/revision_nb10/plate_width_height_match.csv')
