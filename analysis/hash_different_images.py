"""Chance match rate of perceptual hashes: pairs of DIFFERENT bicubic images of one subset (last column of Table A4).
Run from the root of the repository: python analysis/hash_different_images.py"""
import numpy as np, pandas as pd
for s in ('face_real', 'face_syn', 'plate_real', 'plate_syn'):
    d = pd.read_csv(f'results/revision_nb10/phash/{s}__bicubic.csv', dtype=str)
    for h in ('phash', 'dhash'):
        B = np.array([[int(c) for c in bin(int(x, 16))[2:].zfill(64)] for x in d[h]], np.int16)
        D = B @ (1 - B).T + (1 - B) @ B.T; v = D[np.triu_indices(len(B), 1)]
        print(s, h, 'pairs', len(v), 'match <=10 bits: %.3f %%' % (100 * (v <= 10).mean()))
