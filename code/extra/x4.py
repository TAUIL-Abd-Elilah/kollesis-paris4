"""X4 (pre-registered in NOTES, 6 Dec): cross-fibre discontinuity at the tag on the frozen X2 own surfaces. CPU only."""
import glob, os, sys, json, numpy as np
from scipy.stats import mannwhitneyu
SDIR = sys.argv[1] if len(sys.argv) > 1 else 'D:/Kollesis/x2/s'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'D:/Kollesis/x2/x4_scores.json'
EXC, W0, W1, MINR, TW, FAR = 6, 4, 30, 20, 26, 52


def dprof(S):
    a = S.astype(np.float32); I = a[3:6].mean(0); v = a[4] > 70
    H, W = I.shape; cr = H // 2; v[max(0, cr - EXC):cr + EXC + 1] = False
    Z = np.full_like(I, np.nan)
    for c in range(W):
        m = v[:, c]
        if m.sum() >= 3:
            x = I[m, c]; Z[m, c] = (x - x.mean()) / (x.std() + 1e-6)
    D = np.full(W, np.nan)
    for c in range(W1, W - W1):
        L = np.nanmean(Z[:, c - W1:c - W0 + 1], 1)
        R = np.nanmean(Z[:, c + W0:c + W1 + 1], 1)
        ok = np.isfinite(L) & np.isfinite(R)
        if ok.sum() >= MINR:
            D[c] = 1 - np.corrcoef(L[ok], R[ok])[0, 1]
    return D


def tagstat(D, ci):
    W = len(D); idx = np.arange(W)
    near = D[max(0, ci - TW):ci + TW + 1]
    if not np.isfinite(near).any(): return np.nan, np.nan
    t = np.nanmax(near); far = D[(np.abs(idx - ci) > FAR) & np.isfinite(D)]
    if len(far) < 20: return np.nan, t
    return float((far < t).mean()), float(t)


if __name__ == '__main__':
    import warnings; warnings.filterwarnings('ignore')
    out = {}
    for f in sorted(glob.glob(SDIR + '/*.npz')):
        d = np.load(f); D = dprof(d['S']); T, raw = tagstat(D, int(d['ci']) // 8)
        out[os.path.basename(f)[:-4]] = dict(scroll=str(d['scroll']), kind=str(d['kind']), T=T, raw=raw)
    json.dump(out, open(OUT, 'w'))
    R = list(out.values()); nan = sum(not np.isfinite(r['T']) for r in R)
    print('items', len(R), 'NaN T dropped', nan)

    def auc(a, b):
        a = np.array([x for x in a if np.isfinite(x)]); b = np.array([x for x in b if np.isfinite(x)])
        u = mannwhitneyu(a, b, alternative='greater'); return u.statistic / len(a) / len(b), u.pvalue, len(a), len(b)
    g = lambda k, s=None, key='T': [r[key] for r in R if r['kind'] == k and (s is None or r['scroll'] == s)]
    a, p, n1, n0 = auc(g('kol'), g('end'))
    per = {s: auc(g('kol', s), g('end', s))[0] for s in sorted({r['scroll'] for r in R})}
    ok = a >= .65 and p < .01 and all(v > .5 for v in per.values())
    print(f'PRIMARY kol vs end pooled AUC {a:.3f} p {p:.3g} n {n1}/{n0}; per scroll', {k: round(v, 3) for k, v in per.items()}, '->', 'PASS' if ok else 'FAIL')
    for s in sorted({r['scroll'] for r in R}):
        for x, y in (('kol', 'end'), ('kol', 'break'), ('break', 'end')):
            for key in ('T', 'raw'):
                a, p, n1, n0 = auc(g(x, s, key), g(y, s, key)); print(f'  {s} {x} vs {y} {key:3s} AUC {a:.3f} p {p:.3g} n {n1}/{n0}')
