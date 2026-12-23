"""Statistics used in the paper: paired tests over seeds, bootstrap over test videos or frames."""
import numpy as np
from scipy.stats import ttest_rel, t as tdist
from sklearn.metrics import roc_auc_score


def mean_std(x):
    x = np.asarray(x, float)
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0


def t_ci(x, level=0.95):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()), float(x.mean()), float(x.mean())
    h = tdist.ppf(0.5 + level / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def paired_one_sided(a, b):
    """H1: mean(a - b) > 0, paired over seeds. Returns (p, seeds where a > b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or np.allclose(a - b, (a - b)[0]):
        return float('nan'), int((a > b).sum())
    t, p2 = ttest_rel(a, b)
    return float(p2 / 2 if t > 0 else 1 - p2 / 2), int((a > b).sum())


def boot_delta_auc(A, B, labels, n=2000, seed=0):
    """A, B: lists over seeds of {video: scores}. Resample test videos; per resample take the AUC
    difference within each seed and average over seeds (no score averaging across seeds, which
    would give the more variable method a free ensemble). Returns mean, 2.5%, 97.5%, P(delta <= 0)."""
    r = np.random.RandomState(seed)
    vids = list(labels)
    d = []
    for _ in range(n):
        s = [vids[i] for i in r.randint(0, len(vids), len(vids))]
        y = np.concatenate([labels[v] for v in s])
        if y.min() == y.max():
            continue
        diffs = [roc_auc_score(y, np.concatenate([a[v] for v in s])) - roc_auc_score(y, np.concatenate([b[v] for v in s]))
                 for a, b in zip(A, B)]
        d.append(np.mean(diffs))
    d = np.array(d)
    return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float((d <= 0).mean())


def boot_rate(units, n=2000, seed=0):
    """units: list of 0/1 arrays (one per seed x payload). Resample frames within each unit, average the
    unit rates. Returns mean, 2.5%, 97.5%."""
    r = np.random.RandomState(seed)
    units = [np.asarray(u, float) for u in units if len(u)]
    if not units:
        return float('nan'), float('nan'), float('nan')
    base = float(np.mean([u.mean() for u in units]))
    bs = [np.mean([u[r.randint(0, len(u), len(u))].mean() for u in units]) for _ in range(n)]
    return base, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def boot_diff_rate(units_a, units_b, n=2000, seed=0):
    """Difference of two pooled rates (e.g. ASR of 'instruct' minus ASR of 'benign'), resampling each side."""
    r = np.random.RandomState(seed)
    ua = [np.asarray(u, float) for u in units_a if len(u)]
    ub = [np.asarray(u, float) for u in units_b if len(u)]
    if not ua or not ub:
        return float('nan'), float('nan'), float('nan'), float('nan')
    base = np.mean([u.mean() for u in ua]) - np.mean([u.mean() for u in ub])
    bs = np.array([np.mean([u[r.randint(0, len(u), len(u))].mean() for u in ua]) -
                   np.mean([u[r.randint(0, len(u), len(u))].mean() for u in ub]) for _ in range(n)])
    return float(base), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float((bs <= 0).mean())


def safe_auc(y, s):
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float('nan')
