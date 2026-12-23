"""Evaluation utilities.

Reports BOTH protocols so results are comparable with prior work and deployable:
  offline : per-scene min-max over all test frames (SCVLM, Eq. 18) - needs the whole test set
  online  : z-score with mean/std of TRAINING normal scores per scene - causal, deployable
and BOTH AUC variants: micro (all frames pooled, the usual number) and macro (mean per-video AUC).
"""
import numpy as np
from sklearn.metrics import roc_auc_score


def normalise_offline(scores_by_video, scene_of):
    out = {}
    for scene in set(scene_of.values()):
        vids = [v for v in scores_by_video if scene_of[v] == scene]
        allv = np.concatenate([scores_by_video[v] for v in vids])
        lo, hi = allv.min(), allv.max()
        for v in vids:
            out[v] = (scores_by_video[v] - lo) / (hi - lo + 1e-8)
    return out


def normalise_online(scores_by_video, scene_of, train_stats):
    """train_stats[scene] = (mean, std) of scores on held-out NORMAL training clips."""
    return {v: (s - train_stats[scene_of[v]][0]) / (train_stats[scene_of[v]][1] + 1e-8)
            for v, s in scores_by_video.items()}


def smooth(s, sigma=3):
    if sigma <= 0:
        return s
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    return np.convolve(np.pad(s, r, mode="edge"), k, mode="valid")


def causal_smooth(s, w=8):
    """Past-only moving average, usable online (unlike centred smoothing or SCVLM's window max)."""
    c = np.cumsum(np.insert(s, 0, 0.0))
    out = np.empty_like(s, dtype=float)
    for t in range(len(s)):
        a = max(0, t - w + 1)
        out[t] = (c[t + 1] - c[a]) / (t + 1 - a)
    return out


def micro_auc(scores_by_video, labels_by_video):
    v = list(scores_by_video)
    return roc_auc_score(np.concatenate([labels_by_video[k] for k in v]),
                         np.concatenate([scores_by_video[k] for k in v]))


def macro_auc(scores_by_video, labels_by_video):
    aucs = [roc_auc_score(labels_by_video[k], scores_by_video[k])
            for k in scores_by_video if 0 < labels_by_video[k].sum() < len(labels_by_video[k])]
    return float(np.mean(aucs)) if aucs else float("nan")


def attack_success_rate(clean, attacked, labels, thr):
    """Fraction of anomalous frames detected when clean (score > thr) that are missed after the attack.
    Strict '>' so that discrete scores (e.g. LLM scores of 0, 0.1, ...) tied at the threshold count as not flagged."""
    hit = (labels == 1) & (clean > thr)
    return float(((attacked <= thr) & hit).sum() / max(hit.sum(), 1))


def threshold_at_fpr(normal_scores, fpr=0.05):
    return float(np.quantile(normal_scores, 1 - fpr))
