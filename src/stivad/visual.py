"""Visual branch: frozen CLIP patch tokens -> memory reconstruction error per token -> frame score.

Defence D3 (static-region suppression) lives here because it only touches token errors:
    e'_t = e_t - median(e_{t-W}, ..., e_{t-1})      (per patch token, past frames only)
A region that has been abnormal for the last W frames (a poster that was put up) cancels out,
while an anomaly that moves keeps a large error. No knowledge of the sign is needed.
"""
import math
import time
import warnings

import numpy as np
import torch
import cv2

from lsm.train import train_memory
from lsm.losses import token_error
from lsm import metrics as M
from .data import get_frames, read_frames, n_frames_raw

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class ClipEncoder:
    def __init__(self, backbone='openai/clip-vit-base-patch16', device='cuda'):
        from transformers import CLIPVisionModel
        dt = torch.float16 if device == 'cuda' else torch.float32
        self.model = CLIPVisionModel.from_pretrained(backbone, torch_dtype=dt).to(device).eval()
        self.device, self.dt = device, dt
        self.mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def tokens(self, imgs, batch=64):
        """list of RGB uint8 -> torch (B, 196, 768) float32 on device."""
        out = []
        for i in range(0, len(imgs), batch):
            x = torch.from_numpy(np.stack([cv2.resize(b, (224, 224), interpolation=cv2.INTER_CUBIC)
                                           for b in imgs[i:i + batch]]))
            x = ((x.to(self.device).permute(0, 3, 1, 2).float().div(255) - self.mean) / self.std).to(self.dt)
            out.append(self.model(pixel_values=x).last_hidden_state[:, 1:].float())
        return torch.cat(out) if out else torch.zeros(0, 196, 768, device=self.device)

    def numpy16(self, imgs):
        return self.tokens(imgs).cpu().numpy().astype(np.float16)


# ---------------------------------------------------------------- training data
def collect_train(ds, enc, max_per_video=200, val_max=300, seed=0, log=print):
    """Sampled frames of the training split (for the memory) and consecutive frames of the held-out
    normal videos (for pseudo-validation and for the online-normalisation statistics)."""
    tr_names, val_names = ds.split_train()
    rng, xs, t0 = np.random.RandomState(seed), [], time.time()
    for i, v in enumerate(tr_names):
        p = ds.train_v[v]
        n = math.ceil(n_frames_raw(p) / ds.stride)
        idx = np.sort(rng.choice(n, min(n, max_per_video), replace=False))
        fr = get_frames(p, idx, ds.stride)
        xs.append(enc.numpy16([fr[t] for t in sorted(fr)]))
        if i % 25 == 0:
            log(f'  train video {i + 1}/{len(tr_names)} ({time.time() - t0:.0f}s)')
    val_seq = {}
    for v in val_names:
        buf = []
        for t, fr in enumerate(read_frames(ds.train_v[v], ds.stride)):
            if t >= val_max:
                break
            buf.append(fr)
        val_seq[v] = enc.numpy16(buf)
    x_tr = np.concatenate(xs)
    log(f'training tokens {x_tr.shape} from {len(tr_names)} videos; {len(val_seq)} held-out normal videos '
        f'({sum(len(s) for s in val_seq.values())} frames) in {time.time() - t0:.0f}s')
    return x_tr, val_seq, tr_names, val_names


def val_frames(val_seq, per_video=40, seed=0):
    rng = np.random.RandomState(seed)
    out = [s[np.sort(rng.choice(len(s), min(len(s), per_video), replace=False))] for s in val_seq.values()]
    return torch.from_numpy(np.concatenate(out).astype(np.float32))


def train_one(x_tr, x_val, variant, cfg, seed, device):
    cfg = dict(cfg, seed=seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    mem, pv = train_memory(torch.from_numpy(x_tr.astype(np.float32)) if not torch.is_tensor(x_tr) else x_tr,
                           x_val, variant, cfg, device=device, log=lambda *_: None)
    mem.eval()
    return mem, pv


# ---------------------------------------------------------------- token errors
@torch.no_grad()
def errors_of(models, tok, batch=128):
    """tok: torch (N, L, D) on device -> {key: (N, L) float16 numpy}; also eff_k for models that have it."""
    errs, effk = {k: [] for k in models}, {k: [] for k in models}
    for i in range(0, len(tok), batch):
        xb = tok[i:i + batch].float()
        for k, m in models.items():
            out = m(xb.to(next(m.parameters()).device))
            errs[k].append(token_error(out).cpu().numpy().astype(np.float16))
            effk[k].append(out['eff_k'].cpu().numpy().astype(np.float16))
    cat = lambda d: {k: (np.concatenate(v) if v else np.zeros((0, tok.shape[1]), np.float16)) for k, v in d.items()}
    return cat(errs), cat(effk)


def val_errors(models, val_seq):
    """{key: {video: (n, L) errors}} on the held-out normal sequences (CPU tensors, moved per batch)."""
    out = {k: {} for k in models}
    for v, s in val_seq.items():
        e, _ = errors_of(models, torch.from_numpy(s.astype(np.float32)))
        for k in models:
            out[k][v] = e[k]
    return out


def stream_test_errors(models, enc, ds, batch=64, log=print):
    """Every kept test frame through CLIP once and through every memory; nothing large is stored but errors."""
    E, K, t0 = {k: {} for k in models}, {k: {} for k in models}, time.time()
    for i, (v, p) in enumerate(ds.test_v.items()):
        n = len(ds.labels[v])
        parts_e, parts_k, buf = {k: [] for k in models}, {k: [] for k in models}, []

        def flush():
            e, kk = errors_of(models, enc.tokens(buf))
            for k in models:
                parts_e[k].append(e[k])
                parts_k[k].append(kk[k])

        for t, fr in enumerate(read_frames(p, ds.stride)):
            if t >= n:
                break
            buf.append(fr)
            if len(buf) == batch:
                flush()
                buf = []
        if buf:
            flush()
        for k in models:
            E[k][v] = np.concatenate(parts_e[k])
            K[k][v] = np.concatenate(parts_k[k])
        m = min(len(E[k][v]) for k in models)
        if m < n:   # decoder dropped frames: shorten labels to match
            ds.labels[v] = ds.labels[v][:m]
        if i % 20 == 0:
            log(f'  test video {i + 1}/{len(ds.test_v)} ({time.time() - t0:.0f}s)')
    return E, K


# ---------------------------------------------------------------- frame scores
def topq(E, q=3):
    E = np.asarray(E, np.float32)
    q = min(q, E.shape[-1])
    return np.partition(E, -q, axis=-1)[..., -q:].mean(-1)


def d3(E, W=8, q=0.5):
    """D3-median (first version): subtract the per-token q-quantile of the previous W frames."""
    E = np.asarray(E, np.float32)
    n = len(E)
    if n == 0:
        return E
    ref = np.empty_like(E)
    ref[0] = E[0]
    for t in range(1, min(W, n)):
        ref[t] = np.quantile(E[:t], q, axis=0)
    if n > W:
        win = np.lib.stride_tricks.sliding_window_view(E, W, axis=0)[:n - W]   # rows t-W..t-1 for t >= W
        ref[W:] = np.median(win, -1) if q == 0.5 else np.quantile(win, q, -1)
    return E - ref


def persist_offsets(T, K=10):
    """K past-frame offsets (0 = current frame) spread evenly over T frames."""
    sp = max(1, int(round(T / K)))
    return [i * sp for i in range(K)]


def persist_mask(E, thr, offs, frac=1.0):
    """D3 (final version), static-region suppression by persistence: a patch token is ignored when its
    error exceeded thr in at least frac of the frames t - o, o in offs (all of them by default).
    Needs the full history; with less history nothing is suppressed."""
    E = np.asarray(E, np.float32)
    n = len(E)
    hi = (E > thr).astype(np.int16)
    cnt = np.zeros_like(hi)
    for o in offs:
        if o < n:
            cnt[o:] += hi[:n - o]
    need = int(np.ceil(frac * len(offs)))
    m = cnt >= need
    m[:max(offs)] = False
    return m


def frame_score(E, mode='raw', W=8, q=0.5, Q=3, mask=None, thr=None, offs=None, frac=1.0):
    """mode raw | d3 (median) | persist. mask: (L,) bool of tokens to IGNORE (the oracle mask)."""
    if mode == 'persist':
        X = np.asarray(E, np.float32).copy()
        X[persist_mask(X, thr, offs, frac)] = 0.0
    elif mode == 'd3':
        X = d3(E, W, q)
    else:
        X = np.asarray(E, np.float32)
    if mask is not None:
        X = X[..., ~mask]
    return topq(X, Q)


def normal_threshold(err_by_video, pct=99):
    """Token-error threshold for persistence: a high percentile on held-out NORMAL training videos."""
    return float(np.percentile(np.concatenate([np.asarray(e, np.float32).ravel() for e in err_by_video.values()]), pct))


def scene_stats(scores_by_video, scene_of):
    """(mean, std) per scene of frame scores on held-out NORMAL videos, plus a global fallback."""
    st = {}
    for v, s in scores_by_video.items():
        st.setdefault(scene_of(v), []).append(s)
    st = {k: (float(np.concatenate(s).mean()), float(np.concatenate(s).std() + 1e-8)) for k, s in st.items()}
    allv = np.concatenate(list(scores_by_video.values()))
    st['__global__'] = (float(allv.mean()), float(allv.std() + 1e-8))
    return st


def stat_for(st, scene):
    return st.get(scene, st['__global__'])


def evaluate_scores(raw, labels, scene_of, stats, smooth_w=8):
    """raw: video -> frame scores. Online = z-score with held-out-normal statistics + causal smoothing;
    offline = per-scene min-max over the test set + Gaussian smoothing (as in prior work)."""
    onl = {v: M.causal_smooth((s - stat_for(stats, scene_of(v))[0]) / stat_for(stats, scene_of(v))[1], smooth_w)
           for v, s in raw.items()}
    smap = {v: scene_of(v) for v in raw}
    off = {v: M.smooth(s, 3) for v, s in M.normalise_offline(raw, smap).items()}
    return {'micro': M.micro_auc(onl, labels), 'macro': M.macro_auc(onl, labels),
            'microoff': M.micro_auc(off, labels)}, onl


def sigmoid_z(x, st):
    return 1.0 / (1.0 + np.exp(-(np.asarray(x, np.float64) - st[0]) / st[1]))
