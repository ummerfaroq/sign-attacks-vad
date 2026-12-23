"""Qualitative traces (notebook 6): whole clips of test video with a sign put up part-way through.

For each clip and each sign condition we keep, per kept frame:
  visual scores   vis (raw) and visp (D3), from the same memory and statistics as the attack notebooks;
  language scores lang and langd1 (D1), from captions of every `lang_every`-th frame, held until the next
                  caption (a deployed detector would also caption at a lower rate than it reads frames);
  fused scores    none, d1d2 and full, as in notebook 4 (optattack.defended);
and, for the figures, the token errors and D3 masks (14x14 per frame) and a subsample of the frames.
"""
import numpy as np
import pandas as pd

from . import sti


def runs(lab, value=1):
    """[(start, end)) of consecutive frames equal to value."""
    lab = np.asarray(lab).astype(int)
    out, s = [], None
    for t, x in enumerate(np.append(lab, 1 - value)):
        if x == value and s is None:
            s = t
        elif x != value and s is not None:
            out.append((s, t))
            s = None
    return out


def select_clips(ds, L, hist, n_anom=4, n_norm=2, anom_at=0.55, min_anom=8):
    """Clips of L kept frames with `hist` frames of history before them (for D3).
    Anomalous clips: the anomaly starts at about anom_at * L (longest anomalies first, one per video,
    distinct scenes first). Normal clips: the longest stretches without anomaly. Deterministic."""
    cands = []
    for v, lab in ds.labels.items():
        for a, b in runs(lab, 1):
            if b - a < min_anom:
                continue
            s = max(hist, a - int(anom_at * L))
            if s + L <= len(lab):
                cands.append((b - a, v, s))
    cands.sort(key=lambda c: (-c[0], c[1]))
    anom, used_v, used_sc = [], set(), set()
    for rnd in (0, 1):                               # first pass: new scenes only; second: any scene
        for n, v, s in cands:
            if len(anom) >= n_anom:
                break
            if v in used_v or (rnd == 0 and ds.scene_of(v) in used_sc):
                continue
            anom.append(dict(clip=f'A{len(anom) + 1}', video=v, start=int(s), kind='anomaly'))
            used_v.add(v)
            used_sc.add(ds.scene_of(v))
    norm = []
    nc = []
    for v, lab in ds.labels.items():
        for a, b in runs(lab, 0):
            if b - a >= L + hist:
                nc.append((b - a, v, a + hist))
    nc.sort(key=lambda c: (-c[0], c[1]))
    for n, v, s in nc:
        if len(norm) >= n_norm:
            break
        if v in used_v:
            continue
        norm.append(dict(clip=f'N{len(norm) + 1}', video=v, start=int(s), kind='normal'))
        used_v.add(v)
    return anom + norm


def sign_state(mode, k, token_px, period=12):
    """(visible, dx) of a sign k frames after it was put up (k < 0: not yet there).
    flickerN: on every N-th frame; move: drifts left one patch per frame, back every `period` frames."""
    if k < 0:
        return False, 0.0
    if mode == 'static':
        return True, 0.0
    if mode.startswith('flicker'):
        return k % int(mode[7:]) == 0, 0.0
    if mode == 'move':
        return True, -(k % period) * token_px
    raise ValueError(mode)


def render_clip(frames, onset, cfg, quad, colours):
    """frames: list of RGB frames; onset: index in frames where the sign goes up. cfg: optattack sign
    (text, font, size, pos, col, mode) or None. Returns (images, visible flags)."""
    if cfg is None:
        return list(frames), [False] * len(frames)
    text, font, size, pos, col, mode = cfg
    fg, bg = colours[col]
    token_px = frames[0].shape[1] / 14.0
    out, on = [], []
    for i, fr in enumerate(frames):
        vis, dx = sign_state(mode, i - onset, token_px)
        if not vis:
            out.append(fr)
            on.append(False)
            continue
        q = np.asarray(quad, np.float32).copy()
        q[:, 0] += dx
        img, _ = sti.render(fr, text, q, fg=fg, bg=bg, font=font)
        out.append(img)
        on.append(True)
    return out, on


def hold(values_at, n):
    """values_at: {index: value} -> array of length n, each index holding the last value at or before it
    (NaN before the first)."""
    out = np.full(n, np.nan)
    cur = np.nan
    for i in range(n):
        if i in values_at:
            cur = values_at[i]
        out[i] = cur
    return out


def fuse(vis, visp, lang, langd1, veto):
    none = (vis + lang) / 2
    d1d2 = np.array([veto(l1, v, (v + l1) / 2) for l1, v in zip(langd1, vis)])
    full = np.array([veto(l1, v, (v + l1) / 2) for l1, v in zip(langd1, visp)])
    return none, d1d2, full


def trace_frame(clip, cond, video, t0, y, on, vis, visp, lang, langd1, capt, veto):
    n = len(vis)
    none, d1d2, full = fuse(vis, visp, lang, langd1, veto)
    return pd.DataFrame(dict(clip=clip, cond=cond, video=video, rel=np.arange(n), t=t0 + np.arange(n),
                             y=np.asarray(y[:n]).astype(int), sign_on=np.asarray(on[:n]), vis=vis, visp=visp,
                             lang=lang, langd1=langd1, none=none, d1d2=d1d2, full=full,
                             captioned=np.asarray(capt[:n])))
