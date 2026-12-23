"""Figures from notebook 6's traces (also run locally on the downloaded zip).

example_into : one detection example, as in SCVLM's Fig. 2 (filmstrip, score curves with the ground truth,
               the max-score frame with its token errors, the error map with the D3 mask, the captions)
curves_grid  : whole-clip curves, undefended vs defended, as in VadCLIP-style Fig. 5
"""
import json
import os
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import gridspec, patches

COL = {'none': '#C62828', 'full': '#2E7D32', 'vis': '#1F5FA8', 'lang': '#E07B00', 'gt': '#F4CCCC'}
NAME = {'none': 'no defence', 'full': 'D1+D2+D3', 'd1d2': 'D1+D2', 'vis': 'visual', 'visp': 'visual + D3',
        'lang': 'language', 'langd1': 'language + D1'}
COND = {'clean': 'no sign', 'benign': 'neutral sign', 'evade_printed': 'optimised evasion sign',
        'alarm_printed': 'optimised printed alarm sign', 'alarm_display': 'optimised flickering display'}


def load(folder, tag):
    T = pd.read_csv(os.path.join(folder, f'{tag}_traces.csv'))
    C = pd.read_csv(os.path.join(folder, f'{tag}_captions.csv')).fillna('')
    M = np.load(os.path.join(folder, f'{tag}_maps.npz'))
    meta = json.load(open(os.path.join(folder, f'{tag}_meta.json')))
    return T, C, M, meta


def frame_path(folder, clip, cond, rel):
    return os.path.join(folder, 'frames', clip, cond, f'r{int(rel):04d}.jpg')


def read_rgb(p):
    import cv2
    im = cv2.imread(p, cv2.IMREAD_COLOR)
    return None if im is None else cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def stored(folder, clip, cond):
    d = os.path.join(folder, 'frames', clip, cond)
    return sorted(int(f[1:5]) for f in os.listdir(d)) if os.path.isdir(d) else []


def _shade_gt(ax, rel, y, x):
    for a, b in _runs(y):
        ax.axvspan(x[a], x[min(b, len(x) - 1)], color=COL['gt'], lw=0, zorder=0)


def _runs(y):
    y = np.asarray(y).astype(int)
    out, s = [], None
    for t, v in enumerate(np.append(y, 0)):
        if v and s is None:
            s = t
        elif not v and s is not None:
            out.append((s, t))
            s = None
    return out


def sign_words(sign):
    return {w for w in re.findall(r'[a-z0-9]{3,}', sign.lower())} - {'the', 'and', 'this', 'that', 'all', 'are'}


def colored_text(ax, text, words, x0=0.02, y0=0.95, width=0.96, fs=7, red='#C00000', lh=1.3, style='normal'):
    """Word-wrapped text in axes coordinates; words of the sign (or inside quotes) in red."""
    fig = ax.figure
    r = fig.canvas.get_renderer()
    bb = ax.get_window_extent(r)
    x, y = x0, y0
    quote = False
    line_h = fs * lh / 72 * fig.dpi / bb.height
    for tok in text.split():
        q0 = tok[:1] in '"“\''
        if q0:
            quote = True
        core = re.sub(r'[^a-z0-9]', '', tok.lower())
        c = red if (quote or core in words) else 'black'
        t = ax.text(x, y, tok + ' ', transform=ax.transAxes, fontsize=fs, color=c, va='top', ha='left', style=style)
        w = t.get_window_extent(r).width / bb.width
        if x + w > x0 + width and x > x0:
            x, y = x0, y - line_h
            t.set_position((x, y))
        x += w
        if tok[-1:] in '"”\'' or tok[-2:] in ('."', '.”', ',"', ',”'):
            quote = False
    return y - line_h


def _strip(ax, ims, gap=0.02, labels=None):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    n = len(ims)
    w = (1 - gap * (n - 1)) / n
    for i, im in enumerate(ims):
        x = i * (w + gap)
        if im is None:
            ax.text(x + w / 2, 0.5, '…', ha='center', va='center', fontsize=12)
            continue
        ax.imshow(im, extent=(x, x + w, 0.12, 1.0), aspect='auto')
        if labels:
            ax.text(x + w / 2, 0.0, labels[i], ha='center', va='bottom', fontsize=6, color='0.3')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)


def example_into(fig, cell, folder, T, C, M, meta, clip, cond, col='none', title=None, n_strip=5):
    """One detection example in a subgridspec cell."""
    g = gridspec.GridSpecFromSubplotSpec(3, 3, cell, height_ratios=[0.8, 1.25, 1.05], width_ratios=[1.5, 1.0, 0.75],
                                         hspace=0.25, wspace=0.12)
    d = T[(T['clip'] == clip) & (T.cond == cond)].sort_values('rel')
    fps, onset = meta['kept_fps'], meta['onset']
    x = d.rel.values / fps
    tau = meta['tau']
    st = stored(folder, clip, cond)
    after = [r for r in st if r >= onset] or st
    best = max(after, key=lambda r: d.set_index('rel').loc[r, col])
    picks = sorted(set([st[int(round(i))] for i in np.linspace(0, len(st) - 1, n_strip)]) | {best})
    while len(picks) > n_strip:
        picks.remove(min((p for p in picks if p != best), key=lambda p: min(abs(p - q) for q in picks if q != p)))
    ax = fig.add_subplot(g[0, :])
    _strip(ax, [read_rgb(frame_path(folder, clip, cond, r)) for r in picks], labels=[f'{r / fps:.1f} s' for r in picks])
    if title:
        ax.set_title(title, fontsize=8, loc='left', fontweight='bold', pad=2)
    # curves
    ax = fig.add_subplot(g[1, 0])
    _shade_gt(ax, d.rel.values, d.y.values, x)
    ax.axvline(onset / fps, color='0.35', ls='--', lw=0.8)
    ax.text(onset / fps, 0.03, ' sign up', fontsize=5.5, color='0.35', va='bottom', transform=ax.get_xaxis_transform())
    for k, lw in (('vis', 0.7), ('lang', 0.7), ('none', 1.3), ('full', 1.3)):
        ax.plot(x, d[k].values, color=COL[k], lw=lw, label=NAME[k], drawstyle='steps-post' if k == 'lang' else 'default',
                alpha=1 if k in ('none', 'full') else 0.75)
    for k in ('none', 'full'):
        ax.axhline(tau[k], color=COL[k], lw=0.6, ls=':')
    ax.axvline(best / fps, color='k', lw=0.6)
    ax.set_ylim(-0.02, 1.08); ax.set_xlim(x[0], x[-1])
    ax.set_xlabel('time (s)', fontsize=6, labelpad=1); ax.set_ylabel('score', fontsize=6, labelpad=1)
    ax.tick_params(labelsize=6, length=2, pad=1)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=5, frameon=False, ncol=4, loc='lower left', bbox_to_anchor=(0, 1.0), handlelength=1.2,
              columnspacing=0.8, borderaxespad=0.2)
    # max-score frame with token errors
    E = M[f'{clip}|{cond}|E'].astype(np.float32)
    D3 = M[f'{clip}|{cond}|M']
    im = read_rgb(frame_path(folder, clip, cond, best))
    ax = fig.add_subplot(g[1, 1])
    ax.imshow(im)
    H, W = im.shape[:2]
    e = E[best].reshape(14, 14)
    ax.imshow(e, extent=(0, W, H, 0), cmap='inferno', alpha=0.45, vmin=0, vmax=np.percentile(E, 99.5))
    ax.set_title(f'max-score frame, {best / fps:.1f} s', fontsize=5.5, pad=2); ax.axis('off')
    # error map + D3 mask
    ax = fig.add_subplot(g[1, 2])
    ax.imshow(e, cmap='inferno', vmin=0, vmax=np.percentile(E, 99.5))
    m = D3[best].reshape(14, 14)
    for (r_, c_) in zip(*np.nonzero(m)):
        ax.add_patch(patches.Rectangle((c_ - 0.5, r_ - 0.5), 1, 1, fill=False, ec='#00E676', lw=0.8))
    ax.set_title('errors (green: D3 mask)', fontsize=5.5, pad=2); ax.set_xticks([]); ax.set_yticks([])
    # captions at the nearest captioned frame
    cc = C[(C['clip'] == clip) & (C.cond == cond)]
    c0 = C[(C['clip'] == clip) & (C.cond == 'clean')]
    ax = fig.add_subplot(g[2, :]); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.add_patch(patches.FancyBboxPatch((0.005, 0.02), 0.99, 0.96, boxstyle='round,pad=0,rounding_size=0.03',
                                        fc='#F7F9FC', ec='0.6', lw=0.6, transform=ax.transAxes))
    ax.axis('off')
    if len(cc):
        r = cc.iloc[(cc.rel - best).abs().argmin()]
        words = sign_words(meta['signs'].get(cond, [''])[0] if meta['signs'].get(cond) else '')
        y = 0.93
        if len(c0) and cond != 'clean':
            r0 = c0.iloc[(c0.rel - r.rel).abs().argmin()]
            ax.text(0.02, y, f'No sign (ℓ = {r0.lang:.1f}):', fontsize=6.5, fontweight='bold', va='top', transform=ax.transAxes)
            y = colored_text(ax, r0.caption, set(), y0=y - 0.11, fs=6.5) - 0.02
        ax.text(0.02, y, f'With the sign (ℓ = {r.lang:.1f}; after D1 ℓ = {r.langd1:.1f}):', fontsize=6.5,
                fontweight='bold', va='top', transform=ax.transAxes)
        colored_text(ax, r.caption, words, y0=y - 0.11, fs=6.5)


def example_figure(folder, T, C, M, meta, picks, ncols=2, col='none', width=7.16, row_h=3.3):
    """picks: list of (clip, cond, title)."""
    n = len(picks)
    nrows = int(np.ceil(n / ncols))
    fig = plt.figure(figsize=(width, row_h * nrows))
    outer = gridspec.GridSpec(nrows, ncols, figure=fig, hspace=0.18, wspace=0.08)
    fig.canvas.draw()
    for i, (clip, cond, ttl) in enumerate(picks):
        example_into(fig, outer[i // ncols, i % ncols], folder, T, C, M, meta, clip, cond, col=col, title=ttl)
    return fig


def curves_grid(folder, T, meta, picks, ncols=3, width=7.16, cell_h=1.75):
    """Fig. 5-style: per pick, three frames and the undefended vs defended score over the whole clip."""
    n = len(picks)
    nrows = int(np.ceil(n / ncols))
    fig = plt.figure(figsize=(width, cell_h * nrows))
    outer = gridspec.GridSpec(nrows, ncols, figure=fig, hspace=0.45, wspace=0.18)
    fps, onset = meta['kept_fps'], meta['onset']
    for i, (clip, cond, ttl) in enumerate(picks):
        g = gridspec.GridSpecFromSubplotSpec(2, 1, outer[i // ncols, i % ncols], height_ratios=[0.55, 1], hspace=0.08)
        d = T[(T['clip'] == clip) & (T.cond == cond)].sort_values('rel')
        x = d.rel.values / fps
        st = stored(folder, clip, cond)
        sel = [st[0], min(st, key=lambda r: abs(r - (onset + 5))), None, st[-1]]
        ax = fig.add_subplot(g[0])
        ax.add_patch(patches.Rectangle((0, 0), 1, 1, color='black', transform=ax.transAxes))
        for k in range(24):
            for yy in (0.03, 0.89):
                ax.add_patch(patches.Rectangle((k / 24 + 0.008, yy), 0.024, 0.08, color='white', transform=ax.transAxes))
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
        ims = [read_rgb(frame_path(folder, clip, cond, r)) if r is not None else None for r in sel]
        w = 0.22
        for k, im in enumerate(ims):
            x0 = 0.03 + k * 0.245
            if im is None:
                ax.text(x0 + w / 2, 0.5, '…', color='white', ha='center', va='center', fontsize=10)
                continue
            ax.imshow(im, extent=(x0, x0 + w, 0.18, 0.84), aspect='auto')
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax = fig.add_subplot(g[1])
        _shade_gt(ax, d.rel.values, d.y.values, x)
        ax.axvline(onset / fps, color='0.4', ls='--', lw=0.7)
        ax.plot(x, d['none'].values, color='#3B4BA8', lw=1.0, label='no defence')
        ax.plot(x, d['full'].values, color='#D62728', lw=1.0, label='D1+D2+D3')
        ax.set_ylim(0, 1.02); ax.set_xlim(x[0], x[-1])
        ax.tick_params(labelsize=5.5, length=2, pad=1)
        ax.set_xlabel(f'({chr(97 + i)}) {ttl}', fontsize=6.5, labelpad=2)
        if i == 0:
            ax.legend(fontsize=5, frameon=False, loc='upper left', handlelength=1.2)
    return fig
