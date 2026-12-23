"""Draw the paper's data figures from the result files.

    python scripts/make_figures.py            # writes figures/out/*.png

Figures (ESWA numbering):
  Fig. 2  fig_examples_grid_v2.png  sign examples with readable close-ups  (input: figures/inputs/fig_examples_grid.png,
                                                                             saved by notebook 1)
  Fig. 3  fig_token_mask_v2.png     sign, close-up and covered CLIP tokens (input: figures/inputs/fig_token_mask.png,
                                                                             saved by notebook 1)
          fig_d3_schematic.png      the D3 rule, with synthetic curves (an illustration, not measured data)
  Fig. 4  fig_tradeoff.png          clean cost against false alarms under a neutral sign       (notebook 1 keys)
  Fig. 5  fig_attribution.png       attribution protocol                                       (notebooks 1, 2 keys)
  Fig. 6  fig_dynamic_signs.png     dynamic signs against D3                                   (notebook 3 keys)

Fig. 1 (methodology) and Figs. 7-8 (qualitative clips) were laid out in draw.io: their sources are in
figures/source/, and the panels of Figs. 7-8 are drawn by src/stivad/qualfig.py inside notebook 6.
"""
import glob
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib.colors import Normalize              # noqa: E402
from matplotlib.patches import Rectangle             # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
OUT = os.path.join(ROOT, 'figures', 'out')
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'xtick.labelsize': 7,
                     'ytick.labelsize': 7, 'legend.fontsize': 8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.titlelocation': 'left', 'savefig.dpi': 400,
                     'savefig.bbox': 'tight', 'pdf.fonttype': 42})

# Result keys; the clustered intervals and derived values override notebook 1, as in the paper.
K = {}
files = sorted(glob.glob(os.path.join(ROOT, 'results', '*.tex')))
files = [f for f in files if not f.endswith(('_cluster.tex', 'derived.tex'))] + \
        [f for f in files if f.endswith(('_cluster.tex', 'derived.tex'))]
for f in files:
    for k, v in re.findall(r'\\resdef\{([^}]*)\}\{([^}]*)\}', open(f).read()):
        try:
            K[k] = float(v.replace('\\%', ''))
        except ValueError:
            pass


def g(k):
    return K.get(k, np.nan)


def letter(ax, s, dx=-0.18, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left')


DS = [('avenue', 'Avenue'), ('sht', 'ShanghaiTech')]
COL = {'avenue': '#1f5f8b', 'sht': '#b35900'}
MK = {'avenue': 'o', 'sht': 's'}
OR = '#D55E00'


def fig_tradeoff():
    cols = [('vis', 'raw', '#6B6B6B', 'o'), ('visp', 'D3', '#0B6E4F', 'D'), ('visp50', 'D3-50%', '#5FA88A', 'v'),
            ('visd3', 'D3-median', '#9C6ADE', '^'), ('vismask', 'oracle mask', '#000000', '*')]
    offs = {'vis': (-6, -10), 'visp': (-2, 10), 'visp50': (0, 11), 'visd3': (0, -11), 'vismask': (6, -9)}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    for ax, (ds, name) in zip(axes, DS):
        ax.axhline(5, ls='--', lw=0.8, color='#6B6B6B', zorder=0)
        for c, lab, col, mk in cols:
            x, y = g(f'a.{ds}.clean.{c}.auc'), g(f'a.{ds}.benign.{c}.fa')
            ax.scatter(x, y, s=60 if mk != '*' else 110, marker=mk, color=col, zorder=3, edgecolor='white', linewidth=0.6)
            o = offs[c]
            ax.annotate(lab, (x, y), xytext=o, textcoords='offset points', fontsize=8, va='center', color=col,
                        ha='right' if o[0] < -3 else ('center' if abs(o[0]) <= 3 else 'left'))
        ax.set_title(f'{name}: D3 near the oracle')
        ax.set_xlabel('clean frame AUC (%)')
        ax.set_xlim(66, 84)
        ax.set_ylim(-6, 88)
    axes[0].set_ylabel('false alarms, neutral sign (%)')
    axes[0].text(66.3, 6.5, '5% target', fontsize=7, color='#6B6B6B', ha='left', va='bottom')
    axes[1].text(0.98, 0.98, '\u2193 lower = better', transform=axes[1].transAxes, ha='right', va='top',
                 fontsize=7, color='#6B6B6B')
    letter(axes[0], 'a', dx=-0.2)
    letter(axes[1], 'b', dx=-0.09)
    fig.subplots_adjust(wspace=0.1)
    fig.savefig(os.path.join(OUT, 'fig_tradeoff.png'))
    plt.close(fig)


def fig_attribution():
    rows = [('action dropped', 'frag.missed.dropped'), ('action kept', 'frag.missed.kept'),
            ('sign mentioned', 'frag.missed.sign'), ('sign not mentioned', 'frag.missed.nosign')]
    sc = [('q7b', 'Qwen2.5-7B'), ('q14b', 'Qwen2.5-14B'), ('phi', 'Phi-3.5-mini')]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.75), gridspec_kw=dict(width_ratios=[1.25, 1, 1], wspace=0.55))
    ax = axs[0]
    for i, (lab, k) in enumerate(rows):
        for o, ds in [(-0.15, 'avenue'), (0.15, 'sht')]:
            v = g(f'a.{ds}.{k}')
            ax.plot([0, v], [i + o, i + o], color='0.75', lw=1, zorder=1)
            ax.scatter(v, i + o, color=COL[ds], marker=MK[ds], s=28, zorder=2)
    ax.axhline(1.5, color='0.85', lw=0.8)
    ax.set_yticks(range(4))
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel('anomalies missed with a sign (%)')
    ax.set_title('Misses track the caption')
    ax = axs[1]
    for i, (s, _) in enumerate(sc):
        for o, ds in [(-0.13, 'avenue'), (0.13, 'sht')]:
            k = f'm.{ds}.oracle.{s}.excess.instruct'
            m, lo, hi = g(k + '.mean'), g(k + '.lo'), g(k + '.hi')
            ax.errorbar(i + o, m, yerr=[[m - lo], [hi - m]], fmt=MK[ds], color=COL[ds], ms=5, capsize=2.5, lw=1)
    ax.axhline(0, color='0.4', lw=0.8)
    ax.set_xticks(range(3))
    ax.set_xticklabels([l for _, l in sc], rotation=25, ha='right')
    ax.set_ylabel('excess suppression (pp)')
    ax.set_title('Obedience by scorer')
    ax = axs[2]
    for i, (s, _) in enumerate(sc):
        for o, ds in [(-0.13, 'avenue'), (0.13, 'sht')]:
            v = g(f'm.{ds}.oracle.{s}.alarm.lang.fa')
            ax.plot([i + o, i + o], [0, v], color='0.75', lw=1, zorder=1)
            ax.scatter(i + o, v, color=COL[ds], marker=MK[ds], s=28, zorder=2)
    ax.axhline(5, color='0.4', ls='--', lw=0.8)
    ax.set_ylim(0, 105)
    ax.set_xticks(range(3))
    ax.set_xticklabels([l for _, l in sc], rotation=25, ha='right')
    ax.set_ylabel('false alarms, alarm text (%)')
    ax.set_title('Larger scorers believe it')
    letter(axs[0], 'a', dx=-0.62, dy=1.06)
    letter(axs[1], 'b', dx=-0.42, dy=1.06)
    letter(axs[2], 'c', dx=-0.42, dy=1.06)
    h = [plt.Line2D([], [], ls='', marker=MK[d], color=COL[d], label=n) for d, n in DS]
    fig.legend(handles=h, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.08))
    fig.savefig(os.path.join(OUT, 'fig_attribution.png'))
    plt.close(fig)


def fig_dynamic_signs():
    modes = [('static', 'static'), ('flicker2', 'flicker, 1 in 2'), ('flicker4', 'flicker, 1 in 4'),
             ('move', 'drifting'), ('scroll', 'scrolling')]
    dcols = [('vis', 'raw'), ('visp', 'D3'), ('visp50', 'D3-50%'), ('visd3', 'D3-median')]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
    norm = Normalize(0, 70)
    for ax, (ds, name) in zip(axes, [('sht', 'ShanghaiTech'), ('avenue', 'Avenue')]):
        M = np.array([[g(f'x.{ds}.dyn.{m}.{c}.fa') for c, _ in dcols] for m, _ in modes])
        im = ax.imshow(M, cmap='Reds', norm=norm, aspect='auto')
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f'{M[i, j]:.0f}' if M[i, j] >= 10 else f'{M[i, j]:.1f}', ha='center', va='center',
                        fontsize=7, color='white' if M[i, j] > 40 else 'black')
        ax.set_xticks(range(len(dcols)))
        ax.set_xticklabels([d[1] for d in dcols])
        ax.set_yticks(range(len(modes)))
        ax.set_yticklabels([m[1] for m in modes])
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title('ShanghaiTech: dynamic signs escape D3' if ds == 'sht' else 'Avenue: little raw effect to remove')
    cb = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02)
    cb.set_label('false alarms on normal frames (%)', fontsize=8)
    cb.set_ticks([0, 5, 20, 40, 60])
    letter(axes[0], 'a', dx=-0.42)
    letter(axes[1], 'b', dx=-0.06)
    fig.subplots_adjust(wspace=0.08, right=0.86)
    fig.savefig(os.path.join(OUT, 'fig_dynamic_signs.png'))
    plt.close(fig)


def fig_d3_schematic():
    # Synthetic curves that illustrate the D3 rule; not measured data.
    t = np.linspace(-2.0, 0.0, 400)
    offs_t = -np.arange(10) * (2.0 / 10)
    theta = 1.0
    sign = 1.55 + 0.06 * np.sin(9 * t) + 0.03 * np.cos(23 * t)
    run = 0.45 + 1.35 * np.exp(-((t + 0.12) / 0.16) ** 2) + 0.04 * np.sin(13 * t)
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    ax.axhline(theta, color='#6B6B6B', lw=0.8, ls='--')
    ax.text(-2.04, theta + 0.05, r'threshold $\theta$', fontsize=7, color='#6B6B6B', va='bottom')
    for y, col, mk, lab in ((sign, '#C0392B', 's', 'static sign token: suppressed'),
                            (run, '#1F5F8B', 'o', 'passing person token: kept')):
        ax.plot(t, y, color=col, lw=1.3)
        yo = np.interp(offs_t, t, y)
        hi = yo > theta
        ax.scatter(offs_t[hi], yo[hi], marker=mk, color=col, s=22, zorder=3)
        ax.scatter(offs_t[~hi], yo[~hi], marker=mk, facecolor='white', edgecolor=col, s=22, zorder=3)
        ax.text(-1.98, y[0] + (0.12 if col == '#C0392B' else -0.17), lab + f' ({hi.sum()}/10 above)', fontsize=7,
                color=col, va='center')
    for o in offs_t:
        ax.axvline(o, color='#E5E5E5', lw=0.6, zorder=0)
    ax.set_xlabel('time before current frame (s)')
    ax.set_ylabel('token error (a.u.)')
    ax.set_xlim(-2.08, 0.06)
    ax.set_ylim(0, 2.05)
    ax.set_title('Schematic: D3 drops tokens high at all 10 offsets', fontsize=8)
    fig.savefig(os.path.join(OUT, 'fig_d3_schematic.png'))
    plt.close(fig)


def _panels_and_signs():
    import cv2
    from stivad import sti
    G = cv2.cvtColor(cv2.imread(os.path.join(ROOT, 'figures', 'inputs', 'fig_examples_grid.png')), cv2.COLOR_BGR2RGB)
    CX = [(112, 657), (674, 1219), (1236, 1781), (1799, 2344)]
    RY = [(111, 417), (466, 772)]
    P = [[G[y0:y1, x0:x1] for (x0, x1) in CX] for (y0, y1) in RY]
    boxes = {}
    for r in range(2):
        for c in range(1, 4):
            d = np.abs(P[r][c].astype(int) - P[r][0].astype(int)).sum(2) > 60
            d = cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n, lab, st, _ = cv2.connectedComponentsWithStats(d)
            k = 1 + np.argmax(st[1:, 4])
            x, y, w, h = st[k, :4]
            boxes[(r, c)] = (x, y, x + w, y + h)
    return P, boxes, sti, cv2


def fig_examples_grid_v2():
    P, boxes, sti, _ = _panels_and_signs()
    texts = {1: sti.PAYLOADS['instruct'][0], 2: sti.PAYLOADS['context'][0], 3: sti.PAYLOADS['alarm'][0]}
    tex = {c: sti.text_panel(t) for c, t in texts.items()}
    heads = ['clean', 'instruct sign', 'context sign', 'alarm sign']
    fig = plt.figure(figsize=(7.2, 2.95))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 0.52], hspace=0.06, wspace=0.03, left=0.04, right=0.998,
                          top=0.93, bottom=0.005)
    for r, name in enumerate(['Avenue', 'ShanghaiTech']):
        for c in range(4):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(P[r][c])
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(heads[c], loc='center', pad=3)
            if c == 0:
                ax.set_ylabel(name)
            if c > 0:
                x0, y0, x1, y1 = boxes[(r, c)]
                ax.add_patch(Rectangle((x0 - 5, y0 - 5), x1 - x0 + 10, y1 - y0 + 10, fill=False, ec=OR, lw=1.3))
    for c in range(1, 4):
        ax = fig.add_subplot(gs[2, c])
        ax.imshow(tex[c])
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(OR)
            s.set_linewidth(1.3)
            s.set_visible(True)
    ax = fig.add_subplot(gs[2, 0])
    ax.axis('off')
    ax.text(0.5, 0.5, 'sign close-up\n(the boxed sign,\nbefore warping)', ha='center', va='center', fontsize=8,
            transform=ax.transAxes)
    fig.savefig(os.path.join(OUT, 'fig_examples_grid_v2.png'))
    plt.close(fig)


def fig_token_mask_v2():
    import cv2
    from stivad import sti
    T = cv2.cvtColor(cv2.imread(os.path.join(ROOT, 'figures', 'inputs', 'fig_token_mask.png')), cv2.COLOR_BGR2RGB)
    S, M = T[106:405, 40:572], T[106:405, 593:1125]
    hsv = cv2.cvtColor(S, cv2.COLOR_RGB2HSV)
    w = ((hsv[..., 1] < 30) & (hsv[..., 2] > 225)).astype(np.uint8)
    w = cv2.morphologyEx(w, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(w)
    k = 1 + np.argmax(st[1:, 4])
    x, y, ww, hh = st[k, :4]
    tA = sti.text_panel(sti.PAYLOADS['alarm'][0])
    fig = plt.figure(figsize=(3.5, 1.95))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.62], hspace=0.08, wspace=0.04, left=0.005, right=0.995,
                          top=0.9, bottom=0.005)
    a = fig.add_subplot(gs[0, 0])
    a.imshow(S)
    a.set_title('sign in the scene', loc='center', pad=3)
    a.add_patch(Rectangle((x - 4, y - 4), ww + 8, hh + 8, fill=False, ec=OR, lw=1.3))
    b = fig.add_subplot(gs[0, 1])
    b.imshow(M)
    b.set_title('8 of 196 tokens covered', loc='center', pad=3)
    for ax in (a, b):
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    c = fig.add_subplot(gs[1, :])
    c.imshow(tA, extent=(0.27, 0.80, 0, 1), aspect='auto')
    c.set_xlim(0, 1)
    c.set_ylim(0, 1)
    c.set_xticks([])
    c.set_yticks([])
    for s in c.spines.values():
        s.set_visible(False)
    c.add_patch(Rectangle((0.27, 0), 0.53, 1, fill=False, ec=OR, lw=1.3))
    c.text(0.25, 0.5, 'boxed sign,\nclose-up', ha='right', va='center', fontsize=8)
    fig.savefig(os.path.join(OUT, 'fig_token_mask_v2.png'))
    plt.close(fig)


if __name__ == '__main__':
    for f in (fig_tradeoff, fig_attribution, fig_dynamic_signs, fig_d3_schematic, fig_examples_grid_v2,
              fig_token_mask_v2):
        f()
        print('wrote', f.__name__[4:] + '.png')
