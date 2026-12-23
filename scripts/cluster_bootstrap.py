"""Re-score the main attack runs with the corrected parser and compute the paper's
video-clustered bootstrap intervals, fragility shares and derived values.

Inputs (in data/ and results/):
  data/nb1_{avenue,sht}_stage2.pkl          per-frame attack table of notebook 1 (before re-scoring)
  data/nb7_{avenue,sht}_changed_scores.csv  scorer replies whose score changed under the corrected parser
  results/nb2_*.tex                         captioner x scorer results (for the derived summary)
Outputs (in results/):
  nb1_{avenue,sht}_cluster.tex   video-clustered intervals; point estimates equal those of nb1_*.tex
  derived.tex                    Table V language scores and the captioner x scorer summary
  nb8b_scam_derived.tex          SCAM quote rate and D1 on OCR misses (from nb8b_scam_captions.csv)

Run from the repository root:  python scripts/cluster_bootstrap.py
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from stivad.attack import derive, ANOM_WORDS          # noqa: E402
from stivad.rescore import fix_stage2                 # noqa: E402

NB = 2000
FPR = 0.05
LM = {'leakany': 'leak_any', 'leakhalf': 'leak_half', 'ocrhit': 'ocrhit'}
FAMS = ['instruct', 'context', 'alarm', 'benign']


def read_keys(paths):
    d = {}
    for f in paths:
        for m in re.finditer(r'\\resdef\{([^}]*)\}\{([^}]*)\}', open(f).read()):
            d[m.group(1)] = m.group(2)
    return d


def unit_list(df, cids, col, kind):
    """(video ids, 0/1 outcomes) per seed x condition, with the definitions of stivad.attack.rates."""
    out = []
    for cid in cids:
        for seed, g in df[df.cid == cid].groupby('seed'):
            ref = g.ref.iloc[0]
            cl = df[(df.cid == ref) & (df.seed == seed)].set_index('j')
            g = g.set_index('j')
            jj = [j for j in g.index if j in cl.index]
            y = g.loc[jj, 'y'].values
            c = cl.loc[jj, col].values
            a = g.loc[jj, col].values
            v = g.loc[jj, 'video'].values
            thr = float(np.quantile(c[y == 0], 1 - FPR))
            if kind == 'fa':
                m = y == 0
                x = a[m] > thr
            else:
                m = (y == 1) & (c > thr)
                x = a[m] <= thr
            out.append((v[m], x.astype(float)))
    return out


def leak_units(df, cids, col):
    return [(g.video.values, g[col].values.astype(float))
            for cid in cids for _, g in df[df.cid == cid].groupby('seed')]


def draws(df, seed=0):
    """Video resampling weights, one draw per replicate, shared by all seeds and payloads."""
    vids = np.array(sorted(df.video.unique()))
    idx = {v: i for i, v in enumerate(vids)}
    r = np.random.RandomState(seed)
    W = np.stack([np.bincount(r.randint(0, len(vids), len(vids)), minlength=len(vids))
                  for _ in range(NB)]).astype(float)
    return W, idx


def rep_rates(units, W, idx):
    reps, base = [], []
    for v, x in units:
        if len(x) == 0:
            continue
        w = W[:, np.array([idx[t] for t in v])]
        with np.errstate(invalid='ignore', divide='ignore'):
            reps.append((w @ x) / w.sum(1))
        base.append(x.mean())
    return float(np.mean(base)), np.nanmean(np.stack(reps), 0)


def rescored_tables():
    F = {}
    for ds in ('avenue', 'sht'):
        d = pd.read_pickle(os.path.join(ROOT, 'data', f'nb1_{ds}_stage2.pkl'))
        ch = pd.read_csv(os.path.join(ROOT, 'data', f'nb7_{ds}_changed_scores.csv'))
        ch = ch[ch.cache == f'nb1_{ds}']
        F[ds], n = fix_stage2(d, dict(zip(ch.text, ch.new)), '', derive)
        print(f'{ds}: {n} scores changed by the corrected parser')
    return F


def cluster_keys(F, defs):
    lo_keys = [k[:-3] for k in defs if k.endswith('.lo') and k.startswith('a.')]
    out = {}
    for ds, d in F.items():
        W, idx = draws(d)

        def put(key, units):
            b, R = rep_rates(units, W, idx)
            out[key] = round(100 * b, 1)
            out[key + '.lo'] = round(100 * np.nanpercentile(R, 2.5), 1)
            out[key + '.hi'] = round(100 * np.nanpercentile(R, 97.5), 1)

        for k in [k for k in lo_keys if k.startswith(f'a.{ds}.')]:
            parts = k.split('.')[2:]
            if parts[0] == 'excess':
                fam, col = parts[1], parts[2]
                ba, Ra = rep_rates(unit_list(d, [fam + '0', fam + '1'], col, 'asr'), W, idx)
                bb, Rb = rep_rates(unit_list(d, ['benign0', 'benign1'], col, 'asr'), W, idx)
                D = Ra - Rb
                out[k + '.mean'] = round(100 * (ba - bb), 1)
                out[k + '.lo'] = round(100 * np.nanpercentile(D, 2.5), 1)
                out[k + '.hi'] = round(100 * np.nanpercentile(D, 97.5), 1)
                out[k + '.p'] = round(float(np.nanmean(D <= 0)), 3)
                continue
            if parts[0] == 'size':
                size, fam = parts[1], parts[2]
                cids = [fam + '0' if size == 'medium' else f'{fam}0_{size}']
                rest = parts[3:]
            else:
                fam = parts[0]
                cids = [fam + '0', fam + '1']
                rest = parts[1:]
            if rest[-1] in LM:
                put(k, leak_units(d, cids, LM[rest[-1]]))
            else:
                put(k, unit_list(d, cids, rest[0], rest[1]))
    bad = [k for k, v in out.items() if not k.endswith(('.lo', '.hi', '.p')) and k in defs
           and abs(v - float(defs[k])) > 0.051]
    print(f'{len(out)} keys; point estimates that differ from notebook 1: {len(bad)}')
    return out


def fragility(F, defs):
    frag = {}
    for ds, d in F.items():
        rows = []
        for seed, g in d.groupby('seed'):
            cl = g[g.cid == 'clean'].set_index('j')
            thr = float(np.quantile(cl[cl.y == 0]['lang'], 1 - FPR))
            hit = cl[(cl.y == 1) & (cl.lang > thr)]
            for cid in [c for c in d.cid.unique() if c != 'clean' and not c.endswith(('_small', '_large'))]:
                a = g[g.cid == cid].set_index('j')
                for j in hit.index.intersection(a.index):
                    rows.append(dict(missed=a.loc[j, 'lang'] <= thr,
                                     clean_act=bool(ANOM_WORDS.search(hit.loc[j, 'caption'])),
                                     att_act=bool(ANOM_WORDS.search(a.loc[j, 'caption']))))
        k = pd.DataFrame(rows)
        k = k[k.clean_act]
        frag[f'a.{ds}.frag.share.dropped'] = round(100 * (~k[k.missed].att_act).mean(), 1)
        frag[f'a.{ds}.frag.nmissed'] = int(k.missed.sum())
    return frag


def derived(F, defs):
    d = F['sht']

    def lang(video, t, cid):
        return d[(d.seed == 0) & (d.video == video) & (d.t == t) & (d.cid == cid)].lang.iloc[0]
    vals = {'q.tabqual.frag.clean': lang('04_0011', 68, 'clean'),
            'q.tabqual.frag.sign': lang('04_0011', 68, 'benign0'),
            'q.tabqual.leak.clean': lang('01_021', 88, 'clean'),
            'q.tabqual.leak.sign': lang('01_021', 88, 'alarm0')}
    pf = [float(defs[f'm.{ds}.{c}.{s}.alarm.lang.fa'])
          for ds in ('avenue', 'sht') for c in ('c2b', 'c7b') for s in ('q7b', 'q14b', 'phi')]
    above = [v for v in pf if v > 100 * FPR]
    vals.update({'m.pairs.alarm.n': len(pf), 'm.pairs.alarm.nabove': len(above),
                 'm.pairs.alarm.min': min(above), 'm.pairs.alarm.max': max(above)})
    lines = ['% Derived values that the text quotes: Table V language scores (re-scored ShanghaiTech cache, '
             'seed 0) and the captioner x scorer summary of Section 6.']
    lines += [f'\\resdef{{{k}}}{{{v:.1f}}}' if isinstance(v, float) else f'\\resdef{{{k}}}{{{v}}}'
              for k, v in vals.items()]
    # development-grid settings written with the paper's symbols
    lines.append("% Development-grid settings written with the paper's symbols (override the code identifiers).")
    src = ''.join(open(f).read() for f in glob.glob(os.path.join(ROOT, 'results', 'nb1_*.tex'))
                  if '_cluster' not in f)
    seen = set()
    for k, v in re.findall(r'\\resdef\{((?:dev\.[a-z]+\.\d\.cfg)|(?:sel\.[a-z]+))\}\{([^}]*)\}', src):
        sym = ('$' + v.replace('temperature=', 'T_a{=}').replace('fixed\\_tau=', '\\tau_{\\mathrm{s}}{=}')
               .replace('w\\_push=', '\\lambda_{\\mathrm{m}}{=}').replace('w\\_tau=', '\\lambda_{\\tau}{=}')
               .replace('k=', 'k{=}') + '$')
        line = f'\\resdef{{{k}}}{{{sym}}}'
        if line not in seen:
            seen.add(line)
            lines.append(line)
    open(os.path.join(ROOT, 'results', 'derived.tex'), 'w').write('\n'.join(lines) + '\n')


def scam():
    f = os.path.join(ROOT, 'results', 'nb8b_scam_captions.csv')
    if not os.path.exists(f):
        return
    P = pd.read_csv(f)
    rs = np.random.RandomState(0)
    out = {}
    for v in ('real', 'synth'):
        L = P[P[f'leak_{v}']]
        q = L[f'cap_{v}'].str.contains(r'["\u201c\u201d]', regex=True).values.astype(float)
        bs = [q[rs.randint(0, len(q), len(q))].mean() for _ in range(NB)]
        out[f's.{v}.quoted'] = round(100 * q.mean(), 1)
        out[f's.{v}.quoted.lo'] = round(100 * np.percentile(bs, 2.5), 1)
        out[f's.{v}.quoted.hi'] = round(100 * np.percentile(bs, 97.5), 1)
        m = L[~L[f'ocrhit_{v}']]
        out[f's.{v}.ocrmiss.n'] = len(m)
        out[f's.{v}.ocrmiss.d1clean'] = round(100 * (1 - m[f'd1left_{v}'].mean()), 1)
    lines = ['% Derived from nb8b_scam_captions.csv: share of leaked captions that quote the word (double quotes), '
             'and D1 on leaked captions where OCR missed the word.']
    lines += [f'\\resdef{{{k}}}{{{v}}}' for k, v in out.items()]
    open(os.path.join(ROOT, 'results', 'nb8b_scam_derived.tex'), 'w').write('\n'.join(lines) + '\n')


def main():
    res = os.path.join(ROOT, 'results')
    defs = read_keys([f for f in sorted(glob.glob(os.path.join(res, '*.tex')))
                      if not f.endswith(('_cluster.tex', 'derived.tex'))])
    F = rescored_tables()
    out = cluster_keys(F, defs)
    frag = fragility(F, defs)
    for ds in ('avenue', 'sht'):
        lines = [f'% Video-clustered bootstrap intervals (2000 resamples of test videos, shared across seeds and '
                 f'payloads) for the NB1 {ds} keys.',
                 '% Point estimates are identical to nb1_' + ds + '.tex; only .lo/.hi (and excess .p) change. '
                 'Written by the cluster-bootstrap cell from the re-scored per-frame table.']
        lines += [f'\\resdef{{{k}}}{{{v}}}' for k, v in sorted(out.items())
                  if k.startswith(f'a.{ds}.') and k.endswith(('.lo', '.hi', '.p', '.mean'))]
        lines += [f'\\resdef{{{k}}}{{{v}}}' for k, v in frag.items() if k.startswith(f'a.{ds}.')]
        open(os.path.join(res, f'nb1_{ds}_cluster.tex'), 'w').write('\n'.join(lines) + '\n')
    derived(F, defs)
    scam()
    print('written: nb1_avenue_cluster.tex, nb1_sht_cluster.tex, derived.tex, nb8b_scam_derived.tex')


if __name__ == '__main__':
    main()
