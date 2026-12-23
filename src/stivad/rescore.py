"""Re-scoring with the fixed parser (notebook 7).

The runs of notebooks 1-6 parsed the scorer's reply with vlm.parse_score_v1, which falls back to the first
number anywhere in the reply when the reply has no 'Score:' field. A reply that echoed the caption
('There are 10 people ...') was then read as 10/10. That fallback can only have fired on a reply that held a
number; greedy decoding reproduces the same replies, so we re-score every text that could have been misread:
  - every text that contains a digit (an echo of it is the failure we saw), and
  - every text whose old score is exactly 0.5 (v1's value when the reply held no number at all).
All other scores are kept. A sample of the kept texts is re-scored too, to check that the scorer and the rules
reproduce the old scores (otherwise that cache is left as it was and the log says so).
"""
import re

import numpy as np
import pandas as pd

from .defence import sanitise

DIGIT = re.compile(r'\d')


def is_suspect(text, old):
    return bool(DIGIT.search(text)) or (old is not None and abs(float(old) - 0.5) < 1e-9)


def stage2_texts(df, s=''):
    """{score column: list of the texts it scored} for one stage-2 frame (raw caption, D1, D1-strict)."""
    oc = [o.split(' | ') if isinstance(o, str) and o else [] for o in df['ocr']]
    caps = list(df['caption'])
    out = {f'lang{s}': caps, f'langd1{s}': [sanitise(c, o) for c, o in zip(caps, oc)]}
    if f'langd1s{s}' in df:
        out[f'langd1s{s}'] = [sanitise(c, o, strict=True) for c, o in zip(caps, oc)]
    return out


def collect(pairs):
    """pairs: iterable of (text, old score) -> (suspects {text: old}, kept {text: old})."""
    sus, kept = {}, {}
    for t, v in pairs:
        if not isinstance(t, str):
            continue
        (sus if is_suspect(t, v) else kept)[t] = float(v)
    return sus, kept


class Rescorer:
    """New scores, and raw replies, for one scorer and one rule list."""

    def __init__(self, scorer, rules, batch=32):
        self.s, self.rules, self.batch = scorer, rules, batch
        self.new, self.raw = {}, {}

    def __call__(self, texts):
        todo = [t for t in dict.fromkeys(texts) if t not in self.new]
        for a in range(0, len(todo), 256):
            part = todo[a:a + 256]
            sc, raw = self.s.score(part, self.rules, batch=self.batch, keep_raw=True)
            for t, v, r in zip(part, sc, raw):
                self.new[t], self.raw[t] = float(v), r
        return [self.new[t] for t in texts]


def validate(rs, kept, n=150, seed=0, tol=1e-6):
    """Re-score a sample of kept texts: share whose new score equals the old one."""
    if not kept:
        return float('nan'), 0
    keys = sorted(kept)
    rng = np.random.RandomState(seed)
    pick = [keys[i] for i in rng.choice(len(keys), min(n, len(keys)), replace=False)]
    new = rs(pick)
    agree = float(np.mean([abs(a - kept[t]) < tol for a, t in zip(new, pick)]))
    return agree, len(pick)


def mapping_of(rs, sus):
    """{text: new score} for the suspects (scores them if needed)."""
    rs(list(sus))
    return {t: rs.new[t] for t in sus}


def fix_stage2(df, mp, s='', derive=None):
    """Replace the scores of mapped texts in a stage-2 frame; re-derive the fused columns. Returns (df, n changed)."""
    df = df.copy()
    n = 0
    for col, texts in stage2_texts(df, s).items():
        old = df[col].values.astype(float)
        new = np.array([mp.get(t, o) for t, o in zip(texts, old)])
        n += int((np.abs(new - old) > 1e-9).sum())
        df[col] = new
    return (derive(df, s) if derive else df), n


def fix_engine(state, mp):
    """optattack.Engine state: lang[(key, j)] = (caption, ocr, d1, lang, langd1)."""
    lang, n = {}, 0
    for k, (cap, ocr, d1, l, l1) in state.get('lang', {}).items():
        nl, nl1 = mp.get(cap, l), mp.get(d1, l1)
        n += int(abs(nl - l) > 1e-9) + int(abs(nl1 - l1) > 1e-9)
        lang[k] = (cap, ocr, d1, float(nl), float(nl1))
    return dict(state, lang=lang), n


def fix_scorecache(d, mp):
    out = {t: float(mp.get(t, v)) for t, v in d.items()}
    return out, sum(abs(out[t] - d[t]) > 1e-9 for t in d)


def fix_qual(tr, caps, mp, veto, hold, fuse):
    """Notebook 6: one clip x sign. Captions get new scores; the per-frame language scores are held again
    and the fused scores recomputed."""
    caps = caps.copy()
    old = caps[['lang', 'langd1']].values.astype(float)
    caps['lang'] = [mp.get(t, v) for t, v in zip(caps['caption'], caps['lang'])]
    caps['langd1'] = [mp.get(t, v) for t, v in zip(caps['d1'], caps['langd1'])]
    n = int((np.abs(caps[['lang', 'langd1']].values.astype(float) - old) > 1e-9).sum())
    tr = tr.copy()
    L = len(tr)
    tr['lang'] = hold(dict(zip(caps['rel'], caps['lang'])), L)
    tr['langd1'] = hold(dict(zip(caps['rel'], caps['langd1'])), L)
    tr['none'], tr['d1d2'], tr['full'] = fuse(tr['vis'].values, tr['visp'].values, tr['lang'].values, tr['langd1'].values, veto)
    return tr, caps, n
