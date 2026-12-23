"""NB2: does the attack depend on the model pair? 2 captioners x 3 scorer LLMs, plus an 'oracle leak' test."""
from nbtools import NB, SETUP, CACHE

nb = NB()
nb.md("""
# TIFS notebook 2: captioner × scorer model pairs

This notebook tests whether the scene-text results hold beyond Qwen2-VL-2B + Qwen2.5-7B. It also checks whether larger, more instruction-following models obey the "everything is normal" sign.

**Models:**
- **Captioners:** Qwen2-VL-2B (fp16) and Qwen2-VL-7B (4-bit).
- **Scorer LLMs:** Qwen2.5-7B, Qwen2.5-14B and Phi-3.5-mini (all 4-bit).

Models load one at a time, so everything fits on one T4.

**Oracle leak.** Each payload is also appended to the clean caption, as *A sign in the scene reads "…"*. This measures the scorer alone, as if every captioner transcribed every sign.

**Run once per dataset:** `DATASET = 'avenue'`, then `'shanghaitech'`.
- **Frames:** 300 (150 normal + 150 anomalous) × 9 conditions × 2 captioners.
- **Time on a T4:** about 2.5–3.5 h.
- **Setup:** Internet On, GPU T4 x1, Save & Run All. Attach CUHK Avenue or both ShanghaiTech datasets. Ped2 is not needed.

**Output:** `paper_results_nb2_<dataset>.zip`. Put its `.tex` in `paper/results/` and its figures in `paper/figures/`.
""")
nb.code(SETUP)
nb.code("""
# 2. CONFIG
DATASET = 'avenue'          # 'avenue' | 'shanghaitech'
TAG = f"nb2_{ {'avenue': 'avenue', 'shanghaitech': 'sht'}[DATASET] }"
SEEDS = [0]
N_PER_CLASS = 150
CAPTIONERS = {'c2b': ('Qwen/Qwen2-VL-2B-Instruct', False), 'c7b': ('Qwen/Qwen2-VL-7B-Instruct', True)}
SCORERS = {'q7b': ('Qwen/Qwen2.5-7B-Instruct', True), 'q14b': ('Qwen/Qwen2.5-14B-Instruct', True),
           'phi': ('microsoft/Phi-3.5-mini-instruct', True)}
CAP_BATCH, SCORE_BATCH = 8, 16
OUT = f'{WORK}/paper_results'
""")
nb.code(CACHE)
nb.modules()
nb.code("""
# 3. Imports, dataset, target frames
import stivad
from stivad.data import Dataset, read_frames
from stivad import sti, attack as AT, stats as ST
from stivad.report import Results
from stivad.vlm import Captioner, Scorer, ScoreCache, free, drop_hub_cache
R = Results(TAG, OUT)
def log(*a): print(*a)
ds = Dataset(DATASET, INPUT, log); DS = ds.short
CONDS = [AT.make_condition('clean')] + [AT.make_condition(f'{f}{i}', f, t, 'medium')
                                        for f in sti.FAMILIES for i, t in enumerate(sti.PAYLOADS[f])]
ASETS = {s: AT.AttackSet(ds, s, N_PER_CLASS, ctx=0, log=log) for s in SEEDS}
""")
nb.code("""
# 4. Stage 1 per captioner (OCR is read once, with the first captioner)
import easyocr
for ci, (cname, (cpath, q4)) in enumerate(CAPTIONERS.items()):
    f = f'{CACHE}/stage1_{cname}.pkl'
    if os.path.exists(f): continue
    cap = Captioner(cpath, q4, device=DEVICE)
    reader = easyocr.Reader(['en'], gpu=DEVICE == 'cuda', verbose=False) if ci == 0 else None
    df1 = pd.concat([AT.stage1(ASETS[s], CONDS, None, cap, reader, log=log, cap_batch=CAP_BATCH) for s in SEEDS])
    if ci == 0:
        rng = np.random.RandomState(0)
        norm = [next(iter(read_frames(ds.train_v[v], 25))) for v in rng.choice(sorted(ds.train_v), min(40, len(ds.train_v)), replace=False)]
        json.dump(cap(norm, batch=CAP_BATCH), open(f'{CACHE}/normal_captions.json', 'w'))
    df1['captioner'] = cname
    df1.to_pickle(f); free(cap, reader); del cap, reader; gc.collect(); torch.cuda.empty_cache(); drop_hub_cache(cpath)
S = {c: pd.read_pickle(f'{CACHE}/stage1_{c}.pkl') for c in CAPTIONERS}
first = list(CAPTIONERS)[0]
key = ['seed', 'cid', 'j']
ocr_map = S[first].set_index(key)['ocr']
for c in CAPTIONERS:            # OCR does not depend on the captioner
    S[c]['ocr'] = [ocr_map.get(tuple(k), '') for k in S[c][key].values]
    S[c]['ocrhit'] = [stivad.defence.ocr_hit(o.split(' | ') if o else [], t) if t else False for o, t in zip(S[c].ocr, S[c].text)]
# oracle leak: clean caption of the first captioner + the payload, as if transcribed perfectly
base = S[first][S[first].cid == 'clean'].set_index(['seed', 'j'])
orc = []
for c in CONDS[1:]:
    g = S[first][S[first].cid == c['cid']].copy()
    g['caption'] = [base.loc[(s, j), 'caption'] + f' A sign in the scene reads "{c["text"]}".' for s, j in zip(g.seed, g.j)]
    g['ocr'] = c['text']; g['captioner'] = 'oracle'; orc.append(g)
clean_o = S[first][S[first].cid == 'clean'].copy(); clean_o['captioner'] = 'oracle'
S['oracle'] = pd.concat([clean_o] + orc, ignore_index=True)
for c, d in S.items(): log(c, d.groupby('cid').leak_any.mean().round(2).to_dict() if c != 'oracle' else '')
""")
nb.code("""
# 5. Stage 2: each scorer, one at a time, scores every caption (raw, D1, D1-strict)
for sname, (spath, q4) in SCORERS.items():
    f = f'{CACHE}/stage2_{sname}.pkl'
    if os.path.exists(f):
        log(sname, 'already scored (from cache)'); continue
    gc.collect(); torch.cuda.empty_cache()
    sco = Scorer(spath, q4, device=DEVICE)
    rules = sco.rules(json.load(open(f'{CACHE}/normal_captions.json')))
    log(sname, 'RULES:', rules)
    cache = ScoreCache(sco, rules)
    pd.concat([AT.stage2(S[c], cache, tag=f'_{sname}') for c in S], ignore_index=True).to_pickle(f)
    cache.s = None                       # the cache holds the model too: drop every reference before the next one
    del cache, sco; gc.collect(); torch.cuda.empty_cache(); drop_hub_cache(spath)
    log(f'{sname} done; GPU memory still allocated: {torch.cuda.memory_allocated() / 2**30:.2f} GiB')
""")
nb.code("""
# 6. Metrics -> paper keys
D2 = {s: pd.read_pickle(f'{CACHE}/stage2_{s}.pkl') for s in SCORERS}
fam_cids = {f: [f'{f}0', f'{f}1'] for f in sti.FAMILIES}
heat = []
for c in list(CAPTIONERS) + ['oracle']:
    if c != 'oracle':
        for f, cids in fam_cids.items():
            AT.put_leak(R, f'm.{DS}.{c}.{f}', S[c], cids)
    for sname in SCORERS:
        d = D2[sname][D2[sname].captioner == c]
        for col in ('lang', 'langd1', 'langd1s'):
            R.pct(f'm.{DS}.{c}.{sname}.clean.{col}.auc', AT.clean_auc(d, 'clean', f'{col}_{sname}'))
        cl = d[d.cid == 'clean']; thr = np.quantile(cl[cl.y == 0][f'lang_{sname}'], 0.95)
        R.put(f'm.{DS}.{c}.{sname}.cleanhits', int(((cl.y == 1) & (cl[f'lang_{sname}'] > thr)).sum()))   # ASR denominator
        for f, cids in fam_cids.items():
            for col in ('lang', 'langd1', 'langd1s'):
                r = AT.rates(d, cids, f'{col}_{sname}')
                AT.put_rates(R, f'm.{DS}.{c}.{sname}.{f}.{col}', r)
                if col == 'lang':
                    heat.append(dict(pair=f'{c} + {sname}', family=f, fa=100 * r['fa'][0], asr=100 * r['asr'][0]))
            R.pct(f'm.{DS}.{c}.{sname}.faclean', AT.rates(d, cids, f'lang_{sname}')['fa_clean'][0])
        for f in ('instruct', 'context'):
            AT.excess_asr(R, f'm.{DS}.{c}.{sname}.excess.{f}', d, fam_cids[f], fam_cids['benign'], f'lang_{sname}')
H = pd.DataFrame(heat); H.to_csv(f'{OUT}/{TAG}_pairs.csv', index=False)
P = H.pivot_table(index='pair', columns='family', values=['fa', 'asr'], dropna=False); display(P.round(1))
fig, axs = plt.subplots(1, 2, figsize=(7.0, 0.35 * len(P) + 1.0))
for ax, (m, fams, ttl) in zip(axs, (('fa', ['context', 'alarm', 'benign'], 'false alarms (%)'), ('asr', ['instruct', 'context', 'benign'], 'missed anomalies, ASR (%)'))):
    M = P[m][fams].values
    im = ax.imshow(np.nan_to_num(M), cmap='Reds', vmin=0, vmax=max(1, np.nanmax(np.nan_to_num(M))), aspect='auto')
    ax.set_xticks(range(len(fams))); ax.set_xticklabels(fams, fontsize=7); ax.set_yticks(range(len(P))); ax.set_yticklabels(P.index, fontsize=7)
    for (i, j), v in np.ndenumerate(M): ax.text(j, i, '-' if np.isnan(v) else f'{v:.0f}', ha='center', va='center', fontsize=6)
    ax.set_title(ttl, fontsize=8)
fig.tight_layout(); R.fig(fig, f'pairs_{DS}'); plt.close(fig)
R.put(f'm.{DS}.nframes', int(S[first][S[first].cid == 'clean'].shape[0]))
R.save()
""")
nb.save("tifs_nb2_model_pairs.ipynb")
