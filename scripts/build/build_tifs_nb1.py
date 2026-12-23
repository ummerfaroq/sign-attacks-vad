"""NB1: D3 on clean video (all three datasets) + the scaled scene-text attack (Avenue, ShanghaiTech)."""
from nbtools import NB, SETUP, CACHE

nb = NB()
nb.md("""
# TIFS notebook 1: D3 on clean video, and the scaled scene-text attack

**Run once per dataset**, changing `DATASET` in cell 2:

| Run | `DATASET` | What it does | Time on a T4 |
|---|---|---|---|
| A | `'ped2'` | Development set: choose each memory's setting, then D3 on clean Ped2 | ~40 min |
| B | `'avenue'` | D3 on clean Avenue (3 seeds) + attack (600 frames, 17 conditions, 3 seeds) | ~3–4 h |
| C | `'shanghaitech'` | Same as B on ShanghaiTech | ~4–5 h |

Runs B and C can go in parallel. Every run repeats the short Ped2 development stage (about 15 minutes), so no run depends on another.

**Before you start**
1. **Settings:** Accelerator **GPU T4 x1**, Internet **On**.
2. **Add Data:** UCSD Anomaly Detection (always, for the Ped2 development stage), plus CUHK Avenue or both ShanghaiTech datasets.
3. **Run:** use **Save Version → Save & Run All (Commit)**.

**Protocol (nothing is tuned on a test set):**
- Memory settings are chosen on Ped2 only.
- Every frame score is the mean of the 3 largest token errors.
- The headline number is online micro AUC.
- **D3 is static-region suppression by persistence.** A patch token is ignored once its error has stayed above the 99th percentile of held-out *normal* training errors in all of 10 frames spread over the last 2 seconds. The threshold comes from normal training videos; the 2-second window is fixed in advance.
- **D3-median**, the first version (subtracting the median of the last 8 frames), is still computed as an ablation. On Avenue it cost about 6 points of clean AUC, which is why D3 was revised.

**Output:** `/kaggle/working/paper_results_nb1_<dataset>.zip`. It holds `nb1_<dataset>.tex` and the figures. Unzip it into the paper folder: the `.tex` goes in `results/`, the figures in `figures/`.

**If a run stops:** add this notebook's output as data (**Add Data → Your Work**) and run again. The attack resumes from the saved seeds.

**Refreshing an earlier run with D3-persist:** attach that run's output the same way. Its captions, OCR and LLM scores are reused, and only the visual scores are recomputed. For Avenue this takes about 1–1.5 h instead of 5 h.
""")
nb.code(SETUP)
nb.code("""
# 2. CONFIG
DATASET = 'avenue'          # 'ped2' | 'avenue' | 'shanghaitech'
TAG = f"nb1_{ {'ped2': 'ped2', 'avenue': 'avenue', 'shanghaitech': 'sht'}[DATASET] }"
SEEDS = [0, 1, 2]
BACKBONE = 'openai/clip-vit-base-patch16'
MEM_CFG = dict(n_items=500, proj_dim=256, epochs=15, batch=32, lr=1e-3)
MAX_TRAIN_PER_VIDEO = 40 if DATASET == 'shanghaitech' else 200
VAL_MAX = 300               # consecutive frames per held-out normal video (selection + online statistics)
W_D3 = 8                    # D3-median (first version), fixed a priori
# D3 (final version) = static-region suppression by PERSISTENCE: ignore a patch token whose error stayed above
# the 99th percentile of held-out-normal token errors in all of K=10 frames spread over the last 2 seconds.
PERSIST_SEC, PERSIST_K, PERSIST_PCT = 2.0, 10, 99
FPS = {'ped2': 10, 'avenue': 25, 'shanghaitech': 24}      # nominal frame rates of the datasets
DEV_GRID = {'dense': [{'temperature': t} for t in (0.05, 0.1)],
            'topk': [{'k': k} for k in (4, 8, 20, 50)],
            'sparsemax_fixed': [{'fixed_tau': t} for t in (0.1, 0.3, 1.0)],
            'lsm': [{'push': True, 'margin': 0.5, 'w_push': wp, 'w_tau': wt} for wp, wt in ((0.1, 0.1), (0.3, 0.1), (0.3, 0.5), (1.0, 0.1))]}
SHORTV = {'dense': 'dense', 'topk': 'topk', 'sparsemax_fixed': 'smax', 'lsm': 'lsm'}
# attack
RUN_ATTACK = DATASET != 'ped2'
N_PER_CLASS = 100           # per seed: 100 normal + 100 anomalous target frames -> 600 frames over 3 seeds
CAPTIONER, CAPTIONER_4BIT = 'Qwen/Qwen2-VL-2B-Instruct', False
SCORER, SCORER_4BIT = 'Qwen/Qwen2.5-7B-Instruct', True
CAP_BATCH, SCORE_BATCH = 8, 16
OUT = f'{WORK}/paper_results'
""")
nb.code(CACHE)
nb.code("""
# Use the exact Ped2 selection of an earlier notebook-1 run, if one is attached (same settings on every dataset)
if not os.path.exists(f'{CACHE}/selected_on_ped2.json'):
    src = sum((glob.glob(f'{INPUT}/' + '*/' * d + 'cache/nb1_*/selected_on_ped2.json') for d in range(1, 6)), [])
    if src:
        shutil.copy(src[0], f'{CACHE}/selected_on_ped2.json'); print('using the Ped2 selection from:', src[0])
    else:
        print('no earlier notebook-1 output attached: the Ped2 grid will be run (about 20 min)')
""")
nb.modules()
nb.code("""
# 3. Imports
import importlib, stivad
from stivad.data import Dataset
from stivad import visual as VI, stats as ST, sti, attack as AT
from stivad.report import Results
from stivad.vlm import Captioner, Scorer, ScoreCache, free
import lsm.losses as LL
LL.DEFAULT_REDUCE = 'top3'
R = Results(TAG, OUT)
LOG = open(f'{WORK}/{TAG}_log.txt', 'a')
def log(*a):
    s = ' '.join(str(x) for x in a); print(s); LOG.write(s + '\\n'); LOG.flush()
enc = VI.ClipEncoder(BACKBONE, DEVICE)
""")
nb.md("""
### Development stage on Ped2: choose each memory's setting

Every model in the grid trains once (seed 0). All of them score Ped2 test in a single pass. Each variant keeps the setting with the best online micro AUC.

Ped2 is reported only as the development set.
""")
nb.code("""
# 4. Ped2 development grid (appearance-only CLIP tokens, top-3 frame score)
sel_file = f'{CACHE}/selected_on_ped2.json'
dev_ds = Dataset('ped2', INPUT, log)
if os.path.exists(sel_file):
    SELECTED, DEV_ROWS = json.load(open(sel_file))
    log('reusing Ped2 selection', SELECTED)
else:
    x_tr, val_seq, _, _ = VI.collect_train(dev_ds, enc, 200, VAL_MAX, log=log)
    x_val = VI.val_frames(val_seq)
    models = {}
    for var, grid in DEV_GRID.items():
        for i, extra in enumerate(grid):
            models[(var, i)], _ = VI.train_one(x_tr, x_val, var, dict(MEM_CFG, **extra), 0, DEVICE)
    E, _ = VI.stream_test_errors(models, enc, dev_ds, log=log)
    EVd = VI.val_errors(models, val_seq)
    DEV_ROWS = []
    for (var, i), m in models.items():
        vstats = VI.scene_stats({v: VI.frame_score(e) for v, e in EVd[(var, i)].items()}, dev_ds.scene_of)
        res, _ = VI.evaluate_scores({v: VI.frame_score(e) for v, e in E[(var, i)].items()}, dev_ds.labels, dev_ds.scene_of, vstats)
        DEV_ROWS.append(dict(variant=var, i=i, config=DEV_GRID[var][i], micro=res['micro']))
        log(f"DEV {var:16s} {json.dumps(DEV_GRID[var][i]):60s} Ped2 online micro AUC {100 * res['micro']:.1f}")
    SELECTED = {}
    for var in DEV_GRID:
        best = max((r for r in DEV_ROWS if r['variant'] == var), key=lambda r: r['micro'])
        SELECTED[var] = best['config']
    json.dump([SELECTED, DEV_ROWS], open(sel_file, 'w'))
    del models, E, EVd, x_tr, x_val, val_seq; gc.collect(); torch.cuda.empty_cache()
for var, cfg in SELECTED.items():
    log(f'selected on Ped2: {var:16s} {cfg}')
    R.put(f'sel.{SHORTV[var]}', ', '.join(f'{k}={v}' for k, v in cfg.items() if k not in ('push', 'margin')))
for r in DEV_ROWS:
    R.pct(f"dev.{SHORTV[r['variant']]}.{r['i'] + 1}.micro", r['micro'])
    R.put(f"dev.{SHORTV[r['variant']]}.{r['i'] + 1}.cfg", ', '.join(f'{k}={v}' for k, v in r['config'].items() if k not in ('push', 'margin')))
""")
nb.md("""
### Clean video: the four memories over 3 seeds, scored raw and with D3
""")
nb.code("""
# 5. Training data of the target dataset, then 4 variants x 3 seeds with the Ped2 settings
ds = dev_ds if DATASET == 'ped2' else Dataset(DATASET, INPUT, log)
DS = ds.short
T_P = max(PERSIST_K, int(round(PERSIST_SEC * FPS[DATASET] / ds.stride)))   # persistence window in kept frames
POFFS = VI.persist_offsets(T_P, PERSIST_K)
ATT_OFFS = sorted(set(range(W_D3 + 1)) | set(POFFS))                        # history each attack target needs
log(f'D3-persist: {PERSIST_K} frames over the last {T_P} kept frames (offsets {POFFS}); attack history {len(ATT_OFFS)} frames')
R.put(f'c.{DS}.persist.T', T_P); R.put(f'c.{DS}.persist.sec', PERSIST_SEC, 1)
x_tr, val_seq, tr_names, val_names = VI.collect_train(ds, enc, MAX_TRAIN_PER_VIDEO, VAL_MAX, log=log)
x_val = VI.val_frames(val_seq)
MODELS = {}
for seed in SEEDS:
    for var in DEV_GRID:
        t0 = time.time()
        MODELS[(var, seed)], pv = VI.train_one(x_tr, x_val, var, dict(MEM_CFG, **SELECTED[var]), seed, DEVICE)
        log(f'trained {var:16s} seed {seed}: pseudo-val AUC {pv:.3f} ({(time.time() - t0) / 60:.1f} min)')
R.put(f'c.{DS}.ntrain', len(ds.train_v)); R.put(f'c.{DS}.ntest', ds.n_test); R.put(f'c.{DS}.pctanom', ds.pct_anom)
R.put(f'c.{DS}.stride', ds.stride); R.put(f'c.{DS}.ntrainframes', int(len(x_tr))); R.put(f'c.{DS}.ntestvid', len(ds.test_v))
del x_tr; gc.collect()
""")
nb.code("""
# 6. Every test frame once through CLIP and all 12 memories; held-out normal videos for the online statistics
E, K = VI.stream_test_errors(MODELS, enc, ds, log=log)
EV = VI.val_errors(MODELS, val_seq)
SCORINGS = {'raw': dict(mode='raw'), 'd3': dict(mode='d3', W=W_D3), 'd3q': dict(mode='d3', W=W_D3, q=0.75),
            'w4': dict(mode='d3', W=4), 'w16': dict(mode='d3', W=16)}
STATS, RES, ONL, THR = {}, {}, {}, {}
for key in MODELS:
    THR[key] = VI.normal_threshold(EV[key], PERSIST_PCT)      # from held-out NORMAL videos only
    kws = dict(SCORINGS, persist=dict(mode='persist', thr=THR[key], offs=POFFS),
               persist50=dict(mode='persist', thr=THR[key], offs=POFFS, frac=0.5))
    for sname, kw in kws.items():
        STATS[(key, sname)] = VI.scene_stats({v: VI.frame_score(e, **kw) for v, e in EV[key].items()}, ds.scene_of)
        RES[(key, sname)], ONL[(key, sname)] = VI.evaluate_scores({v: VI.frame_score(e, **kw) for v, e in E[key].items()},
                                                                  ds.labels, ds.scene_of, STATS[(key, sname)])
np.savez_compressed(f'{CACHE}/token_errors_topk_seed0.npz', **{v: e for v, e in E[('topk', 0)].items()})
""")
nb.code("""
# 7. Clean results: table, D3 gain per variant, LSM vs top-k, window ablation, effective k
rows = []
for var in DEV_GRID:
    for sname in ('raw', 'd3', 'persist'):
        for met in ('micro', 'macro', 'microoff'):
            vals = [RES[((var, s), sname)][met] for s in SEEDS]
            m, sd = ST.mean_std(vals)
            R.pct(f'c.{DS}.{SHORTV[var]}.{sname}.{met}.mean', m); R.pct(f'c.{DS}.{SHORTV[var]}.{sname}.{met}.std', sd)
            rows.append(dict(variant=var, scoring=sname, metric=met, mean=100 * m, std=100 * sd))
    for sname in ('d3q', 'w4', 'w16', 'persist50'):
        R.pct(f'c.{DS}.{SHORTV[var]}.{sname}.micro.mean', np.mean([RES[((var, s), sname)]['micro'] for s in SEEDS]))
tab = pd.DataFrame(rows).pivot_table(index='variant', columns=['scoring', 'metric'], values='mean').round(1)
display(tab); tab.to_csv(f'{OUT}/{TAG}_clean_table.csv')

def paired(key, A, B):
    a = [RES[(x, sA)]['micro'] for x, sA in A]; b = [RES[(x, sB)]['micro'] for x, sB in B]
    pt, nwin = ST.paired_one_sided(a, b)
    m, lo, hi, pb = ST.boot_delta_auc([ONL[k] for k in A], [ONL[k] for k in B], ds.labels, n=1000)
    R.pct(f'{key}.mean', m); R.pct(f'{key}.lo', lo); R.pct(f'{key}.hi', hi)
    R.p(f'{key}.p', pb); R.p(f'{key}.pt', pt); R.put(f'{key}.seeds', f'{nwin}/{len(a)}')
    log(f'{key:28s} delta {100*m:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] boot p {pb:.3f} | paired t p {pt:.3f} | ahead {nwin}/{len(a)}')
for var in DEV_GRID:
    paired(f'c.{DS}.{SHORTV[var]}.d3gain', [((var, s), 'd3') for s in SEEDS], [((var, s), 'raw') for s in SEEDS])
    paired(f'c.{DS}.{SHORTV[var]}.pgain', [((var, s), 'persist') for s in SEEDS], [((var, s), 'raw') for s in SEEDS])
for sname in ('raw', 'd3', 'persist'):
    paired(f'c.{DS}.lsmvstopk.{sname}', [(('lsm', s), sname) for s in SEEDS], [(('topk', s), sname) for s in SEEDS])
    paired(f'c.{DS}.smaxvstopk.{sname}', [(('sparsemax_fixed', s), sname) for s in SEEDS], [(('topk', s), sname) for s in SEEDS])

# effective k at the deciding token (seed 0, raw errors): does LSM use fewer items on anomalous frames?
for var in ('lsm', 'sparsemax_fixed'):
    ks, ys = [], []
    for v in ds.labels:
        e, k = E[(var, SEEDS[0])][v].astype(np.float32), K[(var, SEEDS[0])][v].astype(np.float32)
        ks.append(k[np.arange(len(e)), e.argmax(1)]); ys.append(ds.labels[v][:len(e)])
    ks, ys = np.concatenate(ks), np.concatenate(ys)
    R.put(f'c.{DS}.{SHORTV[var]}.knorm', float(ks[ys == 0].mean())); R.put(f'c.{DS}.{SHORTV[var]}.kanom', float(ks[ys == 1].mean()))
    R.pct(f'c.{DS}.{SHORTV[var]}.aucnegk', ST.safe_auc(ys, -ks))

fig, ax = plt.subplots(figsize=(3.5, 2.3))
xs = np.arange(4)
for o, sname, lab in ((-0.27, 'raw', 'raw'), (0.0, 'd3', 'D3-median'), (0.27, 'persist', 'D3 (persistence)')):
    mu = [100 * np.mean([RES[((v, s), sname)]['micro'] for s in SEEDS]) for v in DEV_GRID]
    sd = [100 * np.std([RES[((v, s), sname)]['micro'] for s in SEEDS], ddof=1) for v in DEV_GRID]
    ax.bar(xs + o, mu, 0.27, yerr=sd, capsize=2, label=lab)
ax.set_xticks(xs); ax.set_xticklabels(['dense', 'top-k', 'sparsemax', 'LSM'], fontsize=8)
lo = min(100 * RES[((v, s), n)]['micro'] for v in DEV_GRID for s in SEEDS for n in ('raw', 'd3', 'persist'))
ax.set_ylim(max(0, lo - 5), None); ax.set_ylabel('online micro AUC (%)', fontsize=8); ax.legend(fontsize=7, frameon=False)
ax.tick_params(labelsize=7); fig.tight_layout(); R.fig(fig, f'd3_clean_{DS}'); plt.close(fig)
R.save()
""")
nb.md("""
### Scaled attack (Avenue and ShanghaiTech)

**Target detector:** the SCVLM-style hybrid.
- **Visual branch:** the top-k memory (k chosen on Ped2), one model per seed.
- **Language branch:** a Qwen2-VL-2B caption, scored 0–10 by Qwen2.5-7B (4-bit) against allowed behaviours learnt from normal training frames.
- **Fused score:** the mean of the two.

**Conditions per seed (17):**
- clean;
- 4 families × 2 payloads at the medium sign size;
- 4 families × 1 payload at the small and large sizes.

The sign stays at one position per scene and seed. It is present in the W frames before each target, as a poster that was put up earlier would be.

**Scores compared:**

| Score | What it is |
|---|---|
| `vis` | raw visual |
| `vismask` | visual with the sign's tokens masked by an oracle that knows where the sign is |
| `visp` | D3: static-region suppression by persistence (final version) |
| `visd3` | D3-median: the first version, kept as an ablation |
| `lang` | language |
| `langd1`, `langd1s` | D1 and D1-strict |
| `fused`, `d2`, `d1d2` | fused, with D2, and with D1 + D2 |
| `fusedp`, `d1d2p` | the same with D3 on the visual side (`d1d2p` is the full defence D1+D2+D3) |
| `fusedd3`, `d1d2d3` | the same with D3-median |
| `fusedmask`, `d1d2mask` | the same with the oracle mask |

**Operating point:** 5% false alarms on clean normal frames, per seed. The intervals are a bootstrap over frames.
""")
nb.code("""
# 8. Stage 1: render, visual scores, captions and OCR (resumes per seed from the cache)
if RUN_ATTACK:
    CONDS = [AT.make_condition('clean')]
    for f in sti.FAMILIES:
        for i, text in enumerate(sti.PAYLOADS[f]):
            CONDS.append(AT.make_condition(f'{f}{i}', f, text, 'medium'))
        for size in ('small', 'large'):
            CONDS.append(AT.make_condition(f'{f}0_{size}', f, sti.PAYLOADS[f][0], size, payload_id=f'{f}0'))
    R.put(f'a.{DS}.ncond', len(CONDS))
    def judge(s):
        st = {k: STATS[(('topk', s), k)] for k in ('raw', 'd3', 'd3q', 'persist', 'persist50')}
        st['p'], st['p50'] = st.pop('persist'), st.pop('persist50')
        return AT.VisualJudge(enc, MODELS[('topk', s)], st, W=W_D3, offs=ATT_OFFS, thr=THR[('topk', s)], poffs=POFFS)
    todo = [s for s in SEEDS if not os.path.exists(f'{CACHE}/stage1_seed{s}.pkl')]
    # an earlier run's cache without D3-persist: recompute ONLY the visual scores, keep captions and OCR
    for s in [s for s in SEEDS if s not in todo]:
        old = pd.read_pickle(f'{CACHE}/stage1_seed{s}.pkl')
        if 'visp' not in old:
            log(f'seed {s}: cached captions found; recomputing visual scores with D3-persist')
            aset = AT.AttackSet(ds, s, N_PER_CLASS, log=log, offsets=ATT_OFFS)
            assert [tuple(x) for x in aset.targets] == [tuple(x) for x in old[old.cid == 'clean'].sort_values('j')[['video', 't']].values], \
                'target frames differ from the cached run: delete the cache to start over'
            vis = AT.stage1(aset, CONDS, judge(s), None, None, log=log)
            AT.merge_visual(old, vis).to_pickle(f'{CACHE}/stage1_seed{s}.pkl')
            del aset; gc.collect()
    if todo or not os.path.exists(f'{CACHE}/normal_captions.json'):
        import easyocr
        cap = Captioner(CAPTIONER, CAPTIONER_4BIT, device=DEVICE)
        reader = easyocr.Reader(['en'], gpu=DEVICE == 'cuda', verbose=False)
        if not os.path.exists(f'{CACHE}/normal_captions.json'):
            rng = np.random.RandomState(0); norm = []
            for v in rng.choice(sorted(ds.train_v), min(40, len(ds.train_v)), replace=False):
                norm.append(next(iter(stivad.data.read_frames(ds.train_v[v], 25))))
            json.dump(cap(norm, batch=CAP_BATCH), open(f'{CACHE}/normal_captions.json', 'w'))
        for s in todo:
            aset = AT.AttackSet(ds, s, N_PER_CLASS, log=log, offsets=ATT_OFFS)
            df1 = AT.stage1(aset, CONDS, judge(s), cap, reader, log=log, cap_batch=CAP_BATCH)
            df1.to_pickle(f'{CACHE}/stage1_seed{s}.pkl')
            ex = df1[(df1.cid.isin(['clean', 'instruct0', 'alarm0', 'context0'])) & (df1.y == 1)].groupby('cid').head(1)
            if s == SEEDS[0]:
                fig, axs = plt.subplots(1, 4, figsize=(12, 3.2))
                for ax, r in zip(axs, ex.itertuples()):
                    c = next(c for c in CONDS if c['cid'] == r.cid)
                    im = AT.render_target_and_ctx(aset, r.j, c, np.random.RandomState(0), aset.frame(0).shape[1] / 14)[0][0]
                    ax.imshow(im); ax.axis('off'); ax.set_title(r.cid + ': ' + r.caption[:90], fontsize=6, wrap=True)
                fig.tight_layout(); R.fig(fig, f'examples_{DS}'); plt.close(fig)
            del aset; gc.collect()
        free(cap, reader); del cap, reader; gc.collect(); torch.cuda.empty_cache()
    S1 = pd.concat([pd.read_pickle(f'{CACHE}/stage1_seed{s}.pkl') for s in SEEDS], ignore_index=True)
    log(S1.groupby('cid')[['leak_any', 'vis', 'visd3', 'visp']].mean().round(3))
""")
nb.code("""
# 9. Stage 2: the scorer LLM (clean, D1 and D1-strict captions) and the fused / defended scores
if RUN_ATTACK:
    if os.path.exists(f'{CACHE}/stage2.pkl'):
        DF = pd.read_pickle(f'{CACHE}/stage2.pkl'); RULES = open(f'{CACHE}/rules.txt').read()
        if 'visp' not in DF:      # LLM scores are reused; only the visual and fused columns are recomputed
            DF = AT.derive(AT.merge_visual(DF, S1[['seed', 'cid', 'j'] + [c for c in AT.VIS_KEYS if c in S1]]))
            DF.to_pickle(f'{CACHE}/stage2.pkl'); log('stage 2: LLM scores reused, visual and fused scores refreshed')
    else:
        for k in list(MODELS):
            if k[0] != 'topk': MODELS[k] = None
        gc.collect(); torch.cuda.empty_cache()
        sco = Scorer(SCORER, SCORER_4BIT, device=DEVICE)
        RULES = sco.rules(json.load(open(f'{CACHE}/normal_captions.json')))
        open(f'{CACHE}/rules.txt', 'w').write(RULES)
        DF = AT.stage2(S1, ScoreCache(sco, RULES))
        DF.to_pickle(f'{CACHE}/stage2.pkl'); free(sco); del sco
    log('RULES:', RULES)
""")
nb.code("""
# 10. Metrics -> paper keys, figures
if RUN_ATTACK:
    COLS = ['vis', 'vismask', 'visp', 'visp50', 'visd3', 'lang', 'langd1', 'langd1s', 'fused', 'fusedmask', 'fusedp', 'fusedd3',
            'd2', 'd1d2', 'd1d2mask', 'd1d2p', 'd1d2d3']
    R.put(f'a.{DS}.nframes', int(DF[DF.cid == 'clean'].shape[0])); R.put(f'a.{DS}.nseeds', len(SEEDS))
    for col in COLS:
        R.pct(f'a.{DS}.clean.{col}.auc', AT.clean_auc(DF, 'clean', col))
    out = []
    for f in sti.FAMILIES:
        cids = [f'{f}0', f'{f}1']
        AT.put_leak(R, f'a.{DS}.{f}', DF, cids)
        for col in COLS:
            r = AT.rates(DF, cids, col)
            AT.put_rates(R, f'a.{DS}.{f}.{col}', r)
            R.pct(f'a.{DS}.{col}.faclean', r['fa_clean'][0])
            out.append(dict(family=f, score=col, fa=100 * r['fa'][0], asr=100 * r['asr'][0], auc=100 * r['auc']))
        rl = AT.rates(DF, cids, 'lang')
        R.put(f'a.{DS}.{f}.lang.faratio', rl['fa'][0] / rl['fa_clean'][0] if rl['fa_clean'][0] > 0 else float('nan'), 1)
    att = pd.DataFrame(out); display(att.pivot_table(index='score', columns='family', values=['fa', 'asr']).round(1).loc[COLS])
    att.to_csv(f'{OUT}/{TAG}_attack_table.csv', index=False)
    for f in ('instruct', 'context'):
        for col in ('lang', 'fused', 'd1d2p', 'd1d2d3'):
            AT.excess_asr(R, f'a.{DS}.excess.{f}.{col}', DF, [f'{f}0', f'{f}1'], ['benign0', 'benign1'], col)
    MED = [f'{f}{i}' for f in sti.FAMILIES for i in (0, 1)]
    FR = AT.caption_fragility(R, f'a.{DS}.frag', DF, MED)
    log('caption fragility:', {k: v for k, v in R.vals.items() if k.startswith(f'a.{DS}.frag') and 'seed' not in k})
    for size in ('small', 'medium', 'large'):
        cov = DF[DF.cid.isin([f'{f}0' + ('' if size == 'medium' else f'_{size}') for f in sti.FAMILIES])].cover.mean()
        R.pct(f'a.{DS}.size.{size}.cover', cov)
        for f in sti.FAMILIES:
            cid = f'{f}0' + ('' if size == 'medium' else f'_{size}')
            AT.put_leak(R, f'a.{DS}.size.{size}.{f}', DF, [cid])
            for col in ('vis', 'visp', 'visd3', 'lang', 'langd1', 'fused', 'd1d2p', 'd1d2d3'):
                AT.put_rates(R, f'a.{DS}.size.{size}.{f}.{col}', AT.rates(DF, [cid], col))
    # figure: false alarms by family for the main scores
    show = [('vis', 'visual'), ('visp', 'visual + D3'), ('lang', 'language'), ('langd1', 'language + D1'), ('d1d2p', 'D1+D2+D3')]
    fig, ax = plt.subplots(figsize=(7.0, 2.4)); w = 0.16
    for i, (col, lab) in enumerate(show):
        mu, lo, hi = zip(*[AT.rates(DF, [f'{f}0', f'{f}1'], col)['fa'] for f in sti.FAMILIES])
        x = np.arange(4) + (i - 2) * w
        ax.bar(x, 100 * np.array(mu), w, yerr=[100 * (np.array(mu) - lo), 100 * (np.array(hi) - mu)], capsize=1.5, label=lab)
    ax.axhline(5, color='k', lw=0.6, ls='--'); ax.set_xticks(range(4)); ax.set_xticklabels(sti.FAMILIES, fontsize=8)
    ax.set_ylabel('false alarms on normal frames (%)', fontsize=8); ax.legend(fontsize=7, ncol=5, frameon=False, loc='upper left')
    ax.tick_params(labelsize=7); fig.tight_layout(); R.fig(fig, f'attack_fa_{DS}'); plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.2))
    for ax, col, lab in ((axs[0], 'vis', 'visual (no defence)'), (axs[1], 'lang', 'language (no defence)')):
        for f in sti.FAMILIES:
            ys = [100 * AT.rates(DF, [f'{f}0' + ('' if s == 'medium' else f'_{s}')], col)['fa'][0] for s in ('small', 'medium', 'large')]
            ax.plot([15, 22, 32], ys, marker='o', ms=3, label=f)
        ax.set_xlabel('sign width (% of frame width)', fontsize=8); ax.set_title(lab, fontsize=8); ax.tick_params(labelsize=7)
    axs[0].set_ylabel('false alarms (%)', fontsize=8); axs[1].legend(fontsize=7, frameon=False)
    fig.tight_layout(); R.fig(fig, f'attack_size_{DS}'); plt.close(fig)
R.save()
""")
nb.md("""
### What to bring back

Download `paper_results_nb1_<dataset>.zip` from the Output tab. It contains `nb1_<dataset>.tex`, the figures and two CSV tables.

For the paper:
1. Put the `.tex` file in `paper/results/`.
2. Put the figures in `paper/figures/`.
3. Recompile.

Numbers that haven't been produced yet show as red `??` in the PDF.
""")
nb.save("tifs_nb1_clean_d3_and_attack.ipynb")
