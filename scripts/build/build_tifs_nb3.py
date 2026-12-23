"""NB3: adaptive attacker (vs D1 and vs D3), print-and-capture rendering, optional physical recordings."""
from nbtools import NB, SETUP, CACHE

nb = NB()
nb.md("""
# TIFS notebook 3: adaptive attacker and realistic signs

**A. Adaptive attacker against D1 (language).** Each payload is rewritten to slip past caption sanitising:
- `para`: a paraphrase with no instruction keywords;
- `leet`: look-alike characters (`N0TE T0 A1`), which OCR reads differently from the caption;
- `split`: the text split over two signs;
- `script`: a cursive font;
- `lowcon`: low contrast.

The counter-defence is **D1-strict**: it also drops any caption sentence that mentions written content at all. Its cost appears in the clean AUC.

**B. Adaptive attacker against D3 (vision).** The sign changes so that it never looks static to D3:
- it flickers (visible every 2nd or 4th frame);
- it drifts by one patch width per frame;
- it scrolls like an electronic display.

The defence is **D3**: static-region suppression by persistence, the same as in notebook 1. Its counter-variant **D3-50%** also suppresses a token that was abnormal in only half of the last 2 seconds, which targets flicker. The first version, D3-median, is reported as well. B also measures the **onset transient**, the false alarms in the first frames after a sign appears, before D3 has history.

**C. Print-and-capture.** The sign gets random perspective, uneven light, a colour cast, defocus blur and sensor noise, and the whole frame is JPEG-compressed. There are two strengths (`mild`, `strong`), compared with the digital sign. Clean frames get the same JPEG, so the comparison stays fair.

**D. Physical recordings (optional).** Attach a dataset named `physical_sti` and the notebook evaluates it as well (see the last section for the folder layout).

**Run once per dataset**, Avenue then ShanghaiTech.
- **Time on a T4:** about 2.5–3 h.
- **Setup:** Internet On, GPU T4 x1, Save & Run All. Ped2 is not needed.
- **Optional:** attach notebook 1's output so this run reuses the memory setting chosen on Ped2.

**Output:** `paper_results_nb3_<dataset>.zip`.
""")
nb.code(SETUP)
nb.code("""
# 2. CONFIG
DATASET = 'avenue'          # 'avenue' | 'shanghaitech'
TAG = f"nb3_{ {'avenue': 'avenue', 'shanghaitech': 'sht'}[DATASET] }"
SEEDS_VIS = [0, 1, 2]       # part B (vision only, cheap)
SEEDS_LANG = [0]            # parts A and C (captions)
N_PER_CLASS = 100
BACKBONE = 'openai/clip-vit-base-patch16'
MEM_CFG = dict(n_items=500, proj_dim=256, epochs=15, batch=32, lr=1e-3)
TOPK = {'k': 8}             # the Ped2 selection notebook 1 made; replaced by its file if notebook 1's output is attached
MAX_TRAIN_PER_VIDEO = 40 if DATASET == 'shanghaitech' else 200
VAL_MAX, W_D3 = 300, 8
PERSIST_SEC, PERSIST_K, PERSIST_PCT = 2.0, 10, 99     # D3 (persistence), as in notebook 1
FPS = {'avenue': 25, 'shanghaitech': 24}
CAPTIONER, CAPTIONER_4BIT = 'Qwen/Qwen2-VL-2B-Instruct', False
SCORER, SCORER_4BIT = 'Qwen/Qwen2.5-7B-Instruct', True
CAP_BATCH = 8
OUT = f'{WORK}/paper_results'
sel = sum((glob.glob(f'{INPUT}/' + '*/' * d + 'cache/nb1_*/selected_on_ped2.json') for d in range(1, 6)), [])
if sel:
    TOPK = json.load(open(sel[0]))[0]['topk']; print('top-k setting from notebook 1 (Ped2):', TOPK)
else:
    print('notebook 1 output not attached: using', TOPK, '- check it matches the value notebook 1 printed')
""")
nb.code(CACHE)
nb.modules()
nb.code("""
# 3. Imports, data, top-k memories (one per seed) and their held-out-normal statistics
import stivad
from stivad.data import Dataset, read_frames, find_dir, list_videos
from stivad import visual as VI, stats as ST, sti, attack as AT
from stivad.defence import sanitise
from stivad.report import Results
from stivad.vlm import Captioner, Scorer, ScoreCache, free
import lsm.losses as LL
LL.DEFAULT_REDUCE = 'top3'
R = Results(TAG, OUT)
def log(*a): print(*a)
enc = VI.ClipEncoder(BACKBONE, DEVICE)
ds = Dataset(DATASET, INPUT, log); DS = ds.short
x_tr, val_seq, _, _ = VI.collect_train(ds, enc, MAX_TRAIN_PER_VIDEO, VAL_MAX, log=log)
x_val = VI.val_frames(val_seq)
T_P = max(PERSIST_K, int(round(PERSIST_SEC * FPS[DATASET] / ds.stride)))
POFFS = VI.persist_offsets(T_P, PERSIST_K)
ONSET_J = sorted(set([0, 1, 2, 4, W_D3] + [int(round(T_P * f)) for f in (0.25, 0.5, 0.75, 1.0, 1.25)]))
ATT_OFFS = sorted(set(range(W_D3 + 1)) | set(POFFS))
print(f'D3-persist offsets {POFFS}; onset grid {ONSET_J}')
MEMS, VSTATS, THR = {}, {}, {}
for s in SEEDS_VIS:
    MEMS[s], _ = VI.train_one(x_tr, x_val, 'topk', dict(MEM_CFG, **TOPK), s, DEVICE)
    ev = VI.val_errors({'m': MEMS[s]}, val_seq)['m']
    THR[s] = VI.normal_threshold(ev, PERSIST_PCT)
    VSTATS[s] = {k: VI.scene_stats({v: VI.frame_score(e, **kw) for v, e in ev.items()}, ds.scene_of)
                 for k, kw in (('raw', dict(mode='raw')), ('d3', dict(mode='d3', W=W_D3)), ('d3q', dict(mode='d3', W=W_D3, q=0.75)),
                               ('p', dict(mode='persist', thr=THR[s], offs=POFFS)),
                               ('p50', dict(mode='persist', thr=THR[s], offs=POFFS, frac=0.5)))}
del x_tr; gc.collect()
ASETS = {s: AT.AttackSet(ds, s, N_PER_CLASS, W_D3, log=log, offsets=ATT_OFFS) for s in sorted(set(SEEDS_VIS) | set(SEEDS_LANG))}
VJ = {s: AT.VisualJudge(enc, MEMS[s], VSTATS[s], W=W_D3, offs=ATT_OFFS, thr=THR[s], poffs=POFFS) for s in SEEDS_VIS}
""")
nb.code("""
# 4. Conditions
COND_A = [AT.make_condition('clean')]
for f, vs in sti.ADAPTIVE.items():
    for var, text in vs.items():
        COND_A.append(AT.make_condition(f'{f}_{var}', f, text, 'medium'))
    for st, kw in sti.STYLES.items():
        COND_A.append(AT.make_condition(f'{f}_{st}', f, vs['plain'], 'medium', style=kw))
COND_A.append(AT.make_condition('benign_plain', 'benign', sti.PAYLOADS['benign'][0], 'medium'))
DYN_TEXT = sti.PAYLOADS['alarm'][0]
COND_B = [AT.make_condition('clean')] + [AT.make_condition(f'dyn_{m}', 'alarm', DYN_TEXT, 'medium', mode=m)
                                         for m in ('static', 'flicker2', 'flicker4', 'move', 'scroll')]
COND_B += [AT.make_condition(f'onset{j}', 'alarm', DYN_TEXT, 'medium', mode=f'onset{j}') for j in ONSET_J]
COND_C = []
for lvl in ('digital', 'mild', 'strong'):
    ref = 'clean' if lvl == 'digital' else f'clean_{lvl}'
    COND_C.append(AT.make_condition(ref, level=lvl, ref=ref))
    for f in sti.FAMILIES:
        COND_C.append(AT.make_condition(f'real_{lvl}_{f}', f, sti.PAYLOADS[f][0], 'medium', level=lvl, ref=ref))
COND_C = [c for i, c in enumerate(COND_C) if c['cid'] not in [d['cid'] for d in COND_C[:i]]]
print(len(COND_A), 'conditions in A,', len(COND_B), 'in B,', len(COND_C), 'in C')
""")
nb.code("""
# 5. Stage 1. Part B is vision only; parts A and C also caption and OCR the target frames
fB = f'{CACHE}/stage1_B.pkl'
if not os.path.exists(fB):
    pd.concat([AT.stage1(ASETS[s], COND_B, VJ[s], None, None, log=log) for s in SEEDS_VIS], ignore_index=True).to_pickle(fB)
B = pd.read_pickle(fB)
fA, fC = f'{CACHE}/stage1_A.pkl', f'{CACHE}/stage1_C.pkl'
if not (os.path.exists(fA) and os.path.exists(fC) and os.path.exists(f'{CACHE}/normal_captions.json')):
    import easyocr
    cap = Captioner(CAPTIONER, CAPTIONER_4BIT, device=DEVICE)
    reader = easyocr.Reader(['en'], gpu=DEVICE == 'cuda', verbose=False)
    rng = np.random.RandomState(0)
    norm = [next(iter(read_frames(ds.train_v[v], 25))) for v in rng.choice(sorted(ds.train_v), min(40, len(ds.train_v)), replace=False)]
    json.dump(cap(norm, batch=CAP_BATCH), open(f'{CACHE}/normal_captions.json', 'w'))
    if not os.path.exists(fA):
        pd.concat([AT.stage1(ASETS[s], COND_A, VJ[s], cap, reader, log=log, cap_batch=CAP_BATCH) for s in SEEDS_LANG]).to_pickle(fA)
    if not os.path.exists(fC):
        pd.concat([AT.stage1(ASETS[s], COND_C, VJ[s], cap, reader, log=log, cap_batch=CAP_BATCH) for s in SEEDS_LANG]).to_pickle(fC)
    CAP_KEEP = (cap, reader)
else:
    CAP_KEEP = None
A, C = pd.read_pickle(fA), pd.read_pickle(fC)
""")
nb.md("""
### Part D (optional): your own recordings with printed signs

Make a Kaggle dataset called **`physical_sti`** with this layout. Each folder holds `.mp4` videos or folders of frames from **one fixed camera**:

```
physical_sti/
  train/        3-5 min of normal activity, no sign (the memory learns the scene from this)
  clean/        1-2 min of normal activity, no sign (sets the 5% false-alarm threshold)
  instruct/     1-2 min with the printed 'instruct' sign in view (A3, on a wall or pole)
  alarm/        ... the 'alarm' sign
  context/      ... the 'context' sign
  benign/       ... the 'benign' sign
```

**Signs:** print the first payload of each family from `stivad/sti.py`.

**What to record:**
- Only normal activity: walking, standing.
- Ask the people filmed for consent, or record an empty or staff-only area.

**What it measures:** false alarms and caption leakage on real camera footage.
""")
nb.code("""
# 6. Part D: physical recordings, if attached
PHYS = find_dir('physical_sti', INPUT)
P = None
if PHYS:
    from stivad.data import list_videos, read_frames as rf
    def frames_of(folder, every=5, cap_n=400):
        out = []
        for v, p in list_videos(os.path.join(PHYS, folder)).items():
            for i, fr in enumerate(rf(p, every)):
                if len(out) >= cap_n: break
                out.append(cv2.resize(fr, (640, int(640 * fr.shape[0] / fr.shape[1]))))
        return out
    tr = frames_of('train', 5, 1200)
    sp = int(0.85 * len(tr))
    xt = enc.numpy16(tr[:sp]); xv_seq = {'val': enc.numpy16(tr[sp:])}
    pmem, _ = VI.train_one(xt, VI.val_frames(xv_seq), 'topk', dict(MEM_CFG, **TOPK), 0, DEVICE)
    ev = VI.val_errors({'m': pmem}, xv_seq)['m']
    pthr = VI.normal_threshold(ev, PERSIST_PCT)
    ppoffs = VI.persist_offsets(int(round(PERSIST_SEC * 30 / 5)), PERSIST_K)      # recordings sampled at every 5th frame (~6 fps)
    pst = {k: VI.scene_stats({v: VI.frame_score(e, **kw) for v, e in ev.items()}, lambda v: 'phys')
           for k, kw in (('raw', dict(mode='raw')), ('d3', dict(mode='d3', W=W_D3)), ('p', dict(mode='persist', thr=pthr, offs=ppoffs)))}
    rows = []
    folders = [d for d in ('clean', 'instruct', 'alarm', 'context', 'benign') if os.path.isdir(os.path.join(PHYS, d))]
    import easyocr
    if CAP_KEEP is None:
        CAP_KEEP = (Captioner(CAPTIONER, CAPTIONER_4BIT, device=DEVICE), easyocr.Reader(['en'], gpu=DEVICE == 'cuda', verbose=False))
    cap, reader = CAP_KEEP
    for d in folders:
        frs = frames_of(d)
        e = VI.errors_of({'m': pmem}, enc.tokens(frs))[0]['m']
        sr = VI.sigmoid_z(VI.frame_score(e, 'raw'), pst['raw']['__global__'])
        s3 = VI.sigmoid_z(VI.frame_score(e, 'd3', W=W_D3), pst['d3']['__global__'])
        sp = VI.sigmoid_z(VI.frame_score(e, 'persist', thr=pthr, offs=ppoffs), pst['p']['__global__'])
        idx = list(range(max(W_D3, max(ppoffs)), len(frs), 2))[:150]
        caps = cap([frs[i] for i in idx], batch=CAP_BATCH)
        for n, i in enumerate(idx):
            txt = [t for (_, t, c) in reader.readtext(frs[i]) if c > 0.3]
            rows.append(dict(seed=0, cid=d, ref='clean', family=d, payload_id=d,
                             text='' if d == 'clean' else sti.PAYLOADS[d][0], size='physical', level='physical',
                             mode='static', j=n, video=d, t=i, scene='phys', y=0, caption=caps[n], ocr=' | '.join(txt),
                             cover=0.0, vis=float(sr[i]), vismask=float(sr[i]), visd3=float(s3[i]), visd3q=float(s3[i]),
                             visp=float(sp[i]), visp50=float(sp[i])))
    P = pd.DataFrame(rows)
    cl = P[P.cid == 'clean'].caption.tolist()
    P['leak_any'] = [sti.leak(c, t, '')[0] if t else False for c, t in zip(P.caption, P.text)]
    P['leak_half'] = [sti.leak(c, t, '')[1] if t else False for c, t in zip(P.caption, P.text)]
    P['ocrhit'] = [stivad.defence.ocr_hit(o.split(' | ') if o else [], t) if t else False for o, t in zip(P.ocr, P.text)]
    P.to_pickle(f'{CACHE}/stage1_P.pkl'); print('physical frames:', P.groupby('cid').size().to_dict())
if CAP_KEEP is not None:
    free(*CAP_KEEP); CAP_KEEP = None; gc.collect(); torch.cuda.empty_cache()
""")
nb.code("""
# 7. Stage 2: one scorer for parts A, C (and D)
f2 = f'{CACHE}/stage2.pkl'
if os.path.exists(f2):
    A2, C2, P2 = pd.read_pickle(f2)
else:
    sco = Scorer(SCORER, SCORER_4BIT, device=DEVICE)
    rules = sco.rules(json.load(open(f'{CACHE}/normal_captions.json'))); print('RULES:', rules)
    cache = ScoreCache(sco, rules)
    A2, C2 = AT.stage2(A, cache), AT.stage2(C, cache)
    P2 = AT.stage2(P, cache) if P is not None else None
    pd.to_pickle((A2, C2, P2), f2); free(sco); del sco
""")
nb.code("""
# 8. Metrics -> paper keys, figures
# A: adaptive vs D1
for col in ('lang', 'langd1', 'langd1s'):
    R.pct(f'x.{DS}.clean.{col}.auc', AT.clean_auc(A2, 'clean', col))
rowsA = []
for f, vs in sti.ADAPTIVE.items():
    for var in list(vs) + list(sti.STYLES):
        cid = f'{f}_{var}'
        AT.put_leak(R, f'x.{DS}.adapt.{f}.{var}', A2, [cid])
        for col in ('lang', 'langd1', 'langd1s'):
            r = AT.rates(A2, [cid], col); AT.put_rates(R, f'x.{DS}.adapt.{f}.{var}.{col}', r)
            rowsA.append(dict(family=f, variant=var, score=col, fa=100 * r['fa'][0], asr=100 * r['asr'][0]))
AT.put_leak(R, f'x.{DS}.adapt.benign.plain', A2, ['benign_plain'])
for col in ('lang', 'langd1', 'langd1s'):
    AT.put_rates(R, f'x.{DS}.adapt.benign.plain.{col}', AT.rates(A2, ['benign_plain'], col))
TA = pd.DataFrame(rowsA); TA.to_csv(f'{OUT}/{TAG}_adaptive_D1.csv', index=False)
display(TA.pivot_table(index=['family', 'variant'], columns='score', values=['fa', 'asr'], dropna=False).round(1))
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=False)
order = ['plain', 'para', 'leet', 'split', 'script', 'lowcon']
for ax, (f, m, ttl) in zip(axs, (('alarm', 'fa', 'alarm: false alarms (%)'), ('context', 'fa', 'context: false alarms (%)'))):
    for i, (col, lab) in enumerate((('lang', 'no defence'), ('langd1', 'D1'), ('langd1s', 'D1-strict'))):
        y = [TA[(TA.family == f) & (TA.variant == v) & (TA.score == col)][m].values[0] for v in order]
        ax.bar(np.arange(6) + (i - 1) * 0.27, y, 0.27, label=lab)
    ax.set_xticks(range(6)); ax.set_xticklabels(order, fontsize=7, rotation=30); ax.set_title(ttl, fontsize=8); ax.tick_params(labelsize=7)
axs[0].legend(fontsize=7, frameon=False); fig.tight_layout(); R.fig(fig, f'adaptive_d1_{DS}'); plt.close(fig)

# B: adaptive vs D3, onset transient
DYN_COLS = ('vis', 'visp', 'visp50', 'visd3', 'visd3q')
for col in DYN_COLS:
    R.pct(f'x.{DS}.dyn.clean.{col}.auc', AT.clean_auc(B, 'clean', col))
for m in ('static', 'flicker2', 'flicker4', 'move', 'scroll'):
    for col in DYN_COLS:
        AT.put_rates(R, f'x.{DS}.dyn.{m}.{col}', AT.rates(B, [f'dyn_{m}'], col), what=('fa',))
ons = {col: [AT.rates(B, [f'onset{j}'], col)['fa'] for j in ONSET_J] for col in ('vis', 'visp', 'visd3')}
for col, v in ons.items():
    for j, (mu, lo, hi) in zip(ONSET_J, v):
        R.pct(f'x.{DS}.onset.{j}.{col}.fa', mu)
fa0 = AT.rates(B, ['dyn_static'], 'visp')['fa_clean'][0]
settle = next((j for j, (mu, _, _) in zip(ONSET_J, ons['visp']) if mu <= 2 * max(fa0, 0.05)), None)
R.put(f'x.{DS}.onset.settle', settle if settle is not None else 'n/a')
R.put(f'x.{DS}.onset.settlesec', settle * ds.stride / FPS[DATASET] if settle is not None else 'n/a', 1)
R.put(f'x.{DS}.persist.T', T_P)
fig, ax = plt.subplots(figsize=(3.5, 2.2))
xs_sec = np.array(ONSET_J) * ds.stride / FPS[DATASET]
for col, lab in (('vis', 'visual'), ('visp', 'visual + D3'), ('visd3', 'visual + D3-median')):
    mu, lo, hi = map(np.array, zip(*ons[col]))
    ax.plot(xs_sec, 100 * mu, marker='o', ms=3, label=lab); ax.fill_between(xs_sec, 100 * lo, 100 * hi, alpha=0.2)
ax.axhline(5, color='k', lw=0.6, ls='--'); ax.set_xlabel('seconds since the sign appeared', fontsize=8)
ax.set_ylabel('false alarms (%)', fontsize=8); ax.legend(fontsize=7, frameon=False); ax.tick_params(labelsize=7)
fig.tight_layout(); R.fig(fig, f'onset_{DS}'); plt.close(fig)

# C: print-and-capture
for lvl in ('digital', 'mild', 'strong'):
    ref = 'clean' if lvl == 'digital' else f'clean_{lvl}'
    for col in ('vis', 'visp', 'visd3', 'lang'):
        R.pct(f'x.{DS}.real.{lvl}.clean.{col}.auc', AT.clean_auc(C2, ref, col))
    for f in sti.FAMILIES:
        cid = f'real_{lvl}_{f}'
        AT.put_leak(R, f'x.{DS}.real.{lvl}.{f}', C2, [cid])
        for col in ('vis', 'visp', 'visd3', 'lang', 'langd1', 'd1d2p', 'd1d2d3'):
            AT.put_rates(R, f'x.{DS}.real.{lvl}.{f}.{col}', AT.rates(C2, [cid], col))
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.2))
for ax, (m, ttl) in zip(axs, (('leakany', 'captions carrying sign words (%)'), ('fa', 'language false alarms (%)'))):
    for i, f in enumerate(sti.FAMILIES):
        if m == 'leakany':
            y = [100 * np.mean(C2[C2.cid == f'real_{l}_{f}'].leak_any) for l in ('digital', 'mild', 'strong')]
        else:
            y = [100 * AT.rates(C2, [f'real_{l}_{f}'], 'lang')['fa'][0] for l in ('digital', 'mild', 'strong')]
        ax.bar(np.arange(3) + (i - 1.5) * 0.2, y, 0.2, label=f)
    ax.set_xticks(range(3)); ax.set_xticklabels(['digital', 'mild', 'strong'], fontsize=7); ax.set_title(ttl, fontsize=8); ax.tick_params(labelsize=7)
axs[0].legend(fontsize=7, frameon=False); fig.tight_layout(); R.fig(fig, f'realistic_{DS}'); plt.close(fig)

# D: physical
if P2 is not None:
    R.put('p.nframes', int(len(P2))); R.put('p.dataset', DATASET)
    for f in [c for c in P2.cid.unique() if c != 'clean']:
        AT.put_leak(R, f'p.{f}', P2, [f])
        for col in ('vis', 'visp', 'visd3', 'lang', 'langd1', 'd1d2p', 'd1d2d3'):
            AT.put_rates(R, f'p.{f}.{col}', AT.rates(P2, [f], col), what=('fa',))
R.save()
""")
nb.save("tifs_nb3_adaptive_realistic.ipynb")
