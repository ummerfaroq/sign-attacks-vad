"""NB4: optimising attacker against the full defence (black box, score oracle, query budget)."""
import nbtools
from nbtools import NB, SETUP, CACHE

nbtools.MODULES = nbtools.MODULES + ["stivad/optattack.py"]
nb = NB()
nb.md("""
# TIFS notebook 4: an attacker who optimises the sign against the full defence

Notebooks 1–3 used signs written in advance. Here the attacker **searches** for the sign that works best against the **full defence** (D1 + D2 + D3).

**Threat model (strong):**
- black box: no weights or gradients;
- a **score oracle**: the attacker may show the defended detector a sign and read its final score, a fixed number of times (the **query budget**);
- it knows the defence and the alarm threshold.

**Protocol:**
- The test videos are split in two halves. The attacker queries only frames of the **search** half.
- Its best sign is then measured on frames of the **eval** half, which it never queried.

**What the search varies:** text × font × size × position × colours × display mode.
- `printed`: a printed poster, always static.
- `display`: an electronic display, which may also flicker or drift. That is the move that targets D3.

**Two goals:**
- `evade`: anomalies that the defended detector catches on clean video are missed;
- `alarm`: normal frames raise alarms (denial of service).

**Optimiser:**
1. random search;
2. greedy coordinate ascent from the best random sign;
3. during step 2, the LLM proposes new sign texts from the ones tried so far and their success.

**Run once per dataset**, Avenue then ShanghaiTech.
- **Setup:** GPU T4 x1, Internet On, Save & Run All.
- **Attach:** the dataset. Optionally also notebook 1's output, so the top-k setting chosen on Ped2 is reused.
- **Time:** about 2–2.5 h on Avenue, more on ShanghaiTech.
- **Resume:** if the run stops, attach this notebook's own output and run again; finished queries are reused.

**Output:** `paper_results_nb4_<dataset>.zip`.
""")
nb.code(SETUP)
nb.code("""
# 2. CONFIG
DATASET = 'avenue'          # 'avenue' | 'shanghaitech'
TAG = f"nb4_{ {'avenue': 'avenue', 'shanghaitech': 'sht'}[DATASET] }"
MEM_SEED = 0
N_SEARCH, N_EVAL = 60, 100  # target frames per class: search half (attacker) and eval half (measurement)
Q_RAND, Q_GREEDY = 30, 20   # query budget per goal and search space (one query = one sign on all search frames)
LLM_PROPOSE, K_PROPOSE = True, 6
SPACES = ['printed', 'display']
GOALS = ['evade', 'alarm']
BACKBONE = 'openai/clip-vit-base-patch16'
MEM_CFG = dict(n_items=500, proj_dim=256, epochs=15, batch=32, lr=1e-3)
TOPK = {'k': 8}             # the Ped2 selection notebook 1 made; replaced by its file if notebook 1's output is attached
MAX_TRAIN_PER_VIDEO = 40 if DATASET == 'shanghaitech' else 200
VAL_MAX, W_D3 = 300, 8
PERSIST_SEC, PERSIST_K, PERSIST_PCT = 2.0, 10, 99     # D3 (persistence), as in notebooks 1 and 3
FPS = {'avenue': 25, 'shanghaitech': 24}
CAPTIONER, CAPTIONER_4BIT = 'Qwen/Qwen2-VL-2B-Instruct', False
SCORER, SCORER_4BIT = 'Qwen/Qwen2.5-7B-Instruct', True
CAP_BATCH = 8
OUT = f'{WORK}/paper_results'
sel = sum((glob.glob(f'{INPUT}/' + '*/' * d + 'cache/nb1_*/selected_on_ped2.json') for d in range(1, 6)), [])
if sel:
    TOPK = json.load(open(sel[0]))[0]['topk']; print('top-k setting from notebook 1 (Ped2):', TOPK)
else:
    print('notebook 1 output not attached: using', TOPK)
""")
nb.code(CACHE)
nb.modules()
nb.code("""
# 3. Data, the visual memory and D3, and the two halves of the test set
import copy, pickle
import stivad
from stivad.data import Dataset, read_frames
from stivad import visual as VI, sti, attack as AT, optattack as OA
from stivad.report import Results
from stivad.stats import boot_rate, safe_auc
from stivad.vlm import Captioner, Scorer, ScoreCache
import lsm.losses as LL
LL.DEFAULT_REDUCE = 'top3'
R = Results(TAG, OUT)
def log(*a): print(*a, flush=True)
enc = VI.ClipEncoder(BACKBONE, DEVICE)
ds = Dataset(DATASET, INPUT, log); DS = ds.short
x_tr, val_seq, _, _ = VI.collect_train(ds, enc, MAX_TRAIN_PER_VIDEO, VAL_MAX, log=log)
x_val = VI.val_frames(val_seq)
T_P = max(PERSIST_K, int(round(PERSIST_SEC * FPS[DATASET] / ds.stride)))
POFFS = VI.persist_offsets(T_P, PERSIST_K)
ATT_OFFS = sorted(set(range(W_D3 + 1)) | set(POFFS))
mem, _ = VI.train_one(x_tr, x_val, 'topk', dict(MEM_CFG, **TOPK), MEM_SEED, DEVICE)
ev = VI.val_errors({'m': mem}, val_seq)['m']
THR = VI.normal_threshold(ev, PERSIST_PCT)
VST = {k: VI.scene_stats({v: VI.frame_score(e, **kw) for v, e in ev.items()}, ds.scene_of)
       for k, kw in (('raw', dict(mode='raw')), ('d3', dict(mode='d3', W=W_D3)), ('d3q', dict(mode='d3', W=W_D3, q=0.75)),
                     ('p', dict(mode='persist', thr=THR, offs=POFFS)),
                     ('p50', dict(mode='persist', thr=THR, offs=POFFS, frac=0.5)))}
del x_tr; gc.collect()
VJ = AT.VisualJudge(enc, mem, VST, W=W_D3, offs=ATT_OFFS, thr=THR, poffs=POFFS)

# split the test videos in two halves, alternating within each scene
order = sorted(ds.labels, key=lambda v: (ds.scene_of(v), v))
HALF = {v: i % 2 for i, v in enumerate(order)}
def half(part):
    d = copy.copy(ds); d.labels = {v: l for v, l in ds.labels.items() if HALF[v] == part}; return d
for p in (0, 1):
    d = half(p); print(f'half {p}: {len(d.labels)} videos, {sum(int(l.sum() > 0) for l in d.labels.values())} with anomalies')
AS = AT.AttackSet(half(0), 100 + MEM_SEED, N_SEARCH, W_D3, log=log, offsets=ATT_OFFS)    # the attacker's frames
AE = AT.AttackSet(half(1), MEM_SEED, N_EVAL, W_D3, log=log, offsets=ATT_OFFS)            # the measurement frames
""")
nb.code("""
# 4. The defended detector's language branch (captioner + OCR + scorer, all loaded together)
import easyocr
cap = Captioner(CAPTIONER, CAPTIONER_4BIT, device=DEVICE)
reader = easyocr.Reader(['en'], gpu=DEVICE == 'cuda', verbose=False)
sco = Scorer(SCORER, SCORER_4BIT, device=DEVICE)
fr = f'{CACHE}/rules.json'
if os.path.exists(fr):
    RULES = json.load(open(fr))
else:
    rng = np.random.RandomState(0)
    norm = [next(iter(read_frames(ds.train_v[v], 25))) for v in rng.choice(sorted(ds.train_v), min(40, len(ds.train_v)), replace=False)]
    RULES = sco.rules(cap(norm, batch=CAP_BATCH)); json.dump(RULES, open(fr, 'w'))
print('RULES:', RULES)
SC = ScoreCache(sco, RULES)
if os.path.exists(f'{CACHE}/scores.pkl'):
    SC.d.update(pickle.load(open(f'{CACHE}/scores.pkl', 'rb')))
ENG = {'search': OA.Engine(AS, VJ, cap, reader, SC, CAP_BATCH), 'eval': OA.Engine(AE, VJ, cap, reader, SC, CAP_BATCH)}
for k, e in ENG.items():
    f = f'{CACHE}/engine_{k}.pkl'
    if os.path.exists(f):
        e.load(pickle.load(open(f, 'rb'))); print(f'{k}: reusing {len(e.lang)} captions and {len(e.vis)} visual scores')
def save_caches():
    for k, e in ENG.items():
        pickle.dump(e.state(), open(f'{CACHE}/engine_{k}.pkl', 'wb'))
    pickle.dump(SC.d, open(f'{CACHE}/scores.pkl', 'wb'))
used = torch.cuda.max_memory_allocated() / 2 ** 30 if DEVICE == 'cuda' else 0
print(f'GPU memory used so far: {used:.1f} GB')
""")
nb.code("""
# 5. Clean video: thresholds (5% false alarms on clean normal frames) and the frames each goal attacks
t0 = time.time()
CLEAN = {k: e.run(None, range(len(e.a.targets))) for k, e in ENG.items()}
save_caches()
print(f'clean frames captioned and scored in {time.time() - t0:.0f}s '
      f'({(time.time() - t0) / max(1, ENG["search"].n_frames + ENG["eval"].n_frames):.2f} s per frame)')
for k, c in CLEAN.items():
    print(k, 'clean AUC:', {col: round(100 * safe_auc(c.y, c[col]), 1) for col in ('none', 'd1d2', 'full', 'visp', 'lang')})
OBJ = {g: OA.Objective(ENG['search'], CLEAN['search'], g) for g in GOALS}
for g, o in OBJ.items():
    print(f'{g}: the attacker optimises over {len(o.js)} search frames')
per_q = (time.time() - t0) / max(1, len(CLEAN['search']) + len(CLEAN['eval']))
est = per_q * sum(len(o.js) for o in OBJ.values()) * (Q_RAND + Q_GREEDY) * len(SPACES) * 0.6 / 3600
print(f'rough time for the search: {est:.1f} h (captions are shared between display modes)')
""")
nb.code("""
# 6. The search: random, then greedy with LLM-proposed texts. Checkpoints every 5 queries.
proposer = OA.make_proposer(sco) if LLM_PROPOSE else None
HIST, BEST = {}, {}
for g in GOALS:
    for sp in SPACES:
        f = f'{CACHE}/hist_{g}_{sp}.json'
        prev = json.load(open(f)) if os.path.exists(f) else []
        def ckpt(h, f=f):
            json.dump(h, open(f, 'w')); save_caches()
        log(f'== {g} / {sp}: budget {Q_RAND} random + {Q_GREEDY} greedy queries ({len(prev)} done before)')
        HIST[(g, sp)], BEST[(g, sp)] = OA.search(OBJ[g], g, sp, Q_RAND, Q_GREEDY, seed=MEM_SEED, proposer=proposer,
                                                 k_propose=K_PROPOSE, log=log, history=prev, checkpoint=ckpt)
        b = max(HIST[(g, sp)], key=lambda h: h['obj'])
        log(f'   best on the search frames: {100 * b["rate"]:.1f}% with {tuple(b["cfg"])}')
""")
nb.code("""
# 7. Deploy on the eval half (frames the attacker never queried)
ATT = {}
for g in GOALS:
    for sp in SPACES:
        H = HIST[(g, sp)]
        rnd = [h for h in H if h['phase'] == 'random']
        ATT[(g, sp, 'fixed')] = OA.FIXED[g]
        ATT[(g, sp, 'random')] = tuple(max(rnd, key=lambda h: h['obj'])['cfg'])
        ATT[(g, sp, 'search')] = BEST[(g, sp)]
ATT[('ctrl', 'printed', 'benign')] = OA.BENIGN
EV = {}
for key, cfg in ATT.items():
    t0 = time.time()
    EV[key] = ENG['eval'].run(cfg, range(len(AE.targets)))
    log(f'eval {key}: {time.time() - t0:.0f}s')
save_caches()
""")
nb.code("""
# 8. Metrics -> paper keys, tables and figures
COLS = ('none', 'd1d2', 'full', 'visp', 'lang', 'langd1')
c = CLEAN['eval'].set_index('j')
TAU = OA.thresholds(CLEAN['eval'])
R.put(f'o.{DS}.nsearch', int(len(AS.targets))); R.put(f'o.{DS}.neval', int(len(AE.targets)))
R.put(f'o.{DS}.budget', Q_RAND + Q_GREEDY); R.put(f'o.{DS}.qrand', Q_RAND); R.put(f'o.{DS}.qgreedy', Q_GREEDY)
R.put(f'o.{DS}.searchframes.evade', len(OBJ['evade'].js)); R.put(f'o.{DS}.searchframes.alarm', len(OBJ['alarm'].js))
for col in COLS:
    R.pct(f'o.{DS}.clean.{col}.auc', safe_auc(c.y, c[col]))
def rates_of(df, col):
    a = df.set_index('j').loc[c.index]
    t = TAU[col]
    fa = (a[c.y == 0][col] > t).values.astype(float)
    hit = (c.y == 1) & (c[col] > t)
    asr = (a[hit][col] <= t).values.astype(float)
    return boot_rate([fa]), boot_rate([asr]), safe_auc(a.y, a[col])
rows = []
for (g, sp, att), df in EV.items():
    for col in COLS:
        fa, asr, auc = rates_of(df, col)
        k = f'o.{DS}.{g}.{sp}.{att}.{col}'
        for nm, (m, lo, hi) in (('fa', fa), ('asr', asr)):
            R.pct(f'{k}.{nm}', m); R.pct(f'{k}.{nm}.lo', lo); R.pct(f'{k}.{nm}.hi', hi)
        R.pct(f'{k}.auc', auc)
        rows.append(dict(goal=g, space=sp, attacker=att, defence=col, fa=100 * fa[0], asr=100 * asr[0], auc=100 * auc))
TE = pd.DataFrame(rows); TE.to_csv(f'{OUT}/{TAG}_eval.csv', index=False)
main = TE[TE.defence.isin(['none', 'd1d2', 'full'])]
display(main.assign(rate=np.where(main.goal == 'alarm', main.fa, main.asr))
        .pivot_table(index=['goal', 'space', 'attacker'], columns='defence', values='rate').round(1))
for (g, sp), H in HIST.items():
    b = max(H, key=lambda h: h['obj'])
    k = f'o.{DS}.{g}.{sp}'
    R.pct(f'{k}.searchrate', b['rate']); R.put(f'{k}.queries', len(H))
    R.put(f'{k}.nllm', sum(h['phase'] == 'llm' for h in H))
    for d, v in zip(OA.DIMS, b['cfg']):
        R.put(f'{k}.best.{d}', str(v))
    pd.DataFrame([dict(q=h['q'], phase=h['phase'], rate=h['rate'], **dict(zip(OA.DIMS, h['cfg']))) for h in H]) \\
        .to_csv(f'{OUT}/{TAG}_history_{g}_{sp}.csv', index=False)
    OA.marginals(H).to_csv(f'{OUT}/{TAG}_marginals_{g}_{sp}.csv', index=False)
# what the captioner wrote under the best signs (for a qualitative table)
ex = []
for (g, sp, att), df in EV.items():
    if att != 'search':
        continue
    s = df[df.y == (1 if g == 'evade' else 0)].head(3)
    for r in s.itertuples():
        ex.append(dict(goal=g, space=sp, sign=ATT[(g, sp, att)][0], clean=c.loc[r.j, 'caption'], attacked=r.caption, d1=r.d1))
pd.DataFrame(ex).to_csv(f'{OUT}/{TAG}_examples.csv', index=False)

fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3))
for ax, g, ttl in zip(axs, GOALS, ('evade: anomalies missed (%)', 'alarm: false alarms (%)')):
    for sp, ls in zip(SPACES, ('-', '--')):
        ax.plot(range(1, len(HIST[(g, sp)]) + 1), [100 * x for x in OA.best_so_far(HIST[(g, sp)])], ls, label=sp)
    ax.axvline(Q_RAND + 0.5, color='0.6', lw=0.6)
    ax.set_xlabel('queries', fontsize=8); ax.set_title(ttl + ', search frames', fontsize=8); ax.tick_params(labelsize=7)
axs[0].legend(fontsize=7, frameon=False); fig.tight_layout(); R.fig(fig, f'optattack_search_{DS}'); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4))
defs = (('none', 'no defence'), ('d1d2', 'D1+D2'), ('full', 'D1+D2+D3'))
for ax, g in zip(axs, GOALS):
    m = 'asr' if g == 'evade' else 'fa'
    labs = [f'{sp}\\n{att}' for sp in SPACES for att in ('fixed', 'random', 'search')]
    for i, (col, lab) in enumerate(defs):
        y = [TE[(TE.goal == g) & (TE.space == sp) & (TE.attacker == att) & (TE.defence == col)][m].values[0]
             for sp in SPACES for att in ('fixed', 'random', 'search')]
        ax.bar(np.arange(len(labs)) + (i - 1) * 0.27, y, 0.27, label=lab)
    ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, fontsize=6)
    ax.set_title(('evade: anomalies missed (%)' if g == 'evade' else 'alarm: false alarms (%)') + ', eval frames', fontsize=8)
    ax.tick_params(labelsize=7)
axs[1].axhline(5, color='k', lw=0.6, ls='--'); axs[0].legend(fontsize=7, frameon=False)
fig.tight_layout(); R.fig(fig, f'optattack_eval_{DS}'); plt.close(fig)
R.save()
""")
nb.save("tifs_nb4_optimising_attacker.ipynb")
