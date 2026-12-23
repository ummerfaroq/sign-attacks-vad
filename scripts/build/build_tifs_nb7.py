"""NB7: re-score, with the fixed parser, every caption the old parser could have misread; write corrected caches."""
import nbtools
from nbtools import NB, SETUP

nbtools.MODULES = nbtools.MODULES + ["stivad/optattack.py", "stivad/qual.py", "stivad/rescore.py"]
nb = NB()
nb.md("""
# TIFS notebook 7: re-score with the fixed score parser and write corrected caches

**Why this notebook exists.** In notebooks 1–6, the parser read the first number anywhere in the scorer's reply whenever the reply had no `Score:` field. So a reply that echoed the caption ("There are 10 people …") was read as 10/10. The parser is now fixed: it reads only `Score: X`, and asks once more if that field is missing.

**What it does:**
1. It finds the caches of notebooks 1, 2, 3, 4 and 6 for this dataset among the attached outputs.
2. It re-scores, with the same scorer and rules, every text the old parser could have misread:
   - every caption, D1 caption or D1-strict caption that contains a digit;
   - every text whose old score is exactly 0.5.

   Greedy decoding gives the same replies as before, so only misread scores change.
3. **Check:** for each scorer and rule list, it re-scores 150 texts that cannot have been misread, and they must get their old score back. If fewer than 90% do, that cache is copied unchanged and the log says so.
4. It writes **corrected copies of the caches** to `cache/<tag>/`, with every other file copied as it was. It also writes a table of every changed score and corrected NB6 traces.

**Attach:** the outputs of notebooks 1, 2, 3, 4 and 6 for this dataset. No dataset is needed.

**Setup:** GPU T4 x1, Internet On, Save & Run All. About 45–60 min: the 7B scorer, then the 14B and Phi scorers for notebook 2.

**Afterwards:** re-run notebooks 1–5 for this dataset, attaching **this notebook's output instead of their own earlier outputs** (plus the dataset). They find the corrected caches and recompute their numbers without captioning again. See `RUN_ORDER.md`.

**Output:** `paper_results_nb7_<dataset>.zip`. It holds the changed scores, a summary per cache and the corrected NB6 traces.
""")
nb.code(SETUP)
nb.code("""
# 2. CONFIG
DATASET = 'avenue'          # 'avenue' | 'shanghaitech'
SHORT = {'avenue': 'avenue', 'shanghaitech': 'sht'}[DATASET]
TAG = f'nb7_{SHORT}'
SCORER7 = ('Qwen/Qwen2.5-7B-Instruct', True)               # notebooks 1, 3, 4, 6 and notebook 2's q7b
NB2_SCORERS = {'q7b': ('Qwen/Qwen2.5-7B-Instruct', True), 'q14b': ('Qwen/Qwen2.5-14B-Instruct', True),
               'phi': ('microsoft/Phi-3.5-mini-instruct', True)}
BATCH, VALID_N, MIN_AGREE = 32, 150, 0.90
OUT = f'{WORK}/paper_results'
os.makedirs(OUT, exist_ok=True)
""")
nb.modules()
nb.code("""
# 3. Find the caches and copy them (every file) to cache/<tag>/; the score files are replaced later
import pickle
from stivad import attack as AT, qual as Q, rescore as RS
from stivad.defence import veto
from stivad.vlm import Scorer, free, drop_hub_cache
from stivad.report import Results
R = Results(TAG, OUT)
def log(*a): print(*a, flush=True)
SRC = {}
for nbk in ('nb1', 'nb2', 'nb3', 'nb4', 'nb6'):
    tag = f'{nbk}_{SHORT}'
    found = sum((glob.glob(f'{INPUT}/' + '*/' * d + f'cache/{tag}') for d in range(1, 6)), [])
    if not found:
        log(f'{tag}: NOT ATTACHED (skipped)'); continue
    SRC[tag] = found[0]
    dst = f'{WORK}/cache/{tag}'
    shutil.copytree(found[0], dst, dirs_exist_ok=True)
    log(f'{tag}: {found[0]} -> {dst} ({len(os.listdir(dst))} files)')
for j in sum((glob.glob(f'{INPUT}/' + '*/' * d + f'nb4_{SHORT}.json') for d in range(0, 6)), [])[:1]:
    os.makedirs(f'{WORK}/prev/paper_results', exist_ok=True); shutil.copy(j, f'{WORK}/prev/paper_results/')
    log('notebook 4 results file copied (notebook 5 reads it)')
C = lambda tag: f'{WORK}/cache/{tag}'
""")
nb.code("""
# 4. The jobs: which texts each scorer (and rule list) scored in which cache
JOBS = []          # dict(tag, scorer, rules or None (regenerate from normal captions), pairs, apply)
def add(tag, scorer, rules, pairs, normal=None):
    JOBS.append(dict(tag=tag, scorer=scorer, rules=rules, pairs=pairs, normal=normal))
t = f'nb1_{SHORT}'
if t in SRC and os.path.exists(f'{C(t)}/stage2.pkl'):
    df = pd.read_pickle(f'{C(t)}/stage2.pkl')
    add(t, 'q7b', open(f'{C(t)}/rules.txt').read(),
        [(x, v) for col, xs in RS.stage2_texts(df).items() for x, v in zip(xs, df[col])])
t = f'nb2_{SHORT}'
if t in SRC:
    for s in NB2_SCORERS:
        f = f'{C(t)}/stage2_{s}.pkl'
        if os.path.exists(f):
            df = pd.read_pickle(f)
            add(t, s, None, [(x, v) for col, xs in RS.stage2_texts(df, f'_{s}').items() for x, v in zip(xs, df[col])],
                normal=f'{C(t)}/normal_captions.json')
t = f'nb3_{SHORT}'
if t in SRC and os.path.exists(f'{C(t)}/stage2.pkl'):
    parts = [p for p in pd.read_pickle(f'{C(t)}/stage2.pkl') if p is not None]
    add(t, 'q7b', None, [(x, v) for df in parts for col, xs in RS.stage2_texts(df).items() for x, v in zip(xs, df[col])],
        normal=f'{C(t)}/normal_captions.json')
for t in (f'nb4_{SHORT}', f'nb6_{SHORT}'):
    if t not in SRC or not os.path.exists(f'{C(t)}/rules.json'):
        continue
    pairs = []
    for f in glob.glob(f'{C(t)}/engine_*.pkl'):
        for cap, ocr, d1, l, l1 in pickle.load(open(f, 'rb')).get('lang', {}).values():
            pairs += [(cap, l), (d1, l1)]
    if os.path.exists(f'{C(t)}/scores.pkl'):
        pairs += list(pickle.load(open(f'{C(t)}/scores.pkl', 'rb')).items())
    for f in glob.glob(f'{C(t)}/q_*.pkl'):
        tr, caps, mp = pickle.load(open(f, 'rb'))
        pairs += list(zip(caps['caption'], caps['lang'])) + list(zip(caps['d1'], caps['langd1']))
    add(t, 'q7b', json.load(open(f'{C(t)}/rules.json')), pairs)
for jb in JOBS:
    jb['sus'], jb['kept'] = RS.collect(jb['pairs'])
    log(f"{jb['tag']:12s} {jb['scorer']:5s}: {len(jb['sus'])} texts to re-score, {len(jb['kept'])} kept")
""")
nb.code("""
# 5. Re-score, one scorer at a time (the 7B one first). Each (scorer, rules) pair is checked before it is used.
MAPS, CHECK, RAW = {}, [], []
for sname, (path, q4) in NB2_SCORERS.items():
    jobs = [jb for jb in JOBS if jb['scorer'] == sname]
    if not jobs:
        continue
    t0 = time.time()
    gc.collect(); torch.cuda.empty_cache()
    sco = Scorer(path, q4, device=DEVICE)
    RSC = {}
    for jb in jobs:
        rules = jb['rules'] if jb['rules'] is not None else sco.rules(json.load(open(jb['normal'])))
        rs = RSC.setdefault(rules, RS.Rescorer(sco, rules, BATCH))
        agree, n = RS.validate(rs, jb['kept'], VALID_N)
        ok = not (agree < MIN_AGREE)
        mp = RS.mapping_of(rs, jb['sus']) if ok else {}
        changed = {x: (jb['sus'][x], v) for x, v in mp.items() if abs(v - jb['sus'][x]) > 1e-9}
        MAPS[(jb['tag'], sname)] = mp
        CHECK.append(dict(cache=jb['tag'], scorer=sname, rules_regenerated=jb['rules'] is None, check_agree=agree,
                          check_n=n, used=ok, rescored=len(mp), changed=len(changed)))
        RAW += [dict(cache=jb['tag'], scorer=sname, text=x, old=o, new=v, reply=rs.raw.get(x, '')) for x, (o, v) in changed.items()]
        log(f"{jb['tag']} / {sname}: check {100 * agree:.0f}% of {n} kept texts reproduced -> {'USED' if ok else 'NOT USED (cache left as it was)'}; "
            f"{len(mp)} re-scored, {len(changed)} changed ({time.time() - t0:.0f}s)")
    for rs in RSC.values():
        rs.s = None
    free(sco); del sco, RSC; gc.collect(); torch.cuda.empty_cache()
    if sname != 'q7b':
        drop_hub_cache(path)
pd.DataFrame(CHECK).to_csv(f'{OUT}/{TAG}_check.csv', index=False)
pd.DataFrame(RAW).to_csv(f'{OUT}/{TAG}_changed_scores.csv', index=False)
display(pd.DataFrame(CHECK))
""")
nb.code("""
# 6. Write the corrected caches (same file names, so notebooks 1-6 pick them up)
SUM = []
mp_of = lambda tag, s: MAPS.get((tag, s), {})
t = f'nb1_{SHORT}'
if mp_of(t, 'q7b'):
    df, n = RS.fix_stage2(pd.read_pickle(f'{C(t)}/stage2.pkl'), mp_of(t, 'q7b'), '', AT.derive)
    df.to_pickle(f'{C(t)}/stage2.pkl'); SUM.append(dict(cache=t, file='stage2.pkl', changed_scores=n))
t = f'nb2_{SHORT}'
for s in NB2_SCORERS:
    if mp_of(t, s):
        df, n = RS.fix_stage2(pd.read_pickle(f'{C(t)}/stage2_{s}.pkl'), mp_of(t, s), f'_{s}', AT.derive)
        df.to_pickle(f'{C(t)}/stage2_{s}.pkl'); SUM.append(dict(cache=t, file=f'stage2_{s}.pkl', changed_scores=n))
t = f'nb3_{SHORT}'
if mp_of(t, 'q7b'):
    parts, tot = [], 0
    for p in pd.read_pickle(f'{C(t)}/stage2.pkl'):
        if p is None:
            parts.append(None); continue
        p2, n = RS.fix_stage2(p, mp_of(t, 'q7b'), '', AT.derive); parts.append(p2); tot += n
    pd.to_pickle(tuple(parts), f'{C(t)}/stage2.pkl'); SUM.append(dict(cache=t, file='stage2.pkl', changed_scores=tot))
QT, QC = [], []
for t in (f'nb4_{SHORT}', f'nb6_{SHORT}'):
    mp = mp_of(t, 'q7b')
    if not mp:
        continue
    for f in glob.glob(f'{C(t)}/engine_*.pkl'):
        st, n = RS.fix_engine(pickle.load(open(f, 'rb')), mp); pickle.dump(st, open(f, 'wb'))
        SUM.append(dict(cache=t, file=os.path.basename(f), changed_scores=n))
    if os.path.exists(f'{C(t)}/scores.pkl'):
        d, n = RS.fix_scorecache(pickle.load(open(f'{C(t)}/scores.pkl', 'rb')), mp); pickle.dump(d, open(f'{C(t)}/scores.pkl', 'wb'))
        SUM.append(dict(cache=t, file='scores.pkl', changed_scores=n))
    for f in sorted(glob.glob(f'{C(t)}/q_*.pkl')):
        tr, caps, mpp = pickle.load(open(f, 'rb'))
        tr, caps, n = RS.fix_qual(tr, caps, mp, veto, Q.hold, Q.fuse)
        pickle.dump((tr, caps, mpp), open(f, 'wb')); QT.append(tr); QC.append(caps)
        SUM.append(dict(cache=t, file=os.path.basename(f), changed_scores=n))
if QT:
    os.makedirs(f'{OUT}/qual_fixed', exist_ok=True)
    pd.concat(QT, ignore_index=True).to_csv(f'{OUT}/qual_fixed/nb6_{SHORT}_traces.csv', index=False)
    pd.concat(QC, ignore_index=True).to_csv(f'{OUT}/qual_fixed/nb6_{SHORT}_captions.csv', index=False)
S = pd.DataFrame(SUM); S.to_csv(f'{OUT}/{TAG}_summary.csv', index=False)
display(S.groupby('cache').changed_scores.sum())
# the score-bearing files, before and after, so the paper's numbers can also be recomputed without re-running 1-5
KEEP = ('stage2*.pkl', 'engine_*.pkl', 'scores.pkl', 'q_*.pkl', 'rules*', 'normal_captions.json', 'hist_*.json', 'selected_on_ped2.json')
for tag, src in SRC.items():
    for when, d in (('before', src), ('after', C(tag))):
        os.makedirs(f'{OUT}/caches/{when}/{tag}', exist_ok=True)
        for pat in KEEP:
            for f in glob.glob(f'{d}/{pat}'):
                shutil.copy(f, f'{OUT}/caches/{when}/{tag}/')
for j in glob.glob(f'{WORK}/prev/paper_results/*.json'):
    shutil.copy(j, f'{OUT}/caches/')
R.put(f'r.{SHORT}.changed', int(S.changed_scores.sum()) if len(S) else 0)
R.save()
print('Next: re-run notebooks 1-5 for this dataset with THIS notebook\\'s output attached (not their own earlier outputs).')
""")
nb.save("tifs_nb7_rescore.ipynb")
