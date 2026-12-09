"""REPLAY of the 0.531 neural rank-1 swap (sanpier v1 cell 39, arm a, 4/4, cap 15, lib guard 0.825) on OUR 0.526 v4
candidate lists (exact post-STRAT submission.csv + saved e160 member scores). The rule code is executed verbatim from the
notebook (c2cell_v1.py up to _c2_layer20); only its inputs are rebuilt from our traces. Caveat: 0.531 uses 12 analog
neighbours; these lists come from the 8-neighbour pipeline."""
import json, math, sys, time, os
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dupaudit as da

H = os.path.dirname(os.path.abspath(__file__)); O = '/home/user/kaggle_out/p0526_v4'
src = open(f'{H}/c2cell_v1.py').read()
defs = src[:src.index('def _c2_layer20')]
ns = {}; exec(compile(defs, 'c2cell_v1', 'exec'), ns)
assert ns['C2_ARM'] == 'a' and ns['C2_CAP'] == 15 and ns['C2_LIB_GUARD'] == 0.825

T = pd.read_parquet(f'{O}/e160_trace.parquet')
S = {}
for col, name in (('v10', '_v10_out'), ('v9', '_v9_out'), ('cp', '_cp_out'), ('v11', '_v11_out'), ('ice', '_ice_out'), ('gl', '_gl_out')):
    S[name] = {m: {s: (None if pd.isna(v) else float(v)) for s, v in zip(g.smiles, g[col])} for m, g in T.groupby('molecule_id')}
final = ns['_c2_lists'](f'{O}/submission.csv')
ev = pd.read_parquet(f'{O}/frozen_candidate_evidence.parquet', columns=['molecule_id', 'library_max'])
lib = {str(k): float(v) for k, v in ev.groupby('molecule_id').library_max.max().items()}
for m, d in json.load(open(f'{O}/lib_best.json')).items():
    lib[m] = max(lib.get(m, 0.0), float(d.get('lib_max') or 0.0))
formula, key = ns['_c2_chem']()
out, st = ns['_c2_neural']('a', final, S, lib, 0.825, formula, key, time.time() + 3600)
fired = out[:ns['C2_CAP']]

# user-ordered funnel (label-free), recomputed alongside the notebook's own counters
N = len(final); blind = [m for m in final if not (any(v is not None for v in S['_ice_out'].get(m, {}).values()) or any(v is not None for v in S['_gl_out'].get(m, {}).values()))]
libok = [m for m in blind if lib.get(m, 0.0) < 0.825]
def has_chal(m):
    L = list(dict.fromkeys(final[m][:25])); fl = formula(L[0]); kl = key(L[0])
    return any(formula(c) == fl and key(c) not in (None, kl) for c in L[1:] if c not in ns['_C2_BAD'])
chal = [m for m in libok if has_chal(m)]
agree = [e['mid'] for e in out]
funnel = [('all v4 lists', N), ('neither ICEBERG nor GLACIER scored a candidate', len(blind)), ('library_max < 0.825', len(libok)),
          ('same-formula challenger, different competition key', len(chal)), ('all four neural scorers prefer it', len(agree)),
          ('selected (agreed margin, cap 15)', len(fired))]

# label join
Pn = da.Panel('v4', '/home/user/data/v4_base_abl1.csv', '/home/user/data/pseudo_labels_v4.csv', '/home/user/kaggle_out/v4_log')
new = dict(final)
for e in fired:
    L = list(final[e['mid']]); c = e['chal']; L.remove(c); L.remove(e['lead']); new[e['mid']] = [c, e['lead']] + L
    assert set(new[e['mid']]) == set(final[e['mid']]) and len(new[e['mid']]) == len(final[e['mid']])
r0 = {m: da.official_rank(final[m], *Pn.truth[m]) for m in final}; r1 = {m: da.official_rank(new[m], *Pn.truth[m]) for m in final}
rows = []
for e in out:
    m = e['mid']
    rows.append(dict(e, selected=e in fired, truth_rank_before=r0[m], truth_rank_after=r1[m] if e in fired else r0[m]))
R = pd.DataFrame(rows)
d = sum(da.rr(r1[m]) - da.rr(r0[m]) for m in final) / N
res = dict(label='REPLAY of the 0.531 swap on our 0.526 v4 candidate lists (8-neighbour pipeline, not the 12-neighbour 0.531 parent)',
           funnel=funnel, notebook_counters=dict(st), selected=len(fired),
           challenger_rank=R[R.selected]['rank'].value_counts().sort_index().to_dict(),
           correct_leaders_gained=sum(r0[m] != 1 and r1[m] == 1 for m in final), correct_leaders_lost=sum(r0[m] == 1 and r1[m] != 1 for m in final),
           mrr_before=round(sum(map(da.rr, r0.values())) / N, 4), mrr_after=round(sum(map(da.rr, r1.values())) / N, 4), dMRR=round(d, 5))
os.makedirs('/home/user/data/p0531', exist_ok=True)
R.to_csv('/home/user/data/p0531/replay_c2_v4.csv', index=False); json.dump(res, open('/home/user/data/p0531/replay_c2_v4.json', 'w'), indent=1, default=str)
pd.set_option('display.width', 250)
for k, v in funnel: print(f'{v:4d}  {k}')
print(json.dumps({k: v for k, v in res.items() if k != 'funnel'}, default=str))
print(R[['mid', 'rank', 'metric', 'n_agree', 'lib', 'selected', 'truth_rank_before', 'truth_rank_after']].to_string(index=False))
