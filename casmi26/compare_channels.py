"""Stack (APRIOR) vs PubChem channel on one pseudo-test: complementarity and merge-rule ceilings.

usage: python compare_channels.py <stack_submission.csv> <labels.csv> <channel_oof.parquet> <pcch.parquet> [out.csv]

All comparisons are on the same molecules, with MRR@25 over every molecule of the label set (absent truth = 0), keys are
the metric identity (RDKit tautomer-canonical InChIKey14, first occurrence counts). Channel scores are out-of-fold.
Rules:
  stack            stack list as is
  channel          channel OOF ranking
  oracle_best      per molecule, the better of the two (uses the label; diagnostic upper bound)
  keep1_interleave stack rank 1 frozen, then alternate channel / stack for the remaining slots
  keep1_ch@k       stack rank 1 frozen, channel top-1 inserted at rank k (if not already above), rest stack order
  promote_agree    channel top-1 to rank 1 only when it also appears in the stack's top-m (agreement), else stack
  promote_margin   channel top-1 to rank 1 when its OOF margin over channel #2 exceeds t, else keep1_ch@2
  promote_il       channel top-1 to rank 1 when its OOF margin exceeds t, rest (and the else branch) keep1_interleave
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool

from analyze_pseudo import key as _key

CACHE = os.environ.get('KEY_CACHE', '/home/user/data/metric_keys.pkl')
K = pickle.load(open(CACHE, 'rb')) if os.path.exists(CACHE) else {}


def key(s):
    return K[s] if s in K else _key(s)


def warm(smiles, procs=4):
    todo = sorted({x for x in smiles if x and x not in K})
    with Pool(procs) as pool:
        for x, k in zip(todo, pool.imap(_key, todo, chunksize=64)):
            K[x] = k
    print('keys computed', len(todo), 'cached', len(K), flush=True)
    if todo:
        pickle.dump(K, open(CACHE + '.tmp', 'wb')); os.replace(CACHE + '.tmp', CACHE)


def dedup(keys, n=25):
    out, seen = [], set()
    for k in keys:
        if k is None or k in seen:
            continue
        seen.add(k); out.append(k)
        if len(out) == n:
            break
    return out


def rr(lst, t):
    lst = dedup(lst)
    return 1.0 / (lst.index(t) + 1) if t in lst else 0.0


def rank_of(lst, t):
    lst = dedup(lst, 10 ** 9)
    return lst.index(t) + 1 if t in lst else 0


def main(sub_path, labels, oof, pcch, out=None):
    L = pd.read_csv(labels)
    tkey = dict(zip(L.molecule_id, L.key if 'key' in L else L.ik14))
    S = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    O = pd.read_parquet(oof)
    O = O[O.gid.str.startswith(pcch + '|')]
    O = O.sort_values(['molecule_id', 'oof'], ascending=[True, False]).groupby('molecule_id').head(60)
    warm([x for v in S.smiles for x in str(v).split(';')] + list(O.smiles))
    stack = {m: [key(s) for s in str(x).split(';') if s] for m, x in zip(S.molecule_id, S.smiles)}
    ch, margin = {}, {}
    for m, g in O.groupby('molecule_id'):
        g = g.sort_values('oof', ascending=False).head(60)
        ch[m] = [key(s) for s in g.smiles]
        v = g.oof.values
        margin[m] = float(v[0] - v[1]) if len(v) > 1 else 9.0
    rows = []
    for m, t in tkey.items():
        a, c = stack.get(m, []), ch.get(m, [])
        a25, c25 = dedup(a), dedup(c)
        c1 = c25[0] if c25 else None
        r = dict(molecule_id=m, in_pool=bool(L.set_index('molecule_id').in_pool.get(m, False)) if 'in_pool' in L else np.nan,
                 a_rank=rank_of(a, t), c_rank=rank_of(c, t), a_n=len(a25), c_margin=margin.get(m, np.nan),
                 c1=c1, c1_in_a=rank_of(a, c1) if c1 else 0, agree1=bool(a25 and c1 and a25[0] == c1))
        r['stack'] = rr(a, t); r['channel'] = rr(c, t); r['oracle_best'] = max(r['stack'], r['channel'])
        inter = a25[:1] + [x for p in zip(c25, a25[1:]) for x in p] + c25 + a25
        r['keep1_interleave'] = rr(inter, t)
        for k in (2, 3, 5):
            r[f'keep1_ch@{k}'] = rr(a25[:k - 1] + ([c1] if c1 else []) + a25[k - 1:], t)
        for mm in (3, 10, 25):
            ok = c1 is not None and 0 < r['c1_in_a'] <= mm
            r[f'promote_agree{mm}'] = rr(([c1] if ok else []) + a25, t)
        for th in (0.5, 1.0, 2.0):
            ok = c1 is not None and margin.get(m, 0) > th
            r[f'promote_margin{th}'] = rr(([c1] + a25) if ok else (a25[:1] + ([c1] if c1 else []) + a25[1:]), t)
        for th in (0.5, 0.75, 1.0, 1.5):
            ok = c1 is not None and margin.get(m, 0) > th
            r[f'promote_il{th}'] = rr(([c1] + inter) if ok else inter, t)
            r[f'promote_only{th}'] = rr(([c1] + a25) if ok else a25, t)
        rows.append(r)
    R = pd.DataFrame(rows)
    n = len(R)
    rules = [c for c in R.columns if c in ('stack', 'channel', 'oracle_best') or c.startswith(('keep1', 'promote'))]
    print(f'molecules evaluated {n} (labels {len(tkey)}, with stack list {sum(m in stack for m in tkey)}, '
          f'with channel list {sum(m in ch for m in tkey)})')
    print(f'molecules {n} | stack top1 {(R.a_rank == 1).mean():.3f} hit25 {R.a_rank.between(1, 25).mean():.3f} '
          f'| channel top1 {(R.c_rank == 1).mean():.3f} hit25 {R.c_rank.between(1, 25).mean():.3f}')
    for c in rules:
        d = R[c] - R['stack']
        gained = int(((R[c] == 1) & (R['stack'] < 1)).sum()); lost = int(((R['stack'] == 1) & (R[c] < 1)).sum())
        print(f'{c:20s} MRR {R[c].mean():.4f}  delta {d.mean():+.4f}  rank1 +{gained}/-{lost}')
    miss = R[~R.a_rank.between(1, 25)]
    print(f'\nstack misses all 25: {len(miss)} | channel top1 {(miss.c_rank == 1).sum()} top3 '
          f'{miss.c_rank.between(1, 3).sum()} top25 {miss.c_rank.between(1, 25).sum()}')
    dis = R[(~R.agree1) & (R.a_n > 0) & (R.c_rank >= 0)]
    print(f'rank-1 disagreements: {len(dis)} | stack right {(dis.a_rank == 1).sum()} channel right {(dis.c_rank == 1).sum()} '
          f'neither {((dis.a_rank != 1) & (dis.c_rank != 1)).sum()}')
    for lo, hi in [(0, 0.5), (0.5, 1), (1, 2), (2, 99)]:
        s = dis[(dis.c_margin >= lo) & (dis.c_margin < hi)]
        print(f'  channel margin [{lo},{hi}): n={len(s):3d} stack right {(s.a_rank == 1).sum():3d} channel right {(s.c_rank == 1).sum():3d}')
    # paired swap test (ranks 3-25 identical): on each rank-1 disagreement, list A = [stack1, ch1, ...], list B = [ch1,
    # stack1, ...]; promotion gains +0.5 when ch1 is the truth, -0.5 when stack1 is, 0 otherwise.
    D = R[(R.a_n > 0) & R.c1.notna() & ~R.agree1].copy()
    D['pos'] = pd.cut(D.c1_in_a.replace(0, 999), [1, 5, 25, 10 ** 4], labels=['stack2-5', 'stack6-25', 'absent'])
    D['band'] = pd.cut(D.c_margin, [-1, 0.25, 0.5, 1, 2, 99], labels=['<.25', '.25-.5', '.5-1', '1-2', '>2'])
    D['ch_win'] = D.c_rank == 1; D['st_win'] = D.a_rank == 1
    print(f'\nswap test (n={len(R)} molecules, paired delta per group = 0.5*(ch wins - stack wins)/n):')
    for by in ('band', 'pos', ['pos', 'band']):
        T = D.groupby(by, observed=True).agg(n=('ch_win', 'size'), ch_wins=('ch_win', 'sum'), stack_wins=('st_win', 'sum'))
        T['neither'] = T.n - T.ch_wins - T.stack_wins
        T['dMRR'] = (0.5 * (T.ch_wins - T.stack_wins) / len(R)).round(4)
        print(T.to_string(), '\n')
    if 'in_pool' in R and R.in_pool.notna().any():
        print('\nby in_pool:'); print(R.groupby('in_pool')[['stack', 'channel', 'oracle_best', 'keep1_interleave']].mean().round(4))
    if out:
        R.to_csv(out, index=False)


if __name__ == '__main__':
    main(*sys.argv[1:])
