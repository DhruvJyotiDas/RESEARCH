"""Evaluate edit neighbourhoods on a labelled panel (evaluation only; nothing here feeds generation or scoring).

usage: python eval_edits.py <edits.parquet> <v66ag_submission.csv> <labels.csv> <mode: nat|mask> [mist_scores.parquet]
Misses: nat = truth not at V66AG rank 1; mask = every molecule (truth deleted from V66AG's list before seeding).
Per miss: generated (truth InChIKey14 among edits), in V66AG pool (final list or candidate feature tables, competition
key), MassSpecGym fold of the truth. Rankers over each molecule's edits:
  parent   parent rank ascending, then Tanimoto to parent descending (cheap baseline)
  mist     MIST mean cosine descending (edits without a MIST score rank last)
Recall@k counts over ALL misses (an answer the generator never produced is a failure at every k).
"""
import sys

import numpy as np
import pandas as pd

import compare_channels as cc

POOL = ['/home/user/kaggle_out/relay/p3/neural_candidate_features.parquet',
        '/home/user/kaggle_out/relay/p3/outsider_neural_features.parquet']


def main(edits, sub, labels, mode, mist=None):
    E = pd.read_parquet(edits)
    L = pd.read_csv(labels)
    S = pd.read_csv(sub, dtype=str, keep_default_na=False)
    cc.warm([s for v in S.smiles for s in v.split(';') if s])
    lists = {m: cc.dedup([cc.key(s) for s in v.split(';') if s]) for m, v in zip(S.molecule_id, S.smiles)}
    pool = {m: set(v) for m, v in lists.items()}
    for p in POOL:
        T = pd.read_parquet(p, columns=['molecule_id', 'metric_key'])
        for m, k in zip(T.molecule_id, T.metric_key):
            pool.setdefault(m, set()).add(k)
    msg = pd.read_parquet('/home/user/data/msg/msg_keys.parquet')
    fold = {}
    for f in ('test', 'val', 'train'):
        fold.update({k: f for k in msg[msg.fold == f].ik14})
    if mist:
        M = pd.read_parquet(mist)[['molecule_id', 'smiles', 'mist']]
        E = E.merge(M, on=['molecule_id', 'smiles'], how='left')
        done = set(M.molecule_id)
    rows = []
    for r in L.itertuples(index=False):
        lst = lists.get(r.molecule_id, [])
        vr = lst.index(r.key) + 1 if r.key in lst else 0
        if mode == 'nat' and vr == 1:
            continue
        g = E[E.molecule_id == r.molecule_id]
        hitmask = g.ik14.isin({r.ik14, r.key}).values
        row = dict(molecule_id=r.molecule_id, v66_rank=vr, n_edits=len(g), generated=bool(hitmask.any()),
                   in_pool=r.key in pool.get(r.molecule_id, set()), msg_fold=fold.get(r.ik14, 'none'))
        o = g.assign(_h=hitmask).sort_values(['parent_rank', 'parent_sim'], ascending=[True, False])
        row['parent_rank_of_truth'] = int(np.argmax(o._h.values)) + 1 if row['generated'] else 0
        if mist:
            row['mist_done'] = r.molecule_id in done
            o = g.assign(_h=hitmask, _s=g.mist.fillna(-1)).sort_values('_s', ascending=False, kind='stable')
            row['mist_rank_of_truth'] = int(np.argmax(o._h.values)) + 1 if row['generated'] else 0
            row['truth_mist'] = float(o._s.values[o._h.values].max()) if row['generated'] else np.nan
        rows.append(row)
    R = pd.DataFrame(rows)
    out = edits.replace('_edits.parquet', '_eval.parquet'); R.to_parquet(out, index=False)
    rec = lambda x, k: float(((x >= 1) & (x <= k)).mean())
    print(f'[{mode}] misses {len(R)} | generated {R.generated.mean():.3f} ({int(R.generated.sum())}) | truth in V66AG pool '
          f'{R.in_pool.mean():.3f} | generated AND not in pool {int((R.generated & ~R.in_pool).sum())} | median edits '
          f'{int(R.n_edits.median())}')
    print('   MSG fold of truth:', R.msg_fold.value_counts().to_dict())
    subsets = [('all', R)]
    if mist:
        R2 = R[R.mist_done]
        subsets = [('mist-scored', R2), ('mist-scored, truth not in MSG train', R2[R2.msg_fold != 'train'])]
    for nm, g in subsets:
        line = f'   {nm} n={len(g)}: parent@3 {rec(g.parent_rank_of_truth, 3):.3f} @10 {rec(g.parent_rank_of_truth, 10):.3f} ' \
               f'@25 {rec(g.parent_rank_of_truth, 25):.3f}'
        if mist:
            line += f' | MIST@3 {rec(g.mist_rank_of_truth, 3):.3f} @10 {rec(g.mist_rank_of_truth, 10):.3f} ' \
                    f'@25 {rec(g.mist_rank_of_truth, 25):.3f}'
        print(line)
    return R


if __name__ == '__main__':
    main(*sys.argv[1:6])
