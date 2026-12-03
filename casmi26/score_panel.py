"""Score a labelled panel's final predictions: MRR@25, top-1, truth-rank buckets and the rank-1<->2..5 swap oracle.

usage: python score_panel.py <submission.csv> <labels.csv>
Ranks use the competition identity (tautomer-canonical InChIKey14, first occurrence counts). Uses only the final CSV and
the labels; no candidate features.
"""
import sys

import numpy as np
import pandas as pd

import compare_channels as cc


def main(sub, lab):
    L = pd.read_csv(lab)
    tk = dict(zip(L.molecule_id, L['key'] if 'key' in L else L.ik14))
    S = pd.read_csv(sub, dtype=str, keep_default_na=False)
    cc.warm([s for v in S.smiles for s in v.split(';') if s])
    lists = {m: cc.dedup([cc.key(s) for s in v.split(';') if s]) for m, v in zip(S.molecule_id, S.smiles)}
    missing = [m for m in tk if m not in lists]
    r = np.array([(lists.get(m, []).index(t) + 1) if t in lists.get(m, []) else 0 for m, t in tk.items()])
    n = len(r); rr = np.where(r > 0, 1 / np.maximum(r, 1), 0)
    f = lambda lo, hi: int(((r >= lo) & (r <= hi)).sum())
    print(f'molecules {n} (missing from submission {len(missing)}) | list length median '
          f'{int(np.median([len(v) for v in lists.values()]))}')
    print(f'MRR@25 {rr.mean():.4f} | top-1 {f(1, 1) / n:.3f} | hit@5 {f(1, 5) / n:.3f} | hit@25 {f(1, 25) / n:.3f}')
    print(f'truth rank: 1 {f(1, 1)} | 2 {f(2, 2)} | 3-5 {f(3, 5)} | 6-25 {f(6, 25)} | absent {int((r == 0).sum())} '
          f'| absent from top 5: {int(((r == 0) | (r > 5)).sum())}')
    for k in (2, 3, 5):
        o = np.where((r >= 1) & (r <= k), 1.0, rr).mean()
        print(f'oracle swap rank 1 <-> truth at ranks 2..{k}: MRR {o:.4f} ({o - rr.mean():+.4f}, {f(2, k)} molecules)')
    print(f'per net rank-1/rank-2 swap on this panel: {0.5 / n:+.4f} MRR')


if __name__ == '__main__':
    main(*sys.argv[1:3])
