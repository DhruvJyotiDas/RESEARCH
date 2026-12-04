"""Two-list ensemble ceiling on a labelled panel (labels used for evaluation only).

usage: python ensemble_ceiling.py <labels.csv> <base.csv> <alt_name=alt_path> [...]
alt_path: submission-style csv (molecule_id, smiles ';'-joined) or an eng_lists.json ({mid: {smiles: [...]}}).
Keys: tautomer-canonical competition key (compare_channels.key), first 25 distinct keys = the scored list.
Per alternative, overall and split by known training overlap of the truth (MassSpecGym fold of its InChIKey14):
  MRR@25 base/alt; rank-1 disagreements -> base correct / alt correct / neither;
  base misses all 25 -> alt has truth in its top 5 (and top 25);
  oracle per-molecule max(RR_base, RR_alt) - MRR_base  (ceiling of any rule selecting one of the two lists).
Writes <base>_ceiling_<alt>.parquet with the per-molecule rows.
"""
import json
import sys

import numpy as np
import pandas as pd

import compare_channels as cc


def lists_from(path):
    if path.endswith('.json'):
        d = json.load(open(path))
        return {m: v['smiles'] for m, v in d.items()}
    S = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {m: [s for s in v.split(';') if s] for m, v in zip(S.molecule_id, S.smiles)}


def keyed(lst):
    return cc.dedup([k for k in (cc.key(s) for s in lst) if k])[:25]


def rank(keys, t):
    return keys.index(t) + 1 if t in keys else 0


def summarise(R, name):
    out = []
    groups = [('all', R)] + [(g, R[R.overlap == g]) for g in ('MSG-train', 'not-MSG-train')]
    for gname, g in groups:
        n = len(g)
        if n == 0:
            continue
        dis = g[g.base_top != g.alt_top]
        miss = g[g.rb == 0]
        out.append(dict(alt=name, group=gname, n=n, mrr_base=g.rrb.mean(), mrr_alt=g.rra.mean(),
                        oracle=np.maximum(g.rrb, g.rra).mean(), gain=np.maximum(g.rrb, g.rra).mean() - g.rrb.mean(),
                        disagree=len(dis), dis_base_ok=int((dis.rb == 1).sum()), dis_alt_ok=int((dis.ra == 1).sum()),
                        dis_neither=int(((dis.rb != 1) & (dis.ra != 1)).sum()), base_miss25=len(miss),
                        miss_alt_top5=int(((miss.ra >= 1) & (miss.ra <= 5)).sum()),
                        miss_alt_top25=int((miss.ra >= 1).sum()), alt_better=int((g.rra > g.rrb).sum()),
                        base_better=int((g.rrb > g.rra).sum())))
    return out


def main(labels, base, *alts):
    L = pd.read_csv(labels)
    msg = pd.read_parquet('/home/user/data/msg/msg_keys.parquet')
    fold = {}
    for f in ('test', 'val', 'train'):
        fold.update({k: f for k in msg[msg.fold == f].ik14})
    B = lists_from(base)
    A = {a.split('=', 1)[0]: lists_from(a.split('=', 1)[1]) for a in alts}
    cc.warm(list({s for D in [B, *A.values()] for v in D.values() for s in v[:60]}))
    rows = []
    for name, D in A.items():
        R = []
        for r in L.itertuples(index=False):
            kb, ka = keyed(B.get(r.molecule_id, [])), keyed(D.get(r.molecule_id, []))
            rb, ra = rank(kb, r.key), rank(ka, r.key)
            R.append(dict(molecule_id=r.molecule_id, overlap='MSG-train' if fold.get(r.ik14) == 'train' else 'not-MSG-train',
                          base_top=kb[0] if kb else '', alt_top=ka[0] if ka else '', rb=rb, ra=ra,
                          rrb=1 / rb if rb else 0.0, rra=1 / ra if ra else 0.0))
        R = pd.DataFrame(R)
        R.to_parquet(base.replace('.csv', f'_ceiling_{name}.parquet'), index=False)
        rows += summarise(R, name)
    T = pd.DataFrame(rows)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print(T.round(4).to_string(index=False))
    return T


if __name__ == '__main__':
    main(*sys.argv[1:])
