"""Cost/benefit accounting of AI2 (frozen) and the earlier GLI AN2 rank-2 insert, replayed on a panel's 0.521 base lists.

usage: python eval_ai2.py <base.csv> <analog_cands.json> <analog_audit.csv> <labels.csv> <tag>
AN2 (GLI fork cell 36, replayed here on the reranked base; in GLI it ran before ICE/GL fusion): eligible = direct < 0.80
and top-1 pred >= -0.5; the top 50 % of eligible molecules by pred; the top-1 is put at rank 2 (moved there if already
in the list below rank 2, inserted otherwise).
"""
import json
import sys

import numpy as np
import pandas as pd

import compare_channels as cc
from analog_insert import _ik14_factory, apply
from eval_v4 import labels

ik14 = _ik14_factory()


def keyed(smis):
    ks = []
    for s in str(smis).split(';'):
        k = cc.key(s) if s else None
        if k and k not in ks:
            ks.append(k)
    return ks[:25]


def an2(sub, A, audit):
    top = dict(zip(audit.molecule_id.astype(str), audit.top_smiles))
    elig = []
    for m in sub.molecule_id.astype(str):
        a = A.get(m)
        if not a or a['direct'] >= 0.80 or not a['cands'] or m not in top:
            continue
        k, pr = max(a['cands'].items(), key=lambda kv: kv[1])
        if pr >= -0.5:
            elig.append((pr, m, k, top[m]))
    elig.sort(reverse=True)
    chosen = {m: (k, s) for _, m, k, s in elig[:int(round(0.5 * len(elig)))]}
    new = []
    for m, smis in zip(sub.molecule_id.astype(str), sub.smiles):
        c = chosen.get(m)
        if c is None:
            new.append(smis)
            continue
        k, s = c
        lst = [t for t in smis.split(';') if t][:25]
        keys = [ik14(t) for t in lst]
        if k in keys[:2]:
            new.append(smis)
            continue
        if k in keys:
            j = keys.index(k); s = lst.pop(j); keys.pop(j)
        new.append(';'.join((lst[:1] + [s] + lst[1:])[:25]))
    return sub.assign(smiles=new), len(elig), len(chosen)


def account(name, S0, S1, L, A, n_boot=10000):
    T = L.set_index('molecule_id').key.to_dict()
    npc = L.set_index('molecule_id').np_group.ne('unclassified (no NP class assigned)').to_dict() \
        if 'np_group' in L else {}
    b0 = dict(zip(S0.molecule_id, S0.smiles)); b1 = dict(zip(S1.molecule_id, S1.smiles))
    rows = []
    for m in T:
        k0, k1 = keyed(b0[m]), keyed(b1[m])
        r0 = k0.index(T[m]) + 1 if T[m] in k0 else None
        r1 = k1.index(T[m]) + 1 if T[m] in k1 else None
        a = A.get(m)
        rows.append(dict(molecule_id=m, changed=b0[m] != b1[m], r0=r0, r1=r1,
                         direct=(a or {}).get('direct', np.nan), np_class=npc.get(m)))
    D = pd.DataFrame(rows)
    rr = lambda r: 0.0 if r is None or pd.isna(r) else 1.0 / r
    D['d'] = D.r1.map(rr) - D.r0.map(rr)
    n = len(D)
    ent = D[D.r0.isna() & D.r1.notna()]
    down = D[D.r0.notna() & D.r1.notna() & (D.r1 > D.r0)]
    out = D[D.r0.notna() & D.r1.isna()]
    up = D[D.r0.notna() & D.r1.notna() & (D.r1 < D.r0)]
    rng = np.random.default_rng(0)
    x = D.d.values
    bs = [x[rng.integers(0, n, n)].mean() for _ in range(n_boot)]
    print(f'--- {name}: lists changed {int(D.changed.sum())}/{n} | previously missing entered top-25: {len(ent)} '
          f'(landing ranks {sorted(int(v) for v in ent.r1)}) | existing answers moved down {len(down)} '
          f'(sum dRR {down.d.sum():+.3f}), pushed out {len(out)}, moved up {len(up)}')
    print(f'    MRR@25 {D.r0.map(rr).mean():.4f} -> {D.r1.map(rr).mean():.4f} = {x.mean():+.4f} '
          f'[{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}] | rank-1 changes '
          f'{int(((D.r0 == 1) != (D.r1 == 1)).sum())} | gain from entries {ent.d.sum() / n:+.4f}, '
          f'loss from displacement {(down.d.sum() + out.d.sum()) / n:+.4f}')
    ch = D[D.changed]
    for lab, sub in (('direct>=0.80', ch[ch.direct >= 0.8]), ('direct<0.80', ch[ch.direct < 0.8])):
        print(f'    {lab}: changed {len(sub)}, entries {int((sub.r0.isna() & sub.r1.notna()).sum())}, '
              f'dMRR contribution {sub.d.sum() / n:+.4f}')
    if npc:
        for lab, f in (('NP-classified', True), ('unclassified', False)):
            sub = D[D.np_class == f]
            print(f'    {lab}: n {len(sub)}, entries {int((sub.r0.isna() & sub.r1.notna()).sum())}, '
                  f'dMRR contribution {sub.d.sum() / n:+.4f}')
    return D


def main(base, cands, aud, lab, tag):
    S0 = pd.read_csv(base, dtype=str, keep_default_na=False)
    A = json.load(open(cands))
    AU = pd.read_csv(aud, dtype={'molecule_id': str})
    L = labels(lab)
    S1, st = apply(S0, AU)
    print(f'===== {tag}: AI2 {st}')
    D1 = account(f'{tag} AI2 (frozen)', S0, S1, L, A)
    S2, ne, nc = an2(S0, A, AU)
    print(f'===== {tag}: GLI AN2 replay: eligible {ne}, chosen {nc}')
    D2 = account(f'{tag} GLI-AN2', S0, S2, L, A)
    c1, c2 = set(D1[D1.changed].molecule_id), set(D2[D2.changed].molecule_id)
    print(f'    overlap of changed lists AI2 & AN2: {len(c1 & c2)} | AI2 only {len(c1 - c2)} | AN2 only {len(c2 - c1)}')
    D1.to_csv(f'/home/user/data/ai2_account_{tag}.csv', index=False)


if __name__ == '__main__':
    main(*sys.argv[1:])
