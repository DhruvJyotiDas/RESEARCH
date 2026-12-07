"""Pilot set = the 42 E cases + 2 matched base hits each (same panel, same source group, not alkylamine/MULTIPLEX,
truth in base top 25 under the official key, nearest truth mass; without replacement). Labels used for selection only."""
import numpy as np, pandas as pd
import dupaudit as da
from edit_short2 import PANELS
D = '/home/user/data'
R = pd.read_csv(f'{D}/fb/reach.csv')
rows = [dict(tag=r.tag, molecule_id=r.molecule_id, role='E') for r in R.itertuples()]
used = set(R.molecule_id)
for tag, b, l, g in PANELS:
    P = da.Panel(tag, b, l, g); rk = P.ranks(P.lists)
    L = pd.read_csv(l).set_index('molecule_id')
    sg = lambda s: 'Eawag' if 'Eawag' in s else ('Qingdao' if 'Qingdao' in s else 'other')
    from fb_pilot import fm_of
    H = [(m, sg(str(L.src[m])), fm_of(str(L.smiles[m]).split(',')[0])[1], rk[m]) for m in P.mols
         if rk[m] is not None and not P.syn[m]]
    for r in R[R.tag == tag].itertuples():
        mass = fm_of(str(L.smiles[r.molecule_id]).split(',')[0])[1]
        cand = sorted([h for h in H if h[1] == r.srcg and h[0] not in used], key=lambda h: abs(h[2] - mass))[:2]
        for h in cand:
            used.add(h[0]); rows.append(dict(tag=tag, molecule_id=h[0], role='hit', hit_rank=h[3], for_e=r.molecule_id))
S = pd.DataFrame(rows); S.to_csv(f'{D}/fb/pilot_set.csv', index=False)
print(S.role.value_counts().to_dict(), S.groupby('role').tag.value_counts().to_dict())
print('hit ranks', S.hit_rank.value_counts().sort_index().to_dict())
