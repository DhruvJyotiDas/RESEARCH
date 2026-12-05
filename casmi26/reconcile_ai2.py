"""Per-molecule reconciliation of the AI2 replay. usage: reconcile_ai2.py <base.csv> <analog_audit.csv> <labels.csv> <out.csv>"""
import sys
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


base, aud, lab, out = sys.argv[1:5]
S0 = pd.read_csv(base, dtype=str, keep_default_na=False)
AU = pd.read_csv(aud, dtype={'molecule_id': str})
S1, st = apply(S0, AU)
L = labels(lab).set_index('molecule_id')
top = dict(zip(AU.molecule_id, AU.top_smiles))
rows = []
for m, a, b in zip(S0.molecule_id, S0.smiles, S1.smiles):
    t = L.at[m, 'key']; k0, k1 = keyed(a), keyed(b)
    r0 = k0.index(t) + 1 if t in k0 else None
    r1 = k1.index(t) + 1 if t in k1 else None
    ins = top.get(m) if a != b else None
    ik_in, key_in = (ik14(ins), cc.key(ins)) if ins else (None, None)
    raw0 = [x for x in a.split(';') if x][:25]
    rows.append(dict(molecule_id=m, changed=a != b, truth_key=t, old_rank=r0, new_rank=r1,
                     inserted_ik14=ik_in, inserted_key=key_in,
                     inserted_is_truth=key_in == t if ins else False,
                     inserted_key_already_in_list=(key_in in k0) if ins else False,
                     inserted_key_pos_in_list=(k0.index(key_in) + 1) if ins and key_in in k0 else None,
                     n_raw_entries=len(raw0), n_distinct_keys_before=len(k0), n_distinct_keys_after=len(k1),
                     dRR=(1 / r1 if r1 else 0) - (1 / r0 if r0 else 0)))
D = pd.DataFrame(rows); n = len(D)
D.to_csv(out, index=False)
def cls(r):
    if not r.changed: return 'unchanged list'
    if pd.isna(r.old_rank) and pd.notna(r.new_rank): return 'ENTERED (truth was absent)'
    if r.inserted_is_truth and pd.notna(r.old_rank): return 'PROMOTED from within list (key match, different ik14)'
    if pd.notna(r.old_rank) and pd.notna(r.new_rank) and r.new_rank > r.old_rank: return 'moved down'
    if pd.notna(r.old_rank) and pd.notna(r.new_rank) and r.new_rank < r.old_rank: return 'moved up (other)'
    if pd.notna(r.old_rank) and pd.isna(r.new_rank): return 'pushed out'
    return 'changed, truth rank unchanged'
D['class'] = D.apply(cls, axis=1)
print('AI2', st, '| n =', n)
g = D.groupby('class').agg(molecules=('dRR', 'size'), sum_dRR=('dRR', 'sum'))
g['dMRR'] = g.sum_dRR / n; print(g.to_string(float_format=lambda x: f'{x:+.5f}'))
print(f'TOTAL sum dRR {D.dRR.sum():+.4f} / {n} = dMRR {D.dRR.sum() / n:+.5f}')
ch = D[D.changed]
print('changed lists whose inserted candidate is a key-duplicate of an existing list member:',
      int(ch.inserted_key_already_in_list.sum()), '(of which the truth:', int((ch.inserted_key_already_in_list & ch.inserted_is_truth).sum()), ')')
print(D[D['class'].str.startswith(('ENTERED', 'PROMOTED', 'moved up'))][['molecule_id', 'class', 'old_rank', 'new_rank',
      'inserted_key_pos_in_list', 'dRR']].to_string(index=False))
