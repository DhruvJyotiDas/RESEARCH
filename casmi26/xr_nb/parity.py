"""Parity: notebook XR cell (_xr_decide) vs the standalone frozen rule (tf_score.decide + xr_rule gate @1d85699).

A. All cached decisions (v1/v2/v4, emulated 0.526 order, real spectra): molecule-by-molecule sel/cls/promote and the
   reordered list.  Molecules without a V10 record must be left unchanged.
B. Key parity: notebook _xr_key vs dupaudit official key on every top-5 candidate.
C. STRAT-restored fixture: the base 0.521 list (the pre-fusion order STRAT restores) scored with the SAME V10 store joined
   by SMILES; standalone frozen decide() on that list vs the notebook; checks the challenger's score/class belong to the
   candidate now at that rank.  Candidates without a score are missing (NaN).
D. Named fixtures: skeletal promotion, different-formula promotion, positional rejection, missing-score skips,
   unparsable pick.  Writes data/tf/xr_parity.json.
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import dupaudit as da
from fb_pilot import PANEL, split
from tf_eval import kind
from tf_score import decide, emu_lists

D = '/home/user/data'
src = open(os.path.join(HERE, 'xr_cell.py')).read().replace('XR_ON = True', 'XR_ON = False', 1)
NB = {}
exec(compile(src, 'xr_cell.py', 'exec'), NB)


def frozen(lst, v10d):
    """Standalone frozen rule on an arbitrary list: tf_score.decide (v10 method) + xr_rule gate + tf_score reorder."""
    top = lst[:5]
    v = np.array([np.nan if v10d.get(c) is None or not np.isfinite(v10d.get(c)) else v10d[c] for c in top], float)
    g = dict(cands=top, keys=[da.okey(c) for c in top], v10p=v, covp=np.full(len(top), np.nan), v10s=v[:, None])
    d = [x for x in decide(g) if x['method'] == 'v10'][0]
    sel = d['sel']; k = None
    if sel is not None:
        try:
            k = kind(top[0], top[sel])
        except Exception:
            k = None
    xp = bool(d['promote']) and k in ('skeletal', 'different formula')
    new = [lst[sel]] + lst[:sel] + lst[sel + 1:] if xp else list(lst)
    return dict(sel_smiles=None if sel is None else top[sel], v10_promote=bool(d['promote']), cls=k, promote=xp), new


def main():
    X = pd.read_parquet(f'{D}/tf/xr_decisions.parquet')
    rep = dict(rule_commit='1d85699')
    mism, fx, keymis, n_nokey = [], {}, 0, 0
    nA = nprom = 0
    restored = dict(n=0, differ_top5=0, mism=0, promote=0, nb_promote=0, missing_lead=0)
    for tag in ('v1', 'v2', 'v4'):
        L = emu_lists(tag)
        S = pd.read_parquet(f'{D}/tf/{tag}_real.parquet')
        store = {m: {r.smiles: (None if not np.isfinite(r.v10p) else float(r.v10p)) for r in g.itertuples()}
                 for m, g in S.groupby('molecule_id')}
        Xt = X[X.tag == tag].set_index('molecule_id')
        da.warm({s for m in L for s in L[m][:5]})
        for m, lst in L.items():
            v10d = store.get(m)
            new, info = NB['_xr_decide'](lst, v10d, key=da.okey)
            if m not in Xt.index:                       # no V10 record: must be unchanged, no pick
                assert v10d is None
                if new != lst or info['sel_smiles'] is not None:
                    mism.append((tag, m, 'unscored changed'))
                continue
            nA += 1
            r = Xt.loc[m]
            fz, fnew = frozen(lst, v10d)
            exp = dict(sel_smiles=r.sel_smiles, v10_promote=bool(r.v10_promote), cls=r.cls, promote=bool(r.xr_promote))
            got = {k: info[k] for k in exp}
            if got != exp or fz != exp or new != fnew:
                mism.append((tag, m, str(exp), str(got), str(fz)))
            # identity: selected score and class belong to the candidate now at that rank
            if info['sel_rank'] is not None:
                assert lst[info['sel_rank'] - 1] == info['sel_smiles']
                assert math.isclose(info['sel_v10'], v10d[info['sel_smiles']], rel_tol=0, abs_tol=0)
            if info['promote']:
                nprom += 1
                assert new[0] == info['sel_smiles'] and new[1] == lst[0] and new[5:] == lst[5:]
                k = info['cls']
                fx.setdefault(k + ' promotion', dict(tag=tag, molecule_id=m, sel_rank=info['sel_rank'],
                                                    lead=lst[0], pick=info['sel_smiles'], lead_v10=info['lead_v10'],
                                                    pick_v10=info['sel_v10'], old_top5=lst[:5], new_top5=new[:5]))
            elif info['v10_promote'] and info['cls'] == 'positional':
                assert new == lst
                fx.setdefault('positional rejection', dict(tag=tag, molecule_id=m, sel_rank=info['sel_rank'],
                                                           lead=lst[0], pick=info['sel_smiles'], lead_v10=info['lead_v10'],
                                                           pick_v10=info['sel_v10'], list_unchanged=new == lst))
            elif info['sel_rank'] is not None and not info['v10_promote']:
                assert new == lst
                fx.setdefault('pick below leader (no promotion)', dict(tag=tag, molecule_id=m, lead_v10=info['lead_v10'],
                                                                       pick_v10=info['sel_v10'], list_unchanged=True))
            if info['lead_v10'] is None:
                assert new == lst and not info['v10_promote']
                fx.setdefault('leader score missing', dict(tag=tag, molecule_id=m, list_unchanged=True))
            for c in lst[:5]:
                a, b = NB['_xr_key'](c), da._official(c)
                keymis += a != b; n_nokey += a is None
        # C. STRAT-restored fixture: base (pre-fusion) 0.521 order, same V10 store joined by SMILES
        B = pd.read_csv(PANEL[tag][0], dtype=str, keep_default_na=False)
        for m, v in zip(B.molecule_id, B.smiles):
            if m not in store:
                continue
            b = split(v)[:25]
            da.warm(b[:5])
            restored['n'] += 1
            restored['differ_top5'] += b[:5] != L[m][:5]
            new, info = NB['_xr_decide'](b, store[m], key=da.okey)
            fz, fnew = frozen(b, store[m])
            got = {k: info[k] for k in fz}
            if got != fz or new != fnew:
                restored['mism'] += 1
            if info['sel_rank'] is not None:
                assert b[info['sel_rank'] - 1] == info['sel_smiles'] and info['sel_v10'] == store[m][info['sel_smiles']]
            restored['promote'] += fz['promote']; restored['nb_promote'] += info['promote']
            restored['missing_lead'] += info['lead_v10'] is None
            if info['promote'] and b[:5] != L[m][:5] and 'STRAT-restored list promotion' not in fx:
                fx['STRAT-restored list promotion'] = dict(tag=tag, molecule_id=m, restored_top5=b[:5],
                                                           fused_top5=L[m][:5], new_top5=new[:5], cls=info['cls'],
                                                           sel_rank=info['sel_rank'])
            if not info['promote'] and b[:5] != L[m][:5] and 'STRAT-restored list kept' not in fx:
                fx['STRAT-restored list kept'] = dict(tag=tag, molecule_id=m, list_unchanged=new == b,
                                                      sel_rank=info['sel_rank'], cls=info['cls'])
    # D. synthetic edge fixtures (independent of cached data)
    a, b, c = 'CCO', 'COC', 'CC(C)O'
    syn = {}
    syn['store missing'] = NB['_xr_decide']([a, b, c], None)[0] == [a, b, c]
    syn['leader NaN'] = NB['_xr_decide']([a, b, c], {a: float('nan'), b: 9.0, c: 9.0})[0] == [a, b, c]
    syn['all challengers missing'] = NB['_xr_decide']([a, b, c], {a: 1.0})[0] == [a, b, c]
    syn['tie -> better rank, equal to leader -> no promote'] = NB['_xr_decide']([a, b, c], {a: 2.0, b: 2.0, c: 2.0})[1]['sel_rank'] == 2
    nw, inf = NB['_xr_decide'](['CCCC', 'CC(C)C', 'CCCCC', 'CCO'], {'CCCC': 1.0, 'CC(C)C': 3.0, 'CCCCC': 3.0, 'CCO': 9.0})
    syn['rank-5+ ignored, tie to better rank'] = inf['sel_rank'] == 4 and nw == ['CCO', 'CCCC', 'CC(C)C', 'CCCCC']
    syn['unparsable pick -> kept'] = NB['_xr_decide']([a, 'C1CC', c], {a: 1.0, 'C1CC': 5.0, c: 0.0})[0] == [a, 'C1CC', c]
    syn['same key as leader skipped'] = NB['_xr_decide'](['OC=C', 'CC=O', c], {'OC=C': 1.0, 'CC=O': 9.0, c: 0.5})[1]['sel_rank'] in (None, 3)
    nw, inf = NB['_xr_decide']([a, b, c, 'CCCO', 'CCN', 'CCC'], {a: 0.0, 'CCN': 5.0, 'CCC': 99.0})
    syn['pick at rank 5 shifts ranks 1-4, rank 6 unchanged'] = nw == ['CCN', a, b, c, 'CCCO', 'CCC'] and inf['cls'] == 'different formula'
    rep.update(A_molecules=nA, A_promotions=nprom, A_mismatches=len(mism), mismatch_examples=mism[:10],
               B_key_mismatches=int(keymis), B_key_none=int(n_nokey), C_restored=restored, fixtures=fx, synthetic=syn)
    json.dump(rep, open(f'{D}/tf/xr_parity.json', 'w'), indent=1, default=str)
    print(json.dumps({k: v for k, v in rep.items() if k != 'fixtures'}, indent=1, default=str))
    print('fixtures:', list(fx))
    assert not mism and restored['mism'] == 0 and all(syn.values()) and keymis == 0


if __name__ == '__main__':
    main()
