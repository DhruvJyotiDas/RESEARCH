"""Replay a one-candidate insertion policy driven by MIST over V66AG's final lists (labels for evaluation only).

usage: python replay_insert.py <mist_scores.parquet> <v66ag_submission.csv> <labels.csv> <edits_nat> <edits_mask>
Policy INS(tau) (label-free, fixed before results):
  e*  = the highest-MIST edit of the molecule that is not already in V66AG's list (InChIKey14).
  pos = the first final rank i in 1..5 whose candidate has a MIST score in the same formula group and
        MIST(e*) - MIST(list[i]) >= tau; e* is inserted at i, everything from i down shifts by one, list cut to 25.
  no such i -> no insertion.  Also reported: APPEND (e* always placed at rank 25), the low-displacement variant.
Panels: natural (V66AG's real lists: measures displacement losses; the truth is never a new edit there) and masked
(truth deleted from V66AG's list before seeding: measures gains on simulated omissions; baseline MRR there is 0 for
molecules whose truth sat in the list). Only molecules with MIST scores enter.
"""
import sys

import numpy as np
import pandas as pd

import compare_channels as cc


def rr(lst, t):
    return 1.0 / (lst.index(t) + 1) if t in lst[:25] else 0.0


def run(M, S, L, E, mask, tau):
    tk = dict(zip(L.molecule_id, L['key'])); tik = dict(zip(L.molecule_id, L.ik14))
    ms = {(m, s): v for m, s, v in zip(M.molecule_id, M.smiles, M.mist)}
    done = set(M.molecule_id)
    res = []
    for mid, v in zip(S.molecule_id, S.smiles):
        if mid not in done or mid not in tk:
            continue
        smis, keys, seen = [], [], set()
        for s in v.split(';'):
            k = cc.key(s) if s else None
            if k is None or k in seen or (mask and k == tk[mid]):
                continue
            seen.add(k); smis.append(s); keys.append(k)
        base = rr(keys, tk[mid])
        g = E[E.molecule_id == mid]
        g = g.assign(m=[ms.get((mid, s), np.nan) for s in g.smiles]).dropna(subset=['m'])
        out = dict(molecule_id=mid, base=base, ins_pos=0, ins_correct=False, new=base, append=base, displaced=None)
        if len(g):
            e = g.loc[g.m.idxmax()]
            ek = e.ik14
            correct = ek in (tik[mid], tk[mid])
            pos = 0
            for i in range(min(5, len(smis))):
                mi = ms.get((mid, smis[i]))
                if mi is not None and not np.isnan(mi) and e.m - mi >= tau:
                    pos = i + 1
                    break
            tkey = tk[mid]
            ins_key = tkey if correct else '__new__'
            if pos:
                nk = keys[:pos - 1] + [ins_key] + keys[pos - 1:]
                out.update(ins_pos=pos, new=rr(nk[:25], tkey), displaced=keys[pos - 1] if pos - 1 < len(keys) else None)
            ak = keys[:24] + [ins_key]
            out.update(ins_correct=bool(correct), append=rr(ak, tkey), e_mist=float(e.m))
        res.append(out)
    return pd.DataFrame(res)


def main(mist, sub, labels, en, em):
    M = pd.read_parquet(mist); S = pd.read_csv(sub, dtype=str, keep_default_na=False); L = pd.read_csv(labels)
    cc.warm([s for v in S.smiles for s in v.split(';') if s])
    for nm, path, mask in (('natural', en, False), ('masked', em, True)):
        E = pd.read_parquet(path)
        for tau in (0.0, 0.05):
            R = run(M, S, L, E, mask, tau)
            n = len(R); ins = R[R.ins_pos > 0]
            d = R.new - R.base
            print(f'[{nm} tau={tau}] mols {n} | insertions {len(ins)} (correct {int(ins.ins_correct.sum())}) | landing ranks '
                  f'{ins.ins_pos.value_counts().sort_index().to_dict()} | MRR {R.base.mean():.4f} -> {R.new.mean():.4f} '
                  f'({d.mean():+.4f}; gains {int((d > 0).sum())}, losses {int((d < 0).sum())}, first places lost '
                  f'{int(((R.base == 1) & (R.new < 1)).sum())}) | APPEND@25 {R.append.mean() - R.base.mean():+.4f} '
                  f'(correct top edits {int(R.ins_correct.sum())})')


if __name__ == '__main__':
    main(*sys.argv[1:6])
