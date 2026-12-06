"""Rank-1 decision diagnostic for the four new scorers on the actual base (0.521) finalists of the labelled panels.

For each molecule: leader = base rank 1; rivals = same-formula members of the base top 25 (the only candidates the
0.526 isomer fusion can exchange with rank 1); strongest challenger = rival with the highest new-scorer fusion
S = sum_k lam_k * z_k (z within the leader's formula group, as gl_fuse.rerank_multi; uncovered -> 0).
Weights = the notebook's: negative-only lists V10/V9/CP/V11 0.48/0.22/0.16/0.14; otherwise the new-scorer part of
the positive weights 0.22/0.10/0.10/0.08 (ICE/GL not scored here). 'unlocked' adds z(base 1/(rank)) as rerank_multi
does (the rule if rank 1 were not locked, ICE/GL absent).
Truth = competition key + heavy-atom gate (dupaudit.Panel). Labels are read only here, after scoring.

    python newscore_eval.py
"""
import numpy as np
import pandas as pd

import dupaudit as da
from edit_short2 import PANELS

OUT = '/home/user/data/newscore'
W_NEG = dict(v10=0.48, v9=0.22, cp=0.16, v11=0.14)
W_POS = dict(v10=0.22, v9=0.10, cp=0.10, v11=0.08)


def z(v):
    a = np.array([np.nan if x is None or not np.isfinite(x) else x for x in v], float)
    ok = np.isfinite(a)
    if ok.sum() < 2 or np.std(a[ok]) < 1e-9:
        return np.zeros(len(a))
    return np.where(ok, (a - a[ok].mean()) / a[ok].std(), 0.0)


def correct(P, m, s):
    k, h = da.OK[s] if s in da.OK else da._both(s)[1]
    return k in P.truth[m][0] and h in P.truth[m][1]


def decide(G, P, m, cols, W, base_term):
    """G = leader's formula group (rank order). Returns (challenger row, favoured?, scores)."""
    S = sum(W[c] * z(G[c].tolist()) for c in cols)
    if base_term:
        S = S + z((1.0 / G['rank']).tolist())
    lead = S[0]
    j = 1 + int(np.argmax(S[1:]))
    return j, bool(S[j] > lead + 1e-9)


def main():
    rows = []
    for tag, base, lab, log in PANELS:
        P = da.Panel(tag, base, lab, log)
        D = pd.read_parquet(f'{OUT}/scores_{tag}.parquet')
        for m, g in D.groupby('molecule_id', sort=False):
            g = g.sort_values('rank').reset_index(drop=True)
            r_truth = next((int(r) for r, s in zip(g['rank'], g.smiles) if correct(P, m, s)), None)
            pol = g.pol.iloc[0]
            W = W_NEG if pol == 'neg' else W_POS
            G = g[g.formula == g.formula.iloc[0]].reset_index(drop=True)
            rec = dict(tag=tag, molecule_id=m, pol=pol, polclass='pos_only' if pol == 'pos' else 'neg_containing',
                       syn=P.syn[m], r_truth=r_truth, n_group=len(G), lead_ok=r_truth == 1)
            if len(G) >= 2:
                for name, cols, bt in (('fused', list(W), False), ('unlocked', list(W), True),
                                       ('v10', ['v10'], False), ('v9', ['v9'], False), ('cp', ['cp'], False), ('v11', ['v11'], False)):
                    j, fav = decide(G, P, m, cols, W, bt)
                    rec[f'{name}_chal_rank'] = int(G['rank'][j])
                    rec[f'{name}_chal_ok'] = correct(P, m, G.smiles[j])
                    rec[f'{name}_fav'] = fav
                rec['truth_in_group'] = any(correct(P, m, s) for s in G.smiles)
            rows.append(rec)
    R = pd.DataFrame(rows)
    R.to_csv(f'{OUT}/rank1_diag.csv', index=False)
    report(R)


def outcome(R, name):
    g = R[R.n_group >= 2]
    fav = g[f'{name}_fav']
    return dict(
        n=len(R), n_rivals=len(g),
        gain=int((fav & g[f'{name}_chal_ok'] & ~g.lead_ok).sum()),          # favours the correct challenger
        loss=int((fav & g.lead_ok).sum()),                                   # favours a wrong challenger over a correct leader
        hold_ok=int((~fav & g.lead_ok).sum()),
        miss=int((~fav & g[f'{name}_chal_ok']).sum()),                       # correct challenger not favoured
        neither_fav=int((fav & ~g.lead_ok & ~g[f'{name}_chal_ok']).sum()),   # neither correct, swap would be harmless
        neither_hold=int((~fav & ~g.lead_ok & ~g[f'{name}_chal_ok']).sum()),
        truth_other_member=int((~g.lead_ok & g.truth_in_group & ~g[f'{name}_chal_ok']).sum()))


def report(R):
    pd.set_option('display.width', 250)
    for scope, S in (('all', R), ('outside alkylamine/MULTIPLEX', R[~R.syn])):
        print(f'\n=== {scope}')
        out = []
        for pc in ('pos_only', 'neg_containing'):
            for tag in ('v1', 'v2', 'v4', 'pooled'):
                X = S[S.polclass == pc] if tag == 'pooled' else S[(S.polclass == pc) & (S.tag == tag)]
                for name in ('fused', 'unlocked', 'v10', 'v9', 'cp', 'v11'):
                    out.append(dict(polclass=pc, panel=tag, scorer=name, **outcome(X, name)))
        O = pd.DataFrame(out)
        print(O[O.scorer.isin(['fused', 'unlocked'])].to_string(index=False))
        print(O[(O.panel == 'pooled') & ~O.scorer.isin(['fused', 'unlocked'])].to_string(index=False))
        O.to_csv(f'{OUT}/rank1_counts_{"all" if scope == "all" else "nonsyn"}.csv', index=False)


if __name__ == '__main__':
    main()
