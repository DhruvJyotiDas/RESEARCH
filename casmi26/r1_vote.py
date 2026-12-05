"""Rank-1 disagreement swap test: per-spectrum simulator votes (pre-registered rule, see NOTES.md 2026-12-05).
A = cell-48 / base rank-1 pick, B = Engine 2 rank-1 pick. Votes per covered spectrum from sim_peaks 'sims'.
usage: python r1_vote.py <disagree.csv> <meta.csv> <pred_ice.json> <pred_gl.json> <n_total>
"""
import json
import sys

import numpy as np
import pandas as pd

EPS = 0.01


def votes(d, a, b):
    if d is None or a not in d['sims'] or b not in d['sims']:
        return 0, 0, 0
    sa, sb = d['sims'][a], d['sims'][b]
    pa = pb = n = 0
    for x, y in zip(sa, sb):
        if x is None or y is None:
            continue
        n += 1
        if y - x > EPS: pb += 1
        elif x - y > EPS: pa += 1
    return pb, pa, n


def main(dis, meta, pice, pgl, ntot):
    D = pd.read_csv(dis).merge(pd.read_csv(meta), on='mid')
    I, G = json.load(open(pice)), json.load(open(pgl))
    for name, P in (('ice', I), ('gl', G)):
        v = [votes(P.get(m), a, b) for m, a, b in zip(D.mid, D.A, D.B)]
        D[f'{name}_forB'], D[f'{name}_forA'], D[f'{name}_n'] = zip(*v)
        D[f'{name}_majB'] = D[f'{name}_forB'] * 2 > D[f'{name}_n']
        D[f'{name}_meanB'] = [(np.nanmean([y - x for x, y in zip(P[m]['sims'][a], P[m]['sims'][b])
                                           if x is not None and y is not None]) if m in P and a in P[m]['sims']
                               and b in P[m]['sims'] else np.nan) for m, a, b in zip(D.mid, D.A, D.B)]
    D['cls'] = np.where(D.e2_ok, 'E2', np.where(D.c48_ok, 'c48', 'neither'))
    D['elig'] = D.e2pick_in_c48.eq(2) & D.n_cov.ge(2)
    D['swap'] = D.elig & D.ice_majB & D.gl_majB
    print('per-class: both simulators majority for E2 pick (all disagreements with >=1 covered spectrum)')
    C = D[D.n_cov > 0]
    print(pd.crosstab(C.cls, C.ice_majB & C.gl_majB, margins=True))
    print('mean per-spectrum sim(B)-sim(A) by class:'); print(C.groupby('cls')[['ice_meanB', 'gl_meanB']].mean().round(4))
    print('eligible (E2 pick at rank 2, >=2 covered):', int(D.elig.sum()), D[D.elig].cls.value_counts().to_dict())
    S = D[D.swap]
    gain, loss = int((S.cls == 'E2').sum()), int((S.cls == 'c48').sum())
    # rank-2 swap: E2-correct goes 2->1 (+0.5), c48-correct goes 1->2 (-0.5)
    print(f'RULE swaps {len(S)} | rank-1 gained {gain} lost {loss} neither {len(S) - gain - loss} | '
          f'dMRR = ({gain}-{loss})*0.5/{ntot} = {(gain - loss) * 0.5 / ntot:+.4f}')
    # null: random label flips per spectrum (same eligible molecules, same n)
    rng = np.random.default_rng(0); E = D[D.elig]; nulls = []
    for _ in range(2000):
        net = 0
        for m, a, b, c in zip(E.mid, E.A, E.B, E.cls):
            ok = True
            for P in (I, G):
                sa, sb = P[m]['sims'][a], P[m]['sims'][b]
                pr = [(x, y) if rng.random() < .5 else (y, x) for x, y in zip(sa, sb) if x is not None and y is not None]
                fb = sum(y - x > EPS for x, y in pr)
                ok &= fb * 2 > len(pr)
            if ok: net += (c == 'E2') - (c == 'c48')
        nulls.append(net)
    nulls = np.array(nulls)
    print(f'null (per-spectrum label flips): net gain mean {nulls.mean():+.2f}, 95% [{np.percentile(nulls, 2.5):+.0f}, '
          f'{np.percentile(nulls, 97.5):+.0f}], P(null >= observed {gain - loss:+d}) = {(nulls >= gain - loss).mean():.3f}')
    D.to_csv(dis.replace('.csv', '_votes.csv'), index=False)
    return D


if __name__ == '__main__':
    main(*sys.argv[1:5], int(sys.argv[5]))
