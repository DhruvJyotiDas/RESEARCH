"""Offline replay of opening the gated PubChem merge's lib_max >= LIB_TAU branch (frozen cell 43).

For the 'untouched' molecules (PubChem list non-empty, not in the promotion audit = lib_max >= 0.9), apply cell 43's own
merge / promote code (slots from channel rel vs REL_TH, promotion = (S > 6 and pop >= 5) or candidate_rel > 150) to the
given list, then score with metric keys. Reports dMRR on all molecules and with a source family excluded.
usage: python libtau_replay.py <list.csv> <pc_lists.json> <untouched.json> <labels.csv> [exclude_substring]
"""
import json
import sys

import numpy as np
import pandas as pd

import compare_channels as cc

REL_TH, S_TAU, POP_TAU = 600.0, 6.0, 5.0
SLOTS_AGG, SLOTS_GENTLE = [2, 4, 6, 8, 10], [4, 8, 12, 16, 20]


def merge(base, base_keys, pc, pc_keys, slots, n=25):          # verbatim frozen cell 43
    bk = set(base_keys)
    pcs = [s for s, k in zip(pc, pc_keys) if k not in bk]
    out, bi, pj = [], 0, 0
    for pos in range(1, n + 1):
        if pos in slots and pj < len(pcs):
            out.append(pcs[pj]); pj += 1
        elif bi < len(base):
            out.append(base[bi]); bi += 1
        elif pj < len(pcs):
            out.append(pcs[pj]); pj += 1
    return out


def promote(base, base_keys, pc, pc_keys, slots, n=25):        # verbatim frozen cell 43
    usual = merge(base, base_keys, pc, pc_keys, slots, n=n)
    if not pc:
        return usual
    top = pc[0]
    return ([top] + [x for x in usual if x != top])[:n]


def open_branch(smis, p):
    """cell 43 gated branch for one molecule. base keys: the PubChem channel's own inchikey14 convention is
    unknown for the stand-in list, so de-duplication uses metric keys of both (stricter than the notebook)."""
    keys = [cc.key(s) for s in smis]
    pk = [cc.key(s) for s in p['pc']]
    rel = (p['fz_top'] if p.get('fz_top') is not None else p['pc_fz'][0]) - p['best_pool_fz'] \
        if np.isfinite(p['best_pool_fz']) else 1e9
    slots = SLOTS_AGG if rel > REL_TH else SLOTS_GENTLE
    ev = p.get('promotion_evidence', {}).get(p['pc_keys'][0])
    if ev is None:
        prom = False; S = pop = crel = np.nan
    else:
        S, pop, raw = float(ev['S']), float(ev['pop']), float(ev['raw_fz'])
        crel = raw - p['best_pool_fz'] if np.isfinite(p['best_pool_fz']) else 1e9
        prom = bool((S > S_TAU and pop >= POP_TAU) or crel > 150.0)
    f = promote if prom else merge
    return f(smis, keys, p['pc'], pk, slots), dict(rel=rel, aggressive=rel > REL_TH, promoted=prom, S=S, pop=pop,
                                                   crel=crel, has_evidence=ev is not None)


def rank(lst, t):
    seen = []
    for s in lst:
        k = cc.key(s)
        if k and k not in seen:
            seen.append(k)
            if k == t:
                return len(seen)
        if len(seen) >= 25:
            break
    return None


def main(lst_csv, pc_json, unt_json, labels, excl=None):
    S = pd.read_csv(lst_csv, dtype=str, keep_default_na=False)
    B = {m: [s for s in v.split(';') if s] for m, v in zip(S.molecule_id, S.smiles)}
    PC = json.load(open(pc_json)); U = set(json.load(open(unt_json)))
    L = pd.read_csv(labels)
    if 'key' not in L:
        L['key'] = [cc.key(s) for s in L.smiles]
    T, SRC = dict(zip(L.molecule_id, L.key)), dict(zip(L.molecule_id, L.src))
    rows = []
    for m, lst in B.items():
        r0 = rank(lst, T[m]); r1, info = r0, {}
        if m in U and PC.get(m, {}).get('pc'):
            new, info = open_branch(lst, PC[m]); r1 = rank(new, T[m])
        rows.append(dict(molecule_id=m, src=SRC[m], untouched=m in U, r0=r0, r1=r1, **info))
    D = pd.DataFrame(rows)
    rr = lambda r: 0.0 if r is None or pd.isna(r) else 1.0 / r
    D['rr0'], D['rr1'] = D.r0.map(rr), D.r1.map(rr)
    D['top1_0'], D['top1_1'] = D.r0.eq(1), D.r1.eq(1)

    def rep(X, name):
        d = X.rr1 - X.rr0
        print(f'{name:28s} n={len(X):3d} MRR {X.rr0.mean():.4f} -> {X.rr1.mean():.4f} (d {d.mean():+.4f}) | '
              f'rank-1 gained {int((X.top1_1 & ~X.top1_0).sum())} lost {int((X.top1_0 & ~X.top1_1).sum())} | '
              f'improved {int((d > 0).sum())} worsened {int((d < 0).sum())} | top25 new {int((X.rr1 > 0).sum() - (X.rr0 > 0).sum())}')
    rep(D, 'all')
    if excl:
        rep(D[~D.src.str.contains(excl, case=False)], f'excl {excl}')
    u = D[D.untouched]
    print('untouched', len(u), '| promoted', int(u.promoted.fillna(False).sum()), 'aggressive', int(u.aggressive.fillna(False).sum()),
          'evidence', int(u.has_evidence.fillna(False).sum()))
    ch = D[D.rr1 != D.rr0]
    print(ch[['molecule_id', 'src', 'r0', 'r1', 'promoted', 'aggressive']].to_string(index=False))
    return D


if __name__ == '__main__':
    main(*sys.argv[1:])
