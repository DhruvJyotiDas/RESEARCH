"""Frozen rank-1 swap rule (Engine 2 pick + simulator per-spectrum majority). Pre-registered 2026-12-05 (NOTES.md).

Applied AFTER the final base (V66AG final + formula_consensus). For each molecule:
  A = base list's first entry with a metric key, B = Engine 2's first entry with a metric key (eng_lists.json).
  Eligible iff key(B) != key(A), key(B) is the base list's SECOND distinct metric key, and the molecule has >= 2
  covered spectra (positive mode, [M+H]+ / [M+Na]+ -- the simulators' coverage).
  Swap iff on a STRICT majority of covered spectra ICEBERG prefers B by > 0.01 entropy similarity AND, separately,
  GLACIER prefers B by > 0.01 on a strict majority. (ICE+GL = one simulator family, one vote; both must agree.)
  Swap = B's first SMILES moves to position 1; every other entry keeps its relative order.
Fallback: any missing prediction / error -> molecule keeps the base order (no swap).

usage:
  python r1_rule.py eligible <base.csv> <eng_lists.json> <test.parquet> <out_dir>     -> elig.csv, sim_in.json
  (simenv) sim_peaks.py {ice,gl} <out_dir>/sim_in.json <out_dir>/pred_{ice,gl}.json
  python r1_rule.py apply <base.csv> <out_dir> <out.csv>
  python r1_rule.py eval <base.csv> <out.csv> <labels.csv> <out_dir>
"""
import json
import os
import sys

import pandas as pd

import compare_channels as cc
import distinctive_peaks as dp

EPS = 0.01
MIN_COV = 2


def first_keyed(lst):
    for s in lst:
        k = cc.key(s)
        if k:
            return s, k
    return None, None


def distinct_keys(lst, n=25):
    out = []
    for s in lst:
        k = cc.key(s)
        if k and k not in out:
            out.append(k)
            if len(out) >= n:
                break
    return out


def read_lists(path):
    S = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {m: [s for s in v.split(';') if s] for m, v in zip(S.molecule_id, S.smiles)}, list(S.molecule_id)


def eligible(base, eng_json, test, od):
    os.makedirs(od, exist_ok=True)
    B, _ = read_lists(base)
    E = json.load(open(eng_json))
    te = pd.read_parquet(test)
    rows, sim = [], []
    for m, lst in B.items():
        a, ka = first_keyed(lst)
        b, kb = first_keyed((E.get(m) or {}).get('smiles') or [])
        dk = distinct_keys(lst, 2)
        sp = [x for x in dp.spectra_from_test(te, m) if dp.covered(x)]
        ok = bool(a and b and kb != ka and len(dk) == 2 and dk[1] == kb and len(sp) >= MIN_COV)
        rows.append(dict(molecule_id=m, A=a, B=b, key_A=ka, key_B=kb, n_cov=len(sp), eligible=ok))
        if ok:
            sim.append(dict(mid=m, cands=[a, b], spectra=sp))
    pd.DataFrame(rows).to_csv(os.path.join(od, 'elig.csv'), index=False)
    json.dump(sim, open(os.path.join(od, 'sim_in.json'), 'w'))
    print('eligible', len(sim), 'of', len(rows))


def majority_for_b(pred, m, a, b):
    d = pred.get(m)
    if not d or a not in d.get('sims', {}) or b not in d.get('sims', {}):
        return None
    pairs = [(x, y) for x, y in zip(d['sims'][a], d['sims'][b]) if x is not None and y is not None]
    if not pairs:
        return None
    return sum(y - x > EPS for x, y in pairs) * 2 > len(pairs)


def apply(base, od, out):
    B, order = read_lists(base)
    El = pd.read_csv(os.path.join(od, 'elig.csv'), dtype={'eligible': bool})
    P = {k: json.load(open(os.path.join(od, f'pred_{k}.json'))) for k in ('ice', 'gl')}
    swaps, missing = [], 0
    for r in El[El.eligible].itertuples(index=False):
        v = [majority_for_b(P[k], r.molecule_id, r.A, r.B) for k in ('ice', 'gl')]
        if None in v:
            missing += 1; continue
        if all(v):
            lst = B[r.molecule_id]
            B[r.molecule_id] = [r.B] + [s for s in lst if s != r.B]
            swaps.append(r.molecule_id)
    pd.DataFrame(dict(molecule_id=order, smiles=[';'.join(B[m][:25]) for m in order])).to_csv(out, index=False)
    json.dump(dict(swaps=swaps, missing_predictions=missing), open(os.path.join(od, 'apply_report.json'), 'w'))
    print('swaps', len(swaps), swaps, '| eligible without predictions (kept):', missing)


def evaluate(base, out, labels, od):
    L = pd.read_csv(labels)
    T = dict(zip(L.molecule_id, L['key'] if 'key' in L else [cc.key(s) for s in L.smiles]))
    SRC = dict(zip(L.molecule_id, L.src)) if 'src' in L else {}
    def ranks(p):
        Bl, _ = read_lists(p)
        return {m: (lambda k: k.index(T[m]) + 1 if T[m] in k else None)(distinct_keys(v)) for m, v in Bl.items()}
    r0, r1 = ranks(base), ranks(out)
    rr = lambda r: 1.0 / r if r else 0.0
    n = len(r0); assert n == len(r1) and set(r0) == set(r1) == set(T), 'id mismatch'
    g = [m for m in r0 if r1[m] == 1 and r0[m] != 1]; l = [m for m in r0 if r0[m] == 1 and r1[m] != 1]
    m0, m1 = sum(map(rr, r0.values())) / n, sum(map(rr, r1.values())) / n
    sw = json.load(open(os.path.join(od, 'apply_report.json')))['swaps']
    print(f'n {n} | MRR {m0:.4f} -> {m1:.4f} (d {m1 - m0:+.4f}) | rank-1 gained {len(g)} lost {len(l)} | swaps {len(sw)} '
          f'| neither {len(sw) - len(g) - len(l)} | identity check (g-l)/(2n) = {(len(g) - len(l)) / (2 * n):+.4f}')
    for m in sw:
        print(' ', m, SRC.get(m, ''), 'base rank', r0[m], '->', r1[m])


if __name__ == '__main__':
    cmd, *a = sys.argv[1:]
    dict(eligible=eligible, apply=apply, eval=evaluate)[cmd](*a)
