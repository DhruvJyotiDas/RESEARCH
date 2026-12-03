"""Rank-1 <-> same-formula challenger swap by raw fragment coverage (pre-registered rule R1; no labels, no learned weights).

usage: python coverage_swap.py <submission.csv> <test_spectra.parquet> <out.csv> [audit.json]

RULE R1 (frozen before any leaderboard result):
  acquisitions  every query spectrum of the molecule whose adduct is [M+H]+ (ions = neutral fragment + H+) or [M-H]-
                (ions = neutral fragment - H+), with >= 3 peaks after filtering (intensity > 1% base, m/z < precursor+1,
                top 60 by intensity, sqrt-intensity weights). Other adducts are not used.
  coverage      share of the spectrum's sqrt-intensity explained within 0.01 Da by bond-cleavage fragment ions of the
                candidate (1 acyclic cut or 2 cuts in one ring <= 8 bonds, +-2 H, fragments >= 40 Da, plus intact ion).
  challengers   candidates at ranks 2..5 with the same molecular formula as rank 1 and a different InChIKey14 skeleton.
  gain_s        coverage(challenger, s) - coverage(rank1, s) per acquisition s.
  support       gain_s >= +DELTA ; conflict: gain_s <= -DELTA   (DELTA = 0.05)
  eligible      n_acq >= 2: support >= 2 and conflict == 0 ;  n_acq == 1: support == 1
  choice        among eligible challengers, the largest mean gain; swap it with rank 1 (rank-1 candidate takes the
                challenger's old position). At most one swap per molecule. Any failure keeps the V66AG list unchanged.
"""
import json
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog('rdApp.*')
PROTON, HM, TOL, DELTA, MAXRANK = 1.007276, 1.007825, 0.01, 0.05, 5


def neutral_fragments(m):
    if m.GetNumHeavyAtoms() > 60:
        return None
    PT = Chem.GetPeriodicTable()
    w = np.array([PT.GetMostCommonIsotopeMass(a.GetAtomicNum()) + a.GetTotalNumHs() * HM for a in m.GetAtoms()])
    tot, n = w.sum(), m.GetNumAtoms()
    adj = defaultdict(set)
    for b in m.GetBonds():
        adj[b.GetBeginAtomIdx()].add(b.GetEndAtomIdx()); adj[b.GetEndAtomIdx()].add(b.GetBeginAtomIdx())

    def comps(cut):
        seen, out = set(), []
        for s in range(n):
            if s in seen:
                continue
            st, c = [s], []
            seen.add(s)
            while st:
                u = st.pop(); c.append(u)
                for v in adj[u]:
                    if (min(u, v), max(u, v)) in cut or v in seen:
                        continue
                    seen.add(v); st.append(v)
            out.append(c)
        return out

    cuts = [{tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx())))} for b in m.GetBonds() if not b.IsInRing()]
    for ring in m.GetRingInfo().BondRings():
        if len(ring) > 8:
            continue
        rb = [m.GetBondWithIdx(i) for i in ring]
        for i in range(len(rb)):
            for j in range(i + 2, len(rb)):
                cuts.append({tuple(sorted((rb[k].GetBeginAtomIdx(), rb[k].GetEndAtomIdx()))) for k in (i, j)})
    out = {round(tot, 4)}
    for cut in cuts:
        for c in comps(cut):
            fm = w[c].sum()
            if 40 <= fm <= tot - 10:
                for hs in (-2, -1, 0, 1, 2):
                    out.add(round(fm + hs * HM, 4))
    return np.array(sorted(out))


def peaks(mz, it, prec):
    mz, it = np.asarray(mz, float), np.asarray(it, float)
    if len(mz) == 0 or len(mz) != len(it):
        return mz[:0], it[:0]
    k = (it > 0.01 * it.max()) & (mz < float(prec) + 1)
    mz, it = mz[k], it[k]
    o = np.argsort(-it)[:60]
    return mz[o], np.sqrt(it[o])


def coverage(neu, mz, it, sign):
    ions = neu + sign * PROTON
    hit = (np.abs(ions[:, None] - mz[None, :]) <= TOL).any(0)
    return float(it[hit].sum() / it.sum())


def ik14(m):
    try:
        return Chem.MolToInchiKey(m)[:14]
    except Exception:
        return None


def decide(cands, specs, cache):
    """cands: list of smiles (V66AG order). specs: list of (mz, it, sign). Returns (swap_rank or None, detail)."""
    if len(cands) < 2 or not specs:
        return None, dict(reason='no_cands_or_spectra')
    info = []
    for s in cands[:MAXRANK]:
        if s not in cache:
            m = Chem.MolFromSmiles(s)
            cache[s] = None if m is None else (CalcMolFormula(m), ik14(m), neutral_fragments(m))
        info.append(cache[s])
    if info[0] is None or info[0][2] is None:
        return None, dict(reason='rank1_unparsable')
    f1, k1, n1 = info[0]
    c1 = np.array([coverage(n1, mz, it, sg) for mz, it, sg in specs])
    best, out = None, []
    for r, x in enumerate(info[1:], 2):
        if x is None or x[2] is None or x[0] != f1 or x[1] == k1:
            continue
        g = np.array([coverage(x[2], mz, it, sg) for mz, it, sg in specs]) - c1
        sup, con = int((g >= DELTA).sum()), int((g <= -DELTA).sum())
        ok = (sup >= 2 and con == 0) if len(specs) >= 2 else sup == 1
        out.append(dict(rank=r, mean_gain=round(float(g.mean()), 4), support=sup, conflict=con, eligible=ok))
        if ok and (best is None or g.mean() > best[1]):
            best = (r, float(g.mean()))
    return (best[0] if best else None), dict(n_acq=len(specs), challengers=out)


def apply(sub, test, out, audit=None):
    S = pd.read_csv(sub, dtype=str, keep_default_na=False)
    Q = pd.read_parquet(test)
    specs = defaultdict(list)
    for r in Q.itertuples(index=False):
        sign = {'[M+H]+': 1, '[M-H]-': -1}.get(str(r.adduct))
        if sign is None:
            continue
        mz, it = peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
        if len(mz) >= 3:
            specs[r.molecule_id].append((mz, it, sign))
    cache, new, log, n_swap = {}, [], {}, 0
    for mid, v in zip(S.molecule_id, S.smiles):
        lst = [s for s in v.split(';') if s]
        try:
            r, d = decide(lst, specs.get(mid, []), cache)
        except Exception as e:  # never break the submission
            r, d = None, dict(reason=f'error {type(e).__name__}')
        if r is not None:
            lst[0], lst[r - 1] = lst[r - 1], lst[0]
            n_swap += 1
        d['swap_rank'] = r
        log[mid] = d
        new.append(';'.join(lst))
    S2 = S.copy(); S2['smiles'] = new
    S2.to_csv(out, index=False)
    ranks = pd.Series([d['swap_rank'] for d in log.values() if d['swap_rank']]).value_counts().to_dict()
    n_ch = sum(1 for d in log.values() if d.get('challengers'))
    summ = dict(rule='R1', delta=DELTA, molecules=len(S), with_same_formula_challenger=n_ch, swaps=n_swap,
                swaps_by_rank={int(k): int(v) for k, v in ranks.items()},
                multi_acq_swaps=sum(1 for d in log.values() if d['swap_rank'] and d['n_acq'] >= 2))
    print('[R1]', json.dumps(summ), flush=True)
    if audit:
        json.dump(dict(summary=summ, molecules=log), open(audit, 'w'))
    return summ


if __name__ == '__main__':
    apply(*sys.argv[1:5])
