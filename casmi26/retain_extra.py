"""Candidate-retention experiment: carry k extra upstream candidates into the formula_consensus reranker (labels: eval only).

usage: python retain_extra.py <v66_final.csv> <test.parquet> <run_dir> <source> <k> <out.csv> [--min-up R]
  v66_final.csv : V66AG final list (the reranker's input; the working base = its replay)
  source        : upstream stage the extras come from (E2_top40 | PC_top25 | VT_top50 | ICE_pool | GL_pool | E1_base60)
  k             : per molecule, the source's first k distinct keys that are NOT already in the 25-entry list
  --min-up R    : only candidates within the source's top R (default: no limit beyond k)
How the extras are scored: the formula_consensus reranker (AS355 cell 35, code taken verbatim from the notebook) scores a
row from (formula, PubChemLite/pool catalogue priors, precursor-mass ppm, formula consensus over the list's top 10)
and the position prior -log1p(index). Every one of those inputs exists for any candidate: formula from RDKit, priors
from the same catalogue() lookup, mass from the molecule's neutral mass. The extras are appended after the 25 base
entries in source order (index 25.. 25+k-1), evidence_order() is run on the 25+k window with the notebook's scale 1.35
and its rank-1 protection rule unchanged, and the result is cut back to 25. An extra therefore enters the top 25 only
if its score beats the 25th entry's; whatever it displaces drops out (reported). Formula consensus is still computed
over the window's first 10 rows, which the extras (index >= 25) never touch.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_channels as cc
import replay_rerank as rr
from trace_stages import load_stages


def source_lists(run, source):
    st = load_stages(run, None)
    kind, _, d = st[source]
    out = {}
    for m, v in d.items():
        if kind == 'scored':
            v = [s for s, x in sorted([t for t in v if t[1] is not None and np.isfinite(t[1])], key=lambda t: -t[1])]
        out[m] = v
    return out


def run(final_csv, test, run_dir, source, k, out_csv, min_up=None):
    k = int(k)
    ns = {}
    apply_overlay = rr.load_reranker()
    ns = apply_overlay.__globals__
    evidence_order, catalogue = ns['evidence_order'], ns['catalogue']
    assets = rr.assets()
    pool, = assets.rglob('casmi26-v2-pool/pool_meta.parquet')
    annotation, = [p for p in assets.rglob('pubchemlite_annotations.parquet') if (p.parent / 'pool_lsid.npy').is_file()]
    chem_file, = assets.rglob('casmi26-v4b-models/code/casmi/chem.py')
    import importlib.util
    spec = importlib.util.spec_from_file_location('casmi_mass_conversion', str(chem_file))
    mm = importlib.util.module_from_spec(spec); spec.loader.exec_module(mm)
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def identify(smiles):
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        if mol is None:
            return '', ''
        return (cc.key(smiles) or Chem.MolToInchiKey(mol)[:14]), rdMolDescriptors.CalcMolFormula(mol)  # cc.key == score_key (cached)

    sp = pd.read_parquet(test, columns=['molecule_id', 'adduct', 'precursor_mz'])
    sp['neutral'] = mm.neutral_mass(sp.precursor_mz, sp.adduct)
    masses = sp.groupby('molecule_id').neutral.median().dropna().to_dict()
    S = pd.read_csv(final_csv, dtype=str, keep_default_na=False)
    lists = {m: [s for s in v.split(';') if s] for m, v in zip(S.molecule_id, S.smiles)}
    src = source_lists(run_dir, source)
    cc.warm([s for v in src.values() for s in v[:60]] + [s for v in lists.values() for s in v[:25]])
    extras = {}
    for m, lst in lists.items():
        have = {cc.key(s) for s in lst[:25]}
        ex, seen = [], set()
        for i, s in enumerate(src.get(m, []) if k > 0 else []):
            if min_up and i >= int(min_up):
                break
            kk = cc.key(s)
            if kk and kk not in have and kk not in seen:
                seen.add(kk); ex.append(s)
            if len(ex) == k:
                break
        extras[m] = ex
    keys = {identify(s)[0] for m, lst in lists.items() for s in lst[:25] + extras[m]} - {''}
    priors = catalogue(pool, annotation, keys)
    out, audit = [], []
    for m, lst in lists.items():
        win = lst[:25] + extras[m]
        if len(win) < 2:
            out.append((m, ';'.join(lst))); continue
        rows = []
        for s in win:
            key, f = identify(s)
            rows.append((f, *priors.get(key, (0, 0, 0, 0, 0))))
        order = evidence_order(rows, masses.get(m), 'formula_consensus', 1.35)
        ranked = [win[j] for j in order][:25]
        entered = [s for s in ranked if s in extras[m]]
        audit.append(dict(molecule_id=m, n_extra=len(extras[m]), entered=len(entered),
                          entered_ranks=[ranked.index(s) + 1 for s in entered]))
        out.append((m, ';'.join(ranked)))
    pd.DataFrame(out, columns=['molecule_id', 'smiles']).to_csv(out_csv, index=False)
    A = pd.DataFrame(audit); A.to_parquet(out_csv.replace('.csv', '_audit.parquet'), index=False)
    print(f'{source} k={k}: molecules with extras {int((A.n_extra > 0).sum())}, extras {int(A.n_extra.sum())}, '
          f'entered top 25 {int(A.entered.sum())} in {int((A.entered > 0).sum())} molecules')
    return A


def check_identity(final_csv, test, run_dir, out_csv):
    """k=0 must reproduce the verified replay exactly."""
    run(final_csv, test, run_dir, 'E2_top40', 0, out_csv)
    with tempfile.TemporaryDirectory() as td:
        ref = os.path.join(td, 'ref.csv'); rr.replay(final_csv, test, ref)
        a = pd.read_csv(out_csv, dtype=str, keep_default_na=False); b = pd.read_csv(ref, dtype=str, keep_default_na=False)
        same = (a.set_index('molecule_id').smiles.str.split(';').map(lambda x: x[:25]) ==
                b.set_index('molecule_id').smiles.str.split(';').map(lambda x: x[:25])).sum()
        print('k=0 identity vs replay_rerank:', same, '/', len(a))



# ------------------------------------------------------------------------------------------- ceiling -----------------
def row_scores(rows, neutral, scale=1.35):
    """formula_consensus scores, re-implemented from evidence_order (verified against it in ceiling())."""
    import math
    from collections import Counter
    fm = rr.load_reranker().__globals__['formula_mass']
    formulas = Counter()
    for i, row in enumerate(rows[:10]):
        if row[0]:
            formulas[row[0]] += 1 / math.sqrt(1 + i)
    sc = []
    for i, (formula, lsid, lpmid, lotus, npflags, src) in enumerate(rows):
        mass = fm(formula)
        ppm = abs(mass - neutral) / neutral * 1e6 if neutral and mass else None
        ms = math.exp(-0.5 * (ppm / 5) ** 2) if ppm is not None else 0.5
        docs = .46 * min(1., lpmid / 3.) + .31 * min(1., math.log1p(lotus) / 2.) + .13 * min(1., lsid / 5.) + \
            .10 * min(1., int(src).bit_count() / 4.)
        cons = formulas[formula] / sum(formulas.values()) if formulas and formula else 0.
        sc.append(-math.log1p(i) + scale * (.75 * ms + .50 * cons + 1.10 * docs))
    return sc


MAX_SIGNAL = .75 + .50 + 1.10   # mass_score <= 1, consensus <= 1, docs <= 1


def ceiling(final_csv, test, run_dir, source, k, labels, out_csv):
    """Base misses whose truth is among the k extras: earliest rank reachable under the reranker's movement limits
    (the extra gets the maximum possible signal, every other row keeps its actual score; an extra sits at index >= 25,
    so rank-1 protection (winner index > 3 -> original leader stays first) caps it at rank 2), then the actual replay."""
    A = run(final_csv, test, run_dir, source, k, out_csv)
    L = pd.read_csv(labels)
    if 'key' not in L:
        cc.warm(list(L.smiles)); L['key'] = [cc.key(s) for s in L.smiles]
    truth = dict(zip(L.molecule_id, L.key)); n = len(L)
    ev = rr.load_reranker().__globals__['evidence_order']
    # rebuild windows exactly as run() did
    src = source_lists(run_dir, source)
    S = pd.read_csv(final_csv, dtype=str, keep_default_na=False)
    lists = {m: [s for s in v.split(';') if s] for m, v in zip(S.molecule_id, S.smiles)}
    base_csv = out_csv.replace('.csv', '_k0.csv'); run(final_csv, test, run_dir, source, 0, base_csv)
    B = pd.read_csv(base_csv, dtype=str, keep_default_na=False); B = dict(zip(B.molecule_id, B.smiles.str.split(';')))
    R = pd.read_csv(out_csv, dtype=str, keep_default_na=False); R = dict(zip(R.molecule_id, R.smiles.str.split(';')))
    rank = lambda lst, t: (lambda d: d.index(t) + 1 if t in d else 0)(cc.dedup([cc.key(s) for s in lst])[:25])
    rows_out, best_rr, n_cand = [], 0.0, 0
    for m in L.molecule_id:
        rb = rank(B.get(m, []), truth[m]); ra = rank(R.get(m, []), truth[m])
        rows_out.append(dict(molecule_id=m, base_rank=rb, retained_rank=ra))
    T = pd.DataFrame(rows_out)
    # earliest reachable rank for misses whose truth is an extra
    import importlib.util
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    assets = rr.assets()
    pool, = assets.rglob('casmi26-v2-pool/pool_meta.parquet')
    annotation, = [p for p in assets.rglob('pubchemlite_annotations.parquet') if (p.parent / 'pool_lsid.npy').is_file()]
    chem_file, = assets.rglob('casmi26-v4b-models/code/casmi/chem.py')
    spec = importlib.util.spec_from_file_location('mm2', str(chem_file)); mm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mm)
    sp = pd.read_parquet(test, columns=['molecule_id', 'adduct', 'precursor_mz'])
    sp['neutral'] = mm.neutral_mass(sp.precursor_mz, sp.adduct); masses = sp.groupby('molecule_id').neutral.median().to_dict()
    ident = lambda s: ((cc.key(s) or Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14]),
                       rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(s))) if Chem.MolFromSmiles(s) else ('', '')
    catalogue = rr.load_reranker().__globals__['catalogue']
    reach, verified = {}, 0
    todo = {}
    for m in T[T.base_rank == 0].molecule_id:
        have = {cc.key(s) for s in lists[m][:25]}
        ex, seen = [], set()
        for s in src.get(m, []):
            kk = cc.key(s)
            if kk and kk not in have and kk not in seen:
                seen.add(kk); ex.append(s)
            if len(ex) == int(k):
                break
        if any(cc.key(s) == truth[m] for s in ex):
            todo[m] = ex
    ids_all = {s: ident(s) for m, ex in todo.items() for s in lists[m][:25] + ex}
    pri_all = catalogue(pool, annotation, {x[0] for x in ids_all.values()} - {''})
    for m in todo:
        ex = todo[m]
        hit = [i for i, s in enumerate(ex) if cc.key(s) == truth[m]]
        win = lists[m][:25] + ex
        ids = [ids_all[s] for s in win]
        pri = pri_all
        rows = [(f, *pri.get(kk, (0, 0, 0, 0, 0))) for kk, f in ids]
        sc = row_scores(rows, masses.get(m))
        o = sorted(range(len(rows)), key=lambda i: -sc[i])
        if len(o) > 1 and o[0] != 0 and o[0] > 3:
            o.remove(0); o.insert(0, 0)
        verified += o == ev(rows, masses.get(m), 'formula_consensus', 1.35)
        j = 25 + hit[0] if len(lists[m]) >= 25 else len(lists[m][:25]) + hit[0]
        best = -np.log1p(j) + 1.35 * MAX_SIGNAL
        others = [sc[i] for i in range(len(rows)) if i != j]
        r_best = 1 + sum(x > best for x in others)
        r_best = max(r_best, 2) if j > 3 else r_best          # rank-1 protection
        reach[m] = min(r_best, 26)
    T['reach_rank'] = T.molecule_id.map(reach)
    rr_ = lambda r: np.where((r > 0) & (r <= 25), 1 / r.clip(lower=1), 0.0)
    T['rr_base'] = rr_(T.base_rank); T['rr_ret'] = rr_(T.retained_rank)
    T['rr_ceiling'] = np.where(T.reach_rank.notna() & (T.reach_rank <= 25), 1 / T.reach_rank.fillna(1e9), T.rr_base)
    print(f'== {source} k={k}: base misses {int((T.base_rank == 0).sum())} | truth among the extras {len(reach)} '
          f'(score re-implementation matches evidence_order on {verified}/{len(reach)})')
    print('   earliest reachable ranks:', sorted(reach.values()))
    print(f'   ceiling: sum of best-case RR {T.rr_ceiling.sum() - T.rr_base.sum():.3f} -> dMRR <= '
          f'{(T.rr_ceiling.sum() - T.rr_base.sum()) / n:+.4f} over {n}')
    g = T[(T.retained_rank > 0) & ((T.base_rank == 0) | (T.retained_rank < T.base_rank))]
    l = T[(T.base_rank > 0) & ((T.retained_rank == 0) | (T.retained_rank > T.base_rank))]
    print(f'   actual replay: dMRR {(T.rr_ret.sum() - T.rr_base.sum()) / n:+.4f} | new top-25 hits '
          f'{int(((T.base_rank == 0) & (T.retained_rank > 0)).sum())} | displaced hits '
          f'{int(((T.base_rank > 0) & (T.retained_rank == 0)).sum())} | improved {len(g)} worsened {len(l)} | '
          f'rank-1 gained {int(((T.retained_rank == 1) & (T.base_rank != 1)).sum())} lost '
          f'{int(((T.base_rank == 1) & (T.retained_rank != 1)).sum())}')
    T.to_parquet(out_csv.replace('.csv', '_ceiling.parquet'), index=False)
    return T


if __name__ == '__main__':
    argv = sys.argv[1:]
    mu = None
    if '--min-up' in argv:
        i = argv.index('--min-up'); mu = argv[i + 1]; del argv[i:i + 2]
    a = argv
    if a[0] == 'check':
        check_identity(*a[1:5])
    elif a[0] == 'ceiling':
        ceiling(*a[1:8])
    else:
        run(*a[:6], min_up=mu)

