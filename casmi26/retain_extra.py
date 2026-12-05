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
        return (mm.score_key(smiles) or Chem.MolToInchiKey(mol)[:14]), rdMolDescriptors.CalcMolFormula(mol)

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


if __name__ == '__main__':
    argv = sys.argv[1:]
    mu = None
    if '--min-up' in argv:
        i = argv.index('--min-up'); mu = argv[i + 1]; del argv[i:i + 2]
    a = argv
    if a[0] == 'check':
        check_identity(*a[1:5])
    else:
        run(*a[:6], min_up=mu)
