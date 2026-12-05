"""Coverage counts for the isomer-pair idea (no models; CPU only).

A. Opportunity in Enveda-180: pairs of distinct competition keys with the same formula that both have measured spectra
   under at least one shared (adduct, CE) condition; distinct structures, pairs, generic Murcko scaffold families; pairs
   where both sides have >= 2 spectra under the shared condition (needed for "reproducible" distinguishing peaks).
B. Base disputes: on saved base lists (v4, v2, v1), molecules whose rank-1 and rank-2 distinct keys share a formula, and
   how many of those have reference spectra for both / one / neither finalist under a query spectrum's (adduct, CE),
   in Enveda-180 and in all of train.
usage: python isomer_coverage.py A
       python isomer_coverage.py B <base.csv> <test.parquet> <labels.csv> <tag>
"""
import itertools
import os
import pickle
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import compare_channels as cc

TRAIN = '/home/user/data/comp/train.parquet'
META = '/home/user/data/iso_meta.parquet'


def ce_bin(x):
    if x is None:
        return '-1'
    v = np.atleast_1d(np.asarray(x, dtype=float))
    v = v[~np.isnan(v)]
    return '/'.join(str(int(round(c))) for c in sorted(set(v.tolist()))) if len(v) else '-1'


def meta():
    if os.path.exists(META):
        return pd.read_parquet(META)
    t = pq.read_table(TRAIN, columns=['ingest_lib', 'normalized_smiles', 'molecular_formula', 'adduct',
                                      'collision_energy_ev']).to_pandas()
    cc.warm(t.normalized_smiles.unique().tolist(), procs=4)
    t['key'] = t.normalized_smiles.map(cc.key)
    t['ce'] = t.collision_energy_ev.map(ce_bin)
    t = t[['ingest_lib', 'normalized_smiles', 'key', 'molecular_formula', 'adduct', 'ce']]
    t.to_parquet(META)
    return t


def scaffold(smi):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog('rdApp.*')
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    try:
        g = MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(m))
        return Chem.MolToSmiles(g)
    except Exception:  # noqa: BLE001
        return None


def part_a():
    t = meta()
    e = t[t.ingest_lib == 'enveda-180'].dropna(subset=['key'])
    print('enveda-180 spectra', len(e), 'distinct keys', e.key.nunique(), 'formulas', e.molecular_formula.nunique())
    cnt = e.groupby(['key', 'adduct', 'ce']).size().rename('n').reset_index()
    cnt['cond'] = cnt.adduct + '|' + cnt.ce.astype(str)
    form = e.drop_duplicates('key').set_index('key').molecular_formula
    cnt['formula'] = cnt.key.map(form)
    print('top conditions', cnt.groupby('cond').key.nunique().sort_values(ascending=False).head(8).to_dict())
    pairs_any = pairs_rep = 0
    in_pair, in_pair_rep = set(), set()
    pair_scaf_same = 0
    rep_pairs_list = []
    for f, g in cnt.groupby('formula'):
        ks = g.key.unique()
        if len(ks) < 2:
            continue
        cond = g.groupby('key').cond.apply(frozenset).to_dict()
        rep = g[g.n >= 2].groupby('key').cond.apply(frozenset).to_dict()
        # group keys by condition signature, count pairs of signatures that intersect
        sig = Counter(cond.values())
        sl = list(sig.items())
        for i, (a, na) in enumerate(sl):
            for b, nb in sl[i:]:
                if a & b:
                    pairs_any += na * (na - 1) // 2 if a is b else na * nb
        for k, c in cond.items():
            if any(c & c2 for k2, c2 in cond.items() if k2 != k):
                in_pair.add(k)
        rk = list(rep)
        for x, y in itertools.combinations(rk, 2):
            if rep[x] & rep[y]:
                pairs_rep += 1; in_pair_rep.update((x, y)); rep_pairs_list.append((f, x, y))
                if pairs_rep > 2_000_000:
                    break
    print(f'A. same-formula pairs sharing >=1 (adduct, CE) condition: {pairs_any:,} | structures in such pairs '
          f'{len(in_pair):,}')
    print(f'   with >=2 spectra per side under a shared condition (replicate-backed): pairs {pairs_rep:,}, '
          f'structures {len(in_pair_rep):,}')
    smi = e.drop_duplicates('key').set_index('key').normalized_smiles
    sc = {k: scaffold(smi[k]) for k in in_pair_rep}
    fam = Counter(sc.values())
    same = sum(sc[x] == sc[y] for _, x, y in rep_pairs_list)
    print(f'   replicate-backed structures span {len(fam):,} generic scaffold families '
          f'(largest {fam.most_common(1)[0][1] if fam else 0}); pairs within one scaffold family {same:,}')
    pd.DataFrame(rep_pairs_list, columns=['formula', 'key_a', 'key_b']).to_parquet('/home/user/data/iso_rep_pairs.parquet')
    pd.Series(sc).rename('scaffold').to_frame().to_parquet('/home/user/data/iso_scaffolds.parquet')


def part_b(base, test, lab, tag):
    t = meta()
    S = pd.read_csv(base, dtype=str, keep_default_na=False)
    Q = pd.read_parquet(test, columns=['molecule_id', 'adduct', 'collision_energy_ev'])
    Q['ce'] = Q.collision_energy_ev.map(ce_bin)
    qc = Q.groupby('molecule_id').apply(lambda g: set(zip(g.adduct, g.ce))).to_dict()
    qa = Q.groupby('molecule_id').adduct.apply(set).to_dict()
    L = pd.read_csv(lab).set_index('molecule_id') if lab != '-' else None
    T = {m: cc.key(s) for m, s in zip(L.index, L.smiles)} if L is not None else {}
    refs = {}
    for name, sub in (('enveda180', t[t.ingest_lib == 'enveda-180']), ('train_all', t)):
        refs[name] = (sub.groupby('key').apply(lambda g: set(zip(g.adduct, g.ce))).to_dict(),
                      sub.groupby('key').adduct.apply(set).to_dict())
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    fml = lambda s: CalcMolFormula(Chem.MolFromSmiles(s)) if Chem.MolFromSmiles(s) else None
    rows = []
    for m, v in zip(S.molecule_id, S.smiles):
        lst, ks = [], []
        for s in v.split(';'):
            k = cc.key(s)
            if k and k not in ks:
                ks.append(k); lst.append(s)
            if len(ks) == 2:
                break
        if len(ks) < 2:
            continue
        same = fml(lst[0]) == fml(lst[1])
        r = dict(molecule_id=m, same_formula=same, truth_in_top2=T.get(m) in ks if T else None,
                 truth_rank=(ks.index(T[m]) + 1) if T and T.get(m) in ks else None)
        for name, (byc, bya) in refs.items():
            for i, k in enumerate(ks):
                r[f'{name}_c{i + 1}_cond'] = bool(byc.get(k, set()) & qc.get(m, set()))
                r[f'{name}_c{i + 1}_adduct'] = bool(bya.get(k, set()) & qa.get(m, set()))
        rows.append(r)
    D = pd.DataFrame(rows)
    sf = D[D.same_formula]
    print(f'B. {tag}: molecules {len(S)}, with >=2 distinct keys {len(D)}, rank-1/rank-2 same formula {len(sf)}'
          + (f' (truth among the two: {int(sf.truth_in_top2.sum())}; truth at rank 2: '
             f'{int((sf.truth_rank == 2).sum())})' if T else ''))
    for name in refs:
        for lvl in ('cond', 'adduct'):
            a, b = sf[f'{name}_c1_{lvl}'], sf[f'{name}_c2_{lvl}']
            both, one, none = int((a & b).sum()), int((a ^ b).sum()), int((~a & ~b).sum())
            extra = ''
            if T:
                ok = sf[(a & b) & sf.truth_in_top2]
                extra = f' | both & truth in top-2: {len(ok)} (truth at rank 2: {int((ok.truth_rank == 2).sum())})'
            print(f'   {name:9s} match={lvl:6s}: both finalists have refs {both}, one {one}, neither {none}{extra}')
    D.to_csv(f'/home/user/data/iso_disputes_{tag}.csv', index=False)


if __name__ == '__main__':
    if sys.argv[1] == 'A':
        part_a()
    else:
        part_b(*sys.argv[2:6])
