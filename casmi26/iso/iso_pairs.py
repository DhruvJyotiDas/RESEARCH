"""Measured-isomer pairs from PERMITTED training spectra (label-free; v4 structures excluded).
Comparable condition = same instrument family, same adduct, same collision-energy bin (10 eV; unknown only with unknown).
Pair = two structures with the same molecular formula, distinct InChIKey14 and distinct official competition key,
both measured under at least one shared condition.  Large (formula, condition) groups (> 60 structures) are sampled
(3000 pairs each) for the inventory; the exact pair count is reported separately.
Writes data/iso/structs.parquet, pairs.parquet, families_train.csv.
"""
import os
import random
import sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from iso_struct import family_from, feats_job

D = '/home/user/data'
OUT = f'{D}/iso'


def inst_family(x):
    s = str(x).lower()
    if 'tims' in s:
        return 'timsTOF'
    if any(k in s for k in ('orbi', 'qft', 'itft', 'q exactive', 'hcd')):
        return 'Orbitrap'
    if 'tof' in s:
        return 'QTOF'
    return 'other' if s not in ('none', 'nan', '') else 'unk'


def ce_bin(x):
    try:
        v = float(np.mean(np.atleast_1d(np.asarray(x, dtype=float))))
        return str(int(round(v / 10.0) * 10)) if np.isfinite(v) else 'unk'
    except Exception:
        return 'unk'


def main():
    os.makedirs(OUT, exist_ok=True)
    cols = ['normalized_smiles', 'inchikey14', 'molecular_formula', 'instrument_type', 'adduct', 'collision_energy_ev']
    T = pd.read_parquet(f'{D}/comp/train.parquet', columns=cols)
    excl = set(open(f'{D}/pseudo_v4/exclude_ik14.txt').read().split())
    lab = pd.read_csv(f'{D}/pseudo_labels_v4.csv')
    import dupaudit as da
    excl_keys = {da._official(s) for v in lab.smiles for s in str(v).split(',') if s} - {None}
    n0 = len(T)
    T = T[~T.inchikey14.isin(excl)]
    T['cond'] = T.instrument_type.map(inst_family) + '|' + T.adduct.astype(str) + '|' + T.collision_energy_ev.map(ce_bin)
    print('spectra', n0, 'permitted (v4 ik14 removed)', len(T), flush=True)
    S = T.groupby('inchikey14').agg(smiles=('normalized_smiles', 'first'), formula=('molecular_formula', 'first')).reset_index()
    C = T.groupby(['inchikey14', 'cond']).size().rename('n_spec').reset_index()
    print('structures', len(S), 'structure-conditions', len(C), flush=True)
    # official key (tautomer-insensitive) for every structure; drop v4 truths by key too
    da.warm(set(S.smiles))
    S['okey'] = [da.okey(s) for s in S.smiles]
    S = S[S.okey.notna() & ~S.okey.isin(excl_keys)]
    C = C[C.inchikey14.isin(set(S.inchikey14))].merge(S[['inchikey14', 'formula', 'okey']], on='inchikey14')
    G = C.groupby(['formula', 'cond'])
    sizes = G.size()
    n_exact = int((sizes * (sizes - 1) // 2).sum())
    print('exact same-formula same-condition structure pairs (incl. condition repeats)', n_exact, flush=True)
    rng = random.Random(0)
    pairs = defaultdict(lambda: [0, 0])                   # (ik_a, ik_b) -> [shared conditions, min spectra]
    for (f, c), g in G:
        ik = list(g.inchikey14); ok = list(g.okey); ns = list(g.n_spec)
        n = len(ik)
        if n < 2:
            continue
        if n <= 60:
            it = ((i, j) for i in range(n) for j in range(i + 1, n))
        else:
            it = {tuple(sorted(rng.sample(range(n), 2))) for _ in range(3000)}
        for i, j in it:
            if ok[i] == ok[j]:
                continue
            a, b = (ik[i], ik[j]) if ik[i] < ik[j] else (ik[j], ik[i])
            p = pairs[(a, b)]; p[0] += 1; p[1] = max(p[1], min(ns[i], ns[j]))
    P = pd.DataFrame([(a, b, v[0], v[1]) for (a, b), v in pairs.items()], columns=['ik_a', 'ik_b', 'n_cond', 'min_spec'])
    print('distinct structure pairs (sampled in big groups)', len(P), flush=True)
    smi = dict(zip(S.inchikey14, S.smiles))
    need = sorted({smi[x] for x in set(P.ik_a) | set(P.ik_b)})
    with Pool(4) as pool:
        F = dict(pool.imap_unordered(feats_job, need, chunksize=500))
    S['scaf'] = [F.get(s, {}).get('scaf') if F.get(s) else None for s in S.smiles]
    P['family'] = [family_from(F.get(smi[a]), F.get(smi[b])) for a, b in zip(P.ik_a, P.ik_b)]
    P['scaf_a'] = P.ik_a.map(dict(zip(S.inchikey14, S.scaf))); P['scaf_b'] = P.ik_b.map(dict(zip(S.inchikey14, S.scaf)))
    P['formula'] = P.ik_a.map(dict(zip(S.inchikey14, S.formula)))
    S.to_parquet(f'{OUT}/structs.parquet', index=False)
    C.to_parquet(f'{OUT}/struct_conds.parquet', index=False)
    P.to_parquet(f'{OUT}/pairs.parquet', index=False)
    fam = P.groupby('family').agg(pairs=('ik_a', 'size'), scaffolds=('scaf_a', 'nunique')).sort_values('pairs', ascending=False)
    fam.to_csv(f'{OUT}/families_train.csv')
    print(fam.head(30).to_string())
    print('rel totals', P.family.str.split(':').str[0].value_counts().to_dict())


if __name__ == '__main__':
    main()
