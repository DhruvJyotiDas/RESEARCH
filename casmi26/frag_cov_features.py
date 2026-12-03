"""Label-free raw fragment coverage for each molecule's final top-K candidates.

usage: python frag_cov_features.py <submission.csv> <effective_query_spectra.parquet> <out.parquet> [K=5]
For every candidate in the final top K and every query spectrum of the molecule: share of sqrt-intensity of observed
peaks (<= precursor + 1, >= 1% base peak, top 60) explained within 0.01 Da by bond-cleavage fragment ions
(1 acyclic or 2 same-ring cuts, +-2 H; ions +H+ in positive mode, -H+ in negative mode; plus the intact precursor ion).
Aggregates per candidate: mean coverage over spectra, max, and coverage relative to the best candidate of the list.
No labels are read.
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from ab_isomer_test import HM, PROTON, fragments, match


def _frag(s):
    f = fragments(s)
    return s, (None if f is None else f[0])


def neutral_frag_masses(ions):
    return ions - PROTON  # fragments() returns protonated ions; recover neutral fragment masses


def coverage(neutral, mz, it, mode):
    ions = neutral + (PROTON if mode > 0 else -PROTON)
    _, pex = match(ions, mz)
    return float(it[pex].sum() / it.sum()) if it.sum() > 0 else np.nan


def peaks(mz, it, prec):
    mz, it = np.asarray(mz, float), np.asarray(it, float)
    k = (it > 0.01) & (mz < prec + 1)
    mz, it = mz[k], it[k]
    o = np.argsort(-it)[:60]
    return mz[o], np.sqrt(it[o])


def main(sub, qpath, out, K=5):
    S = pd.read_csv(sub, dtype=str, keep_default_na=False)
    Q = pd.read_parquet(qpath)
    lists = {m: [s for s in v.split(';') if s][:K] for m, v in zip(S.molecule_id, S.smiles)}
    todo = sorted({s for v in lists.values() for s in v})
    with Pool(4) as pool:
        F = dict(pool.map(_frag, todo, chunksize=8))
    rows = []
    for mid, g in Q.groupby('molecule_id'):
        if mid not in lists:
            continue
        specs = []
        for r in g.itertuples(index=False):
            mode = 1 if str(r.ionization_mode).lower().startswith('pos') else -1
            mz, it = peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
            if len(mz) >= 3:
                specs.append((mz, it, mode))
        for rank, s in enumerate(lists[mid], 1):
            ions = F.get(s)
            if ions is None or not specs:
                rows.append(dict(molecule_id=mid, rank=rank, smiles=s, cov_mean=np.nan, cov_max=np.nan, n_spec=len(specs)))
                continue
            neu = neutral_frag_masses(ions)
            c = [coverage(neu, mz, it, mode) for mz, it, mode in specs]
            rows.append(dict(molecule_id=mid, rank=rank, smiles=s, cov_mean=float(np.nanmean(c)), cov_max=float(np.nanmax(c)),
                             n_spec=len(specs)))
    R = pd.DataFrame(rows)
    R['cov_rel'] = R.cov_mean - R.groupby('molecule_id').cov_mean.transform('max')
    R.to_parquet(out, index=False)
    print('molecules', R.molecule_id.nunique(), 'rows', len(R), 'coverage available', R.cov_mean.notna().mean().round(3))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 5)
