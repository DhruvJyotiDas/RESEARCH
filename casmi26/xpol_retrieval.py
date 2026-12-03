"""Opposite-polarity exact-structure retrieval with MS2DeepScore (numpy port), plus availability on an ordinary panel.

usage: python xpol_retrieval.py <panel_test.parquet> <labels.csv> <v66ag_submission.csv> <out_prefix>

Per panel molecule and per query polarity d present among its spectra (adducts with a known mass shift):
  candidates   train structures whose neutral mass (from molecular_formula) is within max(10 ppm, 3 mDa) of the query
               neutral mass. Reference spectra: train, excluding the panel's own ingest lib (the queries themselves),
               up to CAP spectra per structure and polarity.
  hidden       the truth's polarity-d reference spectra are removed; only its opposite-polarity spectra remain
               ('xpol'). Control arm 'same': the truth keeps only its polarity-d spectra. Competitors keep everything.
  score        structure score = max cosine(query spectrum, reference spectrum) over all pairs.
Reports per direction: availability (truth has opposite-polarity references), truth rank, exact top-1/top-3, and the
overlap with V66AG's final list (new exact top-3 hits = xpol top-3 has the truth and V66AG's top-3 does not).
Labels are used for evaluation only.
"""
import re
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ms2ds_np import MS2DS

TRAIN = '/home/user/data/comp/train.parquet'
CKPT = '/home/user/data/ms2ds/ms2deepscore_model.pt'
CAP = 12
ADD = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823, '[M+K]+': 38.963158,
       '[M+CH2O2-H]-': 44.998201, '[M+Cl]-': 34.969402, '[M+H-H2O]+': -17.003289}
MONO = {'C': 12.0, 'H': 1.007825, 'N': 14.003074, 'O': 15.994915, 'S': 31.972071, 'P': 30.973762, 'F': 18.998403,
        'Cl': 34.968853, 'Br': 78.918338, 'I': 126.904473, 'Si': 27.976927, 'B': 11.009305, 'Se': 79.916522,
        'Na': 22.989770, 'K': 38.963707, 'As': 74.921596}


def fmass(f):
    try:
        return sum(MONO[e] * (int(n) if n else 1) for e, n in re.findall(r'([A-Z][a-z]?)(\d*)', str(f)))
    except KeyError:
        return np.nan


def pol(x):
    return 'p' if str(x).lower().startswith('p') else 'n'


def main(panel, labels, v66, out):
    Q = pd.read_parquet(panel)
    L = pd.read_csv(labels)
    truth = dict(zip(L.molecule_id, L.ik14))
    panel_lib = 'enveda-np-examples'
    meta = pq.read_table(TRAIN, columns=['inchikey14', 'molecular_formula', 'ionization_mode', 'ingest_lib']).to_pandas()
    meta['pol'] = meta.ionization_mode.map(pol)
    pub = meta[meta.ingest_lib != panel_lib]
    st = pub.drop_duplicates('inchikey14')[['inchikey14', 'molecular_formula']].copy()
    st['mass'] = st.molecular_formula.map(fmass)
    st = st.dropna().sort_values('mass').reset_index(drop=True)
    pmodes = pub.groupby('inchikey14').pol.agg(lambda s: set(s)).to_dict()
    masses = st.mass.values
    # queries and candidate windows
    Q = Q[Q.adduct.isin(ADD)].copy()
    Q['pol'] = Q.ionization_mode.map(pol)
    Q['neutral'] = Q.precursor_mz - Q.adduct.map(ADD)
    jobs, need = [], set()
    for (mid, d), g in Q.groupby(['molecule_id', 'pol']):
        t = truth.get(mid)
        if t is None:
            continue
        mn = float(np.median(g.neutral))
        tol = max(mn * 10e-6, 0.003)
        lo, hi = np.searchsorted(masses, [mn - tol, mn + tol])
        cands = list(st.inchikey14.values[lo:hi])
        opp = {'p': 'n', 'n': 'p'}[d]
        jobs.append(dict(mid=mid, d=d, truth=t, cands=cands, qidx=list(g.index),
                         t_in_window=t in cands, t_opp=opp in pmodes.get(t, set()), t_same=d in pmodes.get(t, set())))
        need.update(cands)
    print('directions', len(jobs), 'candidate structures', len(need), flush=True)
    # stream reference spectra for needed structures
    pf = pq.ParquetFile(TRAIN)
    vs = pa.array(sorted(need), type=pa.string())
    keep = defaultdict(list)
    cols = ['inchikey14', 'ionization_mode', 'ingest_lib', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=cols)
        m = pc.and_(pc.is_in(t.column('inchikey14'), value_set=vs), pc.not_equal(t.column('ingest_lib'), panel_lib))
        t = t.filter(m).to_pandas()
        for r in t.itertuples(index=False):
            k = (r.inchikey14, pol(r.ionization_mode))
            if len(keep[k]) < CAP:
                keep[k].append((r.precursor_mz, r.ms2_mzs, r.ms2_normalized_intensities))
    refs = [(k, x) for k, v in keep.items() for x in v]
    print('reference spectra', len(refs), flush=True)
    M = MS2DS(CKPT)
    R = M.embed([x[1] for _, x in refs], [x[2] for _, x in refs], [1 if k[1] == 'p' else 0 for k, _ in refs],
                [x[0] for _, x in refs])
    ridx = defaultdict(list)
    for i, (k, _) in enumerate(refs):
        ridx[k].append(i)
    QE = M.embed(list(Q.ms2_mzs), list(Q.ms2_normalized_intensities), (Q.pol == 'p').astype(int).values,
                 Q.precursor_mz.values)
    qpos = {ix: i for i, ix in enumerate(Q.index)}
    # V66AG final lists by metric key (same identity as score_panel)
    import compare_channels as cc
    S = pd.read_csv(v66, dtype=str, keep_default_na=False)
    cc.warm([s for v in S.smiles for s in v.split(';') if s])
    vl = {m: cc.dedup([cc.key(s) for s in v.split(';') if s]) for m, v in zip(S.molecule_id, S.smiles)}
    tkey = dict(zip(L.molecule_id, L['key']))
    rows = []
    for j in jobs:
        q = QE[[qpos[i] for i in j['qidx']]]
        opp = {'p': 'n', 'n': 'p'}[j['d']]
        res = {}
        for arm in ('xpol', 'same'):
            sc = {}
            for c in j['cands']:
                if c == j['truth']:
                    ii = ridx.get((c, opp if arm == 'xpol' else j['d']), [])
                else:
                    ii = ridx.get((c, 'p'), []) + ridx.get((c, 'n'), [])
                if ii:
                    sc[c] = float((q @ R[ii].T).max())
            order = sorted(sc, key=lambda c: -sc[c])
            res[arm] = order.index(j['truth']) + 1 if j['truth'] in sc else 0
            if arm == 'xpol':
                top3 = order[:3]
        vr = vl.get(j['mid'], [])
        tk = tkey.get(j['mid'])
        v_rank = vr.index(tk) + 1 if tk in vr else 0
        rows.append(dict(molecule_id=j['mid'], d=j['d'], n_cands=len(j['cands']), t_in_window=j['t_in_window'],
                         t_opp=j['t_opp'], t_same=j['t_same'], xpol_rank=res['xpol'], same_rank=res['same'],
                         v66_rank=v_rank, xpol_top3=';'.join(top3)))
    D = pd.DataFrame(rows)
    D.to_parquet(out + '_directions.parquet', index=False)
    av = D[D.t_opp & D.t_in_window]
    h = lambda r, k: ((r >= 1) & (r <= k))
    print(f'directions {len(D)} | truth in mass window {D.t_in_window.mean():.3f} | truth has opposite-polarity refs '
          f'{D.t_opp.mean():.3f} | evaluable {len(av)} | median candidates {int(D.n_cands.median())}')
    for d, g in [('all', av)] + list(av.groupby('d')):
        print(f'  [{d}] n={len(g)}  xpol top1 {h(g.xpol_rank, 1).mean():.3f} top3 {h(g.xpol_rank, 3).mean():.3f} | '
              f'same-pol control top1 {h(g.same_rank, 1).mean():.3f} top3 {h(g.same_rank, 3).mean():.3f} | '
              f'V66AG top1 {h(g.v66_rank, 1).mean():.3f} top3 {h(g.v66_rank, 3).mean():.3f}')
    miss1, miss3 = av[av.v66_rank != 1], av[~h(av.v66_rank, 3)]
    print(f'V66AG rank-1 misses {len(miss1)}: xpol exact top1 {int(h(miss1.xpol_rank, 1).sum())}, top3 '
          f'{int(h(miss1.xpol_rank, 3).sum())} | V66AG top-3 misses {len(miss3)}: NEW exact xpol top-3 hits '
          f'{int(h(miss3.xpol_rank, 3).sum())}')
    mol = av.groupby('molecule_id').agg(x3=('xpol_rank', lambda r: h(r, 3).any()), v=('v66_rank', 'first'))
    print(f'molecule level (any direction): {len(mol)} molecules; new exact top-3 hits where V66AG top-3 misses: '
          f'{int((mol.x3 & ~h(mol.v, 3)).sum())} of {int((~h(mol.v, 3)).sum())}')


if __name__ == '__main__':
    main(*sys.argv[1:5])
