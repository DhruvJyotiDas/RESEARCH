"""Ambiguity of direct library matches (CPU only; development work on already-inspected panels v1, v2, v4).

Recomputes the V66AG direct-match evidence (analog_core.direct_match: same adduct, precursor within PREC_TOL, structure
mass within 6 mDa / 10 ppm of the query neutral mass, modified cosine with shift 0) but keeps EVERY reference hit, not
only the best structure, so the runner-up structure can be scored.

  build             library + per-row metadata (inchikey14, smiles, CE, source lib, peak hash) -> /home/user/data/amb
  hits <tag> <pseudo_test.parquet> <exclude_ik14.txt>
                    all reference hits with >= MIN_MATCH matched peaks for every query spectrum -> amb/hits_<tag>.parquet
  feat <tag> <labels.csv> [analog_audit.csv]
                    per molecule: direct (recomputed, thresholded exactly like the notebook), best key, best score,
                    best score of a DIFFERENT competition key, gap, winner consistency across query spectra (CE/adduct),
                    library winner vs analog winner vs truth -> amb/feat_<tag>.parquet
Duplicate reference spectra (identical top-30 peak lists) are collapsed before the gap: a duplicate carrying the same key
counts once; a duplicate carrying a different key is flagged (dup_conflict) and does count as a rival at equal score.
"""
import hashlib
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, '/home/user/kaggle_out/fork_as355/analog_src')
import analog_core as ac  # noqa: E402

import compare_channels as cc  # noqa: E402

D = '/home/user/data/amb'
TRAIN = '/home/user/data/comp/train.parquet'
STRONG = 0.80


def build():
    import pyarrow.parquet as pq
    os.makedirs(D, exist_ok=True)
    t0 = time.time()
    cols = ['ingest_lib', 'inchikey14', 'normalized_smiles', 'adduct', 'precursor_mz', 'collision_energy_ev',
            'ms2_mzs', 'ms2_normalized_intensities']
    pf = pq.ParquetFile(TRAIN)
    meta, offs, mzl, itl = [], [0], [], []
    for g in range(pf.num_row_groups):
        df = pf.read_row_group(g, columns=cols).to_pandas()
        df = df[~df.ingest_lib.isin(('enveda-180',))]
        for r in df.itertuples(index=False):
            m, i = ac.top_peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
            if len(m) < 3:
                continue
            h = hashlib.blake2b(np.round(m, 3).tobytes() + np.round(i, 3).tobytes(), digest_size=8).hexdigest()
            ce = r.collision_energy_ev
            ce = '/'.join(str(int(round(c))) for c in sorted(set(np.atleast_1d(np.asarray(ce, float)).tolist()))
                          if c == c) if ce is not None else ''
            meta.append((r.inchikey14, r.normalized_smiles, r.adduct, float(r.precursor_mz), ce, r.ingest_lib, h))
            mzl.append(m); itl.append(i); offs.append(offs[-1] + len(m))
        del df
        print(f'[build] row group {g + 1}/{pf.num_row_groups} rows {len(meta):,} {time.time() - t0:.0f}s', flush=True)
    M = pd.DataFrame(meta, columns=['ik14', 'smiles', 'adduct', 'prec', 'ce', 'lib', 'phash'])
    M.to_parquet(f'{D}/lib_meta.parquet', index=False)
    np.savez(f'{D}/lib_peaks.npz', off=np.array(offs, np.int64), mz=np.concatenate(mzl), it=np.concatenate(itl))
    print(f'[build] {len(M):,} spectra, {M.ik14.nunique():,} structures | {time.time() - t0:.0f}s', flush=True)


def qspecs_of(test_path):
    """Exactly the notebook's query construction (sorted by base-peak intensity, >= 3 peaks), plus the CE."""
    test = pd.read_parquet(test_path).sort_values('base_peak_intensity', ascending=False)
    q = {}
    for r in test.itertuples(index=False):
        m, i = ac.top_peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
        if len(m) >= 3:
            ce = r.collision_energy_ev
            ce = '/'.join(str(int(round(c))) for c in sorted(set(np.atleast_1d(np.asarray(ce, float)).tolist()))
                          if c == c) if ce is not None else ''
            q.setdefault(r.molecule_id, []).append((r.adduct, float(r.precursor_mz), m, i, ce))
    return q


def hits(tag, test_path, excl_path):
    t0 = time.time()
    M = pd.read_parquet(f'{D}/lib_meta.parquet')
    z = np.load(f'{D}/lib_peaks.npz'); off, MZ, IT = z['off'], z['mz'], z['it']
    excl = set(open(excl_path).read().split())
    ok = ~M.ik14.isin(excl).to_numpy()
    smass_by_ik = dict(zip(*np.unique(M.ik14, return_index=True)))
    us = M.drop_duplicates('ik14')
    mass = dict(zip(us.ik14, ac.struct_masses(us.smiles.tolist())))
    rmass = M.ik14.map(mass).to_numpy()
    prec = M.prec.to_numpy()
    by_add = {}
    for a, g in M.groupby('adduct').groups.items():
        rows = np.asarray(g)
        rows = rows[ok[rows]]
        rows = rows[np.argsort(prec[rows])]
        by_add[a] = (rows, prec[rows])
    Q = qspecs_of(test_path)
    out = []
    for mid, qs in Q.items():
        for qi, (adduct, p, qm, qint, qce) in enumerate(qs[:ac.MAX_QUERY_SPECTRA]):
            if adduct not in ac.ADDUCT_MASS or adduct not in by_add:
                continue
            mt = p - ac.ADDUCT_MASS[adduct]
            rows, precs = by_add[adduct]
            lo, hi = np.searchsorted(precs, [p - ac.PREC_TOL, p + ac.PREC_TOL])
            for r in rows[lo:hi]:
                if not abs(mt - rmass[r]) <= max(0.006, 1e-5 * mt):
                    continue
                sc, nm = ac.modcos(qm, qint, MZ[off[r]:off[r + 1]], IT[off[r]:off[r + 1]], p - prec[r], ac.FRAG_TOL)
                if nm >= ac.MIN_MATCH:
                    out.append((mid, qi, adduct, qce, int(r), float(sc), int(nm)))
    H = pd.DataFrame(out, columns=['molecule_id', 'qi', 'q_adduct', 'q_ce', 'row', 'score', 'nm'])
    H = H.join(M[['ik14', 'smiles', 'ce', 'lib', 'phash']], on='row')
    H.to_parquet(f'{D}/hits_{tag}.parquet', index=False)
    print(f'[hits {tag}] molecules {len(Q)}, with >=1 hit {H.molecule_id.nunique()}, hits {len(H):,} | '
          f'{time.time() - t0:.0f}s', flush=True)
    del smass_by_ik


def feat(tag, lab, audit=None):
    H = pd.read_parquet(f'{D}/hits_{tag}.parquet')
    L = pd.read_csv(lab)
    if 'key' not in L or L.key.isna().any():
        L['key'] = [cc.key(s) for s in L.smiles]
    cc.warm(H.smiles.unique().tolist())
    H['key'] = H.smiles.map(cc.key)
    top = {}
    if audit:
        A = pd.read_csv(audit, dtype={'molecule_id': str})
        top = {m: cc.key(s) for m, s in zip(A.molecule_id, A.top_smiles) if isinstance(s, str) and s and ';' not in s}
    rows = []
    for mid in L.molecule_id:
        h = H[H.molecule_id == mid]
        # the notebook's direct score: best (score >= MIN_SCORE) hit over all query spectra
        hv = h[h.score >= ac.MIN_SCORE]
        direct = float(hv.score.max()) if len(hv) else 0.0
        r = dict(molecule_id=mid, direct=direct, truth_key=L.set_index('molecule_id').key[mid],
                 analog_key=top.get(mid), n_hits=len(h))
        if len(h):
            # collapse duplicate reference spectra: one entry per (peak hash, key); conflicting keys flagged
            dd = h.sort_values('score', ascending=False).drop_duplicates(['phash', 'key'])
            conf = dd.groupby('phash').key.nunique()
            r['dup_conflict'] = bool((conf > 1).any())
            r['n_ref_spectra'] = int(dd.phash.nunique())
            per_key = dd.groupby('key').score.max().sort_values(ascending=False)
            r['best_key'], r['best'] = per_key.index[0], float(per_key.iloc[0])
            r['n_keys'] = len(per_key)
            r['second'] = float(per_key.iloc[1]) if len(per_key) > 1 else np.nan
            r['gap'] = r['best'] - r['second'] if len(per_key) > 1 else np.nan
            r['truth_hit_score'] = float(per_key.get(r['truth_key'], np.nan))
            # winner consistency across query spectra (different CE / adduct)
            w = dd.sort_values('score', ascending=False).drop_duplicates('qi')
            r['n_qspec_with_hits'] = len(w)
            r['n_ce_adduct'] = int(w[['q_adduct', 'q_ce']].drop_duplicates().shape[0])
            r['winners_agree'] = bool(w.key.nunique() == 1) if len(w) > 1 else None
        rows.append(r)
    F = pd.DataFrame(rows)
    F['strong'] = F.direct >= STRONG
    F['lib_right'] = F.best_key == F.truth_key
    F['analog_right'] = F.analog_key == F.truth_key
    F['disagree'] = F.analog_key.notna() & F.best_key.notna() & (F.analog_key != F.best_key)
    src = L.set_index('molecule_id').src.astype(str)
    F['synthetic'] = F.molecule_id.map(src).str.contains('ALKYLAMINES|MULTIPLEX')
    F.to_parquet(f'{D}/feat_{tag}.parquet', index=False)
    print(f'[feat {tag}] n {len(F)} strong {int(F.strong.sum())} | strong with known gap '
          f'{int((F.strong & F.gap.notna()).sum())} | analog available {int(F.analog_key.notna().sum())}')
    return F


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'build':
        build()
    elif cmd == 'hits':
        hits(*sys.argv[2:5])
    else:
        feat(*sys.argv[2:])
