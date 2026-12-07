"""Formula-bucket pilot, pass 2: score base finalists and formula-bucket outsiders on ONE list with V10 and V9.

List per molecule = base top 25 (base order) + outsiders = frozen fb/cands.parquet rows of the chosen arm not already in
the base top 25 (ik14), literature order.  Same list for every method, so literature / V10 / V9+V10 compete on identical
candidates.  Spectra modes:
  real   the molecule's own spectra
  shuf   donor spectra from another eligible molecule (label-free choice): same polarity and same base-top-1 formula
         if one exists ('same_formula'), otherwise same polarity, nearest query neutral mass ('near_mass'); the donor's
         precursor m/z is replaced by the query's so only the fragment content differs.
Writes /home/user/data/fb/scores/{set}_{mode}_{chunk:03d}.parquet (label-free; labels are joined by fb_eval.py).

    python -I fb_score.py <set_file.csv> <mode> <arm> <worker i> <n workers> [limit_cands]
"""
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import torch

import newscore as ns
from fb_pilot import ADDUCT, PANEL, split, ik14

OUT = '/home/user/data/fb/scores'
CH = int(os.environ.get('FB_CH', '4'))


def spectra(keep=None, cols=None):
    q = {}
    for tag, (_, tq) in PANEL.items():
        T = pd.read_parquet(tq, columns=cols)
        if keep is not None:                              # only the molecules needed (memory: all panels ~ GBs)
            T = T[T.molecule_id.isin({m for t, m in keep if t == tag})]
        for m, g in T.groupby('molecule_id'):
            q[(tag, m)] = list(g.itertuples(index=False))
    return q


def neutral(rows):
    v = [float(r.precursor_mz) + ADDUCT[r.adduct] for r in rows if r.adduct in ADDUCT]
    return float(np.median(v)) if v else np.nan


def polarity(rows):
    return frozenset(1 if ns._v6k.parse_pol(getattr(r, 'ionization_mode', ''), str(r.adduct or '')) >= 0 else -1 for r in rows)


def donors(Q, base):
    """Label-free donor per (tag, molecule): same panel, same polarity set, same base top-1 formula, else nearest mass."""
    info = {}
    for k, rows in Q.items():
        lst = base.get(k)
        if not lst:
            continue
        info[k] = (polarity(rows), ns.formula(lst[0]), neutral(rows))
    out = {}
    keys = sorted(info)
    for k in keys:
        pol, f, m = info[k]
        same = [j for j in keys if j != k and j[0] == k[0] and info[j][0] == pol and info[j][1] == f]
        if same:
            j = min(same, key=lambda j: (abs(info[j][2] - m), j)); out[k] = (j, 'same_formula')
            continue
        near = [j for j in keys if j != k and j[0] == k[0] and info[j][0] == pol and np.isfinite(info[j][2])]
        j = min(near, key=lambda j: (abs(info[j][2] - m), j)); out[k] = (j, 'near_mass')
    return out


def main():
    setf, mode, arm, wi, wn = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    torch.set_num_threads(int(os.environ.get('NS_THREADS', '1')))
    name = os.path.splitext(os.path.basename(setf))[0]
    S = pd.read_csv(setf)                                 # tag, molecule_id (selection only; no labels)
    C = pd.read_parquet('/home/user/data/fb/cands.parquet')
    C = C[(C.arm == arm) & ~C.in_base]
    C = C[C.molecule_id.isin(set(S.molecule_id))]
    base = {}
    for tag, (b, _) in PANEL.items():
        B = pd.read_csv(b, dtype=str, keep_default_na=False)
        base.update({(tag, m): split(v)[:25] for m, v in zip(B.molecule_id, B.smiles)})
    need = set(zip(S.tag, S.molecule_id))
    don = {}
    if mode == 'shuf':                                    # donors from light metadata, then load only what is needed
        don = donors(spectra(cols=['molecule_id', 'adduct', 'precursor_mz', 'ionization_mode']), base)
        need |= {don[k][0] for k in need}
    Q = spectra(need)
    mols = list(zip(S.tag, S.molecule_id))
    chunks = [mols[i:i + CH] for i in range(0, len(mols), CH)]
    os.makedirs(OUT, exist_ok=True)
    lim = int(sys.argv[6]) if len(sys.argv) > 6 else None
    for c in range(wi, len(chunks), wn):
        dst = f'{OUT}/{name}_{mode}_{arm}_{c:03d}.parquet'
        if os.path.exists(dst):
            continue
        t0 = time.time(); jobs, meta = [], []
        for tag, m in chunks[c]:
            b = base[(tag, m)]
            b14 = {ik14(s) for s in b}
            o = C[(C.tag == tag) & (C.molecule_id == m)].sort_values(['formula', 'lit_rank'])
            o = o[~o.ik14.isin(b14)].drop_duplicates('ik14')
            if lim:
                o = o.groupby('formula').head(lim)
            cs = list(dict.fromkeys(b + o.smiles.tolist()))
            rows = Q[(tag, m)]
            dkind = ''
            if mode == 'shuf':
                (dt, dm), dkind = don[(tag, m)]
                # donor peaks, query precursor (same adduct when the query has it, else the query's first precursor)
                qp = {r.adduct: float(r.precursor_mz) for r in rows}
                p0 = float(rows[0].precursor_mz)
                rows = [r._replace(precursor_mz=qp.get(r.adduct, p0)) for r in Q[(dt, dm)]]
            jobs.append(((tag, m), cs, ns.spec_rows(rows)))
            orow = o.set_index('smiles')
            for i, s in enumerate(cs):
                meta.append(dict(tag=tag, molecule_id=m, smiles=s, base_rank=b.index(s) + 1 if s in b else None,
                                 formula=orow.formula.get(s) if s in orow.index else ns.formula(s),
                                 lit_rank=orow.lit_rank.get(s) if s in orow.index else None, donor_kind=dkind))
        Cc = ns.Caches({s for _, cs, _ in jobs for s in cs})
        t1 = time.time()
        r10 = ns.score_v10(jobs, Cc); t2 = time.time()
        r9 = ns.score_v9(jobs, Cc); t3 = time.time()
        Mx = pd.DataFrame(meta)
        Mx['v10'] = [r10.get((t, m), {}).get(s) for t, m, s in zip(Mx.tag, Mx.molecule_id, Mx.smiles)]
        Mx['v9'] = [r9.get((t, m), {}).get(s) for t, m, s in zip(Mx.tag, Mx.molecule_id, Mx.smiles)]
        Mx['pol'] = [('pos' if {x[6] for x in sp} == {1} else 'neg' if {x[6] for x in sp} == {-1} else 'mixed')
                     for (k, cs, sp) in jobs for _ in cs]
        Mx.to_parquet(dst + '.tmp', index=False); os.replace(dst + '.tmp', dst)
        print(f'chunk {c}: {len(chunks[c])} mol, {len(Mx)} cands, caches {t1 - t0:.0f}s v10 {t2 - t1:.0f}s v9 {t3 - t2:.0f}s',
              flush=True)


if __name__ == '__main__':
    main()
