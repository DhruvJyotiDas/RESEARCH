"""Formula-bucket retrieval pilot (Priority 2).  Pass 1 = label-free candidate generation + reachability join.

gen   (label-free)  For every eligible molecule of the v1/v2/v4 panels:
        formulas F5  = distinct formulas of the base top 5 (query-derived: the base ranks them from the spectrum only)
        formulas F25 = distinct formulas of base ranks 6-25 not in F5 whose exact mass is within 10 ppm of a query
                       neutral mass (precursor m/z + stated adduct) -> the extension arm, recorded separately
        bucket(f)    = PubChem-tier rows whose exact mass equals the formula mass (|dm| < 2e-6 Da), confirmed by RDKit
                       CalcMolFormula == f (charged / differently-charged rows drop out), deduplicated by InChIKey14
        literature order: pc_lpmid desc, pc_lpatent desc, pc_n_depositors desc, tier index (deterministic)
        keep the literature top CAP (200) per formula; rows already among the base top 25 (same ik14) are flagged
      Frozen to /home/user/data/fb/cands.parquet (+ sha256 in cands.sha) before any label is read.
reach (labels)  join the answers: per E-case four flags (in PubChem tier, formula in F5, structure in lit top 200,
      absent from base top 25 under the official key + heavy-atom gate) and the intersection K.

    python fb_pilot.py gen          # all eligible molecules, label-free
    python fb_pilot.py reach
"""
import hashlib
import os
import sys
import time

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Descriptors import ExactMolWt

RDLogger.DisableLog('rdApp.*')
D = '/home/user/data'
OUT = f'{D}/fb'
POP = f'{D}/pop'
TIER = f'{POP}/casmi26-pubchem-tier'
CAP = 200
PANEL = {'v1': (f'{D}/v1_base_abl1_submission.csv', f'{D}/pseudo/test.parquet'),
         'v2': (f'{D}/v2_base_abl1.csv', f'{D}/pseudo_v2/test.parquet'),
         'v4': (f'{D}/v4_base_abl1.csv', f'{D}/pseudo_v4/test.parquet')}
PROTON = 1.007276
ADDUCT = {'[M+H]+': -PROTON, '[M-H]-': PROTON, '[M+Na]+': -22.989218, '[M+NH4]+': -18.033823, '[M+K]+': -38.963158,
          '[M-H2O+H]+': 18.010565 - PROTON, '[M-2H2O+H]+': 2 * 18.010565 - PROTON, '[M-H2O-H]-': 18.010565 + PROTON,
          '[M+Cl]-': -34.969402, '[M+CH2O2-H]-': -(46.005479 - PROTON)}


def split(v):
    v = str(v)
    return [c.strip() for c in (v.split(';') if ';' in v else v.split()) if c.strip()]


class Tier:
    def __init__(self):
        self.mass = np.load(f'{TIER}/pc_mass.npy', mmap_mode='r')
        self.ik = np.load(f'{POP}/pc_ik14.npy', mmap_mode='r')
        self.off = np.load(f'{TIER}/casmi26-pubchem-tier/pc_off.npy', mmap_mode='r')
        self.smi = np.load(f'{TIER}/casmi26-pubchem-tier/pc_smiles.npy', mmap_mode='r')
        self.lit = {k: np.load(f'{POP}/pc_{k}.npy', mmap_mode='r') for k in ('lpmid', 'lpatent', 'n_depositors')}

    def smiles(self, i):
        return bytes(self.smi[self.off[i]:self.off[i + 1]]).decode()

    def bucket(self, f, fm, cap):
        """Literature-ordered rows of exact formula f (mass fm); returns (rows, bucket size before cap)."""
        lo, hi = np.searchsorted(self.mass, fm - 2e-6), np.searchsorted(self.mass, fm + 2e-6)
        idx = np.arange(lo, hi)
        if not len(idx):
            return [], 0
        lp = np.asarray(self.lit['lpmid'][lo:hi], np.float32)
        la = np.asarray(self.lit['lpatent'][lo:hi], np.float32)
        nd = np.asarray(self.lit['n_depositors'][lo:hi], np.float32)
        order = np.lexsort((idx, -nd, -la, -lp))
        out, seen, n_ok = [], set(), 0
        for j in order:                                   # confirm formula in literature order, stop at the cap
            i = int(idx[j]); s = self.smiles(i); m = Chem.MolFromSmiles(s)
            if m is None or rdMolDescriptors.CalcMolFormula(m) != f:
                continue
            k = self.ik[i].decode()
            if k in seen:
                continue
            seen.add(k)
            out.append((i, k, s, float(lp[j]), float(la[j]), float(nd[j])))
            if len(out) >= cap:
                break
        return out, len(idx)                              # size = mass-matched tier rows (pre-dedup, pre-check)


def fm_of(s):
    m = Chem.MolFromSmiles(s)
    return (rdMolDescriptors.CalcMolFormula(m), ExactMolWt(m)) if m is not None else (None, None)


def ik14(s):
    m = Chem.MolFromSmiles(s)
    return Chem.MolToInchiKey(m)[:14] if m is not None else None


def gen():
    os.makedirs(OUT, exist_ok=True)
    T = Tier(); t0 = time.time(); rows, frows, nb = [], [], 0
    for tag, (base, tq) in PANEL.items():
        S = pd.read_csv(base, dtype=str, keep_default_na=False)
        Q = pd.read_parquet(tq, columns=['molecule_id', 'adduct', 'precursor_mz'])
        neut = {m: [p + ADDUCT[a] for a, p in zip(g.adduct, g.precursor_mz) if a in ADDUCT] for m, g in Q.groupby('molecule_id')}
        for mid, v in zip(S.molecule_id, S.smiles):
            cs = split(v)[:25]
            b14 = {ik14(s) for s in cs}
            seen_f = {}
            for r, s in enumerate(cs, 1):
                f, fm = fm_of(s)
                if f and f not in seen_f:
                    seen_f[f] = (r, fm)
            for f, (r, fm) in seen_f.items():
                ppm = min((abs(fm - n) / fm * 1e6 for n in neut.get(mid, [])), default=np.nan)
                arm = 'top5' if r <= 5 else ('ext' if ppm <= 10 else 'none')
                frows.append(dict(tag=tag, molecule_id=mid, formula=f, first_rank=r, mass=fm, ppm=ppm, arm=arm))
                if arm == 'none':
                    continue
                cand, n = T.bucket(f, fm, CAP); nb += 1
                frows[-1]['bucket'] = n
                for lr, (i, k, s, lp, la, nd) in enumerate(cand, 1):
                    rows.append(dict(tag=tag, molecule_id=mid, formula=f, arm=arm, lit_rank=lr, tier_idx=i, ik14=k,
                                     smiles=s, lpmid=lp, lpatent=la, ndep=nd, in_base=k in b14))
            if nb and nb % 500 == 0:
                print(f'{tag} buckets {nb} rows {len(rows):,} {time.time() - t0:.0f}s', flush=True)
    C = pd.DataFrame(rows); F = pd.DataFrame(frows)
    C.to_parquet(f'{OUT}/cands.parquet', index=False); F.to_parquet(f'{OUT}/formulas.parquet', index=False)
    h = hashlib.sha256(open(f'{OUT}/cands.parquet', 'rb').read()).hexdigest()
    open(f'{OUT}/cands.sha', 'w').write(h + '\n')
    print(f'frozen {len(C):,} rows, {C.molecule_id.nunique()} molecules, {nb} buckets, sha {h[:16]} {time.time() - t0:.0f}s')


def reach():
    import dupaudit as da
    from edit_short2 import PANELS
    C = pd.read_parquet(f'{OUT}/cands.parquet'); F = pd.read_parquet(f'{OUT}/formulas.parquet')
    A = pd.read_csv(f'{D}/universe_audit.csv')
    E = A[(~A.artefact) & A.cat.str.startswith('E')]
    P = {t: da.Panel(t, b, l, g) for t, b, l, g in PANELS}
    L = {t: pd.read_csv(f'{D}/pseudo_labels_{t}.csv').set_index('molecule_id') for t in P}
    tr14 = set(pd.read_parquet(f'{D}/pool/train_structs.parquet', columns=['inchikey14']).inchikey14)
    T = Tier(); rows = []
    for r in E.itertuples():
        Pn = P[r.tag]; acc = Pn.truth[r.molecule_id]
        raw = [c for c in str(L[r.tag].smiles[r.molecule_id]).split(',') if c]
        t14 = {ik14(c) for c in raw} - {None}
        f, fm = fm_of(raw[0])
        lo, hi = np.searchsorted(T.mass, fm - 2e-6), np.searchsorted(T.mass, fm + 2e-6)
        in_pc = any(T.ik[i].decode() in t14 for i in range(lo, hi))
        fr = F[(F.tag == r.tag) & (F.molecule_id == r.molecule_id)]
        ff = fr[fr.formula == f]
        c = C[(C.tag == r.tag) & (C.molecule_id == r.molecule_id) & (C.formula == f)]
        hit = c[c.smiles.map(lambda s: da.official_rank([s], *acc) == 1)]
        rows.append(dict(tag=r.tag, molecule_id=r.molecule_id, src=r.src, formula=f, in_np=r.in_np, in_pc_tier=in_pc,
                         f_rank=int(ff.first_rank.iloc[0]) if len(ff) else None,
                         f_top5=bool(len(ff) and ff.arm.iloc[0] == 'top5'),
                         f_ext=bool(len(ff) and ff.arm.iloc[0] == 'ext'),
                         bucket=int(ff.bucket.iloc[0]) if len(ff) and pd.notna(ff.bucket.iloc[0]) else None,
                         lit_rank=int(hit.lit_rank.min()) if len(hit) else None,
                         absent_base=da.official_rank(Pn.lists[r.molecule_id], *acc) is None,
                         in_train=bool(t14 & tr14)))
    R = pd.DataFrame(rows)
    R['in_top200'] = R.lit_rank.notna()
    R['K'] = R.in_pc_tier & R.f_top5 & R.in_top200 & R.absent_base
    R['K_ext'] = R.in_pc_tier & R.f_ext & R.in_top200 & R.absent_base
    R['srcg'] = np.select([R.src.str.upper().str.contains('EAWAG'), R.src.str.contains('Qingdao')], ['Eawag', 'Qingdao'], 'other')
    R.to_csv(f'{OUT}/reach.csv', index=False)
    pd.set_option('display.width', 250)
    print(R.drop(columns=['molecule_id']).to_string(index=False))
    print('\nflags:', {c: int(R[c].sum()) for c in ('in_pc_tier', 'f_top5', 'f_ext', 'in_top200', 'absent_base', 'in_train', 'K', 'K_ext')}, 'of', len(R))
    print('K by source / panel:'); print(pd.crosstab([R.srcg], [R.tag], values=R.K, aggfunc='sum', margins=True).to_string())
    k = int(R.K.sum())
    print(f'protected-rank-1 ceiling K/(2*948) = {k}/{2 * 948} = {k / 1896:.4f}; with ext arm {(k + int(R.K_ext.sum())) / 1896:.4f}')
    print('training overlap among K:', int((R.K & R.in_train).sum()))
    print('E cases in NP table but not in PubChem tier:', int((R.in_np & ~R.in_pc_tier).sum()))


if __name__ == '__main__':
    {'gen': gen, 'reach': reach}[sys.argv[1]]()
