"""fb_xswap.py CLOSED (no submission). Opportunity table: leader error vs never listed (labels used; development evidence on inspected panels).

Each molecule's truth goes in exactly one row (competition key + heavy-atom gate on the top-25 list):
  r1        rank 1
  r2_5      ranks 2-5      oracle gain = sum(1 - 1/r) / N  (promotion to first)
  r6_25     ranks 6-25     oracle gain = sum(1 - 1/r) / N
  idx       not in the top 25, truth InChIKey14 present in the PubChem tier (105.9 M, +-0.01 Da window) ->
            reported: mass-consistent (<= 10 ppm of a query neutral mass), formula in the query-derived base top-5
            formulas (the filter a formula-bucket retrieval would use), gross ceiling if recovered at rank 2 (0.5 / N)
  absent    not in the top 25 and not in the tier (salts / charged / labelled forms included)
Lists: the actual 0.521 base (ABL1) and the 0.526 order EMULATED from it (fork_order; no ICE/GL; rank 1 locked, so the
rank-1 row is identical).  v1 is a DEGRADED replay.  NP = truth in the LOTUS/NPAtlas knowledge table (ik14 or key).

    python fb_opp.py
"""
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Descriptors import ExactMolWt

import dupaudit as da
from edit_short2 import PANELS
from fb_eval import fork_order
from fb_pilot import ADDUCT, fm_of, ik14

RDLogger.DisableLog('rdApp.*')
D = '/home/user/data'
TEST = {'v1': f'{D}/pseudo/test.parquet', 'v2': f'{D}/pseudo_v2/test.parquet', 'v4': f'{D}/pseudo_v4/test.parquet'}
SYN = ('ALKYLAMINE', 'MULTIPLEX')


def main():
    pd.set_option('display.width', 250)
    pc14 = np.load(f'{D}/pop/pc_ik14.npy', mmap_mode='r')
    pcm = np.load(f'{D}/pop/casmi26-pubchem-tier/pc_mass.npy', mmap_mode='r')
    npk = pd.read_parquet(f'{D}/npkt/natural_products.parquet', columns=['ik14', 'scorer_key'])
    np14, npkey = set(npk.ik14.dropna()), set(npk.scorer_key.dropna())
    rows = []
    for tag, b, l, g in PANELS:
        P = da.Panel(tag, b, l, g)
        L = pd.read_csv(l).set_index('molecule_id')
        T = pd.read_parquet(TEST[tag], columns=['molecule_id', 'adduct', 'precursor_mz'])
        neut = {m: [p + ADDUCT[a] for a, p in zip(x.adduct, x.precursor_mz) if a in ADDUCT] for m, x in T.groupby('molecule_id')}
        NS = pd.read_parquet(f'{D}/newscore/scores_{tag}.parquet')
        NSg = {m: x for m, x in NS.groupby('molecule_id')}
        for m, (keys, hacs) in P.truth.items():
            base = P.lists[m][:25]
            sc = NSg.get(m)
            emu = fork_order(base, sc[['smiles', 'v10', 'v9', 'cp', 'v11']] if sc is not None else None,
                             sc.pol.iloc[0] if sc is not None else 'pos')
            raw = [c for c in str(L.smiles[m]).split(',') if c]
            mols = [Chem.MolFromSmiles(c) for c in raw]
            t14 = {ik14(c) for c in raw} - {None}
            mol = next((x for x in mols if x is not None), None)
            f = rdMolDescriptors.CalcMolFormula(mol) if mol is not None else None
            mass = ExactMolWt(mol) if mol is not None else np.nan
            in_pc = False
            if mol is not None:
                lo, hi = np.searchsorted(pcm, mass - 0.01), np.searchsorted(pcm, mass + 0.01)
                in_pc = any(x.decode() in t14 for x in np.asarray(pc14[lo:hi]))
            ppm = min((abs(mass - n) / mass * 1e6 for n in neut.get(m, [])), default=np.nan)
            bf = []
            for s in base:
                ff = fm_of(s)[0]
                if ff and ff not in bf:
                    bf.append(ff)
            src = str(L.src[m]).split('|')[0]
            for ref, lst in (('base0521', base), ('emu0526', emu)):
                r = da.official_rank(lst, keys, hacs)
                cat = ('r1' if r == 1 else 'r2_5' if r and r <= 5 else 'r6_25' if r else 'idx' if in_pc else 'absent')
                rows.append(dict(ref=ref, panel=tag, molecule_id=m, src=src,
                                 srcg='Eawag' if 'EAWAG' in src.upper() else 'synthetic' if any(s in src.upper() for s in SYN) else 'other',
                                 np_=bool(t14 & np14) or bool(set(keys) & npkey), rank=r, cat=cat,
                                 oracle=(1 - 1 / r) if r else 0.0, mass_ok=bool(ppm <= 10),
                                 f_top5=f in bf[:5], formula=f))
    A = pd.DataFrame(rows)
    A.to_csv(f'{D}/fb/opportunity.csv', index=False)
    A['vlabel'] = A.panel.map({'v1': 'v1 (degraded)', 'v2': 'v2', 'v4': 'v4'})

    def table(S, title):
        print(f'\n=== {title}')
        for (ref, v), x in S.groupby(['ref', 'vlabel']):
            N = len(x)
            out = []
            for c in ('r1', 'r2_5', 'r6_25', 'idx', 'absent'):
                y = x[x.cat == c]
                d = dict(row=c, n=len(y), share=len(y) / N if N else np.nan)
                if c in ('r2_5', 'r6_25'):
                    d['oracle_dMRR'] = y.oracle.sum() / N
                if c == 'idx':
                    s = y[y.mass_ok & y.f_top5]
                    d.update(mass_ok=int(y.mass_ok.sum()), formula_top5=len(s), gross_r2_all=0.5 * len(y) / N,
                             gross_r2_filtered=0.5 * len(s) / N)
                out.append(d)
            print(f'-- {ref} {v}  N={N}')
            print(pd.DataFrame(out).round(4).to_string(index=False))
    for ref in ('base0521', 'emu0526'):
        S = A[A.ref == ref]
        Sp = S.assign(vlabel='pooled')
        table(pd.concat([S, Sp]), f'{ref}: all molecules')
        table(pd.concat([S, Sp])[lambda d: d.srcg == 'other'], f'{ref}: excluding Eawag and synthetic libraries')
        table(pd.concat([S, Sp])[lambda d: d.np_], f'{ref}: natural products (LOTUS/NPAtlas)')


if __name__ == '__main__':
    main()
