"""Evaluate the frozen top-five decisions of tf_score.py (labels joined here only; development evidence).

Per method and spectra mode: on the NP recoverable set (truth at emulated-0.526 ranks 2-5) how often the preferred
challenger is the truth and how often the truth is promoted; on NP correct leaders how many are displaced; exact
ΔMRR on all NP (147), NP non-Eawag (32) and all 948 lists, applying the frozen rank change to the full 25-list.
Structural class of every executed promotion (leader vs selected challenger).  Shuffled mode is compared with real on
the same molecules (those with a comparable same-formula donor).

    python tf_eval.py
"""
import glob

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

import dupaudit as da
from edit_short2 import PANELS
from tf_score import emu_lists

RDLogger.DisableLog('rdApp.*')
D = '/home/user/data'


def gscaf(m):
    try:
        return Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(m)))
    except Exception:                                     # hypervalent generic scaffolds: fall back to plain Murcko
        return 'murcko:' + Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))


def kind(a, b):
    ma, mb = Chem.MolFromSmiles(a), Chem.MolFromSmiles(b)
    fa, fb = rdMolDescriptors.CalcMolFormula(ma), rdMolDescriptors.CalcMolFormula(mb)
    if fa != fb:
        return 'different formula'
    ga, gb = gscaf(ma), gscaf(mb)
    return 'positional' if ga == gb else 'skeletal'


def scaffold(s):
    m = Chem.MolFromSmiles(s)
    return gscaf(m) if m else None


def main():
    pd.set_option('display.width', 250)
    Dc = pd.concat([pd.read_parquet(f) for f in glob.glob(f'{D}/tf/decisions_*.parquet')])
    opp = pd.read_csv(f'{D}/fb/opportunity.csv')
    opp = opp[opp.ref == 'emu0526'].rename(columns={'panel': 'tag'})[['tag', 'molecule_id', 'srcg', 'src', 'np_', 'cat']]
    rows = []
    for tag, b, l, g in PANELS:
        P = da.Panel(tag, b, l, g)
        L = emu_lists(tag)
        for r in Dc[Dc.tag == tag].itertuples():
            keys, hacs = P.truth[r.molecule_id]
            lst = L[r.molecule_id]
            r0 = da.official_rank(lst, keys, hacs)
            sel_ok = r.sel_smiles is not None and da.official_rank([r.sel_smiles], keys, hacs) == 1
            new = lst
            if r.promote:
                i = int(r.sel_rank) - 1
                new = [lst[i]] + lst[:i] + lst[i + 1:]
            r1 = da.official_rank(new, keys, hacs)
            rows.append(dict(tag=tag, molecule_id=r.molecule_id, mode=r.mode, method=r.method, n_spec=r.n_spec,
                             sel_rank=r.sel_rank, sel_ok=sel_ok, promote=r.promote, r_old=r0, r_new=r1,
                             d_rr=da.rr(r1) - da.rr(r0),
                             kind=kind(lst[0], r.sel_smiles) if r.promote else '',
                             truth_scaf=scaffold(lst[r0 - 1]) if (sel_ok and r0) else None))
    R = pd.DataFrame(rows).merge(opp, on=['tag', 'molecule_id'], how='left')
    R.to_csv(f'{D}/tf/eval.csv', index=False)
    R['recov'] = R['cat'] == 'r2_5'; R['is_corr'] = R['cat'] == 'r1'

    def summ(x, N):
        rec, cor = x[x.recov], x[x.is_corr]
        return pd.Series(dict(
            n=len(x), recov=len(rec), sel_truth=int(rec.sel_ok.sum()), promoted_truth=int((rec.sel_ok & rec.promote).sum()),
            correct_leaders=len(cor), displaced=int(cor.promote.sum()), promotions=int(x.promote.sum()),
            sum_drr=x.d_rr.sum(), dMRR=x.d_rr.sum() / N))

    for mode in ('real', 'shuf'):
        Rm = R[R['mode'] == mode]
        if not len(Rm):
            continue
        if mode == 'shuf':                                # compare on the same molecules
            ids = set(zip(Rm.tag, Rm.molecule_id))
            Rr = R[(R['mode'] == 'real') & [k in ids for k in zip(R.tag, R.molecule_id)]]
        for title, sel in (('NP (147)', lambda d: d.np_ == True), ('NP non-Eawag (32)', lambda d: (d.np_ == True) & (d.srcg != 'Eawag')),
                           ('NP Eawag', lambda d: (d.np_ == True) & (d.srcg == 'Eawag')), ('all 948', lambda d: d.np_.notna())):
            x = Rm[sel(Rm)]
            N = x.molecule_id.nunique() if mode == 'real' else None
            print(f'\n=== {mode}: {title}  (N={x[["tag", "molecule_id"]].drop_duplicates().shape[0]})')
            Nn = x[['tag', 'molecule_id']].drop_duplicates().shape[0]
            out = x.groupby('method').apply(lambda y: summ(y, Nn), include_groups=False)
            if mode == 'shuf':
                y = Rr[sel(Rr)]
                out2 = y.groupby('method').apply(lambda z: summ(z, Nn), include_groups=False)
                out = pd.concat({'shuf': out, 'real_same_mols': out2})
            print(out.round(5).to_string())
    Rr = R[R['mode'] == 'real']
    print('\n=== structural class of executed promotions (real): leader vs selected challenger')
    for title, x in (('NP', Rr[Rr.np_ == True]), ('all', Rr)):
        p = x[x.promote]
        t = p.groupby(['method', 'kind']).agg(n=('d_rr', 'size'), truth_promoted=('sel_ok', 'sum'),
                                              displaced_correct=('is_corr', 'sum'), sum_drr=('d_rr', 'sum'))
        print(f'-- {title}'); print(t.round(4).to_string())
    print('\n=== truth selections on NP recoverable (real): families')
    s = Rr[(Rr.np_ == True) & Rr.recov & Rr.sel_ok]
    print(s.groupby('method').agg(n=('sel_ok', 'size'), scaffolds=('truth_scaf', 'nunique'),
                                  eawag=('srcg', lambda v: int((v == 'Eawag').sum()))).to_string())
    print('\n=== per-molecule NP recoverable / displaced (real)')
    z = Rr[(Rr.np_ == True) & (Rr.recov | (Rr.is_corr & Rr.promote)) & (Rr.method != 'rank2')]
    print(z.pivot_table(index=['tag', 'molecule_id', 'srcg', 'cat', 'n_spec'], columns='method',
                        values='d_rr', aggfunc='sum').round(3).to_string())


if __name__ == '__main__':
    main()
