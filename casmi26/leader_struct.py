"""Structural difference between the true finalist and the final leader for NP truths at ranks 2-5 that never led
(leader_audit.py part A).  Labels used; describes the pairs only (no evidence test here).
    python leader_struct.py
"""
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

import dupaudit as da
from edit_short2 import PANELS
from fb_eval import fork_order

RDLogger.DisableLog('rdApp.*')
D = '/home/user/data'


def desc(s):
    m = Chem.MolFromSmiles(s)
    g = MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(m))
    return m, rdMolDescriptors.CalcMolFormula(m), Chem.MolToSmiles(g), AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048)


def main():
    pd.set_option('display.width', 250)
    A = pd.read_csv(f'{D}/fb/leader_np25.csv')
    A = A[A.never_led]
    rows = []
    for tag, b, l, g in PANELS:
        P = da.Panel(tag, b, l, g)
        NS = pd.read_parquet(f'{D}/newscore/scores_{tag}.parquet'); NSg = {m: x for m, x in NS.groupby('molecule_id')}
        for m in A[A.panel == tag].molecule_id:
            keys, hacs = P.truth[m]
            sc = NSg.get(m)
            lst = fork_order(P.lists[m][:25], sc[['smiles', 'v10', 'v9', 'cp', 'v11']] if sc is not None else None,
                             sc.pol.iloc[0] if sc is not None else 'pos')
            r = da.official_rank(lst, keys, hacs)
            t, ld = lst[r - 1], lst[0]
            mt, ft, st, fpt = desc(t); ml, fl, sl, fpl = desc(ld)
            sim = DataStructs.TanimotoSimilarity(fpt, fpl)
            v10 = dict(zip(sc.smiles, sc.v10)) if sc is not None else {}
            kind = ('stereo/tautomer-level' if da.okey(t) == da.okey(ld) else
                    'same formula, same generic scaffold (substituent/position isomer)' if ft == fl and st == sl else
                    'same formula, different scaffold (skeletal isomer)' if ft == fl else
                    'different formula')
            rows.append(dict(panel=tag, molecule_id=m, srcg=A[A.molecule_id == m].srcg.iloc[0], r=r, kind=kind,
                             tanimoto=round(sim, 3), f_truth=ft, f_leader=fl, d_heavy=mt.GetNumHeavyAtoms() - ml.GetNumHeavyAtoms(),
                             v10_truth=v10.get(t), v10_leader=v10.get(ld), truth=t, leader=ld))
    R = pd.DataFrame(rows)
    R.to_csv(f'{D}/fb/leader_struct.csv', index=False)
    print(R.groupby(['kind', 'srcg']).size().to_string())
    print('\nTanimoto median by kind:', R.groupby('kind').tanimoto.median().round(3).to_dict())
    R['v10_prefers_truth'] = R.v10_truth > R.v10_leader
    print('V10 prefers truth over leader:', R.groupby('kind').v10_prefers_truth.agg(['sum', 'size']).to_string())
    print(R.drop(columns=['truth', 'leader']).to_string(index=False))


if __name__ == '__main__':
    main()
