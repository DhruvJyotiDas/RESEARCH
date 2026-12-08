"""Restricted V10 promotion rule (FROZEN 2026-12-08 before any label join; development evidence, emulated 0.526 order).

Inputs   tf_score.py decisions (real spectra, method 'v10') on the emulated 0.526 top 5 of all 948 lists.
Pick     unchanged frozen V10 pick: among ranks 2-5 whose competition key differs from the leader's, the highest pooled
         V10 score (finite only); tie -> better original rank.  No re-pick if the class gate fails.
Promote  iff (frozen V10 threshold) pooled V10(pick) > pooled V10(leader) strictly, leader score finite,
         AND structural class(leader, pick) in {skeletal, different formula} by the existing classifier
         (tf_eval.kind: RDKit formula; same formula -> generic Murcko scaffold equal = 'positional', else 'skeletal';
         hypervalent scaffold fallback = plain Murcko).  Unparsable SMILES -> no promotion.
Reorder  pick moves to rank 1; the leader and every candidate above the pick shift down one; others unchanged.
Writes /home/user/data/tf/xr_decisions.parquet (label-free).

    python xr_rule.py
"""
import glob

import pandas as pd

from tf_eval import kind
from tf_score import emu_lists

D = '/home/user/data'


def main():
    Dc = pd.concat([pd.read_parquet(f) for f in glob.glob(f'{D}/tf/decisions_v*_real.parquet')])
    Dc = Dc[Dc.method == 'v10']
    out = []
    for tag in ('v1', 'v2', 'v4'):
        L = emu_lists(tag)
        for r in Dc[Dc.tag == tag].itertuples():
            lst = L[r.molecule_id]
            k = None
            if r.sel_smiles is not None:
                try:
                    k = kind(lst[0], r.sel_smiles)
                except Exception:
                    k = None
            gate = k in ('skeletal', 'different formula')
            out.append(dict(tag=tag, molecule_id=r.molecule_id, sel_rank=r.sel_rank, sel_smiles=r.sel_smiles,
                            v10_promote=bool(r.promote), cls=k, xr_promote=bool(r.promote) and gate))
    X = pd.DataFrame(out)
    X.to_parquet(f'{D}/tf/xr_decisions.parquet', index=False)
    print(X.groupby(['tag', 'cls'], dropna=False)[['v10_promote', 'xr_promote']].sum().to_string())


if __name__ == '__main__':
    main()
