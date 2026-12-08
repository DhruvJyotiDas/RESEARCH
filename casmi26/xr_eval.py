"""Label join for the frozen restricted rule (xr_rule.py) vs unrestricted V10 vs the unchanged base (emulated 0.526).
Development evidence only (the rule was chosen from these 948 lists).
    python xr_eval.py
"""
import numpy as np
import pandas as pd

import dupaudit as da
from edit_short2 import PANELS
from tf_score import emu_lists

D = '/home/user/data'


def main():
    pd.set_option('display.width', 250)
    X = pd.read_parquet(f'{D}/tf/xr_decisions.parquet')
    opp = pd.read_csv(f'{D}/fb/opportunity.csv')
    opp = opp[opp.ref == 'emu0526'].rename(columns={'panel': 'tag'})[['tag', 'molecule_id', 'srcg', 'src', 'np_']]
    rows = []
    for tag, b, l, g in PANELS:
        P = da.Panel(tag, b, l, g); L = emu_lists(tag)
        for r in X[X.tag == tag].itertuples():
            keys, hacs = P.truth[r.molecule_id]; lst = L[r.molecule_id]
            r0 = da.official_rank(lst, keys, hacs)
            c0 = r0 == 1
            sel_ok = r.sel_smiles is not None and da.official_rank([r.sel_smiles], keys, hacs) == 1
            for rule, prom in (('v10_all', r.v10_promote), ('xr', r.xr_promote)):
                new = lst
                if prom:
                    i = int(r.sel_rank) - 1; new = [lst[i]] + lst[:i] + lst[i + 1:]
                r1 = da.official_rank(new, keys, hacs)
                rows.append(dict(tag=tag, molecule_id=r.molecule_id, rule=rule, cls=r.cls, promote=bool(prom),
                                 sel_ok=sel_ok, r_old=r0, r_new=r1, d_rr=da.rr(r1) - da.rr(r0),
                                 kind=('gained' if sel_ok else 'lost' if c0 else 'neither') if prom else ''))
    R = pd.DataFrame(rows).merge(opp, on=['tag', 'molecule_id'], how='left')
    R.to_csv(f'{D}/tf/xr_eval.csv', index=False)
    rng = np.random.default_rng(0)

    def summ(x):
        v = x.d_rr.values; b = [rng.choice(v, len(v)).mean() for _ in range(2000)] if len(v) else [np.nan]
        return pd.Series(dict(N=len(x), promotions=int(x.promote.sum()), gained=int((x.kind == 'gained').sum()),
                              lost=int((x.kind == 'lost').sum()), neither=int((x.kind == 'neither').sum()),
                              sum_drr=v.sum(), dMRR=v.mean(), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5)))
    sets = [('all 948', R), ('v1 (degraded)', R[R.tag == 'v1']), ('v2', R[R.tag == 'v2']), ('v4', R[R.tag == 'v4']),
            ('NP 147', R[R.np_ == True]), ('NP non-Eawag 32', R[(R.np_ == True) & (R.srcg != 'Eawag')]),
            ('non-Eawag all', R[R.srcg != 'Eawag'])]
    print('=== ΔMRR vs unchanged base (emulated 0.526 order); paired molecule bootstrap 95% CI; DEVELOPMENT evidence')
    out = pd.concat({n: s.groupby('rule').apply(summ, include_groups=False) for n, s in sets})
    print(out.round(4).to_string())
    print('\n=== by structural class of the promotion (all 948 / NP)')
    for n, s in (('all', R), ('NP', R[R.np_ == True])):
        p = s[s.promote]
        print(f'-- {n}'); print(p.groupby(['rule', 'cls']).agg(n=('d_rr', 'size'), gained=('kind', lambda k: (k == 'gained').sum()),
                                                            lost=('kind', lambda k: (k == 'lost').sum()), sum_drr=('d_rr', 'sum')).to_string())
    print('\n=== xr: contribution by source (all 948, nonzero)')
    z = R[(R.rule == 'xr') & (R.d_rr != 0)]
    print(z.groupby('src').agg(n=('d_rr', 'size'), gained=('kind', lambda k: (k == 'gained').sum()),
                               lost=('kind', lambda k: (k == 'lost').sum()), sum_drr=('d_rr', 'sum')).sort_values('sum_drr').to_string())
    s = z.d_rr.sort_values(ascending=False)
    print('top-1 share of positive ΔRR', round(s.iloc[0] / s[s > 0].sum(), 3), '| top-5', round(s.iloc[:5].sum() / s[s > 0].sum(), 3))


if __name__ == '__main__':
    main()
