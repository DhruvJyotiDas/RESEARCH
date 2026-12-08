"""Decompose the frozen restricted rule's development ΔMRR (+0.0146 / 948) by challenger rank, promotion class and mechanism.
Uses data/tf/xr_eval.csv (rule 'xr', per-molecule official ranks before/after) + xr_decisions.parquet (sel_rank).
Mechanism per changed list (pick at original rank k moves to 1, ranks 1..k-1 shift down one):
  gain      truth was the pick (r_old == k -> 1)
  loss      truth was the leader (1 -> 2)
  shift     truth at 2..k-1, pushed one place down (1/r -> 1/(r+1)), neither leader nor pick correct
  inert     truth below k or absent (ΔRR = 0)
Development evidence only.   python xr_decomp.py
"""
import numpy as np
import pandas as pd

D = '/home/user/data'


def main():
    pd.set_option('display.width', 220)
    E = pd.read_csv(f'{D}/tf/xr_eval.csv'); E = E[E.rule == 'xr']
    X = pd.read_parquet(f'{D}/tf/xr_decisions.parquet')[['tag', 'molecule_id', 'sel_rank']]
    R = E.merge(X, on=['tag', 'molecule_id'], how='left')
    assert len(R) == 948
    P = R[R.promote].copy()
    k = P.sel_rank.astype(int)
    ro = P.r_old.astype(float)
    P['mech'] = np.select([ro == k, ro == 1, (ro > 1) & (ro < k)], ['gain', 'loss', 'shift'], 'inert')
    P['mech'] = np.where(P.r_old.isna(), 'inert', P.mech)
    # mechanism must reproduce the measured ΔRR exactly
    exp = np.select([P.mech == 'gain', P.mech == 'loss', P.mech == 'shift'],
                    [1 - 1 / k, -0.5, 1 / (ro + 1) - 1 / ro], 0.0)
    bad = ~np.isclose(exp, P.d_rr)
    print('mechanism/ΔRR mismatches (duplicate-key effects):', int(bad.sum()))
    if bad.any():
        print(P[bad][['tag', 'molecule_id', 'sel_rank', 'r_old', 'r_new', 'd_rr', 'mech']].to_string())
    N = 948
    print(f'total ΔMRR = {R.d_rr.sum() / N:+.5f}  (sum ΔRR {R.d_rr.sum():+.4f}; unchanged lists contribute {R[~R.promote].d_rr.sum():.4f})')
    P['cls'] = P.cls.replace({'different formula': 'diff formula'})

    def tab(by):
        g = P.groupby(by)
        t = pd.DataFrame(dict(n=g.size(),
                              gain_n=g.apply(lambda x: (x.mech == 'gain').sum(), include_groups=False),
                              loss_n=g.apply(lambda x: (x.mech == 'loss').sum(), include_groups=False),
                              shift_n=g.apply(lambda x: (x.mech == 'shift').sum(), include_groups=False),
                              gain=g.apply(lambda x: x.d_rr[x.mech == 'gain'].sum(), include_groups=False),
                              loss=g.apply(lambda x: x.d_rr[x.mech == 'loss'].sum(), include_groups=False),
                              shift=g.apply(lambda x: x.d_rr[x.mech == 'shift'].sum(), include_groups=False),
                              sum_drr=g.d_rr.sum()))
        t['dMRR_948'] = t.sum_drr / N
        tot = t.sum(numeric_only=True); tot.name = 'TOTAL'
        return pd.concat([t, tot.to_frame().T])
    for by in (['sel_rank'], ['cls'], ['sel_rank', 'cls'], ['tag']):
        print(f'\n=== by {" x ".join(by)}'); print(tab(by).round(4).to_string())
    P.to_csv(f'{D}/tf/xr_decomp.csv', index=False)


if __name__ == '__main__':
    main()
