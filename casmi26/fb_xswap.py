"""Frozen cross-formula adjacent-swap rule (label-free), replayed on all eligible v1/v2/v4 lists.

Rule (frozen 2026-12-07 before any breakdown was inspected):
  scan the original top-25 list from rank 2 to the bottom; at position i (i >= 2) compare candidates i and i+1:
  swap when both have a known formula, the formulas differ, both have a raw V10 score for this query (cached
  newscore scores, same query), and V10(i+1) > V10(i) strictly; after a swap advance past both (i += 2), else i += 1.
  Ties, missing scores and missing formulas keep the original order. Raw V10, no within-formula normalisation.
  Rank 1 is never touched.
Reference lists: base (ABL1 0.521 base) and the 0.526 order EMULATED by fb_eval.fork_order (no ICE/GL).
v1 is a DEGRADED replay. All cached panels have been inspected: development evidence only.

    python fb_xswap.py
"""
import numpy as np
import pandas as pd

import dupaudit as da
from edit_short2 import PANELS
from fb_eval import fork_order
from fb_pilot import fm_of

D = '/home/user/data'


def xswap(lst, v10, fm):
    out = list(lst); i = 1
    while i + 1 < len(out):
        a, b = out[i], out[i + 1]
        fa, fb = fm.get(a), fm.get(b)
        sa, sb = v10.get(a, np.nan), v10.get(b, np.nan)
        if fa and fb and fa != fb and np.isfinite(sa) and np.isfinite(sb) and sb > sa:
            out[i], out[i + 1] = b, a; i += 2
        else:
            i += 1
    return out


def main():
    pd.set_option('display.width', 250)
    rows = []
    for tag, b, l, g in PANELS:
        P = da.Panel(tag, b, l, g)
        L = pd.read_csv(l).set_index('molecule_id')
        NS = pd.read_parquet(f'{D}/newscore/scores_{tag}.parquet')
        NSg = {m: x for m, x in NS.groupby('molecule_id')}
        for m, (keys, hacs) in P.truth.items():
            base = P.lists[m][:25]
            sc = NSg.get(m)
            v10 = dict(zip(sc.smiles, sc.v10.astype(float))) if sc is not None else {}
            pol = sc.pol.iloc[0] if sc is not None and 'pol' in sc else None
            fm = {s: fm_of(s)[0] for s in base}
            src = str(L.src[m]).split('|')[0]
            srcg = 'Eawag' if 'EAWAG' in src.upper() else 'Qingdao' if 'Qingdao' in src else 'other'
            for ref, lst in (('base', base),
                             ('0526emu', fork_order(base, sc[['smiles', 'v10', 'v9', 'cp', 'v11']] if sc is not None else None,
                                                    pol if pol else 'pos'))):
                new = xswap(lst, v10, fm)
                r0, r1 = da.official_rank(lst, keys, hacs), da.official_rank(new, keys, hacs)
                rows.append(dict(panel=tag, molecule_id=m, srcg=srcg, src=src, ref=ref, changed=new != lst,
                                 n_swaps=sum(x != y for x, y in zip(lst, new)) // 2,
                                 r_old=r0, r_new=r1, d_rr=da.rr(r1) - da.rr(r0)))
    R = pd.DataFrame(rows)
    R.to_csv(f'{D}/fb/xswap.csv', index=False)
    R['band'] = np.select([R.r_old.between(2, 5), R.r_old.between(6, 25)], ['2-5', '6-25'], 'other')
    R['vlabel'] = R.panel.map({'v1': 'v1 (degraded)', 'v2': 'v2', 'v4': 'v4'})

    def summ(x):
        return pd.Series(dict(n=len(x), changed=int(x.changed.sum()), swaps=int(x.n_swaps.sum()),
                              up=int((x.d_rr > 0).sum()), down=int((x.d_rr < 0).sum()),
                              sum_drr=x.d_rr.sum(), dMRR=x.d_rr.sum() / len(x),
                              gain_2_5=x.d_rr[x.band == '2-5'].sum(), gain_6_25=x.d_rr[x.band == '6-25'].sum()))
    for title, S in (('all sources', R), ('Eawag excluded', R[R.srcg != 'Eawag'])):
        print(f'\n=== {title}  (0526emu = emulated 0.526 order; v1 degraded; development evidence)')
        print(S.groupby(['ref', 'vlabel']).apply(summ).round(5).to_string())
        print(S.groupby('ref').apply(summ).round(5).to_string())
    print('\n=== by source group')
    print(R.groupby(['ref', 'srcg']).apply(summ).round(5).to_string())
    print('\n=== per-molecule contributions (truth moved)')
    ch = R[R.d_rr != 0].sort_values(['ref', 'd_rr'], ascending=[True, False])
    print(ch[['ref', 'vlabel', 'molecule_id', 'srcg', 'r_old', 'r_new', 'd_rr']].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
