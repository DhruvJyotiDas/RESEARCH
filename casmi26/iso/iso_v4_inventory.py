"""v4 leader-challenger isomer inventory on the EXACT 0.526 v4 final lists (dev baseline), then the label join.
Step 1 (label-free): for every list, leader vs each challenger at ranks 2-5 with a different official key: same
formula? family(leader, challenger) (iso_struct.family).  A challenger is COVERED when its family has >= MIN_PAIRS
measured training pairs spread over >= MIN_SCAF scaffold groups (data/iso/pairs.parquet).  Eligible list = >= 1 covered
challenger.  Written to data/iso/v4_pairs.parquet BEFORE labels are read.
Step 2 (labels): recoverable truths = truth at ranks 2-5 (39 on this panel); covered ones; correct leaders exposed =
eligible lists with a correct leader; oracle max ΔMRR = promote the covered truth, never move a correct leader.
"""
import json
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dupaudit as da
from iso_struct import family, feats

O = '/home/user/kaggle_out/p0526_v4'
D = '/home/user/data/iso'
MIN_PAIRS, MIN_SCAF = 30, 5


def main():
    S = pd.read_csv(f'{O}/submission.csv', dtype=str, keep_default_na=False)
    fin = {m: da.split(v) for m, v in zip(S.molecule_id, S.smiles)}
    P = pd.read_parquet(f'{D}/pairs.parquet')
    fam = P.groupby('family').agg(pairs=('ik_a', 'size'), scaf=('scaf_a', 'nunique'))
    cov = set(fam[(fam.pairs >= MIN_PAIRS) & (fam.scaf >= MIN_SCAF)].index)
    rows = []
    for m, lst in fin.items():
        L = lst[0]; fl = feats(L); kl = da.okey(L)
        for r in range(2, min(6, len(lst) + 1)):
            c = lst[r - 1]
            if da.okey(c) == kl:
                continue
            fc = feats(c)
            same = fl is not None and fc is not None and fl['formula'] == fc['formula']
            f = family(L, c) if same else None
            rows.append(dict(molecule_id=m, rank=r, challenger=c, same_formula=same, family=f,
                             fam_pairs=int(fam.pairs.get(f, 0)) if f else 0, fam_scaf=int(fam.scaf.get(f, 0)) if f else 0,
                             covered=bool(f in cov)))
    V = pd.DataFrame(rows)
    V.to_parquet(f'{D}/v4_pairs.parquet', index=False)          # label-free inventory written first
    print('v4 challenger pairs', len(V), '| same formula', int(V.same_formula.sum()), '| covered', int(V.covered.sum()),
          '| lists with a same-formula challenger', V[V.same_formula].molecule_id.nunique(), '| eligible lists', V[V.covered].molecule_id.nunique())
    print(V[V.same_formula].family.str.split(':').str[0].value_counts().to_string())
    # ---------- label join
    Pn = da.Panel('v4', '/home/user/data/v4_base_abl1.csv', '/home/user/data/pseudo_labels_v4.csv', '/home/user/kaggle_out/v4_log')
    tr = {m: da.official_rank(fin[m], *Pn.truth[m]) for m in fin}
    V['truth'] = [da.official_rank([c], *Pn.truth[m]) == 1 for m, c in zip(V.molecule_id, V.challenger)]
    lead_ok = {m: tr[m] == 1 for m in fin}
    rec = {m: r for m, r in tr.items() if r is not None and 2 <= r <= 5}
    N = len(fin)

    def row(name, sub):
        el = set(sub.molecule_id)
        tp = sub[sub.truth & (sub['rank'] == sub.molecule_id.map(tr))]
        rt = set(tp.molecule_id)
        P_ = P[P.family.isin(set(sub.family.dropna()))]
        return dict(slice=name, train_pairs=len(P_), scaffold_groups=int(P_.scaf_a.nunique()), families=int(sub.family.nunique()),
                    eligible_lists=len(el), recoverable_truths=len(rt), correct_leaders_exposed=sum(lead_ok[m] for m in el),
                    max_dMRR=round(sum(1 - 1 / tr[m] for m in rt) / N, 4))
    C = V[V.covered]
    out = [row('ALL covered', C), row('RECURRING (positional|group-swap|skeletal)', C[~C.family.str.startswith('skeletal+fg:')])]
    for rel in ('positional', 'group-swap', 'skeletal', 'skeletal+fg'):
        out.append(row(rel, C[C.family.str.startswith(rel + ':')]))
    top = C.groupby('family').molecule_id.nunique().sort_values(ascending=False)
    for f in top.index[:12]:
        out.append(row('  ' + f, C[C.family == f]))
    Tb = pd.DataFrame(out)
    Tb.to_csv(f'{D}/v4_opportunity.csv', index=False)
    pd.set_option('display.width', 250)
    print(Tb.to_string(index=False))
    sf = V[V.same_formula]
    summ = dict(recoverable_r2_5=len(rec), recoverable_same_formula=int(sf[sf.truth].molecule_id.nunique()),
                recoverable_covered=int(C[C.truth].molecule_id.nunique()),
                recoverable_diff_formula=int(V[~V.same_formula & V.truth].molecule_id.nunique()),
                correct_leaders=sum(lead_ok.values()), lists_with_same_formula_challenger=sf.molecule_id.nunique(),
                correct_leaders_with_same_formula_challenger=sum(lead_ok[m] for m in set(sf.molecule_id)),
                oracle_all_recoverable_dMRR=round(sum(1 - 1 / r for r in rec.values()) / N, 4),
                MIN_PAIRS=MIN_PAIRS, MIN_SCAF=MIN_SCAF)
    for r_ in out[:2]:
        # break-even: a flip of a correct leader costs ~0.5/N (truth 1->2); recovering truth r gains (1-1/r)/N
        g = r_['max_dMRR'] * N
        r_['breakeven_q_at_p50'] = round(0.5 * g / (0.5 * r_['correct_leaders_exposed']), 3) if r_['correct_leaders_exposed'] else None
    summ['breakeven'] = {r_['slice']: r_['breakeven_q_at_p50'] for r_ in out[:2]}
    json.dump(summ, open(f'{D}/v4_opportunity_summary.json', 'w'), indent=1)
    print(json.dumps(summ))


if __name__ == '__main__':
    main()
