"""Learned union merger (stack top-25 + channel top-60) evaluated against the interleave rule, out of sample.

usage: python merger_cv.py
Sets: v1 (0.465-stage stack, 420 mol) and v3 (final stack, 352 mol); channel scores are train_channel.py OOF.
Reports MRR@25 over all molecules of each set for: stack, keep1_interleave, learned (free rank 1), learned with stack rank 1
frozen; under 5-fold molecule CV on v1+v3 and under cross-set transfer (train v1 -> test v3, train v3 -> test v1).
"""
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_channels as cc

SETS = {
    'v1': ('/home/user/kaggle_out/pseudo_v1/baseline_submission.csv', '/home/user/data/pseudo_labels_v1.csv',
           '/home/user/data/pcch_v1.parquet'),
    'v3': ('/home/user/kaggle_out/pseudo_v3/submission.csv', '/home/user/data/pseudo_labels_v3.csv',
           '/home/user/data/pcch_v3.parquet'),
}
OOF = '/home/user/data/channel_model_pcch_oof.parquet'
CH_COLS = ['ap', 'ap_top_tan', 'fexpl', 'fexpl_gap', 'fdelta', 'pr_lsid', 'n_heavy', 'abs_ppm']
FEATS = ['a_rank', 'c_rank', 'in_a', 'in_c', 'both', 'c_score', 'c_gap', 'c_z', 'a_n', 'c_margin', 'c1_in_a', 'agree1',
         'a_is1', 'c_is1', 'n_window_log'] + ['ch_' + c for c in CH_COLS]


def rows_for(name, O):
    sub, lab, pc = SETS[name]
    L = pd.read_csv(lab)
    truth = dict(zip(L.molecule_id, L['key'] if 'key' in L else L.ik14))
    S = pd.read_csv(sub, dtype=str, keep_default_na=False)
    P = pd.read_parquet(pc, columns=['molecule_id', 'smiles', 'n_window'] + [c for c in CH_COLS if c != 'abs_ppm'] + ['ppm'])
    P['abs_ppm'] = P.ppm.abs()
    P = P.drop_duplicates(['molecule_id', 'smiles'])
    o = O[O.gid.str.startswith(pc + '|')].merge(P, on=['molecule_id', 'smiles'], how='left')
    o = o.sort_values(['molecule_id', 'oof'], ascending=[True, False]).groupby('molecule_id').head(60)
    stack = {m: cc.dedup([cc.key(s) for s in str(x).split(';') if s]) for m, x in zip(S.molecule_id, S.smiles)}
    out = []
    for m in truth:
        a = stack.get(m, [])
        g = o[o.molecule_id == m].copy()
        g['k'] = [cc.key(s) for s in g.smiles]
        g = g.dropna(subset=['k']).drop_duplicates('k')
        cl = list(g.k)
        sc = g.oof.values
        margin = float(sc[0] - sc[1]) if len(sc) > 1 else (9.0 if len(sc) else np.nan)
        cinfo = g.set_index('k')
        keys = list(dict.fromkeys(a + cl))
        c1 = cl[0] if cl else None
        for k in keys:
            r = dict(set=name, molecule_id=m, k=k, y=int(k == truth[m]),
                     a_rank=a.index(k) + 1 if k in a else 99, c_rank=cl.index(k) + 1 if k in cl else 99,
                     a_n=len(a), c_margin=margin, c1_in_a=(a.index(c1) + 1 if c1 in a else 99) if c1 else np.nan,
                     agree1=int(bool(a and c1 and a[0] == c1)))
            if k in cinfo.index:
                ci = cinfo.loc[k]
                r['c_score'] = ci.oof; r['c_gap'] = ci.oof - sc[0]
                r['c_z'] = (ci.oof - sc.mean()) / (sc.std() + 1e-9)
                r['n_window_log'] = np.log1p(ci.n_window) if pd.notna(ci.n_window) else np.nan
                for c in CH_COLS:
                    r['ch_' + c] = ci[c]
            out.append(r)
    D = pd.DataFrame(out)
    D['in_a'] = (D.a_rank < 99).astype(int); D['in_c'] = (D.c_rank < 99).astype(int); D['both'] = D.in_a * D.in_c
    D['a_is1'] = (D.a_rank == 1).astype(int); D['c_is1'] = (D.c_rank == 1).astype(int)
    D['a_rank'] = np.log(D.a_rank); D['c_rank'] = np.log(D.c_rank)
    return D, len(truth)


def mrr(D, s, n, keep1=False):
    tot = 0.0
    for _, g in D.assign(s=s).groupby('molecule_id', sort=False):
        if keep1:
            g = g.assign(s=np.where(g.a_is1 == 1, np.inf, g.s))
        y = g.y.values[np.argsort(-g.s.values, kind='stable')][:25]
        h = np.flatnonzero(y)
        tot += 1 / (h[0] + 1) if len(h) else 0
    return tot / n


def interleave_score(D):
    """Score reproducing keep1_interleave order: stack 1, ch 1, stack 2, ch 2, ..."""
    a = np.exp(D.a_rank.values); c = np.exp(D.c_rank.values)
    pos = np.minimum(np.where(a < 99, 2 * a - 1, 1e9), np.where(c < 99, 2 * c, 1e9))
    return -pos


PARAMS = dict(objective='lambdarank', learning_rate=0.03, num_leaves=15, min_data_in_leaf=40, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, label_gain=[0, 1],
              lambdarank_truncation_level=25, seed=0)


def fit(tr, n_iter=300):
    tr = tr.sort_values('molecule_id', kind='stable')
    return lgb.train(PARAMS, lgb.Dataset(tr[FEATS].astype(float), tr.y, group=tr.groupby('molecule_id', sort=False).size().values),
                     n_iter)


def report(tag, D, pred, ns):
    for s, g in D.assign(p=pred).groupby('set'):
        n = ns[s]
        print(f'{tag:10s} {s}  stack {mrr(g, -g.a_rank.values, n):.4f}  interleave {mrr(g, interleave_score(g), n):.4f}  '
              f'learned {mrr(g, g.p.values, n):.4f}  learned_keep1 {mrr(g, g.p.values, n, keep1=True):.4f}')


def main():
    O = pd.read_parquet(OOF)
    parts, ns = [], {}
    for s in SETS:
        D, n = rows_for(s, O); parts.append(D); ns[s] = n
        print(s, 'rows', len(D), 'molecules', n, 'truth in union', D.groupby('molecule_id').y.max().sum(), flush=True)
    D = pd.concat(parts, ignore_index=True)
    D['gid'] = D.set + '|' + D.molecule_id
    D['molecule_id'] = D.gid
    pred = np.zeros(len(D))
    for tr, va in GroupKFold(5).split(D, groups=D.gid):
        pred[va] = fit(D.iloc[tr]).predict(D.iloc[va][FEATS].astype(float))
    report('cv5', D, pred, ns)
    for a, b in [('v1', 'v3'), ('v3', 'v1')]:
        m = fit(D[D.set == a]); te = D[D.set == b]
        report(f'{a}->{b}', te, m.predict(te[FEATS].astype(float)), ns)
    full = fit(D)
    print(pd.Series(full.feature_importance('gain'), index=FEATS).sort_values(ascending=False).round(0).head(12).to_dict())
    D.assign(oof=pred).to_parquet('/home/user/data/merger_cv_rows.parquet')


if __name__ == '__main__':
    main()
