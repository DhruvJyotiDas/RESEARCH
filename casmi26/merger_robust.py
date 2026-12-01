"""Robustness sweep for the learned union merger: smaller feature sets + monotone constraints, judged by cross-set transfer.

usage: python merger_robust.py   (reads /home/user/data/merger_cv_rows.parquet written by merger_cv.py)
A variant is only interesting if it beats keep1_interleave in BOTH transfer directions.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb

import merger_cv as mc

D = pd.read_parquet('/home/user/data/merger_cv_rows.parquet')
ns = D.groupby('set').molecule_id.nunique().to_dict()
ns = {'v1': 420, 'v3': 352}
VARIANTS = {
    'full': (mc.FEATS, {}),
    'rank+score': (['a_rank', 'c_rank', 'in_a', 'in_c', 'both', 'c_score', 'c_gap', 'c_z', 'c_margin', 'a_is1', 'c_is1'], {}),
    'rank+score_mono': (['a_rank', 'c_rank', 'in_a', 'in_c', 'both', 'c_score', 'c_gap', 'c_z', 'c_margin', 'a_is1', 'c_is1'],
                        {'a_rank': -1, 'c_rank': -1, 'c_score': 1, 'c_gap': 1, 'c_z': 1, 'both': 1, 'a_is1': 1}),
    'ranks_only_mono': (['a_rank', 'c_rank', 'in_a', 'in_c', 'both', 'a_is1', 'c_is1'],
                        {'a_rank': -1, 'c_rank': -1, 'both': 1, 'a_is1': 1}),
    'ranks+gap_mono': (['a_rank', 'c_rank', 'both', 'a_is1', 'c_gap', 'c_margin'], {'a_rank': -1, 'c_rank': -1, 'both': 1, 'a_is1': 1, 'c_gap': 1}),
}


def fit(tr, feats, mono, n_iter):
    tr = tr.sort_values('molecule_id', kind='stable')
    p = dict(mc.PARAMS, num_leaves=7, min_data_in_leaf=80)
    if mono:
        p['monotone_constraints'] = [mono.get(f, 0) for f in feats]
    return lgb.train(p, lgb.Dataset(tr[feats].astype(float), tr.y, group=tr.groupby('molecule_id', sort=False).size().values), n_iter)


rows = []
for name, (feats, mono) in VARIANTS.items():
    for n_iter in (100, 300):
        for a, b in [('v1', 'v3'), ('v3', 'v1')]:
            te = D[D.set == b]
            p = fit(D[D.set == a], feats, mono, n_iter).predict(te[feats].astype(float))
            n = ns[b]
            rows.append(dict(variant=name, iters=n_iter, dir=f'{a}->{b}', stack=mc.mrr(te, -te.a_rank.values, n),
                             interleave=mc.mrr(te, mc.interleave_score(te), n), learned=mc.mrr(te, p, n),
                             keep1=mc.mrr(te, p, n, keep1=True)))
        print(name, n_iter, flush=True)
R = pd.DataFrame(rows)
R['d_learned'] = R.learned - R.interleave; R['d_keep1'] = R.keep1 - R.interleave
print(R.round(4).to_string(index=False))
