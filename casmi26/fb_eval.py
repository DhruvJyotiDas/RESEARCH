"""Formula-bucket pilot, evaluation (labels joined here only).

Methods on identical lists (base top 25 + frozen outsiders):  lit (PubMed, patent, depositors; tier lookup also for
base finalists, absent from the tier -> lowest), v10 (raw), v9v10 (notebook weights by polarity, z within formula group).
Discrimination: truth rank inside its formula group (outsiders + finalists) per method, real vs shuffled spectra.
Action (protected rank 1): an outsider is eligible when it beats EVERY base finalist of its own formula under the
method (incl. rank 1); the eligible outsider of the best-ranked formula (base first rank), then highest score, is
inserted at rank 2; the list is cut to 25.  Replayed on the base and on a fork emulation (base lists reordered as
gl_fuse.rerank_multi with V10/V9/CP/V11 + base term, rank 1 locked, no ICE/GL).  Per changed list: old rank, new rank,
reciprocal-rank difference.

    python fb_eval.py <set_ids.csv> [modes=real,shuf]
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

import dupaudit as da
from edit_short2 import PANELS
from fb_pilot import Tier, fm_of, ik14, split

D = '/home/user/data'
W = {'neg': (0.48, 0.22), 'pos': (0.22, 0.10), 'mixed': (0.22, 0.10)}
WF = {'neg': dict(v10=0.48, v9=0.22, cp=0.16, v11=0.14), 'pos': dict(v10=0.22, v9=0.10, cp=0.10, v11=0.08)}
WF['mixed'] = WF['pos']


def z(a):
    a = np.asarray(a, float); ok = np.isfinite(a)
    if ok.sum() < 2 or np.nanstd(a[ok]) < 1e-12:
        return np.zeros(len(a))
    return np.where(ok, (a - a[ok].mean()) / a[ok].std(), np.nan)


def lit_lookup(T, smiles):
    out = {}
    for s in smiles:
        f, fm = fm_of(s); k = ik14(s)
        v = -1.0
        if fm is not None:
            lo, hi = np.searchsorted(T.mass, fm - 2e-6), np.searchsorted(T.mass, fm + 2e-6)
            for i in range(lo, hi):
                if T.ik[i].decode() == k:
                    v = max(v, float(T.lit['lpmid'][i]) + 1e-3 * float(T.lit['lpatent'][i]) + 1e-6 * float(T.lit['n_depositors'][i]))
        out[s] = v
    return out


def method_scores(g):
    """g = one molecule's list. Returns {method: array} (higher = better); v9v10 z within formula group."""
    pol = g.pol.iloc[0]; w10, w9 = W.get(pol, W['pos'])
    fused = np.full(len(g), np.nan)
    for f, idx in g.groupby('formula').indices.items():
        fused[idx] = w10 * np.nan_to_num(z(g.v10.values[idx])) + w9 * np.nan_to_num(z(g.v9.values[idx]))
    return {'lit': g.lit.values.astype(float), 'v10': np.nan_to_num(g.v10.values.astype(float), nan=-1e9), 'v9v10': fused}


def fork_order(base, sc, pol):
    """Emulated 0.526 order of the base top 25 (rank 1 locked)."""
    if sc is None or len(base) < 3:
        return base
    w = WF.get(pol, WF['pos'])
    df = pd.DataFrame({'smiles': base, 'rank': np.arange(1, len(base) + 1)}).merge(sc, on='smiles', how='left')
    df['formula'] = [fm_of(s)[0] for s in df.smiles]
    out = list(base)
    for f, idx in df.groupby('formula').indices.items():
        idx = [i for i in sorted(idx) if i > 0]
        if len(idx) < 2:
            continue
        G = df.iloc[idx]
        S = z(1.0 / G['rank'].values)
        for k, l in w.items():
            S = S + l * np.nan_to_num(z(G[k].values.astype(float)))
        order = [G.smiles.values[j] for j in np.argsort(-S, kind='stable')]
        for pos, s in zip(idx, order):
            out[pos] = s
    return out


MARGINS = (0.0, 0.5, 1.0, 1.5)                            # pre-registered before the shuffled control was read


def act(lst, g, M, margin=0.0):
    """Insert at rank 2 the eligible outsider: beats all finalists of its formula under M by `margin` (in SDs of M
    within that formula group; margin 0 == plain 'beats every finalist')."""
    inb = g.base_rank.notna().values
    best = None
    for f, idx in g.groupby('formula').indices.items():
        fin = [i for i in idx if inb[i]]
        out = [i for i in idx if not inb[i]]
        if not fin or not out:
            continue
        Z = dict(zip(idx, np.nan_to_num(z(M[idx]), nan=-1e9)))
        bar = max(Z[i] for i in fin)
        j = max(out, key=lambda i: M[i])
        if Z[j] > bar + margin + 1e-12:
            key = (np.nanmin(g.base_rank.values[fin]), -M[j])
            if best is None or key < best[0]:
                best = (key, g.smiles.values[j])
    if best is None:
        return lst, None
    return (lst[:1] + [best[1]] + [s for s in lst[1:] if s != best[1]])[:25], best[1]


def main():
    setf = sys.argv[1]; modes = (sys.argv[2] if len(sys.argv) > 2 else 'real,shuf').split(',')
    name = os.path.splitext(os.path.basename(setf))[0]
    role = pd.read_csv(f'{D}/fb/pilot_set.csv') if name == 'pilot_ids' else pd.read_csv(setf).assign(role='all')
    reach = pd.read_csv(f'{D}/fb/reach.csv').set_index('molecule_id')
    P = {t: da.Panel(t, b, l, g) for t, b, l, g in PANELS}
    L = {t: pd.read_csv(l).set_index('molecule_id') for t, _, l, _ in PANELS}
    NS = {t: pd.read_parquet(f'{D}/newscore/scores_{t}.parquet') for t in P}
    T = Tier()
    res, disc = [], []
    for mode in modes:
        fs = sorted(glob.glob(f'{D}/fb/scores/{name}_{mode}_top5_*.parquet'))
        if name == 'pilot_ids':                           # OOM re-run of the missing chunks, one molecule per chunk
            fs += sorted(glob.glob(f'{D}/fb/scores/pilot_rest_{mode}_top5_*.parquet')) + sorted(glob.glob(f'{D}/fb/scores/pilot_shuf_{mode}_top5_*.parquet'))
        if not fs:
            continue
        X = pd.concat([pd.read_parquet(f) for f in fs])
        litb = lit_lookup(T, set(X.smiles[X.base_rank.notna()]))
        C =pd.read_parquet(f'{D}/fb/cands.parquet', columns=['tag', 'molecule_id', 'smiles', 'lpmid', 'lpatent', 'ndep'])
        X = X.merge(C.drop_duplicates(['tag', 'molecule_id', 'smiles']), on=['tag', 'molecule_id', 'smiles'], how='left')
        X['lit'] = np.where(X.base_rank.notna(), X.smiles.map(litb).fillna(-1.0),
                            X.lpmid.fillna(0) + 1e-3 * X.lpatent.fillna(0) + 1e-6 * X.ndep.fillna(0))
        for (tag, m), g in X.groupby(['tag', 'molecule_id'], sort=False):
            g = g.reset_index(drop=True)
            acc = P[tag].truth[m]
            ok = np.array([da.official_rank([s], *acc) == 1 for s in g.smiles])
            Ms = method_scores(g)
            base = P[tag].lists[m][:25]
            sc = NS[tag][NS[tag].molecule_id == m][['smiles', 'v10', 'v9', 'cp', 'v11']]
            fork = fork_order(base, sc if len(sc) else None, g.pol.iloc[0])
            r0b, r0f = da.official_rank(base, *acc), da.official_rank(fork, *acc)
            rl = role[(role.tag == tag) & (role.molecule_id == m)]
            rec0 = dict(mode=mode, tag=tag, molecule_id=m, role=rl.role.iloc[0] if len(rl) else 'all',
                        src=str(L[tag].src[m]).split('|')[0], K=bool(reach.K.get(m, False)) if m in reach.index else False)
            # discrimination inside the truth's formula group
            if ok.any():
                tf = g.formula[ok].iloc[0]; grp = np.where(g.formula.values == tf)[0]
                for k, M in Ms.items():
                    tm = max(M[i] for i in grp if ok[i])
                    disc.append(dict(rec0, method=k, n_group=len(grp), n_out=int(g.base_rank.isna()[grp].sum()),
                                     truth_outsider=bool(g.base_rank[ok].isna().all()),
                                     grank=int(sum(M[i] > tm for i in grp)) + 1))
            for k, M in Ms.items():
                for bname, lst, r0 in (('base', base, r0b), ('fork', fork, r0f)):
                  for mg in MARGINS:
                    new, ins = act(lst, g, M, mg)
                    r1 = da.official_rank(new, *acc)
                    res.append(dict(rec0, method=k, ref=bname, margin=mg, inserted=ins is not None,
                                    ins_ok=ins is not None and da.official_rank([ins], *acc) == 1,
                                    r_old=r0, r_new=r1, d_rr=da.rr(r1) - da.rr(r0)))
    R, Dd = pd.DataFrame(res), pd.DataFrame(disc)
    R.to_csv(f'{D}/fb/eval_{name}.csv', index=False); Dd.to_csv(f'{D}/fb/disc_{name}.csv', index=False)
    report(R, Dd)


def report(R, Dd):
    pd.set_option('display.width', 250)
    R['srcg'] = np.select([R.src.str.upper().str.contains('EAWAG'), R.src.str.contains('Qingdao')], ['Eawag', 'Qingdao'], 'other')
    R['vset'] = np.where(R.tag == 'v1', 'v1', 'v2v4')
    print('\n=== discrimination: truth rank inside its formula group (outsiders + finalists)')
    d = Dd.copy(); d['top1'] = d.grank == 1; d['top5'] = d.grank <= 5; d['rr'] = 1 / d.grank
    print(d.groupby(['truth_outsider', 'mode', 'method']).agg(n=('grank', 'size'), med_rank=('grank', 'median'),
                                                               top1=('top1', 'sum'), top5=('top5', 'sum'),
                                                               mrr=('rr', 'mean'), n_group=('n_group', 'median')).round(3).to_string())
    print('\n=== action replay (insert eligible outsider at rank 2)')
    print('\n=== margin grid (base ref, all roles pooled; E gain vs hit loss)')
    m = R[R.ref == 'base'].groupby(['mode', 'method', 'margin', 'role']).agg(
        n=('d_rr', 'size'), inserted=('inserted', 'sum'), ins_ok=('ins_ok', 'sum'), sum_drr=('d_rr', 'sum'))
    print(m.round(3).to_string())
    R = R[R.margin == 0.0]
    a = R.groupby(['mode', 'ref', 'vset', 'role', 'method']).agg(
        n=('d_rr', 'size'), inserted=('inserted', 'sum'), ins_ok=('ins_ok', 'sum'),
        gain=('d_rr', lambda x: int((x > 0).sum())), loss=('d_rr', lambda x: int((x < 0).sum())),
        sum_drr=('d_rr', 'sum'))
    print(a.round(3).to_string())
    print('\n=== by source group (real, base ref)')
    b = R[(R['mode'] == 'real') & (R.ref == 'base')].groupby(['srcg', 'role', 'method']).agg(
        n=('d_rr', 'size'), inserted=('inserted', 'sum'), ins_ok=('ins_ok', 'sum'), sum_drr=('d_rr', 'sum'))
    print(b.round(3).to_string())
    ch = R[(R.d_rr != 0) & (R['mode'] == 'real')][['ref', 'method', 'tag', 'molecule_id', 'role', 'srcg', 'r_old', 'r_new', 'd_rr']]
    print('\n=== changed lists (real)'); print(ch.sort_values(['ref', 'method', 'd_rr']).to_string(index=False))


if __name__ == '__main__':
    main()
