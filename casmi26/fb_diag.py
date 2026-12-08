"""Formula-bucket follow-ups on cached pilot scores (real spectra only; no new scoring).

1  rank10   frozen V10 rule of fb_eval.act (margin 0: best outsider of a formula beats every base finalist of that
            formula; the best-ranked formula wins), insertion position 10 instead of 2; rank 1 untouched.  Replayed on
            the base and on the 0.526 emulation (fork_order: V10/V9/CP/V11 + base term within formula, rank 1 locked;
            ICE/GL are not available on the panels).  Per changed list: old rank, new rank, ΔRR.
2  bucket   per base finalist with a scored formula bucket: V10 percentile vs the distinct-key members of the bucket,
            number scored, margin over the best distinct alternative (bucket) and over the best other finalist of
            the same formula (top-25 shortlist).  Decision test on the reorderable ranks 2-25 (rank 1 protected):
            within-formula disagreements (base-preferred vs V10-preferred, and base vs 0.526-emulation) where one
            side is correct; then a cross-formula pairwise test (truth vs wrong finalist of another formula).
3  qingdao  per reachable Qingdao miss: truth V10 rank within its formula, across all searched formulas, and the
            outsider the frozen rule actually selected; failure class.
Competition key (dupaudit.okey: stereo removed, canonical tautomer, InChIKey14 + heavy-atom gate) throughout.

    python fb_diag.py
"""
import glob

import numpy as np
import pandas as pd

import dupaudit as da
from edit_short2 import PANELS
from fb_eval import fork_order, z
from fb_pilot import fm_of

D = '/home/user/data'


def load():
    fs = sorted(glob.glob(f'{D}/fb/scores/pilot_ids_real_top5_*.parquet')) + \
        sorted(glob.glob(f'{D}/fb/scores/pilot_rest_real_top5_*.parquet'))
    X = pd.concat([pd.read_parquet(f) for f in fs]).drop_duplicates(['tag', 'molecule_id', 'smiles'])
    da.warm(set(X.smiles))
    X['key'] = [da.okey(s) for s in X.smiles]
    return X


def act_at(lst, g, M, pos):
    """fb_eval.act (margin 0) with the insertion position as the only change; returns (list, outsider, formula)."""
    inb = g.base_rank.notna().values
    best = None
    for f, idx in g.groupby('formula').indices.items():
        fin = [i for i in idx if inb[i]]
        out = [i for i in idx if not inb[i]]
        if not fin or not out:
            continue
        j = max(out, key=lambda i: M[i])
        if M[j] > np.nanmax(M[fin]) + 1e-12:
            key = (np.nanmin(g.base_rank.values[fin]), -M[j])
            if best is None or key < best[0]:
                best = (key, g.smiles.values[j], f)
    if best is None:
        return lst, None, None
    rest = [s for s in lst if s != best[1]]
    return (rest[:pos - 1] + [best[1]] + rest[pos - 1:])[:25], best[1], best[2]


def auc(score, y):
    s, y = np.asarray(score, float), np.asarray(y, bool)
    p, n = s[y], s[~y]
    if not len(p) or not len(n):
        return np.nan
    return float(np.mean([(a > b) + 0.5 * (a == b) for a in p for b in n]))


def main():
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    X = load()
    role = pd.read_csv(f'{D}/fb/pilot_set.csv')
    reach = pd.read_csv(f'{D}/fb/reach.csv').set_index('molecule_id')
    P = {t: da.Panel(t, b, l, g) for t, b, l, g in PANELS}
    L = {t: pd.read_csv(l).set_index('molecule_id') for t, _, l, _ in PANELS}
    NS = {t: pd.read_parquet(f'{D}/newscore/scores_{t}.parquet') for t in P}
    r1, fin_rows, dec, pairs, qd = [], [], [], [], []
    for (tag, m), g in X.groupby(['tag', 'molecule_id'], sort=False):
        g = g.reset_index(drop=True)
        keys, hacs = P[tag].truth[m]
        ok = np.array([k in keys and da.OK[s][1] in hacs for s, k in zip(g.smiles, g.key)])
        v10 = np.nan_to_num(g.v10.values.astype(float), nan=-1e9)
        rl = role[(role.tag == tag) & (role.molecule_id == m)]
        rname = rl.role.iloc[0] if len(rl) else '?'
        src = str(L[tag].src[m]).split('|')[0]
        srcg = 'Eawag' if 'EAWAG' in src.upper() else 'Qingdao' if 'Qingdao' in src else 'other'
        base = P[tag].lists[m][:25]
        sc = NS[tag][NS[tag].molecule_id == m][['smiles', 'v10', 'v9', 'cp', 'v11']]
        fork = fork_order(base, sc if len(sc) else None, g.pol.iloc[0])
        # ---- 1. rank-10 insertion
        for ref, lst in (('base', base), ('0526emu', fork)):
            r0 = da.official_rank(lst, keys, hacs)
            for pos in (2, 10):
                new, ins, _ = act_at(lst, g, v10, pos)
                rn = da.official_rank(new, keys, hacs)
                r1.append(dict(tag=tag, molecule_id=m, role=rname, srcg=srcg, ref=ref, pos=pos,
                               inserted=ins is not None, ins_ok=ins is not None and da.official_rank([ins], keys, hacs) == 1,
                               r_old=r0, r_new=rn, d_rr=da.rr(rn) - da.rr(r0)))
        # ---- 2. bucket evidence per finalist (formula groups that have outsiders = scored buckets)
        brank = g.base_rank.values
        grp_of = g.groupby('formula').indices
        stat = {}
        for f, idx in grp_of.items():
            if g.base_rank.isna().values[idx].sum() == 0:
                continue                                   # no bucket scored for this formula
            idx = np.asarray(idx)
            for i in idx:
                if np.isnan(brank[i]):
                    continue
                other = [j for j in idx if g.key.values[j] != g.key.values[i]]
                ofin = [j for j in other if not np.isnan(brank[j])]
                nk = len({g.key.values[j] for j in idx})
                pct = float(np.mean([v10[i] > v10[j] for j in other])) if other else np.nan
                stat[i] = dict(pct=pct, n_scored=nk, m_bucket=v10[i] - max(v10[j] for j in other) if other else np.nan,
                               m_short=v10[i] - max(v10[j] for j in ofin) if ofin else np.nan,
                               gz=float(z(v10[idx])[list(idx).index(i)]))
                fin_rows.append(dict(tag=tag, molecule_id=m, role=rname, formula=f, base_rank=int(brank[i]),
                                     correct=bool(ok[i]), **stat[i]))
        # within-formula decisions on ranks 2-25 (rank 1 protected)
        fpos = {s: r for r, s in enumerate(fork, 1)}
        for f, idx in grp_of.items():
            fi = [i for i in idx if not np.isnan(brank[i]) and brank[i] >= 2 and i in stat]
            if len({g.key.values[i] for i in fi}) < 2:
                continue
            bp = min(fi, key=lambda i: brank[i])
            for other, pick in (('v10', max(fi, key=lambda i: v10[i])),
                                ('0526emu', min(fi, key=lambda i: fpos.get(g.smiles.values[i], 99)))):
                if g.key.values[pick] == g.key.values[bp] or not (ok[bp] or ok[pick]):
                    continue
                dec.append(dict(tag=tag, molecule_id=m, role=rname, srcg=srcg, vs=other, other_right=bool(ok[pick]),
                                n_fin=len(fi), short_diff=v10[pick] - v10[bp], pct_pick=stat[pick]['pct'],
                                pct_base=stat[bp]['pct'], pct_diff=stat[pick]['pct'] - stat[bp]['pct'],
                                mb_pick=stat[pick]['m_bucket'], n_scored=stat[pick]['n_scored']))
        # cross-formula pairs on ranks 2-25: truth finalist vs wrong finalist of another formula (both with buckets)
        tr = [i for i in stat if ok[i] and brank[i] >= 2]
        for t in tr:
            for w in stat:
                if ok[w] or brank[w] < 2 or g.formula.values[w] == g.formula.values[t]:
                    continue
                pairs.append(dict(tag=tag, molecule_id=m, role=rname, base=brank[t] < brank[w],
                                  v10=v10[t] > v10[w], pct=stat[t]['pct'] > stat[w]['pct'],
                                  gz=stat[t]['gz'] > stat[w]['gz'], truth_above=brank[t] < brank[w]))
        # ---- 3. Qingdao reachable misses
        if m in reach.index and bool(reach.K.get(m, False)) and srcg == 'Qingdao':
            ti = [i for i in range(len(g)) if ok[i]]
            t = max(ti, key=lambda i: v10[i])
            tf = g.formula.values[t]
            tk = g.key.values[t]
            idx = grp_of[tf]
            dk = lambda S: len({g.key.values[j] for j in S if v10[j] > v10[t] and g.key.values[j] != tk}) + 1
            fins = [j for j in idx if not np.isnan(brank[j])]
            outs = [j for j in idx if np.isnan(brank[j])]
            _, ins, insf = act_at(base, g, v10, 2)
            ii = int(np.where(g.smiles.values == ins)[0][0]) if ins is not None else None
            beats = v10[t] > max(v10[j] for j in fins) if fins else True
            top_out = g.key.values[max(outs, key=lambda j: v10[j])] == tk
            cls = ('selected (correct)' if ins is not None and g.key.values[ii] == tk else
                   'wrong isomer preferred (truth not best outsider)' if not top_out else
                   'loses to a base finalist of its formula (not eligible)' if not beats else
                   'other formula wins the merger')
            qd.append(dict(tag=tag, molecule_id=m, formula=tf, truth_base_frank=int(min(brank[fins])) if fins else None,
                           n_formula=len({g.key.values[j] for j in idx}), truth_rank_formula=dk(idx),
                           truth_rank_all=dk(range(len(g))), n_all=g.key.nunique(),
                           truth_rank_among_outsiders=dk(outs), best_finalist_gap=v10[t] - max(v10[j] for j in fins) if fins else np.nan,
                           sel_formula=insf, sel_same_formula=insf == tf,
                           sel_rank_formula=(len({g.key.values[j] for j in grp_of[insf] if v10[j] > v10[ii]}) + 1) if ii is not None else None,
                           failure=cls))
    R1, F, Dc, Pr, Q = map(pd.DataFrame, (r1, fin_rows, dec, pairs, qd))
    for n, df in (('rank10', R1), ('finalists', F), ('decisions', Dc), ('xpairs', Pr), ('qingdao', Q)):
        df.to_csv(f'{D}/fb/diag_{n}.csv', index=False)

    print('\n=== 1. frozen V10 rule, insertion position 2 vs 10 (rank 1 untouched)')
    print(R1.groupby(['ref', 'pos', 'role']).agg(n=('d_rr', 'size'), inserted=('inserted', 'sum'), ins_ok=('ins_ok', 'sum'),
                                                 gain=('d_rr', lambda x: int((x > 0).sum())), loss=('d_rr', lambda x: int((x < 0).sum())),
                                                 sum_gain=('d_rr', lambda x: x[x > 0].sum()), sum_loss=('d_rr', lambda x: x[x < 0].sum()),
                                                 net=('d_rr', 'sum')).round(4).to_string())
    print('\nchanged lists at position 10:')
    print(R1[(R1.pos == 10) & (R1.d_rr != 0)].sort_values(['ref', 'd_rr'])[['ref', 'tag', 'molecule_id', 'role', 'srcg', 'r_old', 'r_new', 'd_rr']].to_string(index=False))

    print('\n=== 2. bucket evidence per finalist (formulas with a scored bucket)')
    F['top1_bucket'] = F.pct == 1.0
    print(F.groupby('correct').agg(n=('pct', 'size'), pct_med=('pct', 'median'), top1_bucket=('top1_bucket', 'mean'),
                                   n_scored_med=('n_scored', 'median'), m_bucket_med=('m_bucket', 'median')).round(3).to_string())
    print('\nwithin-formula disagreements on ranks 2-25 (one side correct): does evidence pick the right side?')
    for vs, d in Dc.groupby('vs'):
        y = d.other_right.values
        print(f'  base vs {vs}: n={len(d)}, {vs} right {int(y.sum())}, base right {int((~y).sum())} | AUC for "{vs} right": '
              f'shortlist V10 diff {auc(d.short_diff, y):.3f}, bucket pct of pick {auc(d.pct_pick, y):.3f}, '
              f'pct diff (pick - base) {auc(d.pct_diff, y):.3f}, bucket margin of pick {auc(d.mb_pick, y):.3f}')
    print(Dc.round(3).to_string(index=False))
    print('\ncross-formula pairs on ranks 2-25 (truth finalist vs wrong finalist of another formula): accuracy')
    if len(Pr):
        print(f'  n pairs {len(Pr)} from {Pr.molecule_id.nunique()} molecules; base order {Pr.base.mean():.3f}, raw V10 '
              f'{Pr.v10.mean():.3f}, bucket percentile {Pr.pct.mean():.3f}, within-group z {Pr.gz.mean():.3f}')
        print('  per molecule (majority-weighted equally):', Pr.groupby('molecule_id')[['base', 'v10', 'pct', 'gz']].mean().mean().round(3).to_dict())

    print('\n=== 3. Qingdao reachable misses')
    print(Q.round(3).to_string(index=False))
    print(Q.failure.value_counts().to_string())


if __name__ == '__main__':
    main()
