"""Does the direct-match gap predict library errors, and does the analog fix them?  + targeted AI2 replay.

usage: python amb_eval.py
Cutoffs: terciles of `gap` among strong (direct >= 0.80) v1 molecules with a known gap; fixed before looking at v2/v4.
v1 has no analog dump (pre-V66AG run), so v1 contributes cutoffs and library-error-vs-gap counts only.
Targeted rule (AI2-T): AI2's action (analog top pick inserted at rank 2 iff its InChIKey14 is not in the list) applied
only where direct >= 0.80 and gap <= the v1 lower-tercile cutoff (known gap). Compared on the same molecules with the
0.521 base and unconditional AI2 (frozen analog_insert.apply).
"""
import json

import numpy as np
import pandas as pd

from analog_insert import apply
from eval_ai2 import account
from eval_v4 import labels

D = '/home/user/data/amb'
PANELS = {
    'v2': dict(base='/home/user/data/v2_base_abl1.csv', lab='/home/user/data/pseudo_labels_v2.csv',
               cands='/home/user/kaggle_out/v2fix_log/analog_cands.json',
               audit='/home/user/kaggle_out/v2fix_log/analog_audit.csv'),
    'v4': dict(base='/home/user/data/v4_base_abl1.csv', lab='/home/user/data/pseudo_labels_v4.csv',
               cands='/home/user/kaggle_out/v4_log/analog_cands.json',
               audit='/home/user/kaggle_out/v4_log/analog_audit.csv'),
}


def tercile(g, lo, hi):
    if pd.isna(g):
        return 'gap unknown'
    return 'small' if g <= lo else ('large' if g > hi else 'middle')


def table(F, title):
    S = F[F.strong]
    print(f'  {title}: strong {len(S)} | known gap {int(S.gap.notna().sum())}')
    print(f'    {"gap group":12s} {"n":>4s} {"lib right":>9s} | {"disagree":>8s} {"lib right":>9s} {"analog right":>12s} '
          f'{"neither":>7s}')
    out = []
    for grp in ('small', 'middle', 'large', 'gap unknown'):
        g = S[S.grp == grp]
        d = g[g.disagree]
        row = (grp, len(g), int(g.lib_right.sum()), len(d), int(d.lib_right.sum()), int(d.analog_right.sum()),
               int((~d.lib_right & ~d.analog_right).sum()))
        out.append(row)
        print(f'    {row[0]:12s} {row[1]:4d} {row[2]:9d} | {row[3]:8d} {row[4]:9d} {row[5]:12d} {row[6]:7d}')
    return out


def main():
    F1 = pd.read_parquet(f'{D}/feat_v1.parquet')
    s1 = F1[F1.strong & F1.gap.notna()]
    lo, hi = np.quantile(s1.gap, [1 / 3, 2 / 3])
    print(f'v1 cutoffs (strong, known gap, n={len(s1)}): small gap <= {lo:.4f} < middle <= {hi:.4f} < large')
    res = {'cutoffs': [float(lo), float(hi)]}
    for tag in ('v1', 'v2', 'v4'):
        F = pd.read_parquet(f'{D}/feat_{tag}.parquet')
        F['grp'] = [tercile(g, lo, hi) for g in F.gap]
        S = F[F.strong]
        print(f'\n===== {tag}: n {len(F)}, strong {len(S)} (lib right {int(S.lib_right.sum())}), recomputed direct vs '
              f'saved check below | winners agree across query spectra (strong, >=2 spectra with hits): '
              f'{int((S.winners_agree == True).sum())}/{int(S.winners_agree.notna().sum())} | '  # noqa: E712
              f'dup-conflict {int(S.dup_conflict.fillna(False).sum())}')
        for grp in ('small', 'middle', 'large', 'gap unknown'):
            g = S[S.grp == grp]
            wa = g.winners_agree.dropna()
            print(f'    {grp:12s} n {len(g):3d} lib right {int(g.lib_right.sum()):3d} '
                  f'({g.lib_right.mean() if len(g) else float("nan"):.2f}) | winners agree {int(wa.sum())}/{len(wa)} | '
                  f'truth among hits {int(g.truth_hit_score.notna().sum())}')
        if tag == 'v1':
            continue
        P = PANELS[tag]
        A = json.load(open(P['cands']))
        F['direct_saved'] = F.molecule_id.map(lambda m: (A.get(m) or {}).get('direct', np.nan))
        both = F.direct_saved.notna()
        print(f'  recomputed direct == saved: {int((abs(F.direct - F.direct_saved) < 1e-4)[both].sum())}/{int(both.sum())}'
              f' | strong by saved {int((F.direct_saved >= 0.8).sum())} vs recomputed {int(F.strong.sum())}')
        res[tag] = {'all': table(F, 'all molecules'),
                    'nonsyn': table(F[~F.synthetic], 'outside alkylamine + MULTIPLEX')}
        # ---- targeted replay
        S0 = pd.read_csv(P['base'], dtype=str, keep_default_na=False)
        AU = pd.read_csv(P['audit'], dtype={'molecule_id': str})
        L = labels(P['lab'])
        tgt = set(F[F.strong & (F.grp == 'small')].molecule_id)
        S1, st1 = apply(S0, AU)
        S2, st2 = apply(S0, AU[AU.molecule_id.isin(tgt)])
        print(f'  AI2 {st1}\n  AI2-T (strong & small gap, {len(tgt)} eligible) {st2}')
        D1 = account(f'{tag} AI2 unconditional', S0, S1, L, A, n_boot=2000)
        D2 = account(f'{tag} AI2-T targeted', S0, S2, L, A, n_boot=2000)
        on = D1.molecule_id.isin(tgt)
        print(f'  on the {int(on.sum())} targeted molecules: AI2 dMRR contribution {D1[on].d.sum() / len(D1):+.4f}, '
              f'AI2-T {D2[on].d.sum() / len(D2):+.4f}; AI2 outside them {D1[~on].d.sum() / len(D1):+.4f}')
        syn = D2.molecule_id.isin(set(F[F.synthetic].molecule_id))
        print(f'  AI2-T outside synthetic families: dMRR {D2[~syn].d.sum() / len(D2):+.4f} '
              f'(entries {int((D2[~syn].r0.isna() & D2[~syn].r1.notna()).sum())})')
        D2.merge(F, on='molecule_id').to_csv(f'{D}/replay_{tag}.csv', index=False)
    json.dump(res, open(f'{D}/table.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
