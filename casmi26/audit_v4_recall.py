"""v4 recall audit (diagnosis only; v4 labels are now a development set, not a holdout).

1. Top-25 transitions between the frozen 0.465 list and the 0.521 base (same competition key as eval_v4.py).
2. For every answer gained / lost: every snapshot where it crossed the top-25 boundary, and its final rank.
3. For each final miss: best rank in every saved candidate export, whether that export was truncated for the molecule,
   and the last snapshot where the answer was visible.
4. Per-source decision table.
usage: python audit_v4_recall.py <run_dir> <base.csv> <labels.csv> <out_dir> [<parquet_dir>]
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import compare_channels as cc
from eval_v4 import CHAIN, labels, ranks

N_TOP = 25


def first_rank(keys, t, t2=None):
    """1-based rank of the first distinct key equal to the truth (or its inchikey14), else None."""
    seen = []
    for k in keys:
        if k and k not in seen:
            seen.append(k)
            if k == t or (t2 is not None and k == t2):
                return len(seen)
    return None


def smiles_keys(smis):
    return [cc.key(s) if isinstance(s, str) and s else None for s in smis]


def load_sources(run, pq):
    """{source: (cap or None, {mid: (ordered keys, truncated_bool)})}; ordered keys use the source's own order."""
    J = lambda f: json.load(open(os.path.join(run, f)))
    src = {}
    e = J('e004_candidate_inputs.json')
    for name, cap in (('prefusion', 25), ('base_tail', 60), ('fusion_overflow', 15)):
        src['frozen.' + name] = (cap, {m: (smiles_keys(v), len(v) >= cap) for m, v in e[name].items()})
    src['frozen.engine2'] = (40, {m: (v['keys'], len(v['keys']) >= 40) for m, v in e['engine2'].items()})
    src['frozen.pubchem'] = (25, {m: (smiles_keys(v['pc']), len(v['pc']) >= 25) for m, v in e['pubchem'].items()})
    pc = J('pc_lists.json')
    src['v66.pubchem'] = (25, {m: (smiles_keys(v['pc']), len(v['pc']) >= 25) for m, v in pc.items()})
    eng = J('eng_lists.json')
    src['v66.engine'] = (40, {m: (v['keys'], len(v['keys']) >= 40) for m, v in eng.items()})
    # forward-model pool (the frozen Engine-1 candidates scored by ICEBERG/GLACIER): ranked by the model score
    for model, f_in, f_out in (('ice', 'ice_work/ice_in.json', 'ice_work/ice_out.json'),
                               ('gl', 'gl_work/gl_in.json', 'gl_work/gl_out.json')):
        out = J(f_out)
        d = {}
        for x in J(f_in):
            sc = out.get(x['mid'], {}) if isinstance(out, dict) else {}
            order = sorted(x['cands'], key=lambda s: -(sc.get(s) if sc.get(s) is not None else -1e9)) if sc else x['cands']
            d[x['mid']] = (smiles_keys(order), False)
        src[f'fwd.{model}_pool'] = (None, d)
    an = J('analog_cands.json')
    src['v66.analog'] = (200, {m: ([k for k, _ in sorted(v['cands'].items(), key=lambda kv: -kv[1])],
                                   len(v['cands']) >= 200) for m, v in an.items()})
    p5 = J('p5tail_e1.json')['molecules_data']
    src['v66.p5tail_gen'] = (150, {m: ([g[0] for g in v.get('gen', [])], len(v.get('gen', [])) >= 150)
                                   for m, v in p5.items()})
    vt = J('vt_lists.json')
    src['v66.vt_window'] = (50, {m: (v['keys'], v.get('n_window', 0) > len(v['keys'])) for m, v in vt.items()})
    n1 = J('n1_work/n1_in.json')
    src['frozen.n1_pool'] = (None, {x['mid']: (smiles_keys(x['cands']), False) for x in n1})
    if pq:
        for f, name in (('outsider_evidence.parquet', 'tail_rescue.outsiders'),):
            p = os.path.join(pq, f)
            if os.path.exists(p):
                d = pd.read_parquet(p)
                scol = next((c for c in ('neural_score', 'score', 'rank') if c in d), None)
                kcol = 'metric_key' if 'metric_key' in d else None
                g = {}
                for m, grp in d.groupby('molecule_id'):
                    if scol == 'rank':
                        grp = grp.sort_values('rank')
                    elif scol:
                        grp = grp.sort_values(scol, ascending=False)
                    ks = list(grp[kcol]) if kcol else smiles_keys(grp.smiles)
                    g[m] = (ks, False)
                src[name] = (None, g)
    return src


def main(run, base, lab, out, pq=None):
    os.makedirs(out, exist_ok=True)
    L = labels(lab).set_index('molecule_id')
    T = L.key.to_dict()
    ik = L.ik14.to_dict()
    ids = list(L.index)
    npc = L.np_group != 'unclassified (no NP class assigned)'
    chain = CHAIN + ['FINAL']
    paths = {c: os.path.join(run, c + '.csv') for c in CHAIN}
    paths['FINAL'] = os.path.join(run, 'submission.csv')
    chain = [c for c in chain if os.path.exists(paths[c])] + ['BASE']
    paths['BASE'] = base
    R = pd.DataFrame({c: pd.Series(ranks(paths[c], T)) for c in chain}).reindex(ids)
    a, b = R['submission_baseline0465'], R['BASE']
    inA, inB = a.notna(), b.notna()
    tr = {'both': int((inA & inB).sum()), 'only_0465': int((inA & ~inB).sum()),
          'only_0521': int((~inA & inB).sum()), 'neither': int((~inA & ~inB).sum())}
    print('TRANSITIONS (truth in top-25):', tr, '| gained - lost =', tr['only_0521'] - tr['only_0465'],
          '| r@25 0465', int(inA.sum()), 'base', int(inB.sum()))
    assert tr['only_0521'] - tr['only_0465'] == int(inB.sum()) - int(inA.sum())

    # 2. crossing trace from the 0.465 snapshot onward
    seq = chain[chain.index('submission_baseline0465'):]
    rows = []
    for m in ids:
        if inA[m] == inB[m]:
            continue
        cross = []
        for p, q in zip(seq, seq[1:]):
            rp, rq = R.at[m, p], R.at[m, q]
            if pd.isna(rp) != pd.isna(rq):
                cross.append(f"{'IN' if pd.isna(rp) else 'OUT'}@{q.replace('submission_', '')}"
                             f"({'' if pd.isna(rq) else int(rq)})")
        traj = [('-' if pd.isna(R.at[m, c]) else str(int(R.at[m, c]))) for c in seq]
        rows.append(dict(molecule_id=m, kind='GAINED' if inB[m] else 'LOST', rank_0465=a[m], final_rank=b[m],
                         crossings=' '.join(cross), trajectory=' '.join(traj), np_class=bool(npc[m]),
                         family=L.at[m, 'family']))
    G = pd.DataFrame(rows).sort_values(['kind', 'final_rank'])
    G.to_csv(os.path.join(out, 'gained_lost.csv'), index=False)
    print('\nGAINED / LOST trace (snapshots from 0.465 to BASE):', ' > '.join(s.replace('submission_', '') for s in seq))
    with pd.option_context('display.width', 250, 'display.max_colwidth', 120):
        print(G[['molecule_id', 'kind', 'rank_0465', 'final_rank', 'crossings', 'np_class', 'family']].to_string(index=False))

    # 3. final misses x sources
    miss = [m for m in ids if not inB[m]]
    src = load_sources(run, pq)
    vis_any = R.notna()
    M = []
    for m in miss:
        row = dict(molecule_id=m, np_class=bool(npc[m]), np_group=L.at[m, 'np_group'], family=L.at[m, 'family'],
                   sim_covered=bool(L.at[m, 'sim_covered']))
        vis = [c for c in chain if vis_any.at[m, c]]
        row['best_snapshot_rank'] = R.loc[m].min()
        row['last_visible_snapshot'] = vis[-1] if vis else ''
        for s, (cap, d) in src.items():
            if m not in d:
                row[s] = 'n/a'
                continue
            ks, trunc = d[m]
            r = first_rank(ks, T[m], ik[m])
            row[s] = (f'{r}' if r else ('absent(trunc)' if trunc else 'absent')) + f'/{len(ks)}'
            row[s + '#r'] = r
        M.append(row)
    M = pd.DataFrame(M)
    scols = list(src)
    M['n_sources_with_truth'] = M[[s + '#r' for s in scols if s + '#r' in M]].notna().sum(1)
    M['best_source_rank'] = M[[s + '#r' for s in scols if s + '#r' in M]].min(1)
    M.to_csv(os.path.join(out, 'misses_by_source.csv'), index=False)
    print(f'\nFINAL MISSES: {len(M)} (NP-classified {int(M.np_class.sum())}, unclassified {int((~M.np_class).sum())})')
    print('ever visible in some snapshot top-25:', int(M.best_snapshot_rank.notna().sum()),
          '| present in >=1 inspected export:', int((M.n_sources_with_truth > 0).sum()),
          '| absent from all inspected exports:', int((M.n_sources_with_truth == 0).sum()))
    for lab_, sub in (('NP-classified', M[M.np_class]), ('unclassified', M[~M.np_class])):
        print(f'  {lab_:14s} n={len(sub):3d} in-some-export={int((sub.n_sources_with_truth > 0).sum())} '
              f'ever-in-snapshot={int(sub.best_snapshot_rank.notna().sum())}')
    with pd.option_context('display.width', 300, 'display.max_columns', 40, 'display.max_colwidth', 30):
        show = ['molecule_id', 'np_class', 'best_snapshot_rank', 'last_visible_snapshot'] + scols
        print(M[show].to_string(index=False))

    # 4. per-source decision table
    final_keys = {}
    S = pd.read_csv(base, dtype=str, keep_default_na=False)
    for m, v in zip(S.molecule_id, S.smiles):
        seen = []
        for s_ in v.split(';'):
            k = cc.key(s_)
            if k and k not in seen:
                seen.append(k)
        final_keys[m] = set(seen[:N_TOP])
    gained_final = G[G.kind == 'GAINED'].final_rank.dropna()
    r_ins = float(np.median(gained_final)) if len(gained_final) else 10.0
    n = len(ids)
    D = []
    for s, (cap, d) in src.items():
        r = M[s + '#r'] if s + '#r' in M else pd.Series(np.nan, index=M.index)
        hit = M[r.notna()]
        rr_ = r.dropna()
        others = M[(M.n_sources_with_truth == 1) & r.notna()]
        depth = int(rr_.max()) if len(rr_) else 0
        extra = 0
        for m, (ks, _) in d.items():
            dk = []
            for k in ks:
                if k and k not in dk:
                    dk.append(k)
            extra += len([k for k in dk[:depth] if k not in final_keys.get(m, set())])
        D.append(dict(source=s, cap=cap, molecules=len(d),
                      truncated_mols=sum(t for _, t in d.values()),
                      misses_recoverable=len(hit), unique_to_source=len(others),
                      np_class=int(hit.np_class.sum()), unclassified=int((~hit.np_class).sum()),
                      source_ranks=','.join(str(int(x)) for x in sorted(rr_)),
                      depth_needed=depth, extra_cands_to_score=extra,
                      dMRR_at_rank1=len(hit) / n, dMRR_at_median_rescue_rank=len(hit) / r_ins / n,
                      dMRR_at_rank25=len(hit) / 25 / n))
    D = pd.DataFrame(D).sort_values('misses_recoverable', ascending=False)
    D.to_csv(os.path.join(out, 'source_decision.csv'), index=False)
    print(f'\nSOURCE DECISION TABLE (insertion rank = median final rank of existing successful rescues = {r_ins:g})')
    with pd.option_context('display.width', 300, 'display.max_columns', 30, 'display.max_colwidth', 60):
        print(D.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    union = M[M.n_sources_with_truth > 0]
    print(f'\nUNION of all exports: {len(union)} misses recoverable; dMRR ceiling at rank 1 {len(union) / n:.4f}, '
          f'at rank {r_ins:g} {len(union) / r_ins / n:.4f}')


if __name__ == '__main__':
    main(*sys.argv[1:])
