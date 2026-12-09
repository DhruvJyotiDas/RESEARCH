"""Post-mortem of submission 59540801 on the VISIBLE commit run (smoke run: only 12 molecules V10-scored).
Labels: visible test = training examples (data/smoke_run/labels.csv).  Official metric key + heavy-atom gate (dupaudit).

Part 1  the 7 real promotions: truth rank before/after XR, old leader correct, library_max, STRAT restored, exact ΔRR.
Part 2  emulation fidelity on the same 12 molecules: emulated order = fb_eval.fork_order(real fusion input
        submission_pre_e160.csv, CPU newscore V10/V9/CP/V11), frozen rule (tf_score.decide + xr gate) on its top 5, vs the
        notebook's real final list and real XR decision.
    python xr_vis_audit.py [score]     ('score' runs the CPU scorers once; cached afterwards)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dupaudit as da

O = '/home/user/RESEARCH/casmi26/kernels/out_0526_v2'
D = '/home/user/data'
BASE = f'{D}/xr_vis/base_pre_e160_12.csv'
SC = f'{D}/newscore/scores_vis.parquet'


def rd(f):
    return pd.read_csv(f'{O}/{f}', dtype=str, keep_default_na=False).set_index('molecule_id').smiles.map(da.split)


def main():
    X = pd.read_csv(f'{O}/xr_decisions.csv'); X = X[X.scored].set_index('molecule_id')
    ids = list(X.index)
    lab = pd.read_csv(f'{D}/smoke_run/labels.csv').set_index('molecule_id').smiles
    truth = {}
    for m in ids:
        k, h = da._official(lab[m]), da._hac(lab[m]); truth[m] = ({k}, {h})
    pre, fin, e160, snap, pstrat = (rd(f) for f in ('submission_pre_xr.csv', 'submission.csv', 'submission_pre_e160.csv',
                                                    'submission_pre_overlay.csv', 'submission_pre_strat.csv'))
    ev = pd.read_parquet(f'{O}/frozen_candidate_evidence.parquet', columns=['molecule_id', 'library_max'])
    lm = ev.groupby('molecule_id').library_max.max()
    rk = lambda lst, m: da.official_rank(lst, *truth[m])
    # ---------- Part 1
    rows = []
    for m in ids:
        a, b = pre[m], fin[m]
        r0, r1 = rk(a, m), rk(b, m)
        rows.append(dict(molecule_id=m, promoted=bool(X.loc[m, 'promote']), cls=X.loc[m, 'cls'], sel_rank=int(X.loc[m, 'sel_rank']),
                         truth_old=r0, truth_new=r1, leader_correct=r0 == 1, pick_correct=rk([X.loc[m, 'sel_smiles']], m) == 1,
                         library_max=float(lm.get(m, np.nan)),
                         strat_restored=snap[m] != pstrat[m] and a == snap[m],   # STRAT changed this list to the snapshot
                         strat_noop=pstrat[m] == a, d_rr=da.rr(r1) - da.rr(r0)))
    P = pd.DataFrame(rows)
    pd.set_option('display.width', 250)
    print('=== Part 1: real XR decisions on the 12 scored visible molecules (SMOKE RUN)')
    print(P.to_string(index=False))
    Q = P[P.promoted]
    print(f'promotions {len(Q)}: correct leaders displaced {int(Q.leader_correct.sum())}, correct picks {int(Q.pick_correct.sum())}, '
          f'sum ΔRR {Q.d_rr.sum():+.4f}, ΔMRR over 12 {P.d_rr.sum() / 12:+.4f}, over 400 {P.d_rr.sum() / 400:+.5f}; '
          f'library_max>=0.825 {int((Q.library_max >= 0.825).sum())}/{len(Q)}; STRAT restored {int(Q.strat_restored.sum())}')
    # ---------- Part 2
    if not os.path.exists(SC):
        print('scores_vis.parquet missing: run with "score"'); return
    from fb_eval import fork_order
    from tf_eval import kind
    from tf_score import decide
    S = pd.read_parquet(SC); Sg = {m: g for m, g in S.groupby('molecule_id')}
    out = []
    for m in ids:
        base = e160[m]; sc = Sg[m]
        emu = fork_order(base[:25], sc[['smiles', 'v10', 'v9', 'cp', 'v11']], sc.pol.iloc[0]) + base[25:]
        top = emu[:5]
        v10 = dict(zip(sc.smiles, sc.v10))
        v = np.array([np.nan if v10.get(c) is None or not np.isfinite(v10.get(c)) else v10[c] for c in top], float)
        g = dict(cands=top, keys=[da.okey(c) for c in top], v10p=v, covp=np.full(len(top), np.nan), v10s=v[:, None])
        d = [x for x in decide(g) if x['method'] == 'v10'][0]
        sel = d['sel']; k = None
        if sel is not None:
            try:
                k = kind(top[0], top[sel])
            except Exception:
                k = None
        prom = bool(d['promote']) and k in ('skeletal', 'different formula')
        new = [emu[sel]] + emu[:sel] + emu[sel + 1:] if prom else emu
        real = pre[m]
        rw = X.loc[m, 'sel_smiles'] if X.loc[m, 'promote'] else real[0]          # rank 1 after the real rule
        ew = new[0]
        out.append(dict(molecule_id=m, leader_differs=emu[0] != real[0], ch_set_differs=set(emu[1:5]) != set(real[1:5]),
                        ch_order_differs=emu[1:5] != real[1:5], n_ch_shared=len(set(emu[1:5]) & set(real[1:5])),
                        emu_promote=prom, real_promote=bool(X.loc[m, 'promote']), emu_cls=k,
                        emu_pick=None if sel is None else top[sel] == X.loc[m, 'sel_smiles'],
                        winner_differs=ew != rw,
                        emu_truth_old=rk(emu, m), emu_truth_new=rk(new, m), emu_d_rr=da.rr(rk(new, m)) - da.rr(rk(emu, m)),
                        real_truth=rk(real, m),
                        v10_lead_nb=X.loc[m, 'lead_v10'], v10_lead_cpu=v10.get(real[0])))
    E = pd.DataFrame(out)
    print('\n=== Part 2: emulation fidelity, same 12 molecules (SMOKE-RUN DIAGNOSTIC)')
    print(E.to_string(index=False))
    s = dict(n=len(E), leader_differs=int(E.leader_differs.sum()), challenger_set_differs=int(E.ch_set_differs.sum()),
             challenger_order_differs=int(E.ch_order_differs.sum()), mean_shared_challengers=round(E.n_ch_shared.mean(), 2),
             emu_promotions=int(E.emu_promote.sum()), real_promotions=int(E.real_promote.sum()),
             promote_decision_differs=int((E.emu_promote != E.real_promote).sum()),
             winner_differs=int(E.winner_differs.sum()), emu_sum_d_rr=round(E.emu_d_rr.sum(), 4),
             v10_leader_max_abs_diff_nb_vs_cpu=float(np.nanmax(np.abs(E.v10_lead_nb.astype(float) - E.v10_lead_cpu.astype(float)))))
    print(json.dumps(s))
    os.makedirs(f'{D}/xr_vis', exist_ok=True)
    P.to_csv(f'{D}/xr_vis/part1_promotions.csv', index=False); E.to_csv(f'{D}/xr_vis/part2_fidelity.csv', index=False)
    json.dump(s, open(f'{D}/xr_vis/part2_summary.json', 'w'))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'score':
        import newscore as ns
        X = pd.read_csv(f'{O}/xr_decisions.csv'); ids = set(X[X.scored].molecule_id)
        B = pd.read_csv(f'{O}/submission_pre_e160.csv', dtype=str, keep_default_na=False)
        os.makedirs(os.path.dirname(BASE), exist_ok=True)
        B[B.molecule_id.isin(ids)].to_csv(BASE, index=False)
        ns.PANELS['vis'] = (BASE, f'{D}/comp/test.parquet')
        ns.score('vis')
    main()
