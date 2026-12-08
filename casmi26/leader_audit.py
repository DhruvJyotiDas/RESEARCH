"""Where was the correct first guess lost?  Leader trace through every saved top-25 stage (labels: evaluation only).

Stage chain per panel run (actual saved lists, pipeline order; a missing file is skipped and reported):
  prefusion25 (e004_candidate_inputs.json) -> trace_stages.CHAIN snapshots (0.465 frozen chain, V66AG late stages,
  V66AG final) -> base0521 (final + formula_consensus, the actual 0.521 base list) -> emu0526 (EMULATED 0.526 order;
  rank 1 locked, so it never changes the leader; it only decides where a non-leading truth sits).
Leader = first entry; correct = competition key + heavy-atom gate (dupaudit.official_rank).

Part A  NP cases whose truth finishes at ranks 2-5 (emu0526): leader trajectory, last stage where the truth led, the stage
        that replaced it and the replacing candidate; 'never led' when no saved stage had it first.
Part B  every leader-changing transition on all 948 molecules: correct lost / gained / neither; replay restoring the
        earlier leader (promote the pre-transition leader to rank 1 of the final emu0526 list, dedup by key, cut 25)
        on every triggered molecule; exact per-molecule ΔRR.  v1 is a DEGRADED run.

    python leader_audit.py
"""
import json
import os

import numpy as np
import pandas as pd

import dupaudit as da
from edit_short2 import PANELS
from fb_eval import fork_order
from trace_stages import CHAIN

D = '/home/user/data'
K = '/home/user/kaggle_out'
RUNS = {'v1': f'{K}/v1fix2_log', 'v2': f'{K}/v2fix_log', 'v4': f'{K}/v4_log'}


def read_sub(p):
    S = pd.read_csv(p, dtype=str, keep_default_na=False)
    return {m: [s for s in v.split(';') if s][:25] for m, v in zip(S.molecule_id, S.smiles)}


def stages(tag, P, NSg):
    run = RUNS[tag]; out = []
    p = os.path.join(run, 'e004_candidate_inputs.json')
    if os.path.exists(p):
        out.append(('prefusion25', {m: v[:25] for m, v in json.load(open(p))['prefusion'].items()}))
    for name, f in CHAIN:
        fp = os.path.join(run, f)
        if os.path.exists(fp):
            out.append((name, read_sub(fp)))
    out.append(('base0521', {m: P.lists[m][:25] for m in P.truth}))
    emu = {}
    for m in P.truth:
        sc = NSg.get(m)
        emu[m] = fork_order(P.lists[m][:25], sc[['smiles', 'v10', 'v9', 'cp', 'v11']] if sc is not None else None,
                            sc.pol.iloc[0] if sc is not None else 'pos')
    out.append(('emu0526', emu))
    return out


RESP = {'frozen_cell48_in': 'frozen fusion (E1/E2/PubChem/ICE/GL/N1 -> cell 48 input)', 'frozen_reference': 'cell 48 reference',
        'frozen_e004': 'e004', 'frozen_e006': 'e006', 'frozen_final_0465': 'frozen tail (-> 0.465 output)',
        'neural_V2': 'neural V2 rerank', 'pre_mass_lead': 'post-V2 steps before mass_lead', 'base0521': 'formula_consensus',
        'emu0526': '0.526 V10/V9/CP/V11 fusion (EMULATED, rank 1 locked)'}


def responsible(n0, n1):
    """Stage that turns snapshot n0 into n1: a pre_X snapshot is the input of X."""
    if n0.startswith('pre_'):
        return n0[4:]
    return RESP.get(n1, n1)


def main():
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 70)
    opp = pd.read_csv(f'{D}/fb/opportunity.csv')
    opp = opp[opp.ref == 'emu0526'].set_index(['panel', 'molecule_id'])
    A, B = [], []
    for tag, b, l, g in PANELS:
        P = da.Panel(tag, b, l, g)
        NS = pd.read_parquet(f'{D}/newscore/scores_{tag}.parquet')
        NSg = {m: x for m, x in NS.groupby('molecule_id')}
        S = stages(tag, P, NSg)
        print(tag, 'stages:', [n for n, _ in S], flush=True)
        da.warm({lst[0] for _, d in S for lst in d.values() if lst})
        final = S[-1][1]
        for m, (keys, hacs) in P.truth.items():
            o = opp.loc[(tag, m)]
            traj = []                                     # (stage, leader smiles, key, correct)
            for name, d in S:
                lst = d.get(m)
                if not lst:
                    continue
                s0 = lst[0]
                traj.append((name, s0, da.okey(s0), da.official_rank([s0], keys, hacs) == 1))
            r_final = da.official_rank(final[m], keys, hacs)
            # ---- Part B: transitions
            for (n0, s0, k0, c0), (n1, s1, k1, c1) in zip(traj, traj[1:]):
                if k0 == k1:
                    continue
                new = [s0] + [s for s in final[m] if da.okey(s) != k0]
                r_new = da.official_rank(new[:25], keys, hacs)
                B.append(dict(panel=tag, molecule_id=m, srcg=o.srcg, np_=bool(o.np_), stage=responsible(n0, n1), into=n1, prev=n0,
                              kind='lost' if c0 and not c1 else 'gained' if c1 and not c0 else 'neither',
                              r_final=r_final, r_restore=r_new, d_rr=da.rr(r_new) - da.rr(r_final)))
            # ---- Part A: NP truths finishing at ranks 2-5
            if bool(o.np_) and o['cat'] == 'r2_5':
                led = [i for i, t in enumerate(traj) if t[3]]
                if not led:
                    A.append(dict(panel=tag, molecule_id=m, srcg=o.srcg, src=o.src, r_final=r_final, never_led=True,
                                  last_led='', replaced_at='', replacer='', n_stages=len(traj),
                                  first_leader_stage=traj[0][0] if traj else ''))
                    continue
                i = led[-1]
                j = next((x for x in range(i + 1, len(traj)) if traj[x][2] != traj[i][2]), None)
                A.append(dict(panel=tag, molecule_id=m, srcg=o.srcg, src=o.src, r_final=r_final, never_led=False,
                              last_led=traj[i][0], replaced_at=responsible(traj[j - 1][0], traj[j][0]) if j is not None else '(none?)',
                              replacer=traj[j][1] if j is not None else '', n_stages=len(traj),
                              led_stages=sum(t[3] for t in traj)))
    A, B = pd.DataFrame(A), pd.DataFrame(B)
    A.to_csv(f'{D}/fb/leader_np25.csv', index=False); B.to_csv(f'{D}/fb/leader_transitions.csv', index=False)

    print(f'\n=== A. NP truths finishing at ranks 2-5 (emu0526): n={len(A)}')
    print('never led:', int(A.never_led.sum()), '| led at some stage:', int((~A.never_led).sum()))
    print(A.groupby(['never_led', 'srcg']).size().to_string())
    print('\nreplacing stage (truth led before it):'); print(A[~A.never_led].groupby(['replaced_at', 'srcg']).size().to_string())
    print(A.drop(columns=['src']).to_string(index=False))

    print('\n=== B. leader-changing transitions, all molecules (restore = promote pre-transition leader in final list)')
    def summ(x):
        return pd.Series(dict(changes=len(x), lost=int((x.kind == 'lost').sum()), gained=int((x.kind == 'gained').sum()),
                              neither=int((x.kind == 'neither').sum()), restore_sum_drr=x.d_rr.sum(),
                              restore_up=int((x.d_rr > 0).sum()), restore_down=int((x.d_rr < 0).sum())))
    print(B.groupby('stage', sort=False).apply(summ, include_groups=False).to_string())
    for title, sub in (('NP only', B[B.np_]), ('NP, Eawag', B[B.np_ & (B.srcg == 'Eawag')]),
                       ('NP, non-Eawag', B[B.np_ & (B.srcg != 'Eawag')]), ('non-Eawag all', B[B.srcg != 'Eawag'])):
        print(f'\n-- {title}')
        print(sub.groupby('stage', sort=False).apply(summ, include_groups=False).to_string())
    imp = set(A.replaced_at) - {'', '(none?)'}
    print('\n=== per-molecule restore rows for stages implicated in A (NP only)')
    print(B[B.stage.isin(imp) & B.np_].sort_values(['stage', 'd_rr']).to_string(index=False))


if __name__ == '__main__':
    main()
