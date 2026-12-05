"""v4 holdout evaluation (criteria: PREREG_V4.md).

usage:
  python eval_v4.py stages <run_dir>                         run status per stage from the kernel log (+ real clock)
  python eval_v4.py chain  <run_dir> <base.csv> <labels.csv> stage chain: paired dMRR / flips / family split
  python eval_v4.py rule   <base.csv> <dpk_dir> <labels.csv> <out.csv>   apply the frozen rule once and evaluate it
"""
import glob
import json
import math
import os
import re
import sys

import numpy as np
import pandas as pd

import compare_channels as cc

B_RES, SEED = 10000, 0
CHAIN = ['baseline_submission', 'submission_reference', 'submission_e004_control', 'submission_e006_control',
         'submission_baseline0465', 'submission_control_V2', 'submission_before_mass_lead', 'submission_pre_n1c',
         'submission_pre_n1c_dl1', 'submission_pre_dualsync', 'submission_pre_apex_extlib', 'submission_pre_p5tail',
         'submission_pre_fr325', 'submission_pre_aprior', 'submission_pre_uniq', 'submission_pre_npx',
         'submission_pre_npf', 'submission_pre_e180x', 'submission_pre_support', 'submission_before_vt',
         'submission_before_agree', 'submission']


def labels(path):
    L = pd.read_csv(path)
    if 'key' not in L or L.key.isna().any():
        L['key'] = [cc.key(s) for s in L.smiles]
    return L


def ranks(path, T):
    S = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert len(S) == len(T) and S.molecule_id.is_unique and set(S.molecule_id) == set(T), f'id mismatch in {path}'
    out = {}
    for m, v in zip(S.molecule_id, S.smiles):
        seen = []
        for s in v.split(';'):
            k = cc.key(s)
            if k and k not in seen:
                seen.append(k)
                if len(seen) >= 25:
                    break
        out[m] = seen.index(T[m]) + 1 if T[m] in seen else None
    return out


rr = lambda r: 0.0 if r is None or (isinstance(r, float) and math.isnan(r)) else 1.0 / r


def paired(r0, r1, ids):
    d = np.array([rr(r1[m]) - rr(r0[m]) for m in ids])
    rng = np.random.default_rng(SEED)
    bs = d[rng.integers(0, len(d), size=(B_RES, len(d)))].mean(1)
    wc = sum(r1[m] == 1 and r0[m] != 1 for m in ids); cw = sum(r0[m] == 1 and r1[m] != 1 for m in ids)
    return dict(dMRR=d.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), WC=wc, CW=cw,
                improved=int((d > 0).sum()), worsened=int((d < 0).sum()))


def sign_p(wc, cw):
    n = wc + cw
    return 1.0 if n == 0 else sum(math.comb(n, k) for k in range(wc, n + 1)) / 2 ** n


def summary(r, ids):
    v = [r[m] for m in ids]
    return dict(MRR=np.mean([rr(x) for x in v]), top1=sum(x == 1 for x in v), r5=sum(bool(x and x <= 5) for x in v),
                r25=sum(x is not None for x in v), n=len(v))


def stages(run):
    log = glob.glob(os.path.join(run, '*.log'))
    log = [p for p in log if 'casmi26-v66-pseudo' in p][0]
    L = json.loads(open(log).read())
    pat = re.compile(r'^\s*(\[[a-z0-9_\-]+\]|P5TAIL|PARALLAX REPORT|VALIDATION|V4 FULL-BUDGET|SUBMISSION READY|merge stats|'
                     r'CLAW STAGE|ICE input|GL input|\[Tail|EXPERIMENT|VT OVERLAY|RANK2_OVERLAY|Traceback|.*Error)')
    last = 0
    for x in L:
        last = max(last, x['time'])
        for ln in x['data'].splitlines():
            if pat.match(ln) and not re.match(r'^\s*\[(vt|analog)\]\s+(virtual tier|logits|library|scorers|prior|np prior|extra|parent)', ln):
                print(f"{x['time'] / 3600:6.2f}h  {ln.strip()[:230]}")
    print(f'last log line at {last / 3600:.2f} h real session time')
    for k in ('ice_work/ice_out.json.meta.json', 'gl_work/gl_out.json.meta.json', 'n1_work/n1_out.json.meta.json'):
        p = os.path.join(run, k)
        if os.path.exists(p):
            print(k, {a: b for a, b in json.load(open(p)).items() if not isinstance(b, (list, dict))})


def family_split(L, r0, r1, col):
    rows = []
    for f, g in L.groupby(col):
        ids = list(g.molecule_id)
        p = paired(r0, r1, ids)
        rows.append(dict(family=f, n=len(ids), dMRR=round(p['dMRR'], 4), sum_dRR=round(p['dMRR'] * len(ids), 3),
                         WC=p['WC'], CW=p['CW']))
    return pd.DataFrame(rows).sort_values('sum_dRR')


def chain(run, base, lab):
    L = labels(lab); T = dict(zip(L.molecule_id, L.key)); ids = list(L.molecule_id)
    snaps = [(c, os.path.join(run, c + '.csv')) for c in CHAIN if os.path.exists(os.path.join(run, c + '.csv'))]
    missing = [c for c in CHAIN if not os.path.exists(os.path.join(run, c + '.csv'))]
    snaps.append(('base = final + formula_consensus', base))
    R = {n: ranks(p, T) for n, p in snaps}
    print('snapshots missing from the run:', missing)
    print(f"{'list':34s} {'MRR':>7s} {'top1':>5s} {'r@5':>4s} {'r@25':>5s}")
    for n, _ in snaps:
        s = summary(R[n], ids); print(f"{n:34s} {s['MRR']:7.4f} {s['top1']:5d} {s['r5']:4d} {s['r25']:5d}")
    print('\nconsecutive transitions (paired over all molecules; CI = bootstrap 95%):')
    names = [n for n, _ in snaps]
    trans = []
    for a, b in zip(names, names[1:]):
        p = paired(R[a], R[b], ids)
        stage = a.replace('submission_pre_', '').replace('submission_', '') if 'pre_' in a else f'{a} -> {b}'
        trans.append((stage, a, b, p))
        print(f"{stage[:60]:60s} dMRR {p['dMRR']:+.4f} [{p['lo']:+.4f},{p['hi']:+.4f}] W->C {p['WC']:2d} C->W {p['CW']:2d} "
              f"up {p['improved']:3d} down {p['worsened']:3d}")
    a0, a1 = 'submission_baseline0465', 'base = final + formula_consensus'
    if a0 in R:
        for tgt in ('submission', a1):
            p = paired(R[a0], R[tgt], ids)
            print(f"\nGAP 0.465 -> {tgt}: dMRR {p['dMRR']:+.4f} [{p['lo']:+.4f},{p['hi']:+.4f}] W->C {p['WC']} C->W {p['CW']} "
                  f"sign-test p(one-sided, gains) {sign_p(p['WC'], p['CW']):.3f}")
        if 'sim_covered' in L:
            cid = list(L[L.sim_covered].molecule_id); p = paired(R[a0], R[a1], cid)
            print(f"SECONDARY gap on simulator-scorable n={len(cid)}: dMRR {p['dMRR']:+.4f} [{p['lo']:+.4f},{p['hi']:+.4f}] W->C {p['WC']} C->W {p['CW']}")
        for col in ('family', 'np_group'):
            print(f'\nGAP 0.465 -> base by {col}:'); print(family_split(L, R[a0], R[a1], col).to_string(index=False))
    # late-stage family concentration
    print('\nlate stages (frozen 0.465 -> base) by family, per transition with nonzero effect:')
    start = names.index(a0) if a0 in names else 0
    for stage, a, b, p in trans[start:]:
        if p['WC'] + p['CW'] == 0 and abs(p['dMRR']) < 1e-9:
            continue
        F = family_split(L, R[a], R[b], 'family'); F = F[(F.sum_dRR != 0) | (F.WC + F.CW > 0)]
        net = p['WC'] - p['CW']; top = F.loc[F.sum_dRR.abs().idxmax()] if len(F) else None
        print(f"-- {stage[:50]} (net rank-1 {net:+d}, dMRR {p['dMRR']:+.4f})"); print(F.to_string(index=False))
    pd.DataFrame({n: [R[n][m] for m in ids] for n in names}, index=ids).to_csv(os.path.join(os.path.dirname(base), 'v4_chain_ranks.csv'))


def rule(base, dpk, lab, out):
    import distinctive_peaks as dp
    L = labels(lab); T = dict(zip(L.molecule_id, L.key)); ids = list(L.molecule_id)
    Pp = pd.read_parquet(os.path.join(dpk, 'pair_scores.parquet'))
    pr = dp.PARAMS
    assert pr == dict(MODEL='both', EMIN=0.05, DELTA=0.10), pr
    swap = {r['molecule_id']: (r['A'], r['B']) for _, r in Pp.iterrows() if dp.decide(r, pr['MODEL'], pr['EMIN'], pr['DELTA'])}
    S = pd.read_csv(base, dtype=str, keep_default_na=False)
    new = []
    for m, v in zip(S.molecule_id, S.smiles):
        lst = [s for s in v.split(';') if s]
        if m in swap:
            kb = cc.key(swap[m][1])
            lst = [s for s in lst if cc.key(s) == kb] + [s for s in lst if cc.key(s) != kb]
        new.append(';'.join(lst[:25]))
    pd.DataFrame(dict(molecule_id=S.molecule_id, smiles=new)).to_csv(out, index=False)
    r0, r1 = ranks(base, T), ranks(out, T)
    s0, s1 = summary(r0, ids), summary(r1, ids); p = paired(r0, r1, ids); n = len(ids)
    print(f"base : MRR@25 {s0['MRR']:.4f} | rank-1 {s0['top1']}/{n} = {s0['top1'] / n:.3f}")
    print(f"rule : MRR@25 {s1['MRR']:.4f} | rank-1 {s1['top1']}/{n} = {s1['top1'] / n:.3f}")
    if 'sim_covered' in L:
        cid = list(L[L.sim_covered].molecule_id); q = paired(r0, r1, cid); a, b = summary(r0, cid), summary(r1, cid)
        print(f"SECONDARY (simulator-scorable, n={len(cid)}): MRR {a['MRR']:.4f} -> {b['MRR']:.4f} | rank-1 {a['top1']} -> {b['top1']} "
              f"| dMRR {q['dMRR']:+.4f} [{q['lo']:+.4f}, {q['hi']:+.4f}] W->C {q['WC']} C->W {q['CW']}")
    print(f"swaps {len(swap)} | W->C {p['WC']} C->W {p['CW']} | dMRR {p['dMRR']:+.4f} paired 95% CI [{p['lo']:+.4f}, {p['hi']:+.4f}] "
          f"| sign test p = {sign_p(p['WC'], p['CW']):.4f}")
    net = p['WC'] - p['CW']; TN = max(3, math.ceil(0.01 * n))
    c = [net >= TN, p['CW'] <= max(2, math.floor(0.25 * p['WC'])), sign_p(p['WC'], p['CW']) <= 0.05, p['lo'] > 0]
    print(f'PRE-REGISTERED: (1) net {net} >= T(N={n}) = {TN}: {c[0]} | (2) C->W {p["CW"]} <= {max(2, math.floor(0.25 * p["WC"]))}: {c[1]} '
          f'| (3) sign p <= 0.05: {c[2]} | (4) CI lower > 0: {c[3]}  ==> {"PASS" if all(c) else "FAIL"}')
    fam = dict(zip(L.molecule_id, L.family)) if 'family' in L else {}
    rows = [dict(molecule_id=m, family=fam.get(m, ''), old_rank=r0[m], new_rank=r1[m],
                 dMRR_contrib=round((rr(r1[m]) - rr(r0[m])) / n, 5), key_A=cc.key(swap[m][0]),
                 key_B=cc.key(swap[m][1]), truth=('A' if T[m] == cc.key(swap[m][0]) else 'B' if T[m] == cc.key(swap[m][1]) else 'neither'))
            for m in swap]
    D = pd.DataFrame(rows).sort_values(['truth', 'molecule_id'])
    D.to_csv(out.replace('.csv', '_changes.csv'), index=False)
    print('every changed prediction (rank-1 and rank-2 exchanged):'); print(D.to_string(index=False))
    print('sum of contributions', round(D.dMRR_contrib.sum(), 5), '= dMRR', round(p['dMRR'], 5))


if __name__ == '__main__':
    cmd, *a = sys.argv[1:]
    dict(stages=stages, chain=chain, rule=rule)[cmd](*a)
