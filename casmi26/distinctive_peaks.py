"""Distinctive-peak test of the base's rank-1 vs rank-2 isomers (labels: evaluation only).

usage:
  python distinctive_peaks.py pairs   <base.csv> <test.parquet> <out_dir>            # eligible pairs + simulator input
  (then: simenv python sim_peaks.py {ice,gl} <out_dir>/sim_in.json <out_dir>/pred_{ice,gl}.json)
  python distinctive_peaks.py score   <base.csv> <labels.csv> <out_dir> [run_dir]     # decisions + metrics (+ ICE/GL
                                                                                       #  aggregate scores from run_dir)
Eligible pair: the first two DISTINCT competition keys of the base list (metric order), same molecular formula
(RDKit CalcMolFormula), both with a prediction for at least one covered spectrum ([M+H]+ / [M+Na]+, positive).
Peaks: the runner's own preprocessing (query: clean_peaks x2 + prep_query floor 0.002; prediction: prep_query floor
0.002 -> entropy-weighted intensities), tolerance max(0.01 Da, 20 ppm) = the runner's entropy_sim match rule.
Per spectrum: peaks predicted by BOTH candidates (within tolerance of each other) are set aside; for each candidate the
remaining (distinctive) predicted peaks are matched to the observed spectrum.
  support(X) = sum over spectra of [weight of X's distinctive peaks found in the observation]
               / sum over spectra of [weight of X's distinctive peaks]      (predicted-intensity normalisation)
  evidence(X) = sum over spectra of the weight of X's distinctive peaks     (0 -> no distinguishing evidence)
  support_n(X) = same with every peak weighted 1 (peak-count normalisation)
Decision (frozen parameters below): swap rank 1 and rank 2 iff evidence(A) >= EMIN and evidence(B) >= EMIN and
support(B) - support(A) >= DELTA; no distinctive peaks -> no swap. Model = mean of the ICE and GLACIER supports
(MODEL='both'), or one of them.
CE control: molecules with >= 2 distinct CE buckets within one adduct/instrument: the predictions are re-assigned to
the observed spectra by a cyclic shift within (adduct, instrument) and the same statistics recomputed.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_channels as cc

TOL, PPM, FLOOR = 0.01, 20.0, 0.002
PARAMS = dict(MODEL='both', EMIN=0.05, DELTA=0.10)   # pre-registered default; the grid below is reported in full
GRID = dict(MODEL=['ice', 'gl', 'both'], EMIN=[0.0, 0.05, 0.2], DELTA=[0.0, 0.1, 0.2])


# ---------------------------------------------------------------- runner preprocessing (numpy ports of ice_runner) --
def clean_peaks(mz, it, prec, floor, topk, over):
    m = (mz <= prec + over) & (mz > 0)
    if not m.any() or it[m].max() <= 0:
        return np.zeros(0), np.zeros(0)
    mx = it[m].max(); k = m & (it >= floor * mx)
    mz, it = mz[k], it[k] / mx
    if len(mz) > topk:
        o = np.argsort(it)[len(it) - topk:]; mz, it = mz[o], it[o]
    o = np.argsort(mz)
    return mz[o].astype(np.float32).astype(np.float64), it[o].astype(np.float32).astype(np.float64)


def weights(it, power=1.0, ent=True):
    p = it ** power; s = p.sum()
    if s <= 0:
        return p
    p = p / s
    if ent:
        S = -(p[p > 0] * np.log(p[p > 0])).sum()
        if S < 3.0:
            p = p ** (0.25 + 0.25 * S); p = p / p.sum()
    return p


def prep(mz, it, floor=FLOOR, topk=256):
    mz, it = np.asarray(mz, float), np.asarray(it, float)
    if len(mz) == 0 or it.max() <= 0:
        return np.zeros(0), np.zeros(0)
    k = it >= floor * it.max(); mz, it = mz[k], it[k]
    if len(mz) > topk:
        o = np.sort(np.argsort(it)[len(it) - topk:]); mz, it = mz[o], it[o]
    return mz, weights(it)


def query(sp):
    m1, i1 = clean_peaks(np.asarray(sp['mz'], float), np.asarray(sp['it'], float), float(sp['prec']), 0.001, 512, 2.0)
    m2, i2 = clean_peaks(m1, i1, float(sp['prec']), 0.001, 512, 2.0)
    return prep(m2, i2)


def near(a, b):
    """bool per element of a: is there an element of b within max(TOL, PPM*a)?"""
    if len(a) == 0:
        return np.zeros(0, bool)
    if len(b) == 0:
        return np.zeros(len(a), bool)
    b = np.sort(b); i = np.searchsorted(b, a)
    t = np.maximum(TOL, a * PPM * 1e-6)
    lo = np.abs(a - b[np.clip(i - 1, 0, len(b) - 1)]) <= t
    hi = np.abs(b[np.clip(i, 0, len(b) - 1)] - a) <= t
    return lo | hi


# ----------------------------------------------------------------------------------------------------- pairs ----------
def covered(sp):
    return sp['mode'] in ('positive', 1) and sp['adduct'] in ('[M+H]+', '[M+Na]+')


def spectra_from_test(te, mid):
    out = []
    for r in te[te.molecule_id == mid].itertuples(index=False):
        out.append(dict(mz=[float(x) for x in r.ms2_mzs], it=[float(x) for x in r.ms2_normalized_intensities],
                        prec=float(r.precursor_mz), adduct=r.adduct, mode=r.ionization_mode,
                        instrument=r.instrument_type, ce_ev=[float(x) for x in np.atleast_1d(r.collision_energy_ev)]
                        if r.collision_energy_ev is not None else [], ce_orig=str(r.collision_energy_orig),
                        ce_units=r.collision_energy_orig_units))
    return out


def formula(s):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    m = Chem.MolFromSmiles(s)
    return CalcMolFormula(m) if m else None


def top2(lst):
    seen, out = set(), []
    for s in lst:
        k = cc.key(s)
        if k and k not in seen:
            seen.add(k); out.append((s, k))
        if len(out) == 2:
            break
    return out


def make_pairs(base, test, od):
    os.makedirs(od, exist_ok=True)
    S = pd.read_csv(base, dtype=str, keep_default_na=False)
    B = {m: [s for s in v.split(';') if s] for m, v in zip(S.molecule_id, S.smiles)}
    cc.warm([s for v in B.values() for s in v[:6]])
    te = pd.read_parquet(test)
    rows, sim = [], []
    for m, lst in B.items():
        t = top2(lst)
        if len(t) < 2:
            rows.append(dict(molecule_id=m, reason='fewer than 2 distinct keys')); continue
        (a, ka), (b, kb) = t
        fa, fb = formula(a), formula(b)
        sp = [x for x in spectra_from_test(te, m) if covered(x)]
        reason = 'eligible' if fa == fb and sp else ('different formula' if fa != fb else 'no covered spectrum')
        rows.append(dict(molecule_id=m, A=a, B=b, key_A=ka, key_B=kb, formula_A=fa, formula_B=fb, n_cov=len(sp),
                         reason=reason))
        if reason == 'eligible':
            sim.append(dict(mid=m, cands=[a, b], spectra=sp))
    P = pd.DataFrame(rows); P.to_parquet(os.path.join(od, 'pairs.parquet'), index=False)
    json.dump(sim, open(os.path.join(od, 'sim_in.json'), 'w'))
    print(P.reason.value_counts().to_dict(), '| simulator input molecules', len(sim))


# ---------------------------------------------------------------------------------------------------- scoring --------
def pair_stats(spectra, plan, pa, pb, shift=0):
    """spectra: covered observed spectra (input order) ; plan: runner plan entries ; pa/pb: per-plan predictions.
    shift>0: CE control (prediction of plan entry j assigned to spectrum i = next index with same adduct/instr)."""
    groups = {}
    for i, p in enumerate(plan):
        groups.setdefault((p['adduct'], p['instr']), []).append(i)
    src = list(range(len(plan)))
    if shift:
        for g in groups.values():
            for n, i in enumerate(g):
                src[i] = g[(n + shift) % len(g)]
    acc = {x: [0.0, 0.0, 0, 0] for x in 'AB'}       # matched weight, total weight, matched count, total count
    for i, sp in enumerate(spectra):
        j = src[i]
        if pa[j] is None or pb[j] is None:
            continue
        qm, _ = query(sp)
        am, aw = prep(*pa[j]); bm, bw = prep(*pb[j])
        da, db = ~near(am, bm), ~near(bm, am)          # distinctive = not predicted by the other candidate
        for x, m_, w_, d_ in (('A', am, aw, da), ('B', bm, bw, db)):
            hit = near(m_[d_], qm)
            acc[x][0] += w_[d_][hit].sum(); acc[x][1] += w_[d_].sum(); acc[x][2] += int(hit.sum()); acc[x][3] += int(d_.sum())
    out = {}
    for x in 'AB':
        mw, tw, mc, tc = acc[x]
        out[f'ev_{x}'] = tw; out[f'sup_{x}'] = mw / tw if tw > 0 else np.nan
        out[f'nd_{x}'] = tc; out[f'supn_{x}'] = mc / tc if tc > 0 else np.nan
    return out


def decide(r, model, emin, delta):
    sa = r[f'{model}_sup_A'] if model != 'both' else np.nanmean([r['ice_sup_A'], r['gl_sup_A']])
    sb = r[f'{model}_sup_B'] if model != 'both' else np.nanmean([r['ice_sup_B'], r['gl_sup_B']])
    ea = r[f'{model}_ev_A'] if model != 'both' else np.nanmin([r['ice_ev_A'], r['gl_ev_A']])
    eb = r[f'{model}_ev_B'] if model != 'both' else np.nanmin([r['ice_ev_B'], r['gl_ev_B']])
    if not (np.isfinite(sa) and np.isfinite(sb)) or not (ea >= emin and eb >= emin) or ea <= 0 or eb <= 0:
        return False
    return sb - sa >= delta


def score(base, labels, od, run=None):
    P = pd.read_parquet(os.path.join(od, 'pairs.parquet'))
    L = pd.read_csv(labels)
    if 'key' not in L:
        cc.warm(list(L.smiles)); L['key'] = [cc.key(s) for s in L.smiles]
    truth = dict(zip(L.molecule_id, L.key)); n = len(L)
    sim = {d['mid']: d for d in json.load(open(os.path.join(od, 'sim_in.json')))}
    preds = {m: json.load(open(os.path.join(od, f'pred_{m}.json'))) for m in ('ice', 'gl')
             if os.path.exists(os.path.join(od, f'pred_{m}.json'))}
    agg = {}
    if run:
        for m, f in (('ice', 'ice_work/ice_out.json'), ('gl', 'gl_work/gl_out.json')):
            p = os.path.join(run, f) if os.path.exists(os.path.join(run, f)) else os.path.join(run, os.path.basename(f))
            agg[m] = json.load(open(p)) if os.path.exists(p) else {}
    rows = []
    for r in P[P.reason == 'eligible'].itertuples(index=False):
        row = dict(molecule_id=r.molecule_id, A=r.A, B=r.B, truth_is=('A' if truth.get(r.molecule_id) == r.key_A else
                                                                         'B' if truth.get(r.molecule_id) == r.key_B else
                                                                         'neither'))
        for m, D in preds.items():
            d = D.get(r.molecule_id)
            if not d or r.A not in d['pred'] or r.B not in d['pred']:
                continue
            row.update({f'{m}_{k}': v for k, v in pair_stats(sim[r.molecule_id]['spectra'], d['plan'], d['pred'][r.A],
                                                              d['pred'][r.B]).items()})
            ces = {}
            for p in d['plan']:
                ces.setdefault((p['adduct'], p['instr']), set()).add(p['ce_bucket'])
            row[f'{m}_multi_ce'] = any(len(v) >= 2 for v in ces.values())
            if row[f'{m}_multi_ce']:
                row.update({f'{m}_shuf_{k}': v for k, v in pair_stats(sim[r.molecule_id]['spectra'], d['plan'],
                                                                       d['pred'][r.A], d['pred'][r.B], shift=1).items()})
            row[f'{m}_runner_A'], row[f'{m}_runner_B'] = d['score'].get(r.A), d['score'].get(r.B)
            a = (agg.get(m) or {}).get(r.molecule_id) or {}
            row[f'{m}_nb_A'], row[f'{m}_nb_B'] = a.get(r.A), a.get(r.B)
        rows.append(row)
    R = pd.DataFrame(rows)
    R.to_parquet(os.path.join(od, 'pair_scores.parquet'), index=False)
    out = []
    p = lambda *a: out.append(' '.join(str(x) for x in a))
    p(f'eligible pairs {len(R)} of {n} molecules | reasons', P.reason.value_counts().to_dict())
    p('truth among the finalists:', R.truth_is.value_counts().to_dict())
    have = R.dropna(subset=[c for c in ('ice_sup_A', 'gl_sup_A') if c in R]) if len(R) else R
    for m in preds:
        if f'{m}_ev_A' in R:
            ok = R[f'{m}_ev_A'].gt(0) & R[f'{m}_ev_B'].gt(0)
            p(f'{m}: pairs with predictions {R[f"{m}_ev_A"].notna().sum()} | both have distinctive peaks {int(ok.sum())}'
              f' | median distinctive weight A {R[f"{m}_ev_A"].median():.3f} B {R[f"{m}_ev_B"].median():.3f}')

    def evaluate(swap, name):
        g = ((R.truth_is == 'B') & swap).sum(); l = ((R.truth_is == 'A') & swap).sum()
        ne = ((R.truth_is == 'neither') & swap).sum(); unch = (~swap).sum()
        d = (g - l) / (2 * n)
        return dict(decision=name, swaps=int(swap.sum()), gained=int(g), lost=int(l), swaps_neither=int(ne),
                    unchanged=int(unch), dMRR=round(d, 5), check=round(0.5 * (g - l) / n, 5))
    res = [evaluate(pd.Series(False, index=R.index), 'keep base')]
    for m in ('ice', 'gl'):
        for src, lab in (('nb', 'notebook score'), ('runner', 'local runner score')):
            if f'{m}_{src}_A' in R:
                a, b = R[f'{m}_{src}_A'].astype(float), R[f'{m}_{src}_B'].astype(float)
                res.append(evaluate((b > a) & a.notna() & b.notna(), f'aggregate {m} ({lab}): swap if B > A'))
    if 'ice_runner_A' in R and 'gl_runner_A' in R:
        a = (R.ice_runner_A.astype(float) + R.gl_runner_A.astype(float)) / 2
        b = (R.ice_runner_B.astype(float) + R.gl_runner_B.astype(float)) / 2
        res.append(evaluate((b > a) & a.notna() & b.notna(), 'aggregate ICE+GL mean (local): swap if B > A'))
    for model in GRID['MODEL']:
        if model != 'both' and f'{model}_sup_A' not in R or model == 'both' and not {'ice_sup_A', 'gl_sup_A'} <= set(R):
            continue
        for emin in GRID['EMIN']:
            for delta in GRID['DELTA']:
                sw = R.apply(lambda r: decide(r, model, emin, delta), axis=1) if len(R) else pd.Series(dtype=bool)
                tag = ' <- pre-registered' if (model, emin, delta) == (PARAMS['MODEL'], PARAMS['EMIN'], PARAMS['DELTA']) else ''
                res.append(evaluate(sw.astype(bool), f'distinctive {model} emin={emin} delta={delta}{tag}'))
    T = pd.DataFrame(res)
    p(T.to_string(index=False))
    # discrimination where exactly one finalist is the truth: does the truth's support exceed the other's?
    D = R[R.truth_is.isin(['A', 'B'])]
    for m in preds:
        for pre in ('', 'shuf_'):
            ca, cb = f'{m}_{pre}sup_A', f'{m}_{pre}sup_B'
            if ca not in D:
                continue
            sub = D.dropna(subset=[ca, cb])
            if pre == '' and f'{m}_shuf_sup_A' in D:
                sub_cmp = sub[sub[f'{m}_multi_ce'] == True]
            else:
                sub_cmp = sub
            t = np.where(sub_cmp.truth_is == 'A', sub_cmp[ca] - sub_cmp[cb], sub_cmp[cb] - sub_cmp[ca])
            p(f'{m} {"CE-shuffled" if pre else "matched CE"}: truth support > other on {int((t > 0).sum())}/{len(t)}'
              f' (ties {int((t == 0).sum())}) | mean margin {np.mean(t) if len(t) else float("nan"):.3f}'
              f'{" [multi-CE molecules only]" if pre == "" and f"{m}_shuf_sup_A" in D else ""}')
    open(os.path.join(od, 'summary.txt'), 'w').write('\n'.join(out) + '\n')
    print('\n'.join(out))
    return R, T


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'pairs':
        make_pairs(*sys.argv[2:5])
    else:
        score(*sys.argv[2:6])
