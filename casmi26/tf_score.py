"""Top-five leader-vs-challenger replay: label-free scoring and FROZEN decisions (frozen 2026-12-08, before any label join).

List      top 5 of the emulated 0.526 order (fork_order on the actual 0.521 base; rank 1 = base leader).  Every method sees
          the same leader (rank 1) and the same challengers (ranks 2-5).  A challenger whose competition key equals the
          leader's is skipped by every method (no information).
Spectra   real: the molecule's own query spectra.  shuf: donor spectra from another molecule of the same panel with the
          same base-leader formula and polarity (fb_score.donors, kind 'same_formula' only; 'near_mass' donors are not
          comparable and the molecule is skipped), restricted to donor spectra whose adduct the query also has, each given
          the query's precursor m/z for that adduct.  No comparable donor spectrum -> molecule skipped in shuf.
Scores    v10_s   V10 (2 checkpoints averaged) score of a candidate against ONE spectrum (newscore.score_v10, one spectrum
                  per job);  V10 pooled = mean of v10_s over the molecule's usable spectra (= newscore's pooled score).
          cov_s   fragment coverage of ONE spectrum (coverage_swap: [M+H]+ / [M-H]- only, >= 3 peaks after filtering,
                  <= 2-bond-cleavage fragments, 0.01 Da); coverage pooled = mean cov_s over those spectra.
Rules (identical structure; only the evidence differs).  'Missing' = no finite score.
  V10       preferred challenger = max pooled V10 among challengers with a score (tie: better original rank).
            Promote iff leader score is finite and preferred > leader strictly.  Missing leader score: keep leader.
  coverage  same with pooled coverage.
  CE agree  per challenger: wins = #spectra with v10_s(challenger) > v10_s(leader) (both finite), n = #spectra where both
            are finite.  Preferred = max wins (tie: higher pooled V10, then better rank).  Promote iff n >= 2 and wins == n
            (every collision-energy spectrum agrees).  n < 2: keep leader (preferred challenger still recorded).
  rank-2 control  preferred = the existing rank-2 candidate (non-duplicate key); selection only, never promotes.
Rank change on promotion: the preferred challenger moves to rank 1; the leader and every candidate that was above the
challenger shift down one place; candidates below it are unchanged.  No other change to the 25-list.
Writes /home/user/data/tf/{tag}_{mode}.parquet (per candidate x spectrum scores) and decisions_{mode}.parquet.

    python tf_score.py <tag> <mode real|shuf>
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coverage_swap as cs_
import dupaudit as da
import newscore as ns
from fb_eval import fork_order
from fb_pilot import PANEL, split
from fb_score import donors, spectra

D = '/home/user/data'
OUT = f'{D}/tf'
COV_ADD = {'[M+H]+': 1, '[M-H]-': -1}


def emu_lists(tag):
    B = pd.read_csv(PANEL[tag][0], dtype=str, keep_default_na=False)
    NS = pd.read_parquet(f'{D}/newscore/scores_{tag}.parquet'); NSg = {m: x for m, x in NS.groupby('molecule_id')}
    out = {}
    for m, v in zip(B.molecule_id, B.smiles):
        b = split(v)[:25]; sc = NSg.get(m)
        out[m] = fork_order(b, sc[['smiles', 'v10', 'v9', 'cp', 'v11']] if sc is not None else None,
                            sc.pol.iloc[0] if sc is not None else 'pos')
    return out


def decide(g):
    """g: per-candidate pooled scores + per-spectrum matrices for one molecule. Returns list of decision dicts."""
    out = []
    cands = g['cands']; keys = g['keys']; k0 = keys[0]
    ch = [i for i in range(1, len(cands)) if keys[i] != k0]
    r2 = ch[0] if ch else None
    out.append(dict(method='rank2', sel=r2, promote=False))
    for meth, pooled in (('v10', g['v10p']), ('cov', g['covp'])):
        ok = [i for i in ch if np.isfinite(pooled[i])]
        sel = min(ok, key=lambda i: (-pooled[i], i)) if ok else None
        prom = sel is not None and np.isfinite(pooled[0]) and pooled[sel] > pooled[0]
        out.append(dict(method=meth, sel=sel, promote=bool(prom)))
    V = g['v10s']                                         # (n_cand, n_spec)
    best = None
    for i in ch:
        both = np.isfinite(V[i]) & np.isfinite(V[0])
        n, w = int(both.sum()), int((V[i][both] > V[0][both]).sum())
        key = (-w, -(g['v10p'][i] if np.isfinite(g['v10p'][i]) else -1e9), i)
        if n and (best is None or key < best[0]):
            best = (key, i, w, n)
    if best is None:
        out.append(dict(method='ce_agree', sel=None, promote=False))
    else:
        out.append(dict(method='ce_agree', sel=best[1], promote=bool(best[3] >= 2 and best[2] == best[3])))
    return out


def main():
    tag, mode = sys.argv[1], sys.argv[2]
    torch.set_num_threads(int(os.environ.get('NS_THREADS', '4')))
    os.makedirs(OUT, exist_ok=True)
    L = emu_lists(tag)
    base = {}
    B = pd.read_csv(PANEL[tag][0], dtype=str, keep_default_na=False)
    base.update({(tag, m): split(v)[:25] for m, v in zip(B.molecule_id, B.smiles)})
    need = {(tag, m) for m in L}
    don = {}
    if mode == 'shuf':
        meta = spectra(cols=['molecule_id', 'adduct', 'precursor_mz', 'ionization_mode'])
        meta = {k: v for k, v in meta.items() if k[0] == tag}
        don = {k: v for k, v in donors(meta, base).items() if v[1] == 'same_formula'}
        need = {k for k in need if k in don} | {don[k][0] for k in need if k in don}
    Q = spectra(need)
    rows, decs = [], []
    mols = sorted(m for m in L if (tag, m) in Q and (mode == 'real' or (tag, m) in don))
    mols = mols[:int(os.environ.get('TF_LIMIT', 10 ** 9))]
    da.warm({s for m in mols for s in L[m][:5]})
    jobs, meta_j, info = [], [], {}
    for m in mols:
        top = L[m][:5]
        qr = Q[(tag, m)]
        if mode == 'shuf':
            dt, dm = don[(tag, m)][0]
            qp = {r.adduct: float(r.precursor_mz) for r in qr}
            qr = [r._replace(precursor_mz=qp[r.adduct]) for r in Q[(dt, dm)] if r.adduct in qp]
            if not qr:
                continue
        sp = ns.spec_rows(qr)
        if not sp:
            continue
        info[m] = (top, sp)
        for si, s in enumerate(sp):
            jobs.append(((m, si), top, [s]))
    Cc = ns.Caches({s for t, _ in info.values() for s in t})
    r10 = ns.score_v10(jobs, Cc)
    fr = {}
    for m, (top, sp) in info.items():
        n = len(top)
        V = np.full((n, len(sp)), np.nan); Cv = np.full((n, len(sp)), np.nan)
        for si, s in enumerate(sp):
            a = r10.get((m, si), {})
            for ci, c in enumerate(top):
                v = a.get(c); V[ci, si] = np.nan if v is None else v
            mz, it, prec, ad = s[0], s[1], s[2], s[3]
            if ad in COV_ADD:
                pm, pi = cs_.peaks(mz, it, prec)
                if len(pm) >= 3:
                    for ci, c in enumerate(top):
                        if c not in fr:
                            mm = cs_.Chem.MolFromSmiles(c)
                            fr[c] = None if mm is None else cs_.neutral_fragments(mm)
                        if fr[c] is not None:
                            Cv[ci, si] = cs_.coverage(fr[c], pm, pi, COV_ADD[ad])
        with np.errstate(all='ignore'):
            v10p = np.array([np.nanmean(V[i]) if np.isfinite(V[i]).any() else np.nan for i in range(n)])
            covp = np.array([np.nanmean(Cv[i]) if np.isfinite(Cv[i]).any() else np.nan for i in range(n)])
        g = dict(cands=top, keys=[da.okey(c) for c in top], v10p=v10p, covp=covp, v10s=V)
        for d in decide(g):
            decs.append(dict(tag=tag, molecule_id=m, mode=mode, n_spec=len(sp), n_cand=n,
                             sel_rank=None if d['sel'] is None else d['sel'] + 1,
                             sel_smiles=None if d['sel'] is None else top[d['sel']], method=d['method'],
                             promote=d['promote']))
        for ci, c in enumerate(top):
            rows.append(dict(tag=tag, molecule_id=m, mode=mode, rank=ci + 1, smiles=c, v10p=v10p[ci], covp=covp[ci],
                             v10s=list(V[ci]), covs=list(Cv[ci])))
    pd.DataFrame(rows).to_parquet(f'{OUT}/{tag}_{mode}.parquet', index=False)
    pd.DataFrame(decs).to_parquet(f'{OUT}/decisions_{tag}_{mode}.parquet', index=False)
    print(tag, mode, 'molecules', len(info), 'jobs', len(jobs), flush=True)


if __name__ == '__main__':
    main()
