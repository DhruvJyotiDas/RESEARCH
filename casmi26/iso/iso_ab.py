"""Measured-isomer A/B pilot (research only; nothing here touches a submission).

Pairs: recurring same-scaffold families only (positional / group-swap; skeletal dropped: it chains scaffold groups) from data/iso/pairs.parquet (permitted train spectra,
v4 truths excluded), each pair taken at the shared condition with the most replicate spectra.
Split: union-find over generic scaffolds (scaf_a ~ scaf_b), so close scaffolds, every structure and all of its replicate
acquisitions sit in one fold; 20% of groups = frozen TEST, 10% of the remainder = inner VAL (early stopping only).
Model: antisymmetric low-rank bilinear score  s(x, c1, c2) = <U x, V d> + w.d,  d = phi(c1) - phi(c2)
  x   = sqrt-intensity fragment bins (1 Da, 0-1000) + neutral-loss bins (precursor - mz, 0-400), each block L2-normalised
  phi = log1p Morgan counts (r2, 2048) + RDKit fr_* counts (the structural features that differ)
Candidate order is randomised per example (d sign flip + label flip).
A/B test on TEST pairs: spectrum of A, then spectrum of B, same two candidates both times; both-correct = picks A on A's
spectrum and B on B's.  A spectrum-blind scorer cannot be both-correct (it picks the same candidate twice).
Controls: shuffled-spectra (x permuted across training examples, same training budget); V10 (CPU port, newscore.py) on a
seeded TEST subsample.  V10 was trained on competition train spectra, which likely include these pairs: any leakage favours V10.

  python iso/iso_ab.py data | train | v10 | report
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(H)); sys.path.insert(0, H)
D = '/home/user/data'; OUT = f'{D}/iso/ab'
NF, NL = 1000, 400
SEED = 20261209
REC = ('positional:', 'group-swap:')   # skeletal pairs chain scaffolds into one giant group; 1 v4 truth, dropped


def inst_family(x):
    from iso_pairs import inst_family as f
    return f(x)


def stage_data():
    from iso_pairs import ce_bin
    from iso_struct import feats
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    P = pd.read_parquet(f'{D}/iso/pairs.parquet')
    P = P[P.family.str.startswith(REC)].drop_duplicates(['ik_a', 'ik_b']).reset_index(drop=True)
    C = pd.read_parquet(f'{D}/iso/struct_conds.parquet')
    ca = P[['ik_a', 'ik_b']].merge(C.rename(columns={'inchikey14': 'ik_a', 'n_spec': 'na'})[['ik_a', 'cond', 'na']], on='ik_a')
    ca = ca.merge(C.rename(columns={'inchikey14': 'ik_b', 'n_spec': 'nb'})[['ik_b', 'cond', 'nb']], on=['ik_b', 'cond'])
    ca['m'] = ca[['na', 'nb']].min(axis=1)
    best = ca.sort_values(['m', 'cond'], ascending=[False, True]).drop_duplicates(['ik_a', 'ik_b'])
    P = P.merge(best[['ik_a', 'ik_b', 'cond']], on=['ik_a', 'ik_b'])
    # scaffold groups (union-find)
    par = {}
    def f(x):
        while par.setdefault(x, x) != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for a, b in zip(P.scaf_a, P.scaf_b):
        par[f(a)] = f(b)
    P['grp'] = [f(a) for a in P.scaf_a]
    assign_split(P)
    print('pairs', len(P), P.split.value_counts().to_dict(), 'groups', len(g), 'largest group', P.grp.value_counts().iloc[0], flush=True)
    # spectra: up to 2 replicates per (structure, cond) (train/val), 1 for test (first in seeded order)
    need = set(P.ik_a) | set(P.ik_b)
    cols = ['inchikey14', 'instrument_type', 'adduct', 'collision_energy_ev', 'precursor_mz', 'ms2_mzs',
            'ms2_normalized_intensities', 'ionization_mode', 'normalized_smiles']
    import pyarrow.dataset as ds
    T = ds.dataset(f'{D}/comp/train.parquet').to_table(columns=cols, filter=ds.field('inchikey14').isin(list(need))).to_pandas()
    T['cond'] = T.instrument_type.map(inst_family) + '|' + T.adduct.astype(str) + '|' + T.collision_energy_ev.map(ce_bin)
    want = set(zip(P.ik_a, P.cond)) | set(zip(P.ik_b, P.cond))
    T = T[[k in want for k in zip(T.inchikey14, T.cond)]].sample(frac=1.0, random_state=SEED)
    T['rep'] = T.groupby(['inchikey14', 'cond']).cumcount()
    T = T[T.rep < 2].reset_index(drop=True)
    print('spectra kept', len(T), flush=True)
    X = np.zeros((len(T), NF + NL), dtype=np.float16)
    for i, (mz, it, pr) in enumerate(zip(T.ms2_mzs, T.ms2_normalized_intensities, T.precursor_mz)):
        mz = np.asarray(mz, dtype=np.float64); it = np.sqrt(np.clip(np.asarray(it, dtype=np.float64), 0, None))
        if len(mz) == 0 or len(mz) != len(it):
            continue
        a = np.zeros(NF); b = np.zeros(NL)
        k = np.round(mz).astype(int); ok = (k >= 0) & (k < NF); np.add.at(a, k[ok], it[ok])
        nl = np.round(float(pr) - mz).astype(int); ok = (nl >= 1) & (nl < NL); np.add.at(b, nl[ok], it[ok])
        for v in (a, b):
            n = np.linalg.norm(v)
            if n > 0:
                v /= n
        X[i, :NF] = a; X[i, NF:] = b
    np.save(f'{OUT}/X.npy', X)
    T.drop(columns=['ms2_mzs', 'ms2_normalized_intensities']).to_parquet(f'{OUT}/spectra_meta.parquet', index=False)
    T[['inchikey14', 'cond', 'rep', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities', 'adduct', 'ionization_mode',
       'collision_energy_ev']].to_parquet(f'{OUT}/spectra_raw.parquet', index=False)
    # structures
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    smi = T.drop_duplicates('inchikey14').set_index('inchikey14').normalized_smiles
    S = pd.read_parquet(f'{D}/iso/structs.parquet').set_index('inchikey14').smiles
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    iks = sorted(need); Phi = np.zeros((len(iks), 2048 + 85), dtype=np.float32); okm = np.zeros(len(iks), bool)
    for j, ik in enumerate(iks):
        s = S.get(ik, smi.get(ik)); m = Chem.MolFromSmiles(s) if isinstance(s, str) else None; ft = feats(s) if isinstance(s, str) else None
        if m is None or ft is None:
            continue
        Phi[j, :2048] = np.log1p(gen.GetCountFingerprintAsNumPy(m)); Phi[j, 2048:2048 + len(ft['fg'])] = np.log1p(ft['fg']); okm[j] = True
    np.save(f'{OUT}/Phi.npy', Phi)
    pd.DataFrame(dict(inchikey14=iks, ok=okm, smiles=[S.get(i, smi.get(i)) for i in iks])).to_parquet(f'{OUT}/structs.parquet', index=False)
    P.to_parquet(f'{OUT}/pairs.parquet', index=False)
    print('done data', X.shape, Phi.shape, 'phi ok', okm.mean().round(4), flush=True)


def assign_split(P):
    """Acyclic structures (empty generic scaffold) form one huge group: held out entirely as 'test_acyclic' (never trained
    on, reported separately). Cyclic scaffold groups: 20% test, 10% of the rest val (early stopping), rest train."""
    rng = np.random.default_rng(SEED)
    g = np.array(sorted(set(P.grp) - {''})); rng.shuffle(g)
    nt = int(0.2 * len(g)); test = set(g[:nt]); rest = g[nt:]; val = set(rest[:int(0.1 * len(rest))])
    P['split'] = np.where(P.grp == '', 'test_acyclic', np.where(P.grp.isin(test), 'test', np.where(P.grp.isin(val), 'val', 'train')))
    print('pairs', len(P), P.split.value_counts().to_dict(), 'groups', P.grp.nunique(), 'largest cyclic group',
          P[P.grp != ''].grp.value_counts().iloc[0], flush=True)


def stage_resplit():
    P = pd.read_parquet(f'{OUT}/pairs.parquet'); assign_split(P); P.to_parquet(f'{OUT}/pairs.parquet', index=False)


def examples(P, M, sidx, rng, reps):
    """rows: (spectrum row, true ik row, other ik row, pair idx, side) for both sides of each pair."""
    out = []
    for pi, (a, b, c) in enumerate(zip(P.ik_a, P.ik_b, P.cond)):
        for side, (t, o) in enumerate(((a, b), (b, a))):
            for r in range(reps):
                si = sidx.get((t, c, r))
                if si is not None and t in M and o in M:
                    out.append((si, M[t], M[o], pi, side))
    return np.array(out, dtype=np.int64).reshape(-1, 5)


def load():
    X = np.load(f'{OUT}/X.npy'); Phi = np.load(f'{OUT}/Phi.npy')
    St = pd.read_parquet(f'{OUT}/structs.parquet'); M = {ik: j for j, (ik, ok) in enumerate(zip(St.inchikey14, St.ok)) if ok}
    Sm = pd.read_parquet(f'{OUT}/spectra_meta.parquet')
    sidx = {(i, c, r): j for j, (i, c, r) in enumerate(zip(Sm.inchikey14, Sm.cond, Sm.rep))}
    P = pd.read_parquet(f'{OUT}/pairs.parquet')
    return X, Phi, M, sidx, P


def fit(X, Phi, E, Ev, shuffle, rng, rank=32, wd=3e-4, epochs=25):
    import torch
    torch.manual_seed(SEED + int(shuffle))
    xs = E[:, 0].copy()
    if shuffle:
        xs = rng.permutation(xs)                                    # break spectrum <-> candidate link
    U = torch.nn.Linear(X.shape[1], rank, bias=False); V = torch.nn.Linear(Phi.shape[1], rank, bias=False); w = torch.nn.Linear(Phi.shape[1], 1, bias=False)
    ps = list(U.parameters()) + list(V.parameters()) + list(w.parameters())
    opt = torch.optim.AdamW(ps, lr=2e-3, weight_decay=wd)
    Xt = torch.from_numpy(X.astype(np.float32)); Pt = torch.from_numpy(Phi)

    def score(xi, ti, oi):
        d = Pt[ti] - Pt[oi]
        return (U(Xt[xi]) * V(d)).sum(1) + w(d).squeeze(1)

    def val_acc():
        with torch.no_grad():
            return float((score(torch.from_numpy(Ev[:, 0]), torch.from_numpy(Ev[:, 1]), torch.from_numpy(Ev[:, 2])) > 0).float().mean())
    best, state, bad = -1, None, 0
    n = len(E)
    for ep in range(epochs):
        perm = rng.permutation(n); tl = 0.0
        for k in range(0, n, 2048):
            b = perm[k:k + 2048]
            flip = torch.from_numpy(rng.random(len(b)) < 0.5)         # randomised candidate order
            ti = torch.from_numpy(np.where(flip, E[b, 2], E[b, 1])); oi = torch.from_numpy(np.where(flip, E[b, 1], E[b, 2]))
            y = (~flip).float()
            s = score(torch.from_numpy(xs[b]), ti, oi)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(s, y)
            opt.zero_grad(); loss.backward(); opt.step(); tl += float(loss) * len(b)
        va = val_acc()
        print(f'  ep{ep} loss {tl / n:.4f} val_acc {va:.4f}', flush=True)
        if va > best + 1e-4:
            best, bad = va, 0
            state = [p.detach().clone() for p in ps]
        else:
            bad += 1
            if bad >= 4:
                break
    for p, s_ in zip(ps, state):
        p.data.copy_(s_)
    return lambda xi, ti, oi: score(torch.from_numpy(xi), torch.from_numpy(ti), torch.from_numpy(oi)).detach().numpy(), best


def stage_train():
    rng = np.random.default_rng(SEED)
    X, Phi, M, sidx, P = load()
    E = examples(P[P.split == 'train'], M, sidx, rng, 2); Ev = examples(P[P.split == 'val'], M, sidx, rng, 1)
    Pt = P[P.split.str.startswith('test')].reset_index(drop=True); Et = examples(Pt, M, sidx, rng, 1)
    print('examples train', len(E), 'val', len(Ev), 'test', len(Et), flush=True)
    res = {}
    for name, sh in (('model', False), ('shuffled', True)):
        sc, va = fit(X, Phi, E, Ev, sh, np.random.default_rng(SEED + 7))
        s = sc(Et[:, 0], Et[:, 1], Et[:, 2])                        # > 0 means the true structure wins
        res[name] = dict(val_acc=va); Pt[name + '_A'] = np.nan; Pt[name + '_B'] = np.nan
        for (si, ti, oi, pi, side), v in zip(Et, s):
            Pt.loc[pi, name + ('_A' if side == 0 else '_B')] = float(v)
    Pt.to_parquet(f'{OUT}/test_scores.parquet', index=False)
    json.dump(res, open(f'{OUT}/train_summary.json', 'w'), indent=1)
    print(res, flush=True)


def stage_v10(n=1500):
    """CPU V10 on a seeded TEST subsample: each spectrum scored against both candidates (order randomised)."""
    import newscore as ns
    Pt = pd.read_parquet(f'{OUT}/test_scores.parquet')
    Pt = Pt[Pt.model_A.notna() & Pt.model_B.notna() & (Pt.split == 'test')].sample(n=min(n, (Pt.split == 'test').sum()), random_state=SEED)
    St = pd.read_parquet(f'{OUT}/structs.parquet').set_index('inchikey14').smiles
    R = pd.read_parquet(f'{OUT}/spectra_raw.parquet'); R = R[R.rep == 0].set_index(['inchikey14', 'cond'])
    rng = np.random.default_rng(SEED)
    jobs = []
    for pi, r in Pt.iterrows():
        sa, sb = St[r.ik_a], St[r.ik_b]
        for side, ik in (('A', r.ik_a), ('B', r.ik_b)):
            row = R.loc[(ik, r.cond)]
            row = row.iloc[0] if isinstance(row, pd.DataFrame) else row
            cs = [sa, sb] if rng.random() < 0.5 else [sb, sa]
            jobs.append((f'{pi}|{side}', cs, ns.spec_rows([row])))
    C = ns.Caches({s for _, cs, _ in jobs for s in cs})
    t = time.time(); acc = ns.score_v10(jobs, C); print('v10 scored', len(acc), 'jobs in', round(time.time() - t), 's', flush=True)
    out = []
    for pi, r in Pt.iterrows():
        sa, sb = St[r.ik_a], St[r.ik_b]
        for side in 'AB':
            d = acc.get(f'{pi}|{side}', {})
            va, vb = d.get(sa), d.get(sb)
            v = np.nan if va is None or vb is None else ((va - vb) if side == 'A' else (vb - va))
            out.append(dict(idx=pi, side=side, v10=v))
    V = pd.DataFrame(out).pivot(index='idx', columns='side', values='v10').rename(columns={'A': 'v10_A', 'B': 'v10_B'})
    Pt.join(V).to_parquet(f'{OUT}/test_v10.parquet')


def stage_report():
    A = pd.read_parquet(f'{OUT}/test_scores.parquet'); A = A[A.model_A.notna() & A.model_B.notna()]
    V = pd.read_parquet(f'{OUT}/test_v10.parquet') if os.path.exists(f'{OUT}/test_v10.parquet') else None
    def stats(df, k):
        a, b = df[k + '_A'] > 0, df[k + '_B'] > 0
        return dict(n=len(df), acc_A=round(a.mean(), 4), acc_B=round(b.mean(), 4), both=int((a & b).sum()),
                    both_rate=round((a & b).mean(), 4), neither=int((~a & ~b).sum()), same_pick=int((a != b).sum()))
    rep = {sp: {k: stats(A[A.split == sp], k) for k in ('model', 'shuffled')} for sp in ('test', 'test_acyclic')}
    A = A[A.split == 'test']                                         # family breakdown on the cyclic held-out test
    rep['by_family_rel'] = {rel: {k: stats(A[A.family.str.startswith(rel)], k) for k in ('model', 'shuffled')} for rel in REC}
    if V is not None:
        V = V[V.v10_A.notna() & V.v10_B.notna()]
        rep['v10_subsample'] = {k: stats(V, k) for k in ('model', 'shuffled', 'v10')}
        a = (V.model_A > 0) & (V.model_B > 0); b = (V.v10_A > 0) & (V.v10_B > 0)
        rep['v10_subsample']['mcnemar_model_only_vs_v10_only'] = [int((a & ~b).sum()), int((~a & b).sum())]
    json.dump(rep, open(f'{OUT}/report.json', 'w'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    dict(data=stage_data, resplit=stage_resplit, train=stage_train, v10=stage_v10, report=stage_report)[sys.argv[1]]()
