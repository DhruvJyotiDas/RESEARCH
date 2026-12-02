"""Cheap same-formula A/B isomer test on Enveda-180 timsTOF spectra (no simulator, no GPU).

usage: python ab_isomer_test.py [n_pairs=1500]
For a query spectrum of structure A ([M+H]+, single CE) and a same-formula rival B (another Enveda-180 structure),
decide A vs B with:
  cov    explained sqrt-intensity of observed peaks by bond-cleavage fragment ions (1 acyclic or 2 same-ring cuts, +-2H)
  llr    calibrated fragment likelihood: per predicted fragment ion, P(observed | fragment features, CE) from a logistic
         model fitted on separate families; score = sum log p (observed) + log(1-p) (not observed)
and a wrong-spectrum control (query replaced by a spectrum of a different structure with the same formula/adduct/CE).
Families (Bemis-Murcko scaffold) are split between calibration and evaluation.
Reports accuracy (truth scored above rival) on real vs wrong spectra; ties count 0.5.
"""
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.linear_model import LogisticRegression

RDLogger.DisableLog('rdApp.*')
rng = np.random.default_rng(0)
RIVAL = 'random'
PROTON, HM = 1.007276, 1.007825
TOL = 0.01


def fragments(smi):
    """Fragment ion m/z (protonated, +-2H) with features [nbonds, ring_cut, hshift, mass_frac]."""
    m = Chem.MolFromSmiles(smi)
    if m is None or m.GetNumHeavyAtoms() > 60:
        return None
    mh = Chem.AddHs(m)
    heavy = [a.GetIdx() for a in m.GetAtoms()]
    PT = Chem.GetPeriodicTable()
    amass = np.array([PT.GetMostCommonIsotopeMass(a.GetAtomicNum()) for a in m.GetAtoms()])
    hcount = np.array([a.GetTotalNumHs() for a in m.GetAtoms()])
    w = amass + hcount * HM
    tot = w.sum()
    n = m.GetNumAtoms()
    adj = defaultdict(set)
    for b in m.GetBonds():
        adj[b.GetBeginAtomIdx()].add(b.GetEndAtomIdx()); adj[b.GetEndAtomIdx()].add(b.GetBeginAtomIdx())

    def comps(cut):
        seen, out = set(), []
        for s in range(n):
            if s in seen:
                continue
            st, c = [s], []
            seen.add(s)
            while st:
                u = st.pop(); c.append(u)
                for v in adj[u]:
                    if (min(u, v), max(u, v)) in cut or v in seen:
                        continue
                    seen.add(v); st.append(v)
            out.append(c)
        return out

    cuts = []
    ri = m.GetRingInfo()
    for b in m.GetBonds():
        if not b.IsInRing():
            cuts.append(({(min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()))}, 0))
    for ring in ri.BondRings():
        if len(ring) > 8:
            continue
        rb = [m.GetBondWithIdx(i) for i in ring]
        for i in range(len(rb)):
            for j in range(i + 2, len(rb)):
                e = {tuple(sorted((rb[k].GetBeginAtomIdx(), rb[k].GetEndAtomIdx()))) for k in (i, j)}
                cuts.append((e, 1))
    ions, feats = [], []
    seen = set()
    for cut, ring in cuts:
        for c in comps(cut):
            fm = w[c].sum()
            if fm < 40 or fm > tot - 10:
                continue
            for hs in (-2, -1, 0, 1, 2):
                mz = round(fm + PROTON + hs * HM, 4)
                if mz in seen:
                    continue
                seen.add(mz)
                ions.append(mz); feats.append([len(cut), ring, hs, fm / tot])
    ions.append(tot + PROTON); feats.append([0, 0, 0, 1.0])
    return np.array(ions), np.array(feats, float)


def peaks(mz, it, prec):
    mz, it = np.asarray(mz, float), np.asarray(it, float)
    k = (it > 0.01) & (mz < prec + 1)
    mz, it = mz[k], it[k]
    o = np.argsort(-it)[:60]
    return mz[o], np.sqrt(it[o])


def match(ions, mz):
    """For each ion: observed? For each peak: explained?"""
    if len(mz) == 0:
        return np.zeros(len(ions), bool), np.zeros(0, bool)
    d = np.abs(ions[:, None] - mz[None, :]) <= TOL
    return d.any(1), d.any(0)


def main(n_pairs=1500):
    cols = ['inchikey14', 'normalized_smiles', 'molecular_formula', 'adduct', 'collision_energy_ev', 'precursor_mz',
            'ms2_mzs', 'ms2_normalized_intensities']
    t = pq.read_table('/home/user/data/comp/train.parquet', columns=cols,
                      filters=[('ingest_lib', '=', 'enveda-180'), ('adduct', '=', '[M+H]+')]).to_pandas()
    t['ce'] = t.collision_energy_ev.map(lambda v: float(v[0]) if v is not None and len(v) == 1 else np.nan)
    t = t[t.ce.isin([20.0, 40.0])]
    print('enveda-180 [M+H]+ CE20/40 spectra', len(t), 'structures', t.inchikey14.nunique(), flush=True)
    # formula groups with >=3 structures (truth, rival, wrong-spectrum donor)
    st = t.drop_duplicates('inchikey14')[['inchikey14', 'normalized_smiles', 'molecular_formula']]
    grp = st.groupby('molecular_formula').inchikey14.apply(list)
    grp = grp[grp.map(len) >= 3]
    smi = dict(zip(st.inchikey14, st.normalized_smiles))
    forms = list(grp.index); rng.shuffle(forms)
    spec = {(k, ce): g for (k, ce), g in t.groupby(['inchikey14', 'ce'])}
    trip = []
    from rdkit.Chem import AllChem, DataStructs
    def fp(k):
        return AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smi[k]), 2, 2048)
    for f in forms:
        ks = list(grp[f]); rng.shuffle(ks)
        a = ks[0]
        if RIVAL == 'nearest':
            fa = fp(a); others = ks[1:40]
            sims = [DataStructs.TanimotoSimilarity(fa, fp(k)) for k in others]
            b = others[int(np.argmax(sims))]; c = [k for k in others if k != b][0]
        else:
            b, c = ks[1], ks[2]
        ce = 20.0 if rng.random() < 0.5 else 40.0
        if (a, ce) in spec and (c, ce) in spec:
            trip.append((a, b, c, ce))
        if len(trip) >= n_pairs * 2:
            break
    scaf = {}
    for k in {x for tr in trip for x in tr[:3]}:
        try:
            scaf[k] = MurckoScaffold.MurckoScaffoldSmiles(smi[k])
        except Exception:
            scaf[k] = k
    frag = {}
    for k in {x for tr in trip for x in tr[:3]}:
        frag[k] = fragments(smi[k])
    trip = [tr for tr in trip if all(frag[x] is not None for x in tr[:3])]
    # family split: hash of truth scaffold
    cal = [tr for tr in trip if hash(scaf[tr[0]]) % 2 == 0][:n_pairs]
    ev = [tr for tr in trip if hash(scaf[tr[0]]) % 2 == 1][:n_pairs]
    print('triples calibration', len(cal), 'evaluation', len(ev), flush=True)

    def q(k, ce):
        r = spec[(k, ce)].iloc[0]
        return peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)

    # calibration: P(observed | fragment features, CE) on true structures only
    X, y = [], []
    for a, _, _, ce in cal:
        mz, _ = q(a, ce)
        ions, F = frag[a]
        obs, _ = match(ions, mz)
        X.append(np.c_[F, np.full(len(F), ce / 40), F[:, 3] * ce / 40]); y.append(obs)
    X, y = np.vstack(X), np.concatenate(y)
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(X, y)
    # background: chance that a candidate ion matches a peak of an unrelated same-formula spectrum
    yb = []
    for a, _, c, ce in cal:
        mz, _ = q(c, ce)
        yb.append(match(frag[a][0], mz)[0])
    bg = float(np.concatenate(yb).mean())
    print('calibration rows', len(y), 'observed rate', round(y.mean(), 4), 'background rate', round(bg, 4), flush=True)

    def scores(k, ce, mz, it):
        ions, F = frag[k]
        obs, pex = match(ions, mz)
        cov = float(it[pex].sum() / it.sum()) if it.sum() > 0 else 0.0
        p = clf.predict_proba(np.c_[F, np.full(len(F), ce / 40), F[:, 3] * ce / 40])[:, 1].clip(1e-4, 1 - 1e-4)
        llr = float(np.where(obs, np.log(p / bg), np.log((1 - p) / (1 - bg))).sum())
        # unexplained observed peaks: penalise with a constant miss rate, same for every candidate
        return cov, llr

    res = []
    for a, b, c, ce in ev:
        for cond, (mz, it) in (('real', q(a, ce)), ('wrong', q(c, ce))):
            sa, sb = scores(a, ce, mz, it), scores(b, ce, mz, it)
            res.append(dict(cond=cond, cov=np.sign(sa[0] - sb[0]), llr=np.sign(sa[1] - sb[1])))
    R = pd.DataFrame(res)
    for cond, g in R.groupby('cond'):
        acc = {s: float(((g[s] > 0) + 0.5 * (g[s] == 0)).mean()) for s in ('cov', 'llr')}
        print(f'{cond:5s} n={len(g)}  accuracy truth>rival: coverage {acc["cov"]:.3f}  calibrated-llr {acc["llr"]:.3f}')


if __name__ == '__main__':
    RIVAL = sys.argv[2] if len(sys.argv) > 2 else 'random'
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1500)
