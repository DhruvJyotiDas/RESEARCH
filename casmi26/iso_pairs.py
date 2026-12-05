"""Transferable isomer-pair model: build Enveda-180 measured isomer pairs, featurise them with GLACIER predictions,
train a small pairwise model with scaffold-family hold-out, and apply it to the base's real rank-1/rank-2 disputes.

  build  python iso_pairs.py build <n_anchors> <out_dir>
         anchors: one structure per generic Murcko family (deterministic sample) with an [M+H]+ single-CE spectrum;
         rival: the most Tanimoto-similar distinct-key Enveda-180 structure of the same formula that also has an [M+H]+
         spectrum at that CE. Each pair yields two examples (query = A's spectrum, query = B's spectrum). Fold = hash of
         the anchor's family (5 folds); a pair whose rival family is also an anchor family in another fold is dropped.
         Writes pairs.parquet and sim_in.json (runner input: one entry per example, cands [A, B]).
  (then: simenv python sim_peaks.py gl <out_dir>/sim_in.json <out_dir>/pred_gl.json)
  fit    python iso_pairs.py fit <out_dir>
         5-fold family CV: whole-spectrum GL similarity, the distinctive-peak rule (GL-only, EMIN 0.05 / DELTA 0.10)
         and the logistic pairwise model; accuracy = truth scored higher. Saves the full-data model.
  apply  python iso_pairs.py apply <out_dir> <dpk_dir> <base.csv> <labels.csv> <tag>
         base disputes (distinctive_peaks pairs, GL predictions already computed): swap iff P(B) > 0.5; whole-panel
         metrics, family splits.
"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

import compare_channels as cc
import distinctive_peaks as dp

FEATS = ['d_sim', 'd_sup', 'd_supn', 'l_ev', 'l_nd', 'max_sup', 'min_ev']


def fam(smi):
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    m = Chem.MolFromSmiles(smi)
    try:
        return Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(m))) if m else None
    except Exception:  # noqa: BLE001
        return None


def build(n_anchors, od):
    import pyarrow.parquet as pq
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog('rdApp.*')
    os.makedirs(od, exist_ok=True)
    M = pd.read_parquet('/home/user/data/iso_meta.parquet')
    E = M[(M.ingest_lib == 'enveda-180') & (M.adduct == '[M+H]+') & ~M.ce.str.contains('/')].dropna(subset=['key'])
    E = E.reset_index()                                   # 'index' = row in train.parquet
    byk = E.groupby('key')
    kf = E.drop_duplicates('key').set_index('key')
    kce = byk.ce.apply(set).to_dict()
    rng = np.random.default_rng(0)
    keys = kf.index.to_numpy().copy(); rng.shuffle(keys)
    anchors, fams = [], set()
    for k in keys:
        if len(anchors) >= int(n_anchors) * 3:
            break
        f = fam(kf.at[k, 'normalized_smiles'])
        if f and f not in fams:
            fams.add(f); anchors.append((k, f))
    form_groups = kf.reset_index().groupby('molecular_formula').key.apply(list).to_dict()
    fpc = {}

    def fp(k):
        if k not in fpc:
            m = Chem.MolFromSmiles(kf.at[k, 'normalized_smiles'])
            fpc[k] = AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) if m else None
        return fpc[k]
    pairs = []
    for k, f in anchors:
        grp = [x for x in form_groups.get(kf.at[k, 'molecular_formula'], []) if x != k and kce[x] & kce[k]]
        if not grp or fp(k) is None:
            continue
        grp = grp[:400]
        sims = [(DataStructs.TanimotoSimilarity(fp(k), fp(x)) if fp(x) is not None else -1, x) for x in grp]
        s, r = max(sims)
        ce = sorted(kce[k] & kce[r])[0]
        pairs.append(dict(key_A=k, key_B=r, fam_A=f, fam_B=fam(kf.at[r, 'normalized_smiles']), tanimoto=s, ce=ce,
                          smiles_A=kf.at[k, 'normalized_smiles'], smiles_B=kf.at[r, 'normalized_smiles'],
                          formula=kf.at[k, 'molecular_formula']))
        if len(pairs) >= int(n_anchors):
            break
    P = pd.DataFrame(pairs)
    P['fold'] = [int(hashlib.md5(f.encode()).hexdigest(), 16) % 5 for f in P.fam_A]
    fold_of = dict(zip(P.fam_A, P.fold))
    P = P[[fold_of.get(fb, fa) == fa for fb, fa in zip(P.fam_B, P.fold)]].reset_index(drop=True)
    # one spectrum per side at the shared CE (first row), peaks from train.parquet
    rows = []
    for r in P.itertuples():
        for side in 'AB':
            k = getattr(r, f'key_{side}')
            g = E[(E.key == k) & (E.ce == r.ce)]
            rows.append((r.Index, side, int(g['index'].iloc[0])))
    want = sorted({x[2] for x in rows})
    pf = pq.ParquetFile('/home/user/data/comp/train.parquet')
    cols = ['ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'adduct', 'ionization_mode', 'instrument_type',
            'collision_energy_ev', 'collision_energy_orig', 'collision_energy_orig_units']
    got, off = {}, 0
    ws = set(want)
    for rg in range(pf.num_row_groups):
        n = pf.metadata.row_group(rg).num_rows
        idx = [i for i in range(off, off + n) if i in ws]
        if idx:
            t = pf.read_row_group(rg, columns=cols).to_pandas()
            for i in idx:
                got[i] = t.iloc[i - off]
        off += n
    sim_in = []
    for pi, side, ri in rows:
        x = got[ri]; r = P.loc[pi]
        sp = dict(mz=[float(v) for v in x.ms2_mzs], it=[float(v) for v in x.ms2_normalized_intensities],
                  prec=float(x.precursor_mz), adduct=x.adduct, mode=x.ionization_mode, instrument=x.instrument_type,
                  ce_ev=[float(v) for v in np.atleast_1d(x.collision_energy_ev)], ce_orig=str(x.collision_energy_orig),
                  ce_units=x.collision_energy_orig_units)
        sim_in.append(dict(mid=f'p{pi}_{side}', cands=[r.smiles_A, r.smiles_B], spectra=[sp]))
    P.to_parquet(os.path.join(od, 'pairs.parquet'), index=False)
    json.dump(sim_in, open(os.path.join(od, 'sim_in.json'), 'w'))
    print(f'[build] anchors tried {len(anchors)}, pairs {len(P)} (families {P.fam_A.nunique()}, folds '
          f'{P.fold.value_counts().sort_index().tolist()}), examples {len(sim_in)}, median rival Tanimoto '
          f'{P.tanimoto.median():.2f}')


def featurise(spectra, d, a, b):
    st = dp.pair_stats(spectra, d['plan'], d['pred'][a], d['pred'][b])
    sa = np.nanmean([x for x in d['sims'].get(a, []) if x is not None] or [np.nan])
    sb = np.nanmean([x for x in d['sims'].get(b, []) if x is not None] or [np.nan])
    f = dict(sim_A=sa, sim_B=sb, **st)
    z = lambda v: 0.0 if v is None or not np.isfinite(v) else v
    f['d_sim'] = z(sb) - z(sa)
    f['d_sup'] = z(st['sup_B']) - z(st['sup_A'])
    f['d_supn'] = z(st['supn_B']) - z(st['supn_A'])
    f['l_ev'] = np.log1p(st['ev_B']) - np.log1p(st['ev_A'])
    f['l_nd'] = np.log1p(st['nd_B']) - np.log1p(st['nd_A'])
    f['max_sup'] = max(z(st['sup_A']), z(st['sup_B']))
    f['min_ev'] = np.log1p(min(st['ev_A'], st['ev_B']))
    return f


def rule_gl(f, emin=0.05, delta=0.10):
    ok = f['ev_A'] >= emin and f['ev_B'] >= emin and np.isfinite(f['sup_A'] if f['sup_A'] is not None else np.nan) \
        and np.isfinite(f['sup_B'] if f['sup_B'] is not None else np.nan)
    return bool(ok and f['sup_B'] - f['sup_A'] >= delta)


def examples(od):
    P = pd.read_parquet(os.path.join(od, 'pairs.parquet'))
    sim = {d['mid']: d for d in json.load(open(os.path.join(od, 'sim_in.json')))}
    pred = json.load(open(os.path.join(od, 'pred_gl.json')))
    rows = []
    for pi, r in P.iterrows():
        for side in 'AB':
            mid = f'p{pi}_{side}'
            d = pred.get(mid)
            if not d or r.smiles_A not in d['pred'] or r.smiles_B not in d['pred'] or d['pred'][r.smiles_A][0] is None \
                    or d['pred'][r.smiles_B][0] is None:
                continue
            # orientation: "A" = the candidate currently ranked first. Both orientations are emitted so the model is
            # symmetric; label y = 1 iff the second candidate is the truth.
            for first, second in ((r.smiles_A, r.smiles_B), (r.smiles_B, r.smiles_A)):
                f = featurise(sim[mid]['spectra'], d, first, second)
                truth = r.smiles_A if side == 'A' else r.smiles_B
                rows.append(dict(pair=pi, fold=r.fold, side=side, y=int(second == truth), **f))
    return pd.DataFrame(rows)


def fit(od):
    from sklearn.linear_model import LogisticRegression
    X = examples(od)
    X.to_parquet(os.path.join(od, 'examples.parquet'), index=False)
    print(f'[fit] examples {len(X)} from {X.pair.nunique()} pairs')
    acc = {'whole-spectrum sim': [], 'distinctive rule (GL)': [], 'pairwise logistic': []}
    for k in range(5):
        tr, te = X[X.fold != k], X[X.fold == k]
        m = LogisticRegression(C=1.0, max_iter=1000).fit(tr[FEATS], tr.y)
        p = m.predict_proba(te[FEATS])[:, 1]
        sim_pick = np.where(te.d_sim > 0, 1, np.where(te.d_sim < 0, 0, 0.5))
        acc['whole-spectrum sim'] += list(np.where(sim_pick == 0.5, 0.5, sim_pick == te.y))
        rp = np.array([rule_gl(r) for r in te.to_dict('records')])
        # rule: swap -> predicts second; no swap -> predicts first (accuracy on the decided subset reported too)
        acc['distinctive rule (GL)'] += list((rp.astype(int) == te.y).astype(float))
        acc['pairwise logistic'] += list(((p > 0.5).astype(int) == te.y).astype(float))
    for k_, v in acc.items():
        print(f'  {k_:24s} family-held-out accuracy {np.mean(v):.3f} (n={len(v)})')
    first = X[X.y == 0]
    print(f'  [note] by construction half of the examples have the truth second; the rule only says "swap" on '
          f'{np.mean([rule_gl(r) for r in X.to_dict("records")]):.3f} of examples')
    m = LogisticRegression(C=1.0, max_iter=1000).fit(X[FEATS], X.y)
    json.dump(dict(feats=FEATS, coef=m.coef_[0].tolist(), intercept=float(m.intercept_[0])),
              open(os.path.join(od, 'model.json'), 'w'), indent=1)
    print('  model', dict(zip(FEATS, np.round(m.coef_[0], 3))), 'b', round(float(m.intercept_[0]), 3))


def apply(od, dpk, base, lab, tag):
    M = json.load(open(os.path.join(od, 'model.json')))
    w, b = np.array(M['coef']), M['intercept']
    P = pd.read_parquet(os.path.join(dpk, 'pairs.parquet'))
    sim = {d['mid']: d for d in json.load(open(os.path.join(dpk, 'sim_in.json')))}
    pred = json.load(open(os.path.join(dpk, 'pred_gl.json')))
    S = pd.read_csv(base, dtype=str, keep_default_na=False)
    L = pd.read_csv(lab)
    if 'key' not in L:
        L['key'] = [cc.key(s) for s in L.smiles]
    T = dict(zip(L.molecule_id, L.key)); n = len(L)
    fam_col = 'family' if 'family' in L else 'src'
    F = dict(zip(L.molecule_id, L[fam_col].astype(str)))
    NP = dict(zip(L.molecule_id, L.np_group)) if 'np_group' in L else {}
    rows = []
    for r in P[P.reason == 'eligible'].itertuples(index=False):
        d = pred.get(r.molecule_id)
        if not d or r.A not in d['pred'] or r.B not in d['pred']:
            continue
        f = featurise(sim[r.molecule_id]['spectra'], d, r.A, r.B)
        pB = 1 / (1 + np.exp(-(np.dot(w, [f[x] for x in FEATS]) + b)))
        t = T.get(r.molecule_id)
        rows.append(dict(molecule_id=r.molecule_id, pB=pB, swap=pB > 0.5,
                         truth=('A' if t == r.key_A else 'B' if t == r.key_B else 'neither'),
                         family=F.get(r.molecule_id), np_group=NP.get(r.molecule_id, '')))
    D = pd.DataFrame(rows)
    sw = D[D.swap]
    wc, cw = int((sw.truth == 'B').sum()), int((sw.truth == 'A').sum())
    print(f'=== {tag}: eligible disputes {len(D)} (truth A {int((D.truth == "A").sum())}, B {int((D.truth == "B").sum())}, '
          f'neither {int((D.truth == "neither").sum())}) | swaps {len(sw)} | W->C {wc} C->W {cw} | '
          f'net dMRR over all {n} molecules {(wc - cw) * 0.5 / n:+.4f}')
    synth = D.family.str.contains('ALKYLAMINE|alkylamine|MULTIPLEX', case=False)
    o = D[~synth]; osw = o[o.swap]
    print(f'    outside alkylamine/MULTIPLEX: eligible {len(o)}, swaps {len(osw)}, W->C {int((osw.truth == "B").sum())} '
          f'C->W {int((osw.truth == "A").sum())}')
    if NP:
        for lab_, msk in (('NP-classified', D.np_group != 'unclassified (no NP class assigned)'),
                          ('unclassified', D.np_group == 'unclassified (no NP class assigned)')):
            s2 = D[msk & D.swap]
            print(f'    {lab_}: eligible {int(msk.sum())}, swaps {len(s2)}, W->C {int((s2.truth == "B").sum())} '
                  f'C->W {int((s2.truth == "A").sum())}')
    print(f'    ceiling: truth at rank 2 among eligible = {int((D.truth == "B").sum())} -> max whole-panel dMRR '
          f'{(D.truth == "B").sum() * 0.5 / n:+.4f}')
    D.to_csv(os.path.join(od, f'apply_{tag}.csv'), index=False)


if __name__ == '__main__':
    c = sys.argv[1]
    {'build': lambda: build(sys.argv[2], sys.argv[3]), 'fit': lambda: fit(sys.argv[2]),
     'apply': lambda: apply(*sys.argv[2:7])}[c]()
