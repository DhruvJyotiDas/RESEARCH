"""Paired library-retrieval benchmark (CPU only): reference-present vs reference-absent runs of the SAME query.

  build   library metadata incl. instrument, base-peak intensity, peak hash (m/z+intensity) and m/z-only hash
          (train minus enveda-180, notebook top_peaks, >= 3 peaks)                       -> /home/user/data/bench/lib_*
  count   eligible natural-product molecules, query acquisitions, independent references, families, dev/eval split
                                                                                         -> bench/queries.parquet
  hits    every reference hit (notebook direct-match filters, MIN_MATCH matched peaks) for each query spectrum against
          the library minus the query's own source acquisition and minus any copy of a query spectrum
                                                                                         -> bench/hits.parquet
  eval    per query x run (present / absent): leader, best score, runner-up, CE agreement; protection / flag counts

Definitions
  acquisition   spectra of one structure from one source library, one adduct, one instrument type (CE series)
  query         one acquisition per eligible molecule; instrument preference timsTOF > Q-TOF class; >= 2 distinct
                CEs; up to MAX_QUERY_SPECTRA spectra in base-peak order (as in the notebook)
  independent   a reference spectrum of the same competition key from a DIFFERENT source library whose peak list is
  reference     not a copy of any query spectrum (identical rounded peaks, or identical rounded m/z set)
  present run   library = all spectra minus the query's source-library spectra of the truth minus copies of the
                query spectra (copies are removed whatever key they carry)
  absent run    the present-run library minus EVERY spectrum whose competition key equals the truth's key
Competing structures are identical in both runs by construction (the absent run only drops truth-key rows).
Natural product = ik14 in the LOTUS/NPAtlas table (natural_products.parquet). Families = generic Murcko scaffold;
dev/eval split is by family (hash), so siblings and all replicates of a molecule stay on one side.
"""
import hashlib
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, '/home/user/kaggle_out/fork_as355/analog_src')
import analog_core as ac  # noqa: E402

D = '/home/user/data/bench'
TRAIN = '/home/user/data/comp/train.parquet'
NP = '/home/user/data/npkt/natural_products.parquet'
KEYS = '/home/user/data/bench/official_keys_bench.pkl'  # {smiles: key or None}; separate from dupaudit's cache
QTOF = {'QTOF', 'LC-ESI-QTOF', 'qTof', 'qtof', 'ToF', 'ESI-QTOF', 'LC-ESI-TOF', 'Q-TOF', 'q-tof'}
INST_RANK = lambda i: 0 if i == 'timsTOF' else (1 if i in QTOF else 9)  # noqa: E731


def _ce(ce):
    if ce is None:
        return ''
    v = sorted(set(c for c in np.atleast_1d(np.asarray(ce, float)).tolist() if c == c))
    return '/'.join(str(int(round(c))) for c in v)


def build():
    import pyarrow.parquet as pq
    os.makedirs(D, exist_ok=True)
    t0 = time.time()
    cols = ['ingest_lib', 'inchikey14', 'normalized_smiles', 'adduct', 'instrument_type', 'precursor_mz',
            'collision_energy_ev', 'base_peak_intensity', 'ms2_mzs', 'ms2_normalized_intensities']
    pf = pq.ParquetFile(TRAIN)
    meta, offs, mzl, itl = [], [0], [], []
    for g in range(pf.num_row_groups):
        df = pf.read_row_group(g, columns=cols).to_pandas()
        df = df[df.ingest_lib != 'enveda-180']
        for r in df.itertuples(index=False):
            m, i = ac.top_peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
            if len(m) < 3:
                continue
            ph = hashlib.blake2b(np.round(m, 3).tobytes() + np.round(i, 3).tobytes(), digest_size=8).hexdigest()
            mh = hashlib.blake2b(np.round(np.sort(m), 2).tobytes(), digest_size=8).hexdigest()
            meta.append((r.inchikey14, r.normalized_smiles, r.adduct, r.instrument_type, float(r.precursor_mz),
                         _ce(r.collision_energy_ev), float(r.base_peak_intensity or 0), r.ingest_lib, ph, mh))
            mzl.append(m); itl.append(i); offs.append(offs[-1] + len(m))
        del df
        print(f'[build] {g + 1}/{pf.num_row_groups} rows {len(meta):,} {time.time() - t0:.0f}s', flush=True)
    M = pd.DataFrame(meta, columns=['ik14', 'smiles', 'adduct', 'inst', 'prec', 'ce', 'bpi', 'lib', 'phash', 'mhash'])
    M.to_parquet(f'{D}/lib_meta.parquet', index=False)
    np.savez(f'{D}/lib_peaks.npz', off=np.array(offs, np.int64), mz=np.concatenate(mzl), it=np.concatenate(itl))
    print(f'[build] {len(M):,} spectra, {M.ik14.nunique():,} structures | {time.time() - t0:.0f}s', flush=True)


# ---------------------------------------------------------------- official competition key (verbatim logic)
def _official(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    global _TE
    if '_TE' not in globals():
        _TE = rdMolStandardize.TautomerEnumerator()
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        return Chem.MolToInchiKey(_TE.Canonicalize(mol))[:14]
    except (ValueError, RuntimeError, TypeError):
        return None


def official_keys(smiles):
    cache = pickle.load(open(KEYS, 'rb')) if os.path.exists(KEYS) else {}  # own cache, written only by bench.py
    todo = sorted(set(smiles) - set(cache))
    if todo:
        t0 = time.time()
        with Pool(4) as p:
            for s, k in zip(todo, p.imap(_official, todo, chunksize=64)):
                cache[s] = k
        pickle.dump(cache, open(KEYS, 'wb'))
        print(f'[keys] +{len(todo):,} official keys {time.time() - t0:.0f}s', flush=True)
    return {s: cache[s] for s in smiles}


def _scaffold(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog('rdApp.*')
    try:
        m = Chem.MolFromSmiles(smiles)
        g = MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(m))
        return Chem.MolToSmiles(g) or 'acyclic'
    except Exception:  # noqa: BLE001  (scaffold failure -> own family)
        return 'fail:' + smiles


# ---------------------------------------------------------------- counts + query selection
def count():
    M = pd.read_parquet(f'{D}/lib_meta.parquet')
    N = pd.read_parquet(NP, columns=['ik14', 'in_lotus', 'in_npatlas'])
    npk = set(N[N.in_lotus | N.in_npatlas].ik14)
    M['row'] = np.arange(len(M))
    M['np'] = M.ik14.isin(npk)
    ok_add = M.adduct.isin(ac.ADDUCT_MASS)
    print(f'library spectra {len(M):,} | structures {M.ik14.nunique():,} | NP structures {M[M.np].ik14.nunique():,}')
    A = (M[M.np & ok_add].groupby(['ik14', 'lib', 'adduct', 'inst'])
         .agg(n=('row', 'size'), nce=('ce', 'nunique'), rows=('row', list)).reset_index())
    A['irank'] = A.inst.map(INST_RANK)
    Q = A[(A.irank < 9) & (A.nce >= 2)].copy()
    print(f'NP acquisitions (ik14 x lib x adduct x instrument): {len(A):,}; query-eligible (timsTOF / Q-TOF class, '
          f'>= 2 CEs): {len(Q):,} on {Q.ik14.nunique():,} structures')
    # independent references: same ik14 & adduct, different library, not a copy of a query spectrum
    by_key = {k: g for k, g in M[M.np & ok_add].groupby('ik14')}
    out = []
    Q = Q.sort_values(['irank', 'nce', 'n'], ascending=[True, False, False])
    for k, g in Q.groupby('ik14', sort=False):
        q = g.iloc[0]
        qr = M.loc[q.rows]
        qh, qm = set(qr.phash), set(qr.mhash)
        R = by_key[k]
        R = R[(R.lib != q.lib) & (R.adduct == q.adduct) & ~R.phash.isin(qh) & ~R.mhash.isin(qm)]
        ncopy = int(((by_key[k].lib != q.lib) & (by_key[k].phash.isin(qh) | by_key[k].mhash.isin(qm))).sum())
        if len(R) == 0:
            continue
        # test-like query: one spectrum per distinct CE (highest base peak), at most 3 CEs (lowest, middle, highest)
        pc = qr.sort_values('bpi', ascending=False).drop_duplicates('ce')
        pc = pc.assign(c0=[float(c.split('/')[0]) if c else np.nan for c in pc.ce]).sort_values('c0')
        if len(pc) > 3:
            pc = pc.iloc[[0, len(pc) // 2, len(pc) - 1]]
        out.append(dict(ik14=k, smiles=qr.smiles.iloc[0], q_lib=q.lib, q_adduct=q.adduct, q_inst=q.inst,
                        q_n=len(pc), q_nce=int(q.nce), q_ces='|'.join(pc.ce), q_rows=[int(x) for x in pc.row],
                        q_rows_all=list(q.rows), ref_n=len(R),
                        ref_acq=int(R[['lib', 'inst']].drop_duplicates().shape[0]), ref_libs=int(R.lib.nunique()),
                        ref_unique_peaks=int(R.phash.nunique()), copies_dropped=ncopy,
                        ref_inst='/'.join(sorted(R.inst.astype(str).unique()))))
    E = pd.DataFrame(out)
    sm = E.smiles.tolist()
    with Pool(4) as p:
        E['family'] = p.map(_scaffold, sm, chunksize=64)
    keys = official_keys(sm)
    E['key'] = E.smiles.map(keys)
    E = E[E.key.notna()]
    E['split'] = ['eval' if int(hashlib.md5(f.encode()).hexdigest(), 16) % 2 else 'dev' for f in E.family]
    E.to_parquet(f'{D}/queries.parquet', index=False)
    print(f'eligible NP molecules {len(E):,} | distinct families {E.family.nunique():,} | '
          f'dev {int((E.split == "dev").sum()):,} / eval {int((E.split == "eval").sum()):,} '
          f'(families {E[E.split == "dev"].family.nunique():,} / {E[E.split == "eval"].family.nunique():,})')
    print(f'query instrument: {E.q_inst.value_counts().to_dict()} | query adduct: {E.q_adduct.value_counts().to_dict()}')
    print(f'query spectra used per molecule (<= 3 CEs): {E.q_n.value_counts().sort_index().to_dict()} | '
          f'distinct CEs in source acquisition: median {E.q_nce.median():.0f}')
    print(f'independent reference spectra {int(E.ref_n.sum()):,} (unique peak lists {int(E.ref_unique_peaks.sum()):,}); '
          f'independent acquisitions (lib x instrument) {int(E.ref_acq.sum()):,}; molecules with refs in >= 2 other '
          f'libraries {int((E.ref_libs >= 2).sum()):,}; cross-library copies of query spectra dropped '
          f'{int(E.copies_dropped.sum()):,} on {int((E.copies_dropped > 0).sum()):,} molecules')
    print(f'query library: {E.q_lib.value_counts().to_dict()}')


# ---------------------------------------------------------------- hits
_G = {}


def _init():
    M = pd.read_parquet(f'{D}/lib_meta.parquet', columns=['ik14', 'smiles', 'adduct', 'prec', 'lib', 'phash', 'mhash'])
    z = np.load(f'{D}/lib_peaks.npz')
    us = M.drop_duplicates('ik14')
    mass = dict(zip(us.ik14, ac.struct_masses(us.smiles.tolist())))
    by_add = {}
    prec = M.prec.to_numpy()
    for a, g in M.groupby('adduct').groups.items():
        rows = np.asarray(g)
        rows = rows[np.argsort(prec[rows])]
        by_add[a] = (rows, prec[rows])
    _G.update(M=M, off=z['off'], MZ=z['mz'], IT=z['it'], rmass=M.ik14.map(mass).to_numpy(), prec=prec,
              by_add=by_add, ph=M.phash.to_numpy(), mh=M.mhash.to_numpy(), ik=M.ik14.to_numpy(),
              lib=M.lib.to_numpy(), bpi=pd.read_parquet(f'{D}/lib_meta.parquet', columns=['bpi']).bpi.to_numpy())


def _hits_one(q):
    G = _G
    rows_q = np.asarray(q['q_rows'])
    rows_q = rows_q[np.argsort(-G['bpi'][rows_q], kind='stable')][:ac.MAX_QUERY_SPECTRA]
    rows_all = np.asarray(q['q_rows_all'])
    qh, qm = set(G['ph'][rows_all]), set(G['mh'][rows_all])     # copies of ANY spectrum of the query acquisition
    out = []
    for qi, r0 in enumerate(rows_q):
        adduct = q['q_adduct']
        p = G['prec'][r0]
        qmz, qit = G['MZ'][G['off'][r0]:G['off'][r0 + 1]], G['IT'][G['off'][r0]:G['off'][r0 + 1]]
        mt = p - ac.ADDUCT_MASS[adduct]
        rows, precs = G['by_add'][adduct]
        lo, hi = np.searchsorted(precs, [p - ac.PREC_TOL, p + ac.PREC_TOL])
        for r in rows[lo:hi]:
            if G['ph'][r] in qh or G['mh'][r] in qm:          # copies of a query spectrum (any key): both runs
                continue
            if G['ik'][r] == q['ik14'] and G['lib'][r] == q['q_lib']:   # the query's own source acquisition
                continue
            if not abs(mt - G['rmass'][r]) <= max(0.006, 1e-5 * mt):
                continue
            sc, nm = ac.modcos(qmz, qit, G['MZ'][G['off'][r]:G['off'][r + 1]], G['IT'][G['off'][r]:G['off'][r + 1]],
                               p - G['prec'][r], ac.FRAG_TOL)
            if nm >= ac.MIN_MATCH:
                npk = min(len(qmz), G['off'][r + 1] - G['off'][r])
                out.append((q['ik14'], qi, len(rows_q), int(r), float(sc), int(nm), bool(sc >= 0.995 and nm >= 0.9 * npk)))
    return out


def hits():
    E = pd.read_parquet(f'{D}/queries.parquet')
    t0 = time.time()
    recs = E[['ik14', 'q_adduct', 'q_lib', 'q_rows', 'q_rows_all']].to_dict('records')
    out = []
    with Pool(4, initializer=_init) as p:
        for i, o in enumerate(p.imap_unordered(_hits_one, recs, chunksize=8)):
            out.extend(o)
            if (i + 1) % 1000 == 0:
                print(f'[hits] {i + 1:,}/{len(recs):,} {time.time() - t0:.0f}s', flush=True)
    H = pd.DataFrame(out, columns=['ik14', 'qi', 'nq', 'row', 'score', 'nm', 'near_copy'])
    M = pd.read_parquet(f'{D}/lib_meta.parquet', columns=['ik14', 'smiles', 'lib', 'phash', 'ce'])
    H = H.join(M.rename(columns={'ik14': 'r_ik14'}), on='row')
    keys = official_keys(H.smiles.unique().tolist())
    H['r_key'] = H.smiles.map(keys)
    H.to_parquet(f'{D}/hits.parquet', index=False)
    print(f'[hits] queries {len(E):,}, with >= 1 hit {H.ik14.nunique():,}, hits {len(H):,} | {time.time() - t0:.0f}s')


# ---------------------------------------------------------------- evaluation
def leader_table(H, truth, nq):
    """Per query: leader structure, best score, runner-up, CE agreement. H: hits of the run (key column 'k')."""
    rows = []
    for q, h in H.groupby('q'):
        h = h[h.score >= ac.MIN_SCORE].sort_values('score', ascending=False).drop_duplicates(['qi', 'phash', 'k'])
        if not len(h):
            continue
        pk = h.groupby('k').score.max().sort_values(ascending=False)
        L = pk.index[0]
        top = h.drop_duplicates('qi')                      # top structure of each query spectrum (score desc)
        n_valid = len(top)
        support = int((top.k == L).sum())
        rows.append(dict(q=q, leader=L, s1=float(pk.iloc[0]), runner=pk.index[1] if len(pk) > 1 else None,
                         s2=float(pk.iloc[1]) if len(pk) > 1 else np.nan, n_keys=len(pk), nq=nq[q],
                         n_valid=n_valid, support=support,
                         agree=bool(n_valid >= 2 and support == n_valid),
                         sfrac=support / nq[q], correct=bool(L == truth[q]),
                         truth_rank=(list(pk.index).index(truth[q]) + 1) if truth[q] in pk.index else None))
    T = pd.DataFrame(rows)
    T['gap'] = (T.s1 - T.s2).fillna(T.s1)
    return T


def auc(pos, neg):
    """P(score_pos > score_neg) + 0.5 P(tie)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return np.nan
    allv = np.concatenate([pos, neg])
    r = pd.Series(allv).rank().to_numpy()
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def boot_auc_diff(c, w, fa, fb, fam_c, fam_w, n=2000, seed=0):
    """Family-clustered bootstrap of AUC(fa) - AUC(fb) for correct (c) vs wrong (w) leaders."""
    rng = np.random.default_rng(seed)
    fams = np.array(sorted(set(fam_c) | set(fam_w)))
    ic = pd.Series(np.arange(len(c))).groupby(np.asarray(fam_c)).apply(list).to_dict()
    iw = pd.Series(np.arange(len(w))).groupby(np.asarray(fam_w)).apply(list).to_dict()
    out = []
    for _ in range(n):
        f = rng.choice(fams, len(fams))
        sc = [x for k in f for x in ic.get(k, [])]
        sw = [x for k in f for x in iw.get(k, [])]
        if not sc or not sw:
            continue
        out.append(auc(c[fa][sc], w[fa][sw]) - auc(c[fb][sc], w[fb][sw]))
    return np.percentile(out, [2.5, 97.5])


def rule_counts(t, flag, run):
    """t: leader table of one run; flag: boolean Series (True = leader flagged). Swap ranks 1-2 when flagged."""
    f = flag.to_numpy()
    cor = t.correct.to_numpy()
    has_r = t.runner.notna().to_numpy()
    r_win = t.runner_is_truth.to_numpy()
    d = np.where(f & cor & has_r, -0.5, 0.0) + np.where(f & r_win, 0.5, 0.0)
    return dict(run=run, leaders=len(t), correct=int(cor.sum()), protected_correct=int((~f & cor).sum()),
                flagged_correct=int((f & cor).sum()), wrong=int((~cor).sum()), flagged_wrong=int((f & ~cor).sum()),
                protected_wrong=int((~f & ~cor).sum()), challenger_wins=int((f & r_win).sum()),
                d_sum=float(d.sum()))


def panel_gain(rules):
    """Reference-absent evidence on the real 0.521 lists (v1/v2/v4 panels: truths excluded from the library).
    For each rule: when the panel's direct leader sits at rank 1 of the base list and the rule flags it, swap
    ranks 1 and 2 and score with the official metric. Already-inspected panels: an estimate, not held-out."""
    import ambig
    import dupaudit as da
    K = '/home/user/kaggle_out'
    panels = [('v1', '/home/user/data/v1_base_abl1_submission.csv', '/home/user/data/pseudo_labels_v1.csv', f'{K}/v1fix2_log'),
              ('v2', '/home/user/data/v2_base_abl1.csv', '/home/user/data/pseudo_labels_v2.csv', f'{K}/v2fix_log'),
              ('v4', '/home/user/data/v4_base_abl1.csv', '/home/user/data/pseudo_labels_v4.csv', f'{K}/v4_log')]
    out = {}
    for tag, base, lab, log in panels:
        P = da.Panel(tag, base, lab, log)
        H = pd.read_parquet(f'/home/user/data/amb/hits_{tag}.parquet')
        keys = official_keys(H.smiles.unique().tolist())
        H['k'] = H.smiles.map(keys).fillna('ik:' + H.ik14)
        H = H.rename(columns={'molecule_id': 'q'})
        Q = ambig.qspecs_of(f'/home/user/data/pseudo_panels/{tag}/pseudo_test.parquet')
        nq = {m: min(len(v), ac.MAX_QUERY_SPECTRA) for m, v in Q.items()}
        truth = {m: next(iter(P.truth[m][0])) for m in P.mols}
        T = leader_table(H, truth, nq)
        T = T[T.q.isin(P.mols)]
        r0 = P.ranks(P.lists)
        res = {}
        for name, rule in rules.items():
            fl = set(T.q[rule(T)])
            lists1 = {}
            for m in P.mols:
                lst = P.lists[m]
                if m in fl and lst and da.okey(lst[0]) == T.set_index('q').leader.get(m) and len(lst) > 1:
                    lst = [lst[1], lst[0]] + lst[2:]
                lists1[m] = lst
            r1 = P.ranks(lists1)
            d = np.array([da.rr(r1[m]) - da.rr(r0[m]) for m in P.mols])
            syn = np.array([P.syn[m] for m in P.mols])
            res[name] = dict(n=len(P.mols), leaders=len(T), flagged=len(fl), changed=int((d != 0).sum()),
                             up=int((d > 0).sum()), down=int((d < 0).sum()), d_per_query=float(d.mean()),
                             d_nonsyn=float(d[~syn].sum() / len(d)), lib_leader_correct=int(T.correct.sum()))
        out[tag] = res
        print(f'  panel {tag} (n {len(P.mols)}, direct leaders {len(T)}, leader correct {int(T.correct.sum())}): '
              + ' | '.join(f'{k}: flagged {v["flagged"]}, up {v["up"]}, down {v["down"]}, dRR/query '
                           f'{v["d_per_query"]:+.4f} (non-syn {v["d_nonsyn"]:+.4f})' for k, v in res.items()))
    return out


def evaluate():
    import json
    E = pd.read_parquet(f'{D}/queries.parquet').set_index('ik14')
    H = pd.read_parquet(f'{D}/hits.parquet').rename(columns={'ik14': 'q'})
    H['k'] = H.r_key.fillna('ik:' + H.r_ik14)
    truth = E.key.to_dict()
    H['is_truth'] = H.k == H.q.map(truth)
    nq = E.q_n.to_dict()
    nc = H[H.near_copy]
    print(f'near-copies (score >= 0.995 and >= 90% of peaks matched) removed from both runs: {len(nc):,} hits on '
          f'{nc.q.nunique():,} queries; of which truth-key {int(nc.is_truth.sum()):,} on {nc[nc.is_truth].q.nunique():,}')
    H = H[~H.near_copy]
    T = {}
    for run in ('present', 'absent'):
        Hr = H if run == 'present' else H[~H.is_truth]
        t = leader_table(Hr, truth, nq).merge(E[['split', 'family', 'q_inst', 'q_lib']], left_on='q', right_index=True)
        t['runner_is_truth'] = t.runner == t.q.map(truth)
        T[run] = t
        t.to_parquet(f'{D}/leaders_{run}.parquet', index=False)
    res = {}
    # ---- thresholds fixed on dev, present run: score rule protects the same share of correct leaders as CE agreement
    dv = T['present'][(T['present'].split == 'dev') & (T['present'].nq >= 2)]
    pi = dv[dv.correct].agree.mean()
    t_s1 = float(np.quantile(dv[dv.correct].s1, 1 - pi))
    t_gap = float(np.quantile(dv[dv.correct].gap, 1 - pi))
    rules = {'agree': lambda t: ~t.agree, f's1<{t_s1:.3f}': lambda t: t.s1 < t_s1,
             f'gap<{t_gap:.3f}': lambda t: t.gap < t_gap}
    print(f'dev: CE agreement protects {pi:.3f} of correct leaders; equal-protection thresholds s1 {t_s1:.3f}, '
          f'gap {t_gap:.3f}')
    res['thresholds'] = dict(pi=float(pi), s1=t_s1, gap=t_gap)
    for split in ('dev', 'eval'):
        n_all = int((E.split == split).sum())
        P, A = (T[r][T[r].split == split] for r in ('present', 'absent'))
        Pm, Am = P.set_index('q'), A.set_index('q')
        qs = E.index[E.split == split]
        diff = sum(1 for q in qs if Pm.leader.get(q) != Am.leader.get(q))
        R = res.setdefault(split, {})
        R['counts'] = dict(eligible=n_all, families=int(E[E.split == split].family.nunique()),
                           leader_present=len(P), leader_absent=len(A), top_differs=diff,
                           present_correct=int(P.correct.sum()), present_truth_rank2=int((P.truth_rank == 2).sum()))
        print(f'\n=================== {split}: eligible {n_all:,} (families {R["counts"]["families"]})')
        print(f'  direct leader (score >= {ac.MIN_SCORE}): present {len(P):,} | absent {len(A):,}; top guess differs '
              f'between runs {diff:,}/{n_all:,}')
        print(f'  present: leader correct {int(P.correct.sum()):,}/{len(P):,}, truth runner-up '
              f'{int((P.truth_rank == 2).sum())}, truth among hits at all {int(P.truth_rank.notna().sum())}; '
              f'absent leader correct {int(A.correct.sum())} (0 by construction)')
        assert not A.correct.any()
        Pq, Aq = P[P.nq >= 2], A[A.nq >= 2]
        c, w = Pq[Pq.correct].reset_index(drop=True), Pq[~Pq.correct].reset_index(drop=True)
        wa = pd.concat([w, Aq], ignore_index=True)
        print(f'  discrimination on the same queries (>= 2 query spectra): present correct {len(c)}, present wrong '
              f'{len(w)}, absent wrong {len(Aq)}')
        print(f'    {"feature":8s} {"AUC present":>11s} {"AUC vs wrong of both runs":>26s}')
        R['auc'] = {}
        for f in ('s1', 'gap', 'support', 'agree'):
            R['auc'][f] = (auc(c[f], w[f]), auc(c[f], wa[f]))
            print(f'    {f:8s} {R["auc"][f][0]:11.3f} {R["auc"][f][1]:26.3f}')
        for fa, fb in (('support', 's1'), ('agree', 's1')):
            ci = boot_auc_diff(c, w, fa, fb, c.family.to_numpy(), w.family.to_numpy())
            cia = boot_auc_diff(c, wa, fa, fb, c.family.to_numpy(), wa.family.to_numpy())
            R['auc'][f'{fa}-{fb}'] = dict(present=[float(R['auc'][fa][0] - R['auc'][fb][0]), *map(float, ci)],
                                          both=[float(R['auc'][fa][1] - R['auc'][fb][1]), *map(float, cia)])
            print(f'    AUC({fa}) - AUC({fb}): present {R["auc"][fa][0] - R["auc"][fb][0]:+.3f} '
                  f'[{ci[0]:+.3f}, {ci[1]:+.3f}] | both runs {R["auc"][fa][1] - R["auc"][fb][1]:+.3f} '
                  f'[{cia[0]:+.3f}, {cia[1]:+.3f}] (family bootstrap)')
        R['rules'] = {}
        print(f'  rules (flag -> swap ranks 1-2 of the library list), all leaders of the split:')
        for name, rule in rules.items():
            for run, t in (('present', P), ('absent', A)):
                rc = rule_counts(t, rule(t), run)
                rc['d_per_query'] = rc['d_sum'] / n_all
                R['rules'][f'{name}|{run}'] = rc
                print(f'    {name:10s} {run:7s} leaders {rc["leaders"]:5d} | correct {rc["correct"]:5d}: protected '
                      f'{rc["protected_correct"]:5d} flagged {rc["flagged_correct"]:4d} | wrong {rc["wrong"]:5d}: '
                      f'flagged {rc["flagged_wrong"]:5d} protected {rc["protected_wrong"]:5d} | challenger wins '
                      f'{rc["challenger_wins"]:4d} | dRR/query {rc["d_per_query"]:+.4f}')
        # per instrument (timsTOF vs Q-TOF class) on eval only
        if split == 'eval':
            for inst, g in Pq.groupby(Pq.q_inst == 'timsTOF'):
                cc_, ww_ = g[g.correct], g[~g.correct]
                print(f'    query {"timsTOF" if inst else "Q-TOF class"}: correct {len(cc_)}, wrong {len(ww_)}, '
                      f'AUC s1 {auc(cc_.s1, ww_.s1):.3f}, support {auc(cc_.support, ww_.support):.3f}')
    print('\n  reference-absent evidence on the real 0.521 lists (swap ranks 1-2 when the flagged leader is at rank 1):')
    res['panels'] = panel_gain(rules)
    # ---- break-even share of reference-present molecules (eval rules x panel absent gains, mean over panels)
    print('\n  break-even: net(p) = p * dRR_present(eval) + (1 - p) * dRR_absent; absent from the library-only '
          'benchmark (0 by construction) and from the panels (mean of v1/v2/v4)')
    for name in rules:
        dp = res['eval']['rules'][f'{name}|present']['d_per_query']
        da_b = res['eval']['rules'][f'{name}|absent']['d_per_query']
        da_p = float(np.mean([res['panels'][t][name]['d_per_query'] for t in res['panels']]))
        be = (da_p / (da_p - dp)) if (dp < 0 < da_p) else None
        res.setdefault('breakeven', {})[name] = dict(d_present=dp, d_absent_bench=da_b, d_absent_panels=da_p, p=be)
        print(f'    {name:10s} present {dp:+.4f} | absent bench {da_b:+.4f} | absent panels {da_p:+.4f} | '
              f'break-even present share {"n/a" if be is None else f"{be:.3f}"}')
    json.dump(res, open(f'{D}/results.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    {'build': build, 'count': count, 'hits': hits, 'eval': evaluate}[sys.argv[1]]()
