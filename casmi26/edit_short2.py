"""Edit-shortlist experiment on REAL omissions of the 0.521 lists (v1/v2/v4), competition matching key (CPU only).

  freq   python edit_short2.py freq          edit frequencies from 1,500 training scaffold families, EXCLUDING every
                                             generic Murcko family (and structure) of any v1/v2/v4 truth
  run    python edit_short2.py run           generate (cached per seed), rank, report

Seeds: first 5 distinct COMPETITION keys of the 0.521 list (natural); masked = truth-key entries removed from the list
first (simulated omission, reported separately; only molecules whose truth WAS in the top 25).
Natural set = molecules whose truth (competition key, metric gate) is absent from the 0.521 top 25.
Children: edit_shortlist.neighbours_desc (2-switch A/B edits); children whose InChIKey14 is already in the top 25 are
dropped (not new). Truth matching uses the competition key: InChIKey14 equality, or - because tautomers share the
heavy-atom connectivity - the exact official key computed for children with the truth's heavy-atom skeleton.
Parents are counted as distinct competition keys among the seeds. Rankings (higher = better):
  base     -log(best parent rank) + 0.01 * Tanimoto(child, that parent)        (== parent rank, then Tanimoto)
  +par     base + log(number of distinct parent structures generating the child)
  +freq    +par + edit log-odds log((support + 1) / (seen + 2)) of the child's best descriptor (family-held-out)
"""
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

import dupaudit as da
from edit_shortlist import fam, neighbours_desc

RDLogger.DisableLog('rdApp.*')
D = '/home/user/data/es2'
K = '/home/user/kaggle_out'
PANELS = [('v1', '/home/user/data/v1_base_abl1_submission.csv', '/home/user/data/pseudo_labels_v1.csv', f'{K}/v1fix2_log'),
          ('v2', '/home/user/data/v2_base_abl1.csv', '/home/user/data/pseudo_labels_v2.csv', f'{K}/v2fix_log'),
          ('v4', '/home/user/data/v4_base_abl1.csv', '/home/user/data/pseudo_labels_v4.csv', f'{K}/v4_log')]
NBC = f'{D}/nb_cache.pkl'          # own cache: {seed smiles: {ik14: (smiles, descriptor)}}
SKS = (10, 50, 100)


def skeleton(smi):
    """Heavy-atom connectivity with elements, no bond orders / aromaticity / H / charge (tautomer-invariant)."""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    rw = Chem.RWMol(m)
    for b in rw.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE); b.SetIsAromatic(False)
    for a in rw.GetAtoms():
        a.SetIsAromatic(False); a.SetFormalCharge(0); a.SetNoImplicit(True); a.SetNumExplicitHs(0)
    try:
        return Chem.MolToSmiles(rw.GetMol(), canonical=True)
    except Exception:  # noqa: BLE001
        return None


def truth_families():
    fams, iks = set(), set()
    for _, _, lab, _ in PANELS:
        L = pd.read_csv(lab)
        for s in L.smiles:
            for c in str(s).split(','):
                f = fam(c)
                if f:
                    fams.add(f)
                m = Chem.MolFromSmiles(c)
                if m is not None:
                    iks.add(Chem.MolToInchiKey(m)[:14])
    return fams, iks


def freq():
    import pyarrow.parquet as pq
    os.makedirs(D, exist_ok=True)
    t0 = time.time()
    fams_ex, iks_ex = truth_families()
    T = pq.read_table('/home/user/data/comp/train.parquet', columns=['inchikey14', 'normalized_smiles']).to_pandas()
    T = T.drop_duplicates('inchikey14')
    observed = set(T.inchikey14)
    T = T[~T.inchikey14.isin(iks_ex)].sample(frac=1.0, random_state=0)
    T = T[T.normalized_smiles.str.len() <= 90]
    with Pool(4) as p:
        T['fam'] = p.map(fam, T.normalized_smiles.tolist(), chunksize=256)
    n0 = T.fam.nunique()
    T = T.dropna(subset=['fam'])
    T = T[~T.fam.isin(fams_ex)]
    P = T.drop_duplicates('fam').head(1500)
    print(f'[freq] eval truth families excluded {len(fams_ex):,} (train families before {n0:,}, after '
          f'{T.fam.nunique():,}); sampled {len(P)} | {time.time() - t0:.0f}s', flush=True)
    with Pool(4) as p:
        NB = dict(p.imap_unordered(neighbours_desc, P.normalized_smiles.tolist(), chunksize=2))
    fam_of = dict(zip(P.normalized_smiles, P.fam))
    seen, sup = {}, {}
    for s, nb in NB.items():
        f = fam_of[s]
        for k, (_, d) in nb.items():
            seen.setdefault(d, set()).add(f)
            if k in observed:
                sup.setdefault(d, set()).add(f)
    F = pd.DataFrame({'desc': list(seen), 'seen': [len(seen[d]) for d in seen],
                      'support': [len(sup.get(d, ())) for d in seen]})
    F.to_parquet(f'{D}/freq_famheldout.parquet', index=False)
    print(f'[freq] descriptors {len(F):,}, with support {(F.support > 0).sum():,} | {time.time() - t0:.0f}s', flush=True)


def fp(s):
    m = Chem.MolFromSmiles(s)
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) if m is not None else None


def seeds_for(P, m, mask):
    tk = P.truth[m][0]
    out, seen = [], set()
    for s in P.lists[m]:
        k = da.okey(s)
        if k is None or k in seen or (mask and k in tk):
            continue
        seen.add(k); out.append((s, k))
    return out[:5]


def _ok(s):
    return s, da._official(s)


def run():
    t0 = time.time()
    F = pd.read_parquet(f'{D}/freq_famheldout.parquet').set_index('desc')
    lo = np.log((F.support + 1) / (F.seen + 2)).to_dict()
    prior = float(np.log(1 / 2))
    nb = pickle.load(open(NBC, 'rb')) if os.path.exists(NBC) else {}
    panels = [(t, da.Panel(t, b, lab, log)) for t, b, lab, log in PANELS]
    jobs = []
    for tag, P in panels:
        r0 = P.ranks(P.lists)
        for m in P.mols:
            mode = 'natural' if r0[m] is None else 'masked'
            jobs.append((tag, P, m, mode, seeds_for(P, m, mode == 'masked')))
    todo = sorted({s for j in jobs for s, _ in j[4]} - set(nb))
    print(f'[run] molecules {len(jobs)}, seeds to generate {len(todo):,} (cached {len(nb):,})', flush=True)
    if todo:
        with Pool(4) as p:
            for i, (s, o) in enumerate(p.imap_unordered(neighbours_desc, todo, chunksize=2)):
                nb[s] = o
                if (i + 1) % 200 == 0:
                    print(f'[gen] {i + 1:,}/{len(todo):,} {time.time() - t0:.0f}s', flush=True)
                    pickle.dump(nb, open(NBC, 'wb'))
        pickle.dump(nb, open(NBC, 'wb'))
    rows, tcache = [], {}
    sk_need = []
    for tag, P, m, mode, sd in jobs:
        acc = P.truth[m][0]
        listik14 = set()
        for s in P.lists[m]:
            if mode == 'masked' and da.okey(s) in acc:      # simulated omission: the truth is not "already listed"
                continue
            mm = Chem.MolFromSmiles(s)
            if mm is not None:
                listik14.add(Chem.MolToInchiKey(mm)[:14])
        agg = {}
        for r, (s, k) in enumerate(sd, 1):
            for ck, (cs, d) in nb.get(s, {}).items():
                if ck in listik14:
                    continue
                a = agg.setdefault(ck, dict(smiles=cs, rank=r, parents=set(), descs=set()))
                a['parents'].add(k); a['descs'].add(d)
        sfp = [fp(s) for s, _ in sd]
        for ck, a in agg.items():
            f = fp(a['smiles'])
            p0 = sfp[a['rank'] - 1]
            sim = DataStructs.TanimotoSimilarity(f, p0) if f is not None and p0 is not None else 0.0
            rows.append((tag, m, mode, ck, a['smiles'], a['rank'], sim, len(a['parents']),
                         max(lo.get(d, prior) for d in a['descs'])))
    E = pd.DataFrame(rows, columns=['tag', 'molecule_id', 'mode', 'ik14', 'smiles', 'prank', 'sim', 'n_par', 'edit_lo'])
    print(f'[run] edits {len(E):,} | {time.time() - t0:.0f}s', flush=True)
    # ---- truth matching with the competition key
    info = {}
    labs = {t: pd.read_csv(lab).set_index('molecule_id') for t, _, lab, _ in PANELS}
    for tag, P, m, mode, sd in jobs:
        acc = P.truth[m][0]
        tsk, tik = set(), set()
        L = labs[tag]
        for c in str(L.smiles[m]).split(','):
            mm = Chem.MolFromSmiles(c)
            if mm is not None:
                tik.add(Chem.MolToInchiKey(mm)[:14]); tsk.add(skeleton(c))
        info[(tag, m)] = (acc, tsk, tik, P.syn[m], len(sd))
    E['is_truth'] = [ik in info[(t, mm)][2] for t, mm, ik in zip(E.tag, E.molecule_id, E.ik14)]
    with Pool(4) as p:
        sks = p.map(skeleton, E.smiles.tolist(), chunksize=512)
    E['sk'] = sks
    cand = E[np.array([sk in info[(t, mm)][1] for t, mm, sk in zip(E.tag, E.molecule_id, E.sk)]) & ~E.is_truth.to_numpy()]
    print(f'[run] skeleton matches needing the exact key {len(cand):,} | {time.time() - t0:.0f}s', flush=True)
    with Pool(4) as p:
        ok = dict(p.map(_ok, cand.smiles.unique().tolist(), chunksize=16))
    E.loc[cand.index, 'is_truth'] = [ok[s] in info[(t, mm)][0] for s, t, mm in zip(cand.smiles, cand.tag, cand.molecule_id)]
    E['s_base'] = -np.log(E.prank) + 0.01 * E.sim
    E['s_par'] = E.s_base + np.log(E.n_par)
    E['s_freq'] = E.s_par + E.edit_lo
    for s in ('s_base', 's_par', 's_freq'):
        E['r_' + s[2:]] = E.groupby(['tag', 'molecule_id'])[s].rank(ascending=False, method='first')
    E.drop(columns=['sk']).to_parquet(f'{D}/edits.parquet', index=False)
    report(E, info, jobs)


def report(E, info, jobs):
    M = pd.DataFrame([(t, m, mode, info[(t, m)][3], info[(t, m)][4]) for t, P, m, mode, sd in jobs],
                     columns=['tag', 'molecule_id', 'mode', 'syn', 'n_seeds'])
    T = E[E.is_truth].groupby(['tag', 'molecule_id']).agg(r_base=('r_base', 'min'), r_par=('r_par', 'min'),
                                                         r_freq=('r_freq', 'min'), n_par=('n_par', 'max'))
    M = M.merge(T, left_on=['tag', 'molecule_id'], right_index=True, how='left')
    ne = E.groupby(['tag', 'molecule_id']).size().rename('n_edits')
    M = M.merge(ne, left_on=['tag', 'molecule_id'], right_index=True, how='left')
    M.to_csv(f'{D}/molecules.csv', index=False)
    for mode in ('natural', 'masked'):
        print(f'\n===== {mode.upper()} ' + ('(truth absent from the 0.521 top 25: real omissions)' if mode == 'natural'
                                            else '(truth WAS in the top 25; removed before seeding: simulated)'))
        for tag in ('v1', 'v2', 'v4', 'all'):
            for scope, sub in (('all', None), ('non-syn', False)):
                g = M[(M['mode'] == mode) & ((M.tag == tag) if tag != 'all' else True)]
                if sub is not None:
                    g = g[g.syn == sub]
                reach = g.r_base.notna()
                cells = []
                for r in ('base', 'par', 'freq'):
                    c = [int((g['r_' + r] <= k).sum()) for k in SKS]
                    cells.append(f'{r} ' + '/'.join(map(str, c)))
                print(f'  {tag:3s} {scope:7s} n {len(g):4d} reachable {int(reach.sum()):3d} | median edits '
                      f'{int(g.n_edits.median()) if len(g) else 0:5d} | truth kept @10/50/100: ' + ' | '.join(cells))
    # second-parent support: truth child vs wrong children (reachable molecules)
    print('\n  second parent (n_par >= 2): truth children vs wrong children of the same molecules')
    for mode in ('natural', 'masked'):
        for scope in ('all', 'non-syn'):
            mm = M[(M['mode'] == mode) & M.r_base.notna() & ((~M.syn) if scope == 'non-syn' else True)]
            keys = set(zip(mm.tag, mm.molecule_id))
            sub = E[[(t, m) in keys for t, m in zip(E.tag, E.molecule_id)]]
            tr, wr = sub[sub.is_truth], sub[~sub.is_truth]
            per = sub.groupby(['tag', 'molecule_id']).apply(lambda g: (g[~g.is_truth].n_par >= 2).mean()).mean() \
                if len(sub) else np.nan
            print(f'    {mode:7s} {scope:7s} molecules {len(mm):3d}: truth {int((tr.n_par >= 2).sum())}/{len(tr)} '
                  f'({(tr.n_par >= 2).mean() if len(tr) else float("nan"):.3f}) | wrong {int((wr.n_par >= 2).sum()):,}/'
                  f'{len(wr):,} ({(wr.n_par >= 2).mean() if len(wr) else float("nan"):.3f}; per-molecule mean {per:.3f})')


if __name__ == '__main__':
    {'freq': freq, 'run': run}[sys.argv[1]]()
