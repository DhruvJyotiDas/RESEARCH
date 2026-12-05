"""Shrink the one-edit search before scoring: learned edit-type frequency vs the parent-rank baseline (CPU only).

Edits = edit_export's 2-switch type A (two bonds re-paired) and type B (H shift + bond move), each now labelled with a
descriptor: the changed bonds written as (env_a, order, env_b) with env = element + aromatic flag + ring flag + heavy degree
of the end atoms in the parent.

  train   python edit_shortlist.py train <n_families> <exclude_ik14.txt> <out.parquet>
          one structure per generic Murcko family (deterministic sample) from competition train; for every one-edit
          neighbour that is itself an observed train structure, record the descriptor. support(d) = distinct families
          in which d connected two observed structures; seen(d) = distinct families in which d was generated at all.
  gen     python edit_shortlist.py gen <base.csv> <labels.csv> <out_prefix> [--mask]
          neighbours of the first 5 distinct keys of each list (+ descriptors, all parents that generate each child)
  eval    python edit_shortlist.py eval <freq.parquet> <prefix> <labels.csv> <tag> [--mask]
Scores (fixed before any label was looked at):
  baseline  parent rank ascending, then Tanimoto to that parent descending (the existing cheap ranking)
  freq      edit log-odds = log((support+1)/(seen+2)) of the child's best descriptor
            + log(number of distinct parents generating the child) - log(best parent rank)
"""
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold

import compare_channels as cc
from edit_reach import adjacency, build, ik14

RDLogger.DisableLog('rdApp.*')


def env(m, i):
    a = m.GetAtomWithIdx(int(i))
    return f"{a.GetSymbol()}{'a' if a.GetIsAromatic() else ''}{'r' if a.IsInRing() else ''}{a.GetDegree()}"


def bl(m, x, y, order):
    a, b = sorted((env(m, x), env(m, y)))
    return f'{a}~{order}~{b}'


def neighbours_desc(smi):
    """{ik14: (smiles, descriptor)} of one-edit neighbours (first descriptor that produces each child)."""
    m0 = Chem.MolFromSmiles(smi)
    if m0 is None or m0.GetNumAtoms() > 60:
        return smi, {}
    m = Chem.RWMol(m0); Chem.Kekulize(m, clearAromaticFlags=True); m = m.GetMol()
    A = adjacency(m); H = np.array([a.GetTotalNumHs() for a in m.GetAtoms()])
    n = len(H)
    bonds = [(i, j) for i in range(n) for j in range(i + 1, n) if A[i, j]]
    out = {}

    def add(B, H2, d):
        mm = build(m, B, H2)
        if mm is not None:
            k = ik14(mm)
            if k and k not in out:
                out[k] = (Chem.MolToSmiles(mm), d)
    for a in range(len(bonds)):
        u, v = bonds[a]
        for b in range(a + 1, len(bonds)):
            w, z = bonds[b]
            if len({u, v, w, z}) < 4:
                continue
            for (p, q), (r, s) in (((u, w), (v, z)), ((u, z), (v, w))):
                B = A.copy(); B[u, v] -= 1; B[v, u] -= 1; B[w, z] -= 1; B[z, w] -= 1
                B[p, q] += 1; B[q, p] += 1; B[r, s] += 1; B[s, r] += 1
                rem = sorted((bl(m0, u, v, A[u, v]), bl(m0, w, z, A[w, z])))
                ad = sorted((bl(m0, p, q, B[p, q]), bl(m0, r, s, B[r, s])))
                add(B, H, 'A:' + '|'.join(rem) + '>' + '|'.join(ad))
    for u in range(n):
        if H[u] == 0:
            continue
        for v, w in bonds:
            for vv, ww in ((v, w), (w, v)):
                if u in (vv, ww):
                    continue
                B = A.copy(); B[vv, ww] -= 1; B[ww, vv] -= 1; B[u, vv] += 1; B[vv, u] += 1
                H2 = H.copy(); H2[u] -= 1; H2[ww] += 1
                add(B, H2, f'B:{env(m0, u)}-H>{bl(m0, vv, ww, A[vv, ww])}>{env(m0, ww)}+H')
    return smi, out


def fam(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    try:
        return Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(m)))
    except Exception:  # noqa: BLE001
        return None


def train(n_fam, excl, out):
    import pyarrow.parquet as pq
    t0 = time.time()
    T = pq.read_table('/home/user/data/comp/train.parquet', columns=['inchikey14', 'normalized_smiles']).to_pandas()
    T = T.drop_duplicates('inchikey14')
    ex = set(open(excl).read().split()) if excl != '-' else set()
    T = T[~T.inchikey14.isin(ex)]
    observed = set(T.inchikey14)
    T = T.sample(frac=1.0, random_state=0)
    T = T[T.normalized_smiles.str.len() <= 90]
    with Pool(4) as pool:
        T['fam'] = pool.map(fam, T.normalized_smiles.tolist(), chunksize=256)
    P = T.dropna(subset=['fam']).drop_duplicates('fam').head(int(n_fam))
    print(f'[train] structures {len(observed):,} families sampled {len(P)} ({time.time() - t0:.0f}s)', flush=True)
    with Pool(4) as pool:
        NB = dict(pool.imap_unordered(neighbours_desc, P.normalized_smiles.tolist(), chunksize=2))
    fam_of = dict(zip(P.normalized_smiles, P.fam))
    seen, sup = {}, {}
    hits = 0
    for s, nb in NB.items():
        f = fam_of[s]
        for k, (_, d) in nb.items():
            seen.setdefault(d, set()).add(f)
            if k in observed:
                sup.setdefault(d, set()).add(f); hits += 1
    F = pd.DataFrame({'desc': list(seen), 'seen': [len(seen[d]) for d in seen],
                      'support': [len(sup.get(d, ())) for d in seen]})
    F.to_parquet(out, index=False)
    print(f'[train] neighbours {sum(len(v) for v in NB.values()):,}, observed-structure hits {hits:,}, descriptors '
          f'{len(F):,}, with support {(F.support > 0).sum():,} | {time.time() - t0:.0f}s', flush=True)


def fp(s):
    m = Chem.MolFromSmiles(s)
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) if m is not None else None


def gen(base, lab, prefix, mask=False):
    t0 = time.time()
    S = pd.read_csv(base, dtype=str, keep_default_na=False)
    L = pd.read_csv(lab)
    if 'key' not in L:
        L['key'] = [cc.key(s) for s in L.smiles]
    tk = dict(zip(L.molecule_id, L['key']))
    seeds = {}
    for mid, v in zip(S.molecule_id, S.smiles):
        seen, lst = set(), []
        for s in v.split(';'):
            k = cc.key(s) if s else None
            if k is None or k in seen or (mask and k == tk.get(mid)):
                continue
            seen.add(k); lst.append(s)
        seeds[mid] = lst[:5]
    flat = sorted({s for v in seeds.values() for s in v})
    with Pool(4) as pool:
        NB = dict(pool.imap_unordered(neighbours_desc, flat, chunksize=2))
    rows = []
    for mid, sd in seeds.items():
        sfp = [fp(s) for s in sd]
        lk = {Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in sd if Chem.MolFromSmiles(s)}
        agg = {}
        for r, s in enumerate(sd, 1):
            for k, (e, d) in NB.get(s, {}).items():
                if k in lk:
                    continue
                a = agg.setdefault(k, dict(smiles=e, parent_rank=r, desc=d, parents=set(), descs=set()))
                a['parents'].add(r); a['descs'].add(d)
        for k, a in agg.items():
            f = fp(a['smiles']); r = a['parent_rank']
            sim = DataStructs.TanimotoSimilarity(f, sfp[r - 1]) if f is not None and sfp[r - 1] is not None else 0.0
            rows.append((mid, a['smiles'], k, r, sim, len(a['parents']), '\t'.join(sorted(a['descs']))))
    E = pd.DataFrame(rows, columns=['molecule_id', 'smiles', 'ik14', 'parent_rank', 'parent_sim', 'n_parents', 'descs'])
    E.to_parquet(prefix + ('_mask' if mask else '_nat') + '_edits.parquet', index=False)
    print(f'[gen] {"masked" if mask else "natural"}: molecules {len(seeds)} seeds {len(flat)} edits {len(E):,} '
          f'median/mol {int(E.groupby("molecule_id").size().median())} | {time.time() - t0:.0f}s', flush=True)


def evaluate(freq, prefix, lab, tag, mask=False):
    F = pd.read_parquet(freq).set_index('desc')
    lo = np.log((F.support + 1) / (F.seen + 2))
    prior = float(np.log(1 / 2))                        # unseen descriptor
    E = pd.read_parquet(prefix + ('_mask' if mask else '_nat') + '_edits.parquet')
    L = pd.read_csv(lab).set_index('molecule_id')
    E['edit_lo'] = [max(lo.get(d, prior) for d in ds.split('\t')) for ds in E.descs]
    E['s_base'] = -E.parent_rank * 10 + E.parent_sim
    E['s_freq'] = E.edit_lo + np.log(E.n_parents) - np.log(E.parent_rank)
    E['is_truth'] = E.ik14 == E.molecule_id.map(L.ik14)
    res = []
    for name in ('s_base', 's_freq'):
        E['r'] = E.groupby('molecule_id')[name].rank(ascending=False, method='first')
        tr = E[E.is_truth].set_index('molecule_id').r
        res.append((name, tr))
    mols = E.molecule_id.unique()
    gen_ids = set(E[E.is_truth].molecule_id)
    print(f'=== {tag} {"MASKED (truth removed from list before seeding)" if mask else "NATURAL"}: molecules with '
          f'edits {len(mols)}, truth generated {len(gen_ids)}, median edits/mol {int(E.groupby("molecule_id").size().median())}')
    for name, tr in res:
        cells = []
        for K in (3, 10, 50, 100):
            c = int((tr <= K).sum())
            cells.append(f'@{K} {c} ({c / max(1, len(mols)):.3f} all | {c / max(1, len(gen_ids)):.3f} gen)')
        print(f'  {name:7s} ' + '  '.join(cells) + f' | median truth rank {tr.median():.0f}')
    return E


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if x != '--mask']
    mk = '--mask' in sys.argv
    if a[0] == 'train':
        train(*a[1:4])
    elif a[0] == 'gen':
        gen(a[1], a[2], a[3], mk)
    else:
        evaluate(a[1], a[2], a[3], a[4], mk)
