"""Edit-neighbourhood export from V66AG's final top five (label-free generation; labels only in the report).

usage: python edit_export.py <v66ag_submission.csv> <out_prefix> [labels.csv] [--mask]
Seeds: the first 5 distinct competition keys of each molecule's final list (with --mask, the truth is first deleted from
the list, simulating an omitted answer; evaluation only). Edits: every valid one-edit 2-switch neighbour of each seed
(edit_reach.neighbours rules), kept as SMILES, deduplicated by InChIKey14 (same connectivity and mobile-H layer => same
competition key; tautomer pairs that differ in InChIKey14 are kept apart, a slight under-merge), minus keys already in the
final list. Per edit: best parent rank, Tanimoto (Morgan r2 2048) to that parent.
Outputs <out_prefix>_edits.parquet (molecule_id, smiles, ik14, parent_rank, parent_sim) and a timing line.
"""
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

import compare_channels as cc
from edit_reach import adjacency, build, ik14

RDLogger.DisableLog('rdApp.*')


def neighbours_smiles(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None or m.GetNumAtoms() > 60:
        return smi, {}
    m = Chem.RWMol(m); Chem.Kekulize(m, clearAromaticFlags=True); m = m.GetMol()
    A = adjacency(m); H = np.array([a.GetTotalNumHs() for a in m.GetAtoms()])
    n = len(H)
    bonds = [(i, j) for i in range(n) for j in range(i + 1, n) if A[i, j]]
    out = {}

    def add(B, H2):
        mm = build(m, B, H2)
        if mm is not None:
            k = ik14(mm)
            if k and k not in out:
                out[k] = Chem.MolToSmiles(mm)
    for a in range(len(bonds)):
        u, v = bonds[a]
        for b in range(a + 1, len(bonds)):
            w, z = bonds[b]
            if len({u, v, w, z}) < 4:
                continue
            for (p, q), (r, s) in (((u, w), (v, z)), ((u, z), (v, w))):
                B = A.copy(); B[u, v] -= 1; B[v, u] -= 1; B[w, z] -= 1; B[z, w] -= 1
                B[p, q] += 1; B[q, p] += 1; B[r, s] += 1; B[s, r] += 1
                add(B, H)
    for u in range(n):
        if H[u] == 0:
            continue
        for v, w in bonds:
            for vv, ww in ((v, w), (w, v)):
                if u in (vv, ww):
                    continue
                B = A.copy(); B[vv, ww] -= 1; B[ww, vv] -= 1; B[u, vv] += 1; B[vv, u] += 1
                H2 = H.copy(); H2[u] -= 1; H2[ww] += 1
                add(B, H2)
    return smi, out


def fp(s):
    m = Chem.MolFromSmiles(s)
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) if m is not None else None


def main(sub, outp, labels=None, mask=False):
    t0 = time.time()
    S = pd.read_csv(sub, dtype=str, keep_default_na=False)
    tk = {}
    if labels:
        L = pd.read_csv(labels); tk = dict(zip(L.molecule_id, L['key']))
    cc.warm([s for v in S.smiles for s in v.split(';') if s])
    seeds, listed = {}, {}
    for mid, v in zip(S.molecule_id, S.smiles):
        seen, lst = set(), []
        for s in v.split(';'):
            k = cc.key(s) if s else None
            if k is None or k in seen:
                continue
            if mask and k == tk.get(mid):
                continue
            seen.add(k); lst.append(s)
        seeds[mid] = lst[:5]
        listed[mid] = seen | ({tk[mid]} if mask and mid in tk else set())
    flat = sorted({s for v in seeds.values() for s in v})
    with Pool(4) as pool:
        NB = dict(pool.imap_unordered(neighbours_smiles, flat, chunksize=2))
    t_gen = time.time() - t0
    rows = []
    for mid, sd in seeds.items():
        best = {}
        sfp = [fp(s) for s in sd]
        lk = {Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in sd if Chem.MolFromSmiles(s)}
        for r, s in enumerate(sd, 1):
            for k, e in NB.get(s, {}).items():
                if k in lk or k in best:
                    continue
                best[k] = (e, r)
        for k, (e, r) in best.items():
            f = fp(e)
            sim = DataStructs.TanimotoSimilarity(f, sfp[r - 1]) if f is not None and sfp[r - 1] is not None else 0.0
            rows.append((mid, e, k, r, sim))
    E = pd.DataFrame(rows, columns=['molecule_id', 'smiles', 'ik14', 'parent_rank', 'parent_sim'])
    E.to_parquet(outp + '_edits.parquet', index=False)
    print(f'[edits] molecules {len(seeds)} seeds {len(flat)} edits {len(E)} median/mol '
          f'{int(E.groupby("molecule_id").size().median()) if len(E) else 0} | generation {t_gen:.0f}s total '
          f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if x != '--mask']
    main(a[0], a[1], a[2] if len(a) > 2 else None, '--mask' in sys.argv)
