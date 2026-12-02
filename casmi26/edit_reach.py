"""Oracle for formula-preserving isomer editing (GEMS-style 2-switch edits) on labeled stack outputs.

usage: python edit_reach.py <stack_submission.csv> <labels.csv> [n_seeds=5]
For molecules whose truth is absent from the stack's top-25 (and for rank-1 errors), enumerate every valid one-edit
2-switch neighbour (type A: two heavy-atom bonds exchange partners; type B: a C/N/O-H bond and a heavy-atom bond
exchange) of the stack's top-n seeds and report how often the truth's InChIKey14 is reached, plus the neighbourhood
size (how many candidates a scorer would have to rank). Exact connectivity is compared with plain InChIKey14 of
kekulized, sanitized products (tautomer variants may be missed, so reach is a slight underestimate).
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog('rdApp.*')
BT = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}


def ik14(m):
    try:
        k = Chem.MolToInchiKey(m)
        return k[:14] if k else None
    except Exception:
        return None


def adjacency(m):
    n = m.GetNumAtoms()
    A = np.zeros((n, n), dtype=np.int8)
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        A[i, j] = A[j, i] = int(b.GetBondTypeAsDouble())
    return A


def build(m0, A, H):
    """Molecule from heavy-atom bond-order matrix and explicit H counts; None if invalid."""
    rw = Chem.RWMol()
    for a in m0.GetAtoms():
        na = Chem.Atom(a.GetAtomicNum()); na.SetFormalCharge(a.GetFormalCharge())
        na.SetNumExplicitHs(int(H[a.GetIdx()])); na.SetNoImplicit(True)
        rw.AddAtom(na)
    n = len(H)
    for i in range(n):
        for j in range(i + 1, n):
            if A[i, j]:
                if A[i, j] > 3:
                    return None
                rw.AddBond(i, j, BT[int(A[i, j])])
    m = rw.GetMol()
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return None
    if len(Chem.GetMolFrags(m)) != 1:
        return None
    ri = m.GetRingInfo()
    if any(len(r) < 5 for r in ri.AtomRings()) and not any(len(r) < 5 for r in m0.GetRingInfo().AtomRings()):
        return None  # new 3/4-membered rings: chemically implausible for natural products
    return m


def neighbours(smi):
    """All valid one-edit 2-switch neighbours (InChIKey14 set) of a seed."""
    m = Chem.MolFromSmiles(smi)
    if m is None or m.GetNumAtoms() > 60:
        return set()
    m = Chem.RWMol(m); Chem.Kekulize(m, clearAromaticFlags=True); m = m.GetMol()
    A = adjacency(m); H = np.array([a.GetTotalNumHs() for a in m.GetAtoms()])
    n = len(H)
    bonds = [(i, j) for i in range(n) for j in range(i + 1, n) if A[i, j]]
    out = set()
    # type A: (u,v),(w,z) -> (u,w),(v,z) and (u,z),(v,w), one bond unit each
    for a in range(len(bonds)):
        u, v = bonds[a]
        for b in range(a + 1, len(bonds)):
            w, z = bonds[b]
            if len({u, v, w, z}) < 4:
                continue
            for (p, q), (r, s) in (((u, w), (v, z)), ((u, z), (v, w))):
                B = A.copy(); B[u, v] -= 1; B[v, u] -= 1; B[w, z] -= 1; B[z, w] -= 1
                B[p, q] += 1; B[q, p] += 1; B[r, s] += 1; B[s, r] += 1
                mm = build(m, B, H)
                if mm is not None:
                    k = ik14(mm)
                    if k:
                        out.add(k)
    # type B: H on u, bond (v,w): remove u-H, v-w loses one unit, add u-v, H moves to w (and the v/w swap)
    for u in range(n):
        if H[u] == 0:
            continue
        for v, w in bonds:
            for vv, ww in ((v, w), (w, v)):
                if u in (vv, ww):
                    continue
                B = A.copy(); B[vv, ww] -= 1; B[ww, vv] -= 1; B[u, vv] += 1; B[vv, u] += 1
                H2 = H.copy(); H2[u] -= 1; H2[ww] += 1
                mm = build(m, B, H2)
                if mm is not None:
                    k = ik14(mm)
                    if k:
                        out.add(k)
    return out


def main(sub, lab, n_seeds=5):
    L = pd.read_csv(lab)
    tsmi = dict(zip(L.molecule_id, L.smiles))
    S = pd.read_csv(sub, dtype=str, keep_default_na=False)
    rows, jobs = [], []
    for mid, v in zip(S.molecule_id, S.smiles):
        if mid not in tsmi:
            continue
        tm = Chem.MolFromSmiles(tsmi[mid])
        if tm is None:
            continue
        tk, tf = ik14(tm), CalcMolFormula(tm)
        lst = [s for s in v.split(';') if s][:25]
        keys = [ik14(Chem.MolFromSmiles(s)) if Chem.MolFromSmiles(s) else None for s in lst]
        rank = keys.index(tk) + 1 if tk in keys else 0
        if rank == 1:
            continue
        seeds = [s for s in lst if Chem.MolFromSmiles(s) and CalcMolFormula(Chem.MolFromSmiles(s)) == tf][:n_seeds]
        rows.append(dict(molecule_id=mid, rank=rank, tk=tk, n_seed=len(seeds)))
        jobs.append(seeds)
    flat = sorted({s for j in jobs for s in j})
    with Pool(4) as pool:
        nb = dict(zip(flat, pool.map(neighbours, flat, chunksize=4)))
    for r, seeds in zip(rows, jobs):
        allk = set().union(*[nb[s] for s in seeds]) if seeds else set()
        r['reach1'] = r['tk'] in allk
        r['nbhd'] = len(allk)
    R = pd.DataFrame(rows)
    for lab_, g in (('absent (miss)', R[R['rank'] == 0]), ('rank 2-25', R[R['rank'] > 1])):
        e = g[g.n_seed > 0]
        print(f'{lab_}: n={len(g)} with same-formula seeds {len(e)} | truth one edit from top-{n_seeds} seeds: '
              f'{int(e.reach1.sum())} ({e.reach1.mean() if len(e) else 0:.3f} of eligible, {e.reach1.sum() / max(len(g), 1):.3f} of all) '
              f'| neighbourhood size median {e.nbhd.median() if len(e) else 0:.0f}')
    return R


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 5)
