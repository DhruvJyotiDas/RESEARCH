"""Duplicate guesses under the OFFICIAL metric, dedup / tail-fill replays, and AI2 split into insert vs promote.

The official metric (kaggle.com/code/metric/casmi-mean-reciprocal-rank, pulled 2026-12-06) differs from our earlier local
evaluator in two ways: (1) rank = raw position in the submitted list (duplicates occupy positions; no dedup), and
(2) the key strips stereochemistry BEFORE tautomer canonicalization. official_key / official_rank below copy its logic
(including the heavy-atom-composition gate). RDKit pinned 2026.03.3 here as in the metric.

usage: python dupaudit.py
Panels: v1, v2, v4 (0.521-config lists). The visible-test 0.521 lists are not available locally (kernel output 429,
submission download 403), so the competition commit is not audited.
"""
import json
import os
import time
import pickle
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

from analog_insert import _ik14_factory, apply

RDLogger.DisableLog('rdApp.*')
assert rdkit.__version__ == '2026.03.3', rdkit.__version__
_TE = rdMolStandardize.TautomerEnumerator()
CACHE = '/home/user/data/official_keys.pkl'
OK = pickle.load(open(CACHE, 'rb')) if os.path.exists(CACHE) else {}
OUT = '/home/user/data/dup'


def _official(smiles):
    if not isinstance(smiles, str):
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        return Chem.MolToInchiKey(_TE.Canonicalize(mol))[:14]
    except (ValueError, RuntimeError, TypeError):
        return None


def _hac(smiles):
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    c = {}
    for a in mol.GetAtoms():
        if a.GetSymbol() != 'H':
            c[a.GetSymbol()] = c.get(a.GetSymbol(), 0) + 1
    return tuple(sorted(c.items()))


def _both(s):
    return s, (_official(s), _hac(s))


def _dump():
    pickle.dump(OK, open(CACHE + '.tmp', 'wb')); os.replace(CACHE + '.tmp', CACHE)


def warm(smiles):
    todo = sorted({s for s in smiles if s and s not in OK})
    if todo:
        t0 = time.time()
        with Pool(4) as pool:
            for i, (s, v) in enumerate(pool.imap_unordered(_both, todo, chunksize=64), 1):
                OK[s] = v
                if i % 25000 == 0:                     # checkpoint: a killed run resumes from the cache
                    _dump()
                    print(f'[keys] {i:,}/{len(todo):,} {time.time() - t0:.0f}s', flush=True)
        _dump()
    print(f'[keys] computed {len(todo):,}, cached {len(OK):,}', flush=True)


def okey(s):
    if s not in OK:
        OK[s] = _both(s)[1]
    return OK[s][0]


def split(v):
    return [c.strip() for c in str(v).split(';') if c.strip()]


def official_rank(lst, acc_keys, acc_hac):
    """1-based raw position of the first match (metric semantics), None if absent; lst capped at 25."""
    for r, g in enumerate(lst[:25], 1):
        k, h = OK[g] if g in OK else _both(g)[1]
        if h not in acc_hac:
            continue
        if k in acc_keys:
            return r
    return None


rr = lambda r: 0.0 if r is None else 1.0 / r


class Panel:
    def __init__(self, tag, base, lab, log, audit=None):
        self.tag = tag
        S = pd.read_csv(base, dtype=str, keep_default_na=False)
        self.lists = {m: split(v) for m, v in zip(S.molecule_id, S.smiles)}
        L = pd.read_csv(lab)
        self.truth = {}
        for m, s in zip(L.molecule_id, L.smiles):
            cands = [c for c in str(s).split(',') if c]
            self.truth[m] = ({k for k in map(_official, cands) if k}, {h for h in map(_hac, cands) if h})
            assert self.truth[m][0], f'unparseable answer {m}'
        src = L.set_index('molecule_id').src.astype(str)
        self.syn = {m: bool(any(t in src.get(m, '') for t in ('ALKYLAMINES', 'MULTIPLEX'))) for m in self.truth}
        self.mols = [m for m in L.molecule_id]
        assert set(self.mols) == set(self.lists), 'id mismatch'
        self.audit = pd.read_csv(audit, dtype={'molecule_id': str}) if audit else None
        # upstream order for tail fill: V66 stage lists from the latest stage back to the earliest
        from eval_v4 import CHAIN
        self.up = {m: [] for m in self.mols}
        for st in reversed(CHAIN):
            p = os.path.join(log, st + '.csv')
            if not os.path.exists(p):
                continue
            U = pd.read_csv(p, dtype=str, keep_default_na=False)
            for m, v in zip(U.molecule_id, U.smiles):
                if m in self.up:
                    self.up[m].extend(split(v))
        allsmi = {s for v in self.lists.values() for s in v} | {s for v in self.up.values() for s in v}
        if self.audit is not None:
            allsmi |= {s for s in self.audit.top_smiles if isinstance(s, str)}
        warm(allsmi)

    def ranks(self, lists):
        return {m: official_rank(lists[m], *self.truth[m]) for m in self.mols}


def acct(P, name, r0, r1, lists0, lists1, subset=None, n_boot=5000):
    ms = [m for m in P.mols if subset is None or subset(m)]
    d = np.array([rr(r1[m]) - rr(r0[m]) for m in ms])
    up = [m for m in ms if rr(r1[m]) > rr(r0[m])]
    down = [m for m in ms if rr(r1[m]) < rr(r0[m])]
    ent = [m for m in up if r0[m] is None]
    out = [m for m in down if r1[m] is None]
    ch = sum(lists0[m] != lists1[m] for m in ms)
    rng = np.random.default_rng(0)
    n = len(P.mols)
    bs = [d[rng.integers(0, len(d), len(d))].sum() / n for _ in range(n_boot)] if len(d) else [0]
    print(f'  {name:38s} changed {ch:3d} | up {len(up):3d} (entered {len(ent)}: ranks {sorted(r1[m] for m in ent)}) '
          f'| down {len(down):3d} (out {len(out)}) | gain {sum(d[d > 0]) / n:+.4f} loss {sum(d[d < 0]) / n:+.4f} '
          f'| dMRR {d.sum() / n:+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]')
    return dict(changed=int(ch), up=len(up), entered=len(ent), down=len(down), out=len(out),
                dmrr=float(d.sum() / n), gain=float(sum(d[d > 0]) / n), loss=float(sum(d[d < 0]) / n))


def dedup(lst):
    seen, out = set(), []
    for s in lst:
        k = okey(s)
        if k is None:
            out.append(s)            # failed conversion: kept in place
            continue
        if k in seen:
            continue
        seen.add(k); out.append(s)
    return out


def tail_fill(lst, up, n=25):
    out = list(lst)
    have = {okey(s) for s in out} - {None}
    for s in up:
        if len(out) >= n:
            break
        k = okey(s)
        if k is None or k in have:
            continue
        have.add(k); out.append(s)
    return out


def ai2_variants(P):
    ik14 = _ik14_factory()
    top = {str(m): s for m, s in zip(P.audit.molecule_id, P.audit.top_smiles)
           if isinstance(s, str) and s and ';' not in s}
    ins, prom, both = {}, {}, {}
    n = dict(fires=0, key_absent=0, key_at_r1=0, key_at_r2=0, key_below_r2=0)
    for m in P.mols:
        lst = P.lists[m][:25]
        ins[m], prom[m], both[m] = lst, lst, lst
        s = top.get(m)
        if s is None or ik14(s) is None or ik14(s) in {ik14(t) for t in lst}:
            continue                                   # the frozen AI2 rule would not fire
        n['fires'] += 1
        k = okey(s)
        keys = [okey(t) for t in lst]
        if k is None or k not in keys:
            n['key_absent'] += 1
            ins[m] = both[m] = (lst[:1] + [s] + lst[1:])[:25]
            continue
        j = keys.index(k)
        if j == 0:
            n['key_at_r1'] += 1
        elif j == 1:
            n['key_at_r2'] += 1
        else:
            n['key_below_r2'] += 1
            rep = lst[j]
            rest = lst[:j] + lst[j + 1:]
            prom[m] = both[m] = rest[:1] + [rep] + rest[1:]
    return ins, prom, both, n


def main():
    os.makedirs(OUT, exist_ok=True)
    K = '/home/user/kaggle_out'
    panels = [
        ('v1', '/home/user/data/v1_base_abl1_submission.csv', '/home/user/data/pseudo_labels_v1.csv', f'{K}/v1fix2_log', None),
        ('v2', '/home/user/data/v2_base_abl1.csv', '/home/user/data/pseudo_labels_v2.csv', f'{K}/v2fix_log',
         f'{K}/v2fix_log/analog_audit.csv'),
        ('v4', '/home/user/data/v4_base_abl1.csv', '/home/user/data/pseudo_labels_v4.csv', f'{K}/v4_log',
         f'{K}/v4_log/analog_audit.csv'),
    ]
    res = {}
    for tag, base, lab, log, aud in panels:
        P = Panel(tag, base, lab, log, aud)
        R = res[tag] = {}
        print(f'\n===== {tag}: molecules {len(P.mols)}')
        # ---- audit
        rows = []
        failed = 0
        for m in P.mols:
            lst = P.lists[m]
            keys = [okey(s) for s in lst]
            failed += sum(k is None for k in keys)
            seen = {}
            for i, k in enumerate(keys, 1):
                if k is None:
                    continue
                if k in seen:
                    rows.append((m, k, seen[k], i))
                else:
                    seen[k] = i
        A = pd.DataFrame(rows, columns=['molecule_id', 'key', 'first_rank', 'copy_rank'])
        A.to_csv(f'{OUT}/dups_{tag}.csv', index=False)
        nslots = sum(len(v) for v in P.lists.values())
        r0 = P.ranks(P.lists)
        # duplicates sitting above the first correct guess cost positions
        cost = 0
        for m in P.mols:
            if r0[m]:
                cost += int(((A.molecule_id == m) & (A.copy_rank < r0[m])).sum() > 0)
        R['audit'] = dict(molecules=len(P.mols), affected=int(A.molecule_id.nunique()), redundant_slots=len(A),
                          slots=nslots, failed_key=failed,
                          copy_rank_hist=A.copy_rank.value_counts().sort_index().to_dict(),
                          truths_behind_a_dup=cost)
        print(f'  audit: molecules with >=1 duplicate key {A.molecule_id.nunique()} / {len(P.mols)}, redundant slots '
              f'{len(A)} / {nslots}, failed key conversion {failed} (kept in place) | later-copy ranks: median '
              f'{A.copy_rank.median() if len(A) else float("nan")}, <=5: {int((A.copy_rank <= 5).sum())}, <=10: '
              f'{int((A.copy_rank <= 10).sum())} | found truths with a duplicate above them: {cost}')
        # ---- old evaluator vs official on the base
        from eval_v4 import labels
        import compare_channels as cc
        Lk = labels(lab).set_index('molecule_id').key.to_dict()
        old = np.mean([cc.rr([cc.key(s) for s in P.lists[m]], Lk[m]) for m in P.mols])
        off = np.mean([rr(r0[m]) for m in P.mols])
        R['mrr_base_official'] = float(off); R['mrr_base_local_dedup'] = float(old)
        print(f'  base MRR@25 official {off:.4f} vs earlier local (dedup, no stereo strip) {old:.4f}')
        # ---- dedup replay
        Ld = {m: dedup(P.lists[m]) for m in P.mols}
        rd = P.ranks(Ld)
        worse = [m for m in P.mols if rr(rd[m]) < rr(r0[m])]
        assert not worse, f'dedup made the first correct rank worse for {worse[:5]}'
        R['dedup'] = acct(P, 'dedup (shorter lists allowed)', r0, rd, P.lists, Ld)
        acct(P, '  outside alkylamine + MULTIPLEX', r0, rd, P.lists, Ld, subset=lambda m: not P.syn[m])
        # ---- tail fill of freed slots only
        Lt = {m: tail_fill(Ld[m], P.up[m]) for m in P.mols}
        assert all(Lt[m][:len(Ld[m])] == Ld[m] for m in P.mols)
        rt = P.ranks(Lt)
        freed = sum(25 - len(Ld[m]) for m in P.mols if len(P.lists[m]) == 25)
        filled = sum(len(Lt[m]) - len(Ld[m]) for m in P.mols)
        newhit = [m for m in P.mols if rd[m] is None and rt[m] is not None]
        R['tailfill'] = acct(P, 'dedup + tail fill (vs base)', r0, rt, P.lists, Lt)
        R['tailfill'].update(freed=int(freed), filled=int(filled), new_hits=len(newhit),
                             new_hit_ranks=sorted(int(rt[m]) for m in newhit))
        print(f'    freed slots {freed}, filled {filled} from upstream stage lists, new exact hits {len(newhit)} at ranks '
              f'{sorted(rt[m] for m in newhit)}')
        # ---- AI2 decomposition
        if P.audit is None:
            print('  (no analog dump on this panel: AI2 variants not replayed)')
            continue
        S0 = pd.DataFrame({'molecule_id': P.mols, 'smiles': [';'.join(P.lists[m]) for m in P.mols]})
        S1, st = apply(S0, P.audit)
        La = {m: split(v) for m, v in zip(S1.molecule_id, S1.smiles)}
        ins, prom, both, n = ai2_variants(P)
        print(f'  frozen AI2 fires on {n["fires"]}: official key absent {n["key_absent"]}, key already at rank 1 '
              f'{n["key_at_r1"]}, at rank 2 {n["key_at_r2"]}, below rank 2 {n["key_below_r2"]}')
        R['ai2_counts'] = n
        for name, Lx in (('AI2 frozen', La), ('A: insert iff official key absent', ins),
                         ('B: promote existing key to rank 2', prom), ('A+B', both)):
            assert all(Lx[m][:1] == P.lists[m][:1] for m in P.mols), name
            rx = P.ranks(Lx)
            R[name] = acct(P, name, r0, rx, P.lists, Lx)
            R[name + ' | non-synthetic'] = acct(P, '  outside alkylamine + MULTIPLEX', r0, rx, P.lists, Lx,
                                                subset=lambda m: not P.syn[m])
    json.dump(res, open(f'{OUT}/summary.json', 'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
