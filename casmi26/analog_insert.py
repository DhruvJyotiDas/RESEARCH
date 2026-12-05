"""AI2 — FROZEN analog rank-2 insertion of NEW structures (frozen 2026-12-05 before any variant was tried).

Rule (label-free; the same function runs offline and as the last cell of the competition notebook):
  for every molecule that has a row in analog_audit.csv (written by V66AG's analog channel) with a parseable top_smiles
  (= the analog ranker's top-1 candidate, highest LightGBM pred):
    k = InChIKey14(top_smiles)
    L = the molecule's current list (';'-separated, non-empty entries, first 25)
    if k equals the InChIKey14 of any entry of L: unchanged
    else: L' = L[:1] + [top_smiles] + L[1:], cut to 25        (rank 1 never changes)
  no direct-match gate, no ranker-score floor, no share cap, at most one insertion per list.
Applied after the formula_consensus reranker, i.e. on top of the 59317895 (0.521) configuration.
Selection history (disclosed): the slot (2) and the "new structures only" condition were chosen after looking at v4 and
v2 replays (slots 2/3/5/10/25 inspected); no independent panel has seen this rule.

usage (offline replay): python analog_insert.py <base.csv> <analog_audit.csv> <out.csv>
"""
import sys

import pandas as pd

SLOT = 2
MAX_LEN = 25


def _ik14_factory():
    from functools import lru_cache

    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')

    @lru_cache(maxsize=None)
    def ik14(s):
        m = Chem.MolFromSmiles(s) if s else None
        return Chem.MolToInchiKey(m)[:14] if m is not None else None
    return ik14


def apply(sub, audit):
    """sub: DataFrame(molecule_id, smiles); audit: DataFrame(molecule_id, top_smiles). Returns (new_sub, stats)."""
    ik14 = _ik14_factory()
    top = {str(m): s for m, s in zip(audit.molecule_id, audit.top_smiles) if isinstance(s, str) and s and ';' not in s}
    stats = dict(rows=len(sub), with_analog=0, already_in_list=0, inserted=0, unparseable=0)
    new = []
    for mid, smis in zip(sub.molecule_id.astype(str), sub.smiles):
        s = top.get(mid)
        if s is None:
            new.append(smis)
            continue
        stats['with_analog'] += 1
        k = ik14(s)
        if k is None:
            stats['unparseable'] += 1
            new.append(smis)
            continue
        lst = [t for t in str(smis).split(';') if t][:MAX_LEN]
        if k in {ik14(t) for t in lst}:
            stats['already_in_list'] += 1
            new.append(smis)
            continue
        out = (lst[:SLOT - 1] + [s] + lst[SLOT - 1:])[:MAX_LEN]
        assert (not lst or out[0] == lst[0]) and 1 <= len(out) <= MAX_LEN
        stats['inserted'] += 1
        new.append(';'.join(out))
    res = sub.assign(smiles=new)
    assert len(res) == len(sub) and (res.molecule_id.values == sub.molecule_id.values).all()
    return res, stats


if __name__ == '__main__':
    base, aud, out = sys.argv[1:4]
    S = pd.read_csv(base, dtype=str, keep_default_na=False)
    A = pd.read_csv(aud, dtype={'molecule_id': str})
    R, st = apply(S, A)
    R.to_csv(out, index=False)
    print('AI2', st)
