"""Measured-isomer pilot, shared structure features (label-free).
family(a, b) for two same-formula structures:
  rel   positional   same generic Murcko scaffold, same functional-group counts
        group-swap   same generic scaffold, functional-group counts differ
        skeletal     different generic scaffold, same functional-group counts
        skeletal+fg  different scaffold and different functional-group counts
  delta the functional groups whose counts differ (RDKit fr_* names, sorted, at most 3)
  family = rel + ':' + '/'.join(delta)
Also: per-structure features for the model (FG count vector, ring/aromatic counts).
"""
from functools import lru_cache

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Fragments, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog('rdApp.*')
FR = sorted((n, f) for n, f in Descriptors.descList if n.startswith('fr_'))
FR_NAMES = [n for n, _ in FR]


def gscaf(m):
    try:
        return Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(m)))
    except Exception:
        return 'murcko:' + Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))


@lru_cache(maxsize=400000)
def feats(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    fg = tuple(int(f(m)) for _, f in FR)
    return dict(scaf=gscaf(m), fg=fg, formula=rdMolDescriptors.CalcMolFormula(m),
                rings=rdMolDescriptors.CalcNumRings(m), arom=rdMolDescriptors.CalcNumAromaticRings(m))


def family_from(fa, fb):
    if fa is None or fb is None:
        return None
    d = sorted(FR_NAMES[i] for i, (x, y) in enumerate(zip(fa['fg'], fb['fg'])) if x != y)
    same_s = fa['scaf'] == fb['scaf']
    rel = ('positional' if not d else 'group-swap') if same_s else ('skeletal' if not d else 'skeletal+fg')
    return rel + ':' + '/'.join(d[:3]) + ('+' if len(d) > 3 else '')


def family(a, b):
    return family_from(feats(a), feats(b))


def feats_job(s):
    return s, feats(s)
