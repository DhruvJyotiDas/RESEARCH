"""Where does the truth of each genuine outside-family miss first become unavailable?  (diagnostic; labels used here only)

Misses = natural misses of the 0.521 base (truth absent from the top 25) outside GNPS-ALKYLAMINES / MULTIPLEX
(es2/ranked_molecules.csv, mode natural, syn False): 193 molecules (v1 119, v2 17, v4 57).

Per miss:
  presence   PubChem tier (105.9 M InChIKey14, mass-sorted, searched in a +-0.01 Da window around the truth mass),
             Engine-2 candidate pool (pool_meta, 710,701, competition key), competition train structures, NP knowledge
             table (LOTUS / NPAtlas), measured reference libraries (MassBank-harmonized, extlib, GNPS CC0, open set incl.
             MSnLib, MassBank 2611 / MSnLib ms-pred labels).  ik14 and competition key both tried where available.
  bucket     PubChem same-formula count (pc_formula_isomers), truth's rank inside the bucket by PubMed-literature count.
  query      neutral mass from precursor m/z + adduct (median over spectra); ppm error of the truth mass.
  formula    truth formula among the formulas of the base top 1 / top 5 / top 25.
  stages     truth (competition key) in any exported candidate table of the panel run: Engine-2 top 40, PubChem channel,
             virtual tier lists, analog dump (v2/v4), every top-25 stage snapshot (submission_*.csv).
  parent     an independently measured parent: a reference structure R != truth such that the truth is produced by ONE
             analog_gen edit of R (the existing analog channel's vocabulary).  Found by applying inverse edits to the
             truth and confirmed forward (truth key in apply_edit(R, e)).  Reported for competition-train parents (what
             the current analog channel can reach) and for all measured libraries.

First point of unavailability (in this order):
  A absent        in no index (PubChem / pool / NP / train / reference libraries)
  B mass/adduct   indexed, but |truth mass - query neutral mass| > 10 ppm for every spectrum
  C reached       truth present in an exported candidate table -> reached a scorer, lost before / at the top 25
  D pool-unexported  in the Engine-2 pool, mass OK, not in any export (Engine-2 exports only its top 40: retrieved-and-
                  ranked-below-40 vs pruned cannot be separated from exports -> unresolved between retrieval and scoring)
  E pubchem-only  in PubChem (or NP / reference tables) but not in the Engine-2 pool, mass OK, never surfaced
                  (retrieval-source failure: the main engine cannot see it; PubChem channel did not surface it)
Writes /home/user/data/universe_audit.csv and prints the tables.
"""
import glob
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Descriptors import ExactMolWt

RDLogger.DisableLog('rdApp.*')
sys.path.insert(0, '/home/user/untrusted/jn_cells')
import analog_gen as ag                                   # pure RDKit (read before use)
import dupaudit as da

D = '/home/user/data'
K = '/home/user/kaggle_out'
RUNS = {'v1': f'{K}/v1fix2_log', 'v2': f'{K}/v2fix_log', 'v4': f'{K}/v4_log'}
BASE = {'v1': f'{D}/v1_base_abl1_submission.csv', 'v2': f'{D}/v2_base_abl1.csv', 'v4': f'{D}/v4_base_abl1.csv'}
TEST = {'v1': f'{D}/pseudo/test.parquet', 'v2': f'{D}/pseudo_v2/test.parquet', 'v4': f'{D}/pseudo_v4/test.parquet'}
PROTON = 1.007276
ADDUCT = {'[M+H]+': -PROTON, '[M-H]-': PROTON, '[M+Na]+': -22.989218, '[M+NH4]+': -18.033823, '[M+K]+': -38.963158,
          '[M-H2O+H]+': 18.010565 - PROTON, '[M-2H2O+H]+': 2 * 18.010565 - PROTON, '[M-H2O-H]-': 18.010565 + PROTON,
          '[M+Cl]-': -34.969402, '[M+CH2O2-H]-': -(46.005479 - PROTON)}
INV = {}
for e in ag.ALL_EDITS:
    INV[e] = ('-' + e[1:]) if e[0] == '+' else ('+' + e[1:])


from rdkit.Chem.MolStandardize import rdMolStandardize
_LF, _UN = rdMolStandardize.LargestFragmentChooser(preferOrganic=True), rdMolStandardize.Uncharger()


def parent_smiles(s):
    """Largest organic fragment, neutralised, isotopes removed (salts / hydrates / deuterium are panel-label artefacts)."""
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    m = _UN.uncharge(_LF.choose(m))
    for a in m.GetAtoms():
        a.SetIsotope(0)
    return Chem.MolToSmiles(Chem.RemoveHs(m))


def ik14(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    return Chem.MolToInchiKey(m)[:14] if m is not None else None


def split(v):
    v = str(v)
    return [c.strip() for c in (v.split(';') if ';' in v else v.split()) if c.strip()]


def ref_sets():
    """Measured reference structures: {ik14} for competition train and for external libraries."""
    tr = pd.read_parquet(f'{D}/pool/train_structs.parquet', columns=['inchikey14', 'key', 'smiles'])
    ext = set()
    ext |= set(pd.read_parquet(f'{D}/ext/mbh/structures_with_fingerprints.parquet', columns=['inchikey']).inchikey.str[:14])
    ext |= set(pd.read_parquet(f'{D}/ext/extlib/ext_meta.parquet', columns=['inchikey14']).inchikey14)
    ext |= set(pd.read_parquet(f'{D}/ext_new/gnpscc0/gnps_cc0_trainschema.parquet', columns=['inchikey14']).inchikey14)
    ext |= set(pd.read_parquet(f'{D}/ext_new/open/public_spectra.parquet', columns=['inchikey14']).inchikey14)
    for f in glob.glob(f'{D}/ext_new/*/ms-pred/data/spec_datasets/*/labels.tsv'):
        ext |= set(pd.read_csv(f, sep='\t', usecols=['inchikey']).inchikey.astype(str).str[:14])
    ext.discard(None)
    return set(tr.inchikey14), set(tr.key.dropna()), ext


def stage_keys(tag, mid, run, cache):
    """Competition keys of every exported candidate table for one molecule -> {stage: set(keys)}."""
    out = {}
    if 'eng' not in cache:
        cache['eng'] = json.load(open(f'{run}/eng_lists.json'))
        cache['pc'] = json.load(open(f'{run}/pc_lists.json'))
        cache['vt'] = json.load(open(f'{run}/vt_lists.json')) if os.path.exists(f'{run}/vt_lists.json') else {}
        cache['an'] = json.load(open(f'{run}/analog_cands.json')) if os.path.exists(f'{run}/analog_cands.json') else None
        cache['snap'] = {}
        for f in sorted(glob.glob(f'{run}/submission*.csv')) + [BASE[tag]]:
            S = pd.read_csv(f, dtype=str, keep_default_na=False)
            col = 'smiles' if 'smiles' in S else S.columns[1]
            cache['snap'][os.path.basename(f)] = {m: split(v)[:25] for m, v in zip(S.molecule_id, S[col])}
    e = cache['eng'].get(mid) or {}
    out['engine2_top40'] = {da.okey(s) for s in e.get('smiles', [])}
    p = cache['pc'].get(mid) or {}
    out['pubchem_channel'] = {da.okey(s) for s in (p.get('pc') or []) if isinstance(s, str)} | set(p.get('pc_keys') or [])
    v = cache['vt'].get(mid)
    if isinstance(v, dict):
        v = v.get('smiles') or v.get('cands') or []
    out['virtual_tier'] = {da.okey(s) for s in (v or []) if isinstance(s, str)}
    if cache['an'] is not None:
        a = cache['an'].get(mid) or {}
        out['analog_dump'] = set((a.get('cands') or {}).keys()) | {da.okey(s) for s in (a.get('smiles') or {}).values()
                                                                  if isinstance(s, str) and ';' not in s}
    snaps = set()
    for lst in cache['snap'].values():
        snaps |= {da.okey(s) for s in lst.get(mid, [])}
    out['top25_snapshots'] = snaps
    return out


def parents(smi, tkey, tr14, ext14):
    """One-edit measured parents of the truth (inverse edit then forward confirmation)."""
    found = {'train': set(), 'ext': set()}
    for e in ag.ALL_EDITS:
        try:
            prods = ag.apply_edit(smi, INV[e])
        except Exception:
            continue
        for p in prods:
            k14 = ik14(p)
            if k14 is None:
                continue
            where = [w for w, S in (('train', tr14), ('ext', ext14)) if k14 in S]
            if not where:
                continue
            try:
                fwd = {da.okey(x) for x in ag.apply_edit(p, e)}
            except Exception:
                fwd = set()
            if tkey in fwd and da.okey(p) != tkey:
                for w in where:
                    found[w].add((e, k14))
    return found


def main():
    R = pd.read_csv(f'{D}/es2/ranked_molecules.csv')
    M = R[(R['mode'] == 'natural') & (~R.syn)]
    print('misses', len(M), M.tag.value_counts().to_dict(), flush=True)
    pc14 = np.load(f'{D}/pop/pc_ik14.npy', mmap_mode='r')
    pcm = np.load(f'{D}/pop/casmi26-pubchem-tier/pc_mass.npy', mmap_mode='r')
    pciso = np.load(f'{D}/pop/pc_formula_isomers.npy', mmap_mode='r')
    pcpm = np.load(f'{D}/pop/pc_lpmid.npy', mmap_mode='r')
    assert np.all(np.diff(pcm[:1000000]) >= 0), 'pc_mass not sorted'
    pool = pd.read_parquet(f'{D}/pool/pool_meta.parquet', columns=['key', 'smiles', 'formula'])
    pool_keys = set(pool.key.dropna())
    pool_f = pool.formula.value_counts()
    npk = pd.read_parquet(f'{D}/npkt/natural_products.parquet', columns=['ik14', 'scorer_key', 'in_lotus', 'in_npatlas'])
    np14, npkey = set(npk.ik14.dropna()), set(npk.scorer_key.dropna())
    tr14, trkey, ext14 = ref_sets()
    print(f'indexes: pubchem {len(pc14):,} | pool {len(pool_keys):,} | NP {len(np14):,} | train {len(tr14):,} | '
          f'measured ext {len(ext14):,}', flush=True)
    rows = []
    for tag in ('v1', 'v2', 'v4'):
        L = pd.read_csv(f'{D}/pseudo_labels_{tag}.csv').set_index('molecule_id')
        T = pd.read_parquet(TEST[tag], columns=['molecule_id', 'adduct', 'precursor_mz'])
        base = {m: split(v)[:25] for m, v in pd.read_csv(BASE[tag], dtype=str, keep_default_na=False)[['molecule_id', 'smiles']].values}
        cache = {}
        for mid in M[M.tag == tag].molecule_id:
            raw = [c for c in str(L.smiles[mid]).split(',') if c]
            artefact = any(('.' in c) or ('[2H]' in c) or ('+]' in c or '-]' in c) for c in raw)
            smis = [p for p in (parent_smiles(c) for c in raw) if p]
            s0 = smis[0]
            mol = Chem.MolFromSmiles(s0)
            tkey = da.okey(s0)
            raw_keys = {da.okey(c) for c in raw}
            t14 = ({ik14(s) for s in smis} | {ik14(c) for c in raw}) - {None}
            form = rdMolDescriptors.CalcMolFormula(mol)
            mass = ExactMolWt(mol)
            q = T[T.molecule_id == mid]
            neut = [p + ADDUCT[a] for a, p in zip(q.adduct, q.precursor_mz) if a in ADDUCT]
            ppm = min(abs(mass - n) / mass * 1e6 for n in neut) if neut else np.nan
            lo, hi = np.searchsorted(pcm, mass - 0.01), np.searchsorted(pcm, mass + 0.01)
            win = np.asarray(pc14[lo:hi])
            hit = [lo + i for i, x in enumerate(win) if x.decode() in t14]
            in_pc = bool(hit)
            bucket = int(pciso[hit[0]]) if hit else None
            if hit:                                       # truth's literature rank within its exact-formula bucket
                same = [lo + i for i in range(len(win)) if pciso[lo + i] == bucket]
                pm = np.asarray(pcpm[same], float); r_lit = int((pm > float(pcpm[hit[0]])).sum()) + 1
            else:
                r_lit = None
            bforms = [rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(s)) for s in base.get(mid, [])
                      if Chem.MolFromSmiles(s) is not None]
            st = stage_keys(tag, mid, RUNS[tag], cache)
            reached = [k for k, v in st.items() if tkey in v]
            parent_in_base25 = tkey in {da.okey(x) for x in base.get(mid, [])} and tkey not in raw_keys
            par = parents(s0, tkey, tr14, ext14)
            rec = dict(tag=tag, molecule_id=mid, src=str(L.src[mid]).split('|')[0], artefact=artefact,
                       parent_in_base25=parent_in_base25, formula=form, mass=round(mass, 4),
                       ppm=round(ppm, 2), in_pubchem=in_pc, in_pool=tkey in pool_keys, in_np=bool(t14 & np14) or tkey in npkey,
                       in_train=bool(t14 & tr14) or tkey in trkey, in_ext=bool(t14 & ext14),
                       pc_bucket=bucket, pc_lit_rank=r_lit, pool_bucket=int(pool_f.get(form, 0)),
                       f_top1=bool(bforms[:1] and bforms[0] == form), f_top5=form in bforms[:5], f_top25=form in bforms,
                       reached='|'.join(reached), n_parent_train=len(par['train']), n_parent_ext=len(par['ext']),
                       parent_edits='|'.join(sorted({e for e, _ in par['train'] | par['ext']})))
            rows.append(rec)
        print(f'[{tag}] done', flush=True)
    A = pd.DataFrame(rows)
    # searchable structure databases only: the external spectral libraries are where the panel queries came from,
    # so 'present in a measured library' is circular for these panels and is NOT counted as indexed.
    A['indexed'] = A.in_pubchem | A.in_pool | A.in_np | A.in_train
    A['cat'] = np.select([A.parent_in_base25, ~A.indexed, A.ppm > 10, A.reached != '', A.in_pool],
                         ['0 label artefact (parent in top 25)', 'A absent from structure DBs', 'B mass/adduct',
                          'C reached a scorer', 'D pool, unexported'], 'E PubChem/NP only, not in pool')
    A.to_csv(f'{D}/universe_audit.csv', index=False)
    report(A)


def report(A):
    N = {'v1': 420, 'v2': 293, 'v4': 235}
    print('\n=== first point of unavailability (193 outside-family natural misses)')
    t = pd.crosstab(A.cat, A.tag, margins=True)
    print(t.to_string())
    print('\nfraction of misses / of all panel molecules:')
    for c, g in A.groupby('cat'):
        print(f'  {c:28s} {len(g):4d}  {len(g) / len(A):.3f} of misses  {len(g) / sum(N.values()):.3f} of 948 molecules')
    print('\n=== presence (any match)')
    print(f'  label artefacts (salt / hydrate / isotope / charge): {int(A.artefact.sum())}; parent already in base top 25: '
          f'{int(A.parent_in_base25.sum())}')
    for c in ('in_pubchem', 'in_pool', 'in_np', 'in_train', 'in_ext'):
        print(f'  {c:11s} {int(A[c].sum()):4d} / {len(A)}')
    print(f'  mass error > 10 ppm: {int((A.ppm > 10).sum())}; NaN: {int(A.ppm.isna().sum())}')
    print('\n=== truth formula among base formulas: top1 %d, top5 %d, top25 %d / %d' %
          (A.f_top1.sum(), A.f_top5.sum(), A.f_top25.sum(), len(A)))
    p = A[A.in_pubchem]
    print('=== PubChem bucket (same formula) for indexed truths: median %d, IQR %s; literature rank in bucket: median %s, '
          '<=10 %d, <=100 %d of %d' % (p.pc_bucket.median(), p.pc_bucket.quantile([.25, .75]).tolist(),
                                       p.pc_lit_rank.median(), (p.pc_lit_rank <= 10).sum(), (p.pc_lit_rank <= 100).sum(), len(p)))
    print('=== stages reached (C):', Counter(s for r in A.reached for s in r.split('|') if s).most_common())
    print('\n=== measured-parent reachability (one analog_gen edit from a measured reference structure)')
    for c, g in A.groupby('cat'):
        print(f'  {c:28s} n={len(g):3d}  train parent {int((g.n_parent_train > 0).sum()):3d}  '
              f'any measured parent {int(((g.n_parent_train > 0) | (g.n_parent_ext > 0)).sum()):3d}')
    print('  all: train %d, any %d / %d; edits %s' % ((A.n_parent_train > 0).sum(), ((A.n_parent_train > 0) | (A.n_parent_ext > 0)).sum(),
                                                     len(A), Counter(e for r in A.parent_edits for e in r.split('|') if e).most_common(12)))
    print('\nby source (top):'); print(pd.crosstab(A.src, A.cat).loc[A.src.value_counts().index[:10]].to_string())


if __name__ == '__main__':
    main()
