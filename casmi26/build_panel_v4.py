"""Build the fresh labelled holdout panel v4 (evaluation only; never uploaded with labels).

Selection (fixed before any pipeline output on v4 exists; documented in PANEL_V4.md):
  frame      MassBank-harmonized LC-ESI MS2 + external GNPS-collection library (extlib) (v1's frame: after the
             exclusions below it holds only alkylamine amides) + three newer public compilations: GNPS community CC0
             snapshot 2026-11-13, open MassBank/GNPS2/MultiMS2 compilation 2026-10-07, MassBank 2026.11 release.
             MULTIPLEX synthesis-library spectra are excluded everywhere.
  spectra    adduct in the competition's 10 adducts; peaks <= precursor + 2, >= 3 peaks; precursor within 20 ppm of
             the structure's adduct m/z.
  exclude    structure (inchikey14) in competition train / MassSpecGym (all folds) / panels p3, v1, v2, v3 / any
             structure with a spectrum from the MS2DeepScore training or test sets;
             structure whose tautomer-insensitive metric key equals the metric key of any of those structures;
             molecule with ANY spectrum duplicating a spectrum of train, of panels p3/v1/v2/v3, or of another v4
             molecule (same polarity, |precursor diff| <= 0.01 Da, cosine >= 0.95 at 0.01 Da, sqrt intensities).
  compose    alkylamine libraries (GNPS-ALKYLAMINES*, one synthetic amide family) capped at 15 % of the panel
             (deterministic sample); everything else kept.
  per mol    <= 6 spectra, one per (adduct, CE/10 bucket), same as v1.
usage: python build_panel_v4.py
"""
import hashlib
import json
import os

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

import compare_channels as cc

RDLogger.DisableLog('rdApp.*')
D = '/home/user/data'
OUT = f'{D}/pseudo_v4'
ALK_SHARE = 0.15
COS_DUP, MZ_TOL, PREC_TOL = 0.95, 0.01, 0.01
TA = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+', '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-',
      '[M+Cl]-']
AMAP = {'[M+H-H2O]+': '[M-H2O+H]+', '[M+H-2H2O]+': '[M-2H2O+H]+', '[M-H-H2O]-': '[M-H2O-H]-', '[M+HCOO]-': '[M+CH2O2-H]-',
        '[M+FA-H]-': '[M+CH2O2-H]-', '[M+CHO2]-': '[M+CH2O2-H]-'}
ADD = {'[M+H]+': 1.007276, '[M+NH4]+': 18.033823, '[M-H2O+H]+': 1.007276 - 18.010565, '[M-2H2O+H]+': 1.007276 - 36.02113,
       '[M+Na]+': 22.989218, '[M+K]+': 38.963158, '[M-H]-': -1.007276, '[M-H2O-H]-': -1.007276 - 18.010565,
       '[M+CH2O2-H]-': 44.998201, '[M+Cl]-': 34.969402}
LOG = []


def log(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def ce_ev(s, prec):        # identical to build_pseudotest.py
    import re
    s = str(s) if s is not None else ''
    nums = [float(x) for x in re.findall(r'\d+(?:\.\d+)?', s)]
    if not nums: return [40.0]
    if '%' in s or 'nce' in s.lower() or 'nominal' in s.lower():
        return [round(n * prec / 500.0, 1) for n in nums[:3]]
    if s.strip().upper().endswith('V') and 'EV' not in s.upper():
        return [40.0]
    return nums[:3]


def clean(mz, it, prec):
    mz, it = np.asarray(mz, float), np.asarray(it, float)
    ok = (mz > 0) & (mz <= prec + 2) & (it > 0)
    mz, it = mz[ok], it[ok]
    if len(mz) < 3: return None
    o = np.argsort(mz)
    return mz[o], it[o] / it.max()


def cosine(a, b):
    (ma, ia), (mb, ib) = a, b
    ia, ib = np.sqrt(ia), np.sqrt(ib)
    na, nb = np.linalg.norm(ia), np.linalg.norm(ib)
    if na == 0 or nb == 0: return 0.0
    i = j = 0; s = 0.0; used = set()
    pairs = []
    for x in range(len(ma)):
        lo = np.searchsorted(mb, ma[x] - MZ_TOL); hi = np.searchsorted(mb, ma[x] + MZ_TOL, side='right')
        for y in range(lo, hi):
            pairs.append((ia[x] * ib[y], x, y))
    pairs.sort(reverse=True); ux, uy = set(), set()
    for v, x, y in pairs:
        if x in ux or y in uy: continue
        ux.add(x); uy.add(y); s += v
    return s / (na * nb)


def candidates():
    rows = []
    b = pd.read_parquet(f'{D}/ext/mbh/spectra.parquet')
    b = b[b.instrument_type.str.contains('LC-ESI', na=False) & (b.ms_type == 'MS2') & b.smiles.notna()]
    b['ik14'] = b.inchikey.str[:14]; b['adduct'] = b.adduct.replace(AMAP); b = b[b.adduct.isin(TA)]
    for r in b.itertuples(index=False):
        rows.append(dict(src='mbh:' + str(r.source_institution), ik14=r.ik14, smiles=r.smiles, adduct=r.adduct,
                         mode='positive' if str(r.ion_mode).lower().startswith('p') else 'negative',
                         prec=float(r.precursor_mz), mz=r.mzs, it=r.intensities,
                         ce=ce_ev(r.collision_energy, float(r.precursor_mz)), ce_orig=str(r.collision_energy)))
    m = pd.read_parquet(f'{D}/ext/extlib/ext_meta.parquet')
    MZ = np.load(f'{D}/ext/extlib/ext_mz.npy', mmap_mode='r'); IN = np.load(f'{D}/ext/extlib/ext_in.npy', mmap_mode='r')
    m['adduct'] = m.adduct.replace(AMAP)
    ms2ds_keys = set(m[m.source_library.str.startswith('ms2deepscore')].inchikey14)
    sel = m[~m.source_library.str.startswith('MULTIPLEX') & ~m.source_library.str.startswith('ms2deepscore') &
            m.adduct.isin(TA)]
    for i, r in sel.iterrows():
        rows.append(dict(src='ext:' + r.source_library, ik14=r.inchikey14, smiles=r.normalized_smiles, adduct=r.adduct,
                         mode=r.ionization_mode, prec=float(r.precursor_mz), mz=MZ[i], it=IN[i], ce=[40.0],
                         ce_orig='unknown'))
    # --- newer public libraries (downloaded to ext_new/; parquet only): GNPS community CC0 snapshot (2026-11-13),
    # open MassBank/GNPS2/MultiMS2 compilation (2026-10-07), MassBank 2026.11 release rows of extclean (2026-12-03)
    X = f'{D}/ext_new'
    fin = lambda v: v is not None and np.isfinite(v)
    g = pd.read_parquet(f'{X}/gnpscc0/gnps_cc0_trainschema.parquet')
    g['adduct'] = g.adduct.replace(AMAP)
    g = g[g.adduct.isin(TA) & ~g.library.str.contains('MULTIPLEX', na=False)]
    for r in g.itertuples(index=False):
        ce = float(r.collision_energy_ev) if fin(r.collision_energy_ev) else 40.0
        rows.append(dict(src='gnpscc0:' + str(r.library), ik14=r.inchikey14, smiles=r.normalized_smiles, adduct=r.adduct,
                         mode=r.ionization_mode, prec=float(r.precursor_mz), mz=r.ms2_mzs, it=r.ms2_normalized_intensities,
                         ce=[ce], ce_orig='unknown' if not fin(r.collision_energy_ev) else str(ce)))
    o = pd.read_parquet(f'{X}/open/public_spectra.parquet')
    o['adduct'] = o.adduct.replace(AMAP)
    o = o[o.clean.astype(bool) & o.adduct.isin(TA) & ~o.library.astype(str).str.contains('MULTIPLEX')]
    for r in o.itertuples(index=False):
        ce = float(r.collision_energy_ev) if fin(r.collision_energy_ev) else 40.0
        rows.append(dict(src=f'open:{r.source}:{r.library}', ik14=str(r.inchikey14)[:14], smiles=r.smiles, adduct=r.adduct,
                         mode=r.ionization_mode, prec=float(r.precursor_mz), mz=r.ms2_mzs, it=r.ms2_normalized_intensities,
                         ce=[ce], ce_orig='unknown' if not fin(r.collision_energy_ev) else str(ce)))
    e = pd.read_parquet(f'{X}/extclean/spectra.parquet')
    e = e[(e.source == 'MassBank') & e.instrument_type.str.contains('LC-ESI', na=False) & e.smiles.notna()]
    e['adduct'] = e.adduct.replace(AMAP); e = e[e.adduct.isin(TA)]
    for r in e.itertuples(index=False):
        acc = str(r.accession).split('-')
        rows.append(dict(src='mb2611:' + (acc[1] if len(acc) > 2 and acc[0] == 'MSBNK' else acc[0][:4]),
                         ik14=str(r.inchikey14)[:14], smiles=r.smiles, adduct=r.adduct,
                         mode='positive' if str(r.ion_mode).upper().startswith('P') else 'negative',
                         prec=float(r.precursor_mz), mz=r.mz, it=r.intensity,
                         ce=ce_ev(r.collision_energy, float(r.precursor_mz)), ce_orig=str(r.collision_energy)))
    df = pd.DataFrame(rows)
    df = df[df.ik14.astype(str).str.len() == 14]
    log('frame spectra', len(df), 'structures', df.ik14.nunique())
    cl = [clean(r.mz, r.it, r.prec) for r in df.itertuples(index=False)]
    keep = [c is not None for c in cl]
    df = df[keep].copy(); df['mz'] = [c[0] for c in cl if c is not None]; df['it'] = [c[1] for c in cl if c is not None]
    mass = {}
    for s in df.smiles.unique():
        mol = Chem.MolFromSmiles(s); mass[s] = ExactMolWt(mol) if mol is not None else np.nan
    df['M'] = df.smiles.map(mass)
    df['ppm'] = (df.prec - (df.M + df.adduct.map(ADD))) / df.prec * 1e6
    df = df[df.ppm.abs() <= 20]
    log('after peak / precursor checks: spectra', len(df), 'structures', df.ik14.nunique())
    return df, ms2ds_keys


def main():
    os.makedirs(OUT, exist_ok=True)
    df, ms2ds_keys = candidates()
    train = pd.read_parquet(f'{D}/pool/train_structs.parquet', columns=['inchikey14', 'key'])
    train_ik = set(pd.read_parquet(f'{D}/trainlib_meta.parquet', columns=['inchikey14']).inchikey14.unique()) | set(train.inchikey14)
    msg = pd.read_parquet(f'{D}/msg/msg_keys.parquet')
    prev = {v: pd.read_csv(f'{D}/pseudo_labels_{v}.csv') for v in ('p3', 'v1', 'v2', 'v3')}
    prev_ik = set().union(*[set(p.ik14) for p in prev.values()])
    ex = {'train': train_ik, 'MassSpecGym': set(msg.ik14), 'p3/v1/v2/v3': prev_ik, 'MS2DeepScore sets': ms2ds_keys}
    st = df.groupby('ik14').agg(smiles=('smiles', 'first'), src=('src', lambda x: '|'.join(sorted(set(x)))), n=('src', 'size')).reset_index()
    for name, s in ex.items():
        log(f'exclude by inchikey14 ({name}):', int(st.ik14.isin(s).sum()))
    st = st[~st.ik14.isin(set().union(*ex.values()))].copy()
    log('structures after inchikey14 exclusion', len(st))
    # metric-key exclusion (tautomer-insensitive; catches stereo / tautomer variants with a different inchikey14)
    st['key'] = [cc.key(s) for s in st.smiles]
    st = st[st.key.notna()]
    forms = {CalcMolFormula(Chem.MolFromSmiles(s)) for s in st.smiles}
    msg_same = [s for s in msg.smiles if isinstance(s, str) and (lambda m: m is not None and CalcMolFormula(m) in forms)(Chem.MolFromSmiles(s))]
    keyset = {'train': set(train.key.dropna()), 'MassSpecGym': {cc.key(s) for s in msg_same},
              'p3/v1/v2/v3': set().union(*[{cc.key(s) for s in p.smiles} for p in prev.values()])}
    for name, s in keyset.items():
        log(f'exclude by metric key ({name}):', int(st.key.isin(s).sum()))
    st = st[~st.key.isin(set().union(*keyset.values()))]
    st = st.drop_duplicates('key')      # one molecule per metric key inside the panel
    log('structures after metric-key exclusion', len(st))
    df = df[df.ik14.isin(set(st.ik14))].copy()
    df['key'] = df.ik14.map(dict(zip(st.ik14, st.key)))
    # spectra per molecule: <= 6, one per (adduct, CE bucket) -- same rule as v1
    df = df.sample(frac=1, random_state=3)
    df['b'] = df.ik14 + '|' + df.adduct + '|' + df.ce.map(lambda c: str(round(c[0] / 10)))
    df = df.drop_duplicates('b'); df = df[df.groupby('ik14').cumcount() < 6].copy()
    # spectral duplicates vs train / previous panels / other v4 molecules
    dup = spectral_duplicates(df)
    log('molecules with a duplicate spectrum:', {k: len(v) for k, v in dup.items()})
    bad = set().union(*dup.values())
    df = df[~df.ik14.isin(bad)]
    st = st[st.ik14.isin(set(df.ik14))]
    alk = st[st.src.str.contains('ALKYLAMINES')]; other = st[~st.src.str.contains('ALKYLAMINES')]
    n_alk = int(round(ALK_SHARE * len(other) / (1 - ALK_SHARE)))
    alk = alk.sort_values('ik14').sample(n=min(n_alk, len(alk)), random_state=44)
    keep = set(other.ik14) | set(alk.ik14)
    log('eligible: other', len(other), '| alkylamine', len(st) - len(other), '-> kept', len(alk), '| panel', len(keep))
    df = df[df.ik14.isin(keep)]
    write(df)


def spectral_duplicates(df):
    """molecules whose spectra duplicate a train / earlier-panel / other-v4 spectrum (see module doc)."""
    q = df[['ik14', 'mode', 'prec', 'mz', 'it']].reset_index(drop=True)
    out = {'train': set(), 'panels p3/v1/v2/v3': set(), 'within v4': set()}
    # train: scan by row group, keep only rows inside a precursor window of some query
    pf = pq.ParquetFile(f'{D}/comp/train.parquet')
    qp = np.sort(q.prec.values)
    def in_window(v):
        i = np.searchsorted(qp, v - PREC_TOL)
        return (i < len(qp)) & (np.abs(qp[np.minimum(i, len(qp) - 1)] - v) <= PREC_TOL)
    hits = []
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g, columns=['precursor_mz', 'ionization_mode'])
        p = t.column('precursor_mz').to_numpy(zero_copy_only=False)
        w = in_window(p)
        if w.any():
            idx = np.where(w)[0]
            t2 = pf.read_row_group(g, columns=['precursor_mz', 'ionization_mode', 'ms2_mzs', 'ms2_normalized_intensities',
                                               'inchikey14']).take(pa.array(idx))
            hits.append(t2.to_pandas())
    T = pd.concat(hits) if hits else pd.DataFrame()
    log('train spectra inside a query precursor window:', len(T))
    ref = [('train', T.precursor_mz.values, T.ionization_mode.values,
            [clean(a, b, p) for a, b, p in zip(T.ms2_mzs, T.ms2_normalized_intensities, T.precursor_mz)])]
    P = []
    for v, path in (('p3', 'pseudo_p3'), ('v1', 'pseudo'), ('v2', 'pseudo_v2'), ('v3', 'pseudo_v3')):
        t = pd.read_parquet(f'{D}/{path}/test.parquet'); P.append(t)
    P = pd.concat(P)
    ref.append(('panels p3/v1/v2/v3', P.precursor_mz.values, P.ionization_mode.values,
                [clean(a, b, p) for a, b, p in zip(P.ms2_mzs, P.ms2_normalized_intensities, P.precursor_mz)]))
    for name, prec, mode, specs in ref:
        o = np.argsort(prec); prec, mode = prec[o], np.asarray(mode)[o]; specs = [specs[i] for i in o]
        for r in q.itertuples():
            lo = np.searchsorted(prec, r.prec - PREC_TOL); hi = np.searchsorted(prec, r.prec + PREC_TOL, side='right')
            for j in range(lo, hi):
                if mode[j] != r.mode or specs[j] is None: continue
                if cosine((r.mz, r.it), specs[j]) >= COS_DUP:
                    out[name].add(r.ik14); break
    o = np.argsort(q.prec.values); qs = q.iloc[o].reset_index(drop=True)
    for i in range(len(qs)):
        j = i + 1
        while j < len(qs) and qs.prec[j] - qs.prec[i] <= PREC_TOL:
            if qs.ik14[i] != qs.ik14[j] and qs['mode'][i] == qs['mode'][j] and \
                    cosine((qs.mz[i], qs.it[i]), (qs.mz[j], qs.it[j])) >= COS_DUP:
                out['within v4'].update([qs.ik14[i], qs.ik14[j]])
            j += 1
    return out


def write(df):
    BPI = float(pd.read_parquet(f'{D}/comp/test.parquet').base_peak_intensity.median())
    mol_id = {k: 'm_' + hashlib.md5(('ptv4' + k).encode()).hexdigest()[:6] for k in df.ik14.unique()}
    assert len(set(mol_id.values())) == len(mol_id)
    out = pd.DataFrame(dict(
        molecule_id=df.ik14.map(mol_id).values,
        spectrum_id=['s_' + hashlib.md5(f'v4{k}{i}'.encode()).hexdigest()[:8] for i, k in enumerate(df.ik14)],
        ms2_mzs=list(df.mz), ms2_normalized_intensities=list(df.it), base_peak_intensity=BPI,
        adduct=df.adduct.values, ionization_mode=df['mode'].values, instrument_type='timsTOF', precursor_mz=df.prec.values,
        collision_energy_orig=[','.join(str(int(round(x))) for x in c) for c in df.ce], collision_energy_ev=list(df.ce),
        collision_energy_orig_units='eV'))
    out = out.sample(frac=1, random_state=4).reset_index(drop=True)
    out.to_parquet(f'{OUT}/test.parquet', index=False)
    pd.DataFrame(dict(molecule_id=sorted(out.molecule_id.unique()), smiles='CCO')).to_csv(f'{OUT}/sample_submission.csv', index=False)
    lab = df.drop_duplicates('ik14')[['ik14', 'smiles', 'src', 'key']].assign(molecule_id=lambda d: d.ik14.map(mol_id))
    lab.to_csv(f'{D}/pseudo_labels_v4.csv', index=False)          # labels stay local, never uploaded
    open(f'{OUT}/exclude_ik14.txt', 'w').write('\n'.join(sorted(lab.ik14)))
    log('PANEL v4: molecules', out.molecule_id.nunique(), 'spectra', len(out))
    json.dump(LOG, open(f'{OUT}/build_log.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
