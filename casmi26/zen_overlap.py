"""Overlap filters for the plant-metabolite mzVault deposit (Zenodo 10.5281/zenodo.6916522, MD5 993ad3bf...).
Reads /home/user/data/ext_zen6916522/compounds.csv (extracted read-only from the .db). No model outputs used.
    python zen_overlap.py
"""
import glob

import pandas as pd
from rdkit import Chem, RDLogger

import dupaudit as da

RDLogger.DisableLog('rdApp.*')
D = '/home/user/data'


def ik14(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    return Chem.MolToInchiKey(m)[:14] if m is not None else None


def main():
    C = pd.read_csv(f'{D}/ext_zen6916522/compounds.csv')
    print('compounds', len(C))
    C['ik14'] = [ik14(s) for s in C.SmilesDescription]
    S = C[C.ik14.notna()].copy()
    print('with parsable structure', len(S), '| without structure (names only)', len(C) - len(S))
    da.warm(set(S.SmilesDescription)); S['key'] = [da.okey(s) for s in S.SmilesDescription]
    S = S.drop_duplicates('key'); print('distinct competition keys', len(S))
    tr = pd.read_parquet(f'{D}/pool/train_structs.parquet', columns=['inchikey14', 'key'])
    tl = set(pd.read_parquet(f'{D}/trainlib_meta.parquet', columns=['inchikey14']).inchikey14)
    msg = pd.read_parquet(f'{D}/msg/msg_keys.parquet')
    m14 = set(msg.ik14); da.warm(set(msg.smiles.dropna())); mkey = {da.okey(s) for s in msg.smiles.dropna().unique()}
    pan14, pkey = set(), set()
    for f in glob.glob(f'{D}/pseudo*/exclude_ik14.txt') + glob.glob(f'{D}/pseudo_panels/*/exclude_ik14.txt'):
        pan14 |= set(open(f).read().split())
    for f in glob.glob(f'{D}/pseudo_labels_*.csv'):
        for v in pd.read_csv(f).smiles.astype(str):
            pkey |= {da.okey(c) for c in v.split(',') if c}
    ext = set(pd.read_parquet(f'{D}/ext_new/gnpscc0/gnps_cc0_trainschema.parquet', columns=['inchikey14']).inchikey14)
    ext |= set(pd.read_parquet(f'{D}/ext_new/open/public_spectra.parquet', columns=['inchikey14']).inchikey14)
    ext |= set(pd.read_parquet(f'{D}/ext/extlib/ext_meta.parquet', columns=['inchikey14']).inchikey14)
    ext |= set(pd.read_parquet(f'{D}/ext/mbh/structures_with_fingerprints.parquet', columns=['inchikey']).inchikey.str[:14])
    S['train'] = S.ik14.isin(set(tr.inchikey14) | tl) | S.key.isin(set(tr.key))
    S['msg'] = S.ik14.isin(m14) | S.key.isin(mkey)
    S['panel'] = S.ik14.isin(pan14) | S.key.isin(pkey)
    S['ext_lib'] = S.ik14.isin(ext)
    n = len(S); x = S
    for c, lab in (('train', 'competition train (KNOWN checkpoint-training overlap: V9/V10/V11/CP train inside it)'),
                   ('msg', 'MassSpecGym (known for MIST; UNKNOWN for other third-party scorers)'),
                   ('panel', 'inspected panels p3/v1/v2/v3/v4'),
                   ('ext_lib', 'local public reference libraries (GNPS CC0 / open / extlib / MassBank-harmonized)')):
        x = x[~x[c]]
        print(f'after removing {lab}: {len(x)}  (overlap in full set {int(S[c].sum())}/{n})')
    S.to_csv(f'{D}/ext_zen6916522/overlap.csv', index=False)
    x[['CompoundId', 'Name', 'Formula', 'ik14', 'key', 'SmilesDescription']].to_csv(f'{D}/ext_zen6916522/survivors.csv', index=False)
    print('survivors', len(x)); print(x[['Name', 'Formula', 'ik14']].to_string(index=False))


if __name__ == '__main__':
    main()
