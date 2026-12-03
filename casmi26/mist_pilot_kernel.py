"""Kaggle GPU job: MIST (MassSpecGym checkpoint) scores for edit neighbourhoods + V66AG lists. No labels are attached.

Inputs (dataset dhruvjyoti/casmi26-mist-pilot): queries.parquet (query spectra), cands.parquet (molecule_id, smiles),
molecules.txt (processing order; first N_MOL are run). Model: ahmedberatozer/casmi26-mist-msg-v1 via its pinned adapter.
Per molecule: candidate fingerprint (official morgan4096 featurizer) and formula; per formula group, ONE fingerprint
prediction per supported query spectrum ([M+H]+/[M+Na]+), score = mean over spectra of cosine(pred, candidate fp).
Output: /kaggle/working/mist_scores.parquet (molecule_id, smiles, formula, mist, n_rows), timing.json; checkpointed.
"""
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

T0 = time.time()
N_MOL = int(os.environ.get('N_MOL', '60'))
BUDGET = float(os.environ.get('BUDGET_S', str(11 * 3600)))
ck = glob.glob('/kaggle/input/**/weights/mist_fp.ckpt', recursive=True)
assert len(ck) == 1, ck
PKG = str(Path(ck[0]).parent.parent)
ADP = glob.glob(PKG + '/**/mist_adapter.py', recursive=True)[0]
sys.path.insert(0, os.path.dirname(ADP))
from mist_adapter import MistAdapter  # noqa: E402

D = os.path.dirname(glob.glob('/kaggle/input/**/casmi26-mist-pilot/cands.parquet', recursive=True)[0])
Q = pd.read_parquet(f'{D}/queries.parquet')
C = pd.read_parquet(f'{D}/cands.parquet')
mols = open(f'{D}/molecules.txt').read().split()[:N_MOL]
W = Path('/kaggle/working')
ad = MistAdapter(PKG, W / 'mist_subforms', device='cuda')
print('adapter ready', round(time.time() - T0, 1), 's', flush=True)
qby = {m: g for m, g in Q.groupby('molecule_id')}
cby = {m: list(dict.fromkeys(g.smiles)) for m, g in C.groupby('molecule_id')}
out, timing, fails = [], [], {}


def save():
    pd.DataFrame(out, columns=['molecule_id', 'smiles', 'formula', 'mist', 'n_rows']).to_parquet(W / 'mist_scores.parquet', index=False)
    json.dump(dict(timing=timing, failures=fails, elapsed=time.time() - T0, n_done=len(timing)),
              open(W / 'timing.json', 'w'))


for mi, mid in enumerate(mols):
    if time.time() - T0 > BUDGET:
        print('budget reached', flush=True)
        break
    t1 = time.time()
    groups = {}
    for s in cby.get(mid, []):
        try:
            f, fp, prod = ad.candidate(s)
            groups.setdefault(f, [prod, [], []])
            groups[f][1].append(s); groups[f][2].append(np.asarray(fp, np.float32))
        except Exception as e:
            fails[f'cand:{type(e).__name__}:{e}'[:80]] = fails.get(f'cand:{type(e).__name__}:{e}'[:80], 0) + 1
    t_fp = time.time() - t1
    rows = qby.get(mid)
    n_pred = 0
    for fi, (f, (prod, smis, fps)) in enumerate(groups.items()):
        feats = []
        if rows is not None:
            for ri, r in enumerate(rows.to_dict('records')):
                try:
                    ft, _ = ad.feature(r, f, f'{mid}_{fi}_{ri}', prod)
                    feats.append(ft)
                except Exception as e:
                    k = f'feat:{e}'[:80]; fails[k] = fails.get(k, 0) + 1
        if not feats:
            out.extend((mid, s, f, np.nan, 0) for s in smis)
            continue
        pred = ad.predict(feats); n_pred += len(feats)
        F = np.stack(fps)
        sc = np.zeros(len(smis), np.float32)
        for a in range(0, len(smis), 4096):
            sc[a:a + 4096] = ad.cosine(pred, F[a:a + 4096]).mean(0)
        out.extend((mid, s, f, float(v), len(feats)) for s, v in zip(smis, sc))
    timing.append(dict(mid=mid, n_cands=len(cby.get(mid, [])), n_formulas=len(groups), n_pred=n_pred,
                       t_fp=round(t_fp, 2), t_total=round(time.time() - t1, 2)))
    print(mi, timing[-1], flush=True)
    if mi % 5 == 0:
        save()
save()
print('done', len(timing), 'molecules', round(time.time() - T0, 1), 's', flush=True)
