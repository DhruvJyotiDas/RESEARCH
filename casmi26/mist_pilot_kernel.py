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
try:
    import rdkit  # noqa: F401
except ImportError:  # offline RDKit wheel shipped with the V66AG inputs (same one the submission notebook installs)
    import subprocess
    _tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    _wh = sorted(Path('/kaggle/input').rglob(f'rdkit-*-{_tag}-*.whl'))
    assert _wh, 'no offline RDKit wheel attached'
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '-q', str(_wh[0])])
    print('installed', _wh[0].name, flush=True)
N_MOL = int(os.environ.get('N_MOL', '60'))
BUDGET = float(os.environ.get('BUDGET_S', str(11 * 3600)))
ck = glob.glob('/kaggle/input/**/weights/mist_fp.ckpt', recursive=True)
assert len(ck) == 1, ck
PKG = str(Path(ck[0]).parent.parent)
ADP = glob.glob(PKG + '/**/mist_adapter.py', recursive=True)[0]
sys.path.insert(0, os.path.dirname(ADP))
import hashlib as _hl  # noqa: E402
import mist_adapter as _ma  # noqa: E402  (unmodified pinned adapter)


class MistCPU(_ma.MistAdapter):
    """User-approved CPU runner: same pinned source loader (load_source: 8 source-file SHA-256s), same checkpoint size/MD5/
    SHA-256 checks, same architecture pins and strict state dict as MistAdapter.__init__; runs on CUDA when present."""
    def __init__(self, pkg, workdir):
        self.api = _ma.load_source(pkg)
        self.torch = self.api.torch
        device = 'cuda' if self.torch.cuda.is_available() else 'cpu'
        paths = list(Path(pkg).rglob('mist_fp.ckpt'))
        assert len(paths) == 1, paths
        blob = paths[0].read_bytes()
        assert len(blob) == _ma.CHECKPOINT_BYTES, 'size'
        assert _hl.md5(blob).hexdigest() == _ma.CHECKPOINT_MD5, 'md5'
        ck_sha = _hl.sha256(blob).hexdigest()
        assert ck_sha == _ma.CHECKPOINT_SHA256, 'sha256'
        del blob
        ck = self.torch.load(paths[0], map_location='cpu', weights_only=True)
        hp = dict(ck['hyper_parameters'])
        assert hp.get('model') == 'MistNet' and hp['fp_names'] == ['morgan4096'], hp.get('model')
        expected = dict(hidden_size=512, peak_attn_layers=3, num_heads=8, form_embedder='pos-cos',
                        iterative_preds='growing', refine_layers=5, top_layers=1, pairwise_featurization=True,
                        no_diffs=True, embed_instrument=False, cls_type='ms1', set_pooling='cls', max_peaks=None,
                        magma_modulo=512, magma_aux_loss=True, shuffle_train=False)
        bad = {k: (hp.get(k), v) for k, v in expected.items() if hp.get(k) != v}
        assert not bad, bad
        self.hp, self.device = hp, device
        self.model = self.api.MistNet(**hp)
        self.model.load_state_dict(ck['state_dict'], strict=True)
        del ck
        self.model.eval().to(device)
        workdir = Path(workdir); workdir.mkdir(parents=True, exist_ok=True); self.workdir = workdir
        fh = dict(hp); fh.update(subform_folder=str(workdir), cache_featurizers=False, augment_data=False,
                                 forward_labels=None, forward_aug_folder=None, magma_folder=None)
        self.spec_featurizer = self.api.feats.PeakFormulaTest(**fh)
        self.fp_featurizer = self.api.feats.FingerprintFeaturizer(fp_names=hp['fp_names'])
        self.metadata = dict(checkpoint_sha256=ck_sha, device=device, strict_state=True, runner='MistCPU')

D = os.path.dirname(glob.glob('/kaggle/input/**/casmi26-mist-pilot/cands.parquet', recursive=True)[0])
Q = pd.read_parquet(f'{D}/queries.parquet')
C = pd.read_parquet(f'{D}/cands.parquet')
mols = open(f'{D}/molecules.txt').read().split()[:N_MOL]
W = Path('/kaggle/working')
ad = MistCPU(PKG, W / 'mist_subforms')
print('adapter ready', ad.metadata, round(time.time() - T0, 1), 's', flush=True)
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
