"""Offline replay of the AS355/ABL1 formula_consensus reranker (code cell 35 of dhruvjyoti/casmi26-fork-as355 v1).

usage: python replay_rerank.py <in_submission.csv> <test.parquet> <out_submission.csv>
The reranker's code is taken verbatim from the notebook (only its final apply_overlay(...) call line is removed) and run
against a local asset tree with the same three inputs the notebook resolves under /kaggle/input:
  casmi26-v2-pool/pool_meta.parquet, casmi26-pubchem-popularity-prior/{pubchemlite_annotations.parquet,pool_*.npy},
  casmi26-v4b-models/code/casmi/chem.py.
Input lists only (no model scores): the reranker is a function of the top-25 list, precursor mass/adduct and catalogue
priors (PubChemLite citations/substances, LOTUS refs, NP flags, source mask).
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

NB = '/home/user/kaggle_kernels/fork_as355/casmi26-fork-as355.ipynb'
ASSETS = Path('/home/user/data/rerank_assets')
SRC = {'casmi26-v2-pool/pool_meta.parquet': '/home/user/data/pool/pool_meta.parquet',
       'casmi26-v4b-models/code/casmi/chem.py': '/home/user/data/v4b/casmi26-v4b-models/code/casmi/chem.py'}
for f in ('pubchemlite_annotations.parquet', 'pool_lsid.npy', 'pool_lpmid.npy', 'pool_lotus_refs.npy', 'pool_np.npy',
          'pool_src_mask.npy'):
    SRC[f'casmi26-pubchem-popularity-prior/{f}'] = f'/home/user/data/prior/{f}'


def assets():
    for rel, src in SRC.items():
        p = ASSETS / rel
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True); os.symlink(src, p)
    return ASSETS


def load_reranker():
    cells = [''.join(c['source']) for c in json.load(open(NB))['cells'] if c['cell_type'] == 'code']
    src = cells[34]
    assert src.startswith('"""Bounded shortlist rerankers'), 'cell 35 is not the reranker'
    lines = src.rstrip().splitlines()
    assert lines[-1].startswith("print(apply_overlay('formula_consensus'"), lines[-1]
    ns = {}
    exec(compile('\n'.join(lines[:-1]), 'as355_cell35', 'exec'), ns)
    return ns['apply_overlay']


def replay(in_csv, test_parquet, out_csv):
    apply_overlay = load_reranker()
    with tempfile.TemporaryDirectory() as td:
        comp = Path(td) / 'comp'; comp.mkdir()
        os.symlink(os.path.abspath(test_parquet), comp / 'test.parquet')
        work = Path(td) / 'work'; work.mkdir()
        shutil.copy(in_csv, work / 'submission.csv')
        diag = apply_overlay('formula_consensus', work / 'submission.csv', comp, assets())
        shutil.copy(work / 'submission.csv', out_csv)
    return diag


if __name__ == '__main__':
    print(replay(*sys.argv[1:4]))
