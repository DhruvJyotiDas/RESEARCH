"""Patch the V66AG notebook so that one run scores a labelled pseudo-test (evaluation only, never submitted).

usage: python make_pseudo_v66.py <v66ag.ipynb> <out_dir> <kernel_id> <panel: p3|v1|v3>
(panels live in dataset dhruvjyoti/casmi26-pseudo-panels/<panel>/{pseudo_test.parquet,pseudo_sample.csv,exclude_ik14.txt})

What the run sees:
  - test.parquet / sample_submission.csv: the pseudo-test (dataset with test.parquet, sample_submission.csv,
    exclude_ik14.txt).
  - train.parquet: the competition file minus every spectrum whose inchikey14 is in exclude_ik14.txt (spectra-only
    removal: structures stay reachable through the candidate databases, e.g. COCONUT/PubChem tiers).
  - external spectral libraries (apex-extlib Sources A/B/C): reference spectra of excluded structures dropped.
Mechanism: a setup cell builds /tmp/pcomp and a sitecustomize.py (on PYTHONPATH, so the frozen-pipeline subprocesses
inherit it) that remaps reads of the competition's test/train/sample files (pandas, pyarrow) to /tmp/pcomp; COMP is
rebound to /tmp/pcomp right after the session cell. Exposure through pretrained weights is NOT removed.
"""
import base64
import copy
import hashlib
import json
import lzma
import os
import re
import sys

SETUP = r'''# ===== PSEUDO-TEST SETUP (offline evaluation run; never submitted) =====
import os, sys, glob, shutil, textwrap
import pyarrow as _pa, pyarrow.parquet as _pq, pyarrow.compute as _pc
# panel files are deliberately NOT named test.parquet: upstream code globs /kaggle/input/**/test.parquet
_PT = sorted(glob.glob('/kaggle/input/**/casmi26-pseudo-panels/%(panel)s/pseudo_test.parquet', recursive=True), key=len)
assert _PT, 'pseudo panel dataset not attached'
_SRC = os.path.dirname(_PT[0]); _PCOMP = '/tmp/pcomp'
os.makedirs(_PCOMP, exist_ok=True)
shutil.copy(os.path.join(_SRC, 'pseudo_test.parquet'), os.path.join(_PCOMP, 'test.parquet'))
shutil.copy(os.path.join(_SRC, 'pseudo_sample.csv'), os.path.join(_PCOMP, 'sample_submission.csv'))
_EXCL = sorted(set(open(os.path.join(_SRC, 'exclude_ik14.txt')).read().split()))
_TR = sorted((p for p in glob.glob('/kaggle/input/**/train.parquet', recursive=True) if 'mass-spectra' in p.lower()), key=len)[0]
_pf = _pq.ParquetFile(_TR); _w = None; _kept = _drop = 0
_ex = _pa.array(_EXCL, type=_pa.string())
for _i in range(_pf.num_row_groups):
    _t = _pf.read_row_group(_i)
    _m = _pc.invert(_pc.is_in(_t.column('inchikey14').cast(_pa.string()), value_set=_ex))
    _f = _t.filter(_m); _kept += _f.num_rows; _drop += _t.num_rows - _f.num_rows
    if _w is None:
        _w = _pq.ParquetWriter(os.path.join(_PCOMP, 'train.parquet'), _t.schema)
    _w.write_table(_f)
_w.close()
print('[pseudo] train spectra kept', _kept, 'dropped', _drop, '| excluded structures', len(_EXCL), flush=True)
os.makedirs('/tmp/pc_site', exist_ok=True)
open('/tmp/pc_site/sitecustomize.py', 'w').write(textwrap.dedent("""
    import os, sys
    _PC = os.environ.get('PSEUDO_COMP')
    def _remap(p):
        try:
            s = os.fspath(p)
        except TypeError:
            return p
        if not isinstance(s, str) or not s.startswith('/kaggle/input') or 'mass-spectra' not in s.lower():
            return p
        b = os.path.basename(s)
        if b in ('test.parquet', 'train.parquet', 'sample_submission.csv'):
            return os.path.join(_PC, b)
        return p
    def install():
        if not _PC:
            return
        import pandas as pd, pyarrow.parquet as pq
        if getattr(pd, '_pc_patched', False):
            return
        _rp, _rc, _rt, _md, _sc = pd.read_parquet, pd.read_csv, pq.read_table, pq.read_metadata, pq.read_schema
        pd.read_parquet = lambda path, *a, **k: _rp(_remap(path), *a, **k)
        pd.read_csv = lambda path, *a, **k: _rc(_remap(path), *a, **k)
        pq.read_table = lambda source, *a, **k: _rt(_remap(source), *a, **k)
        pq.read_metadata = lambda where, *a, **k: _md(_remap(where), *a, **k)
        pq.read_schema = lambda where, *a, **k: _sc(_remap(where), *a, **k)
        _pfi = pq.ParquetFile.__init__
        def _pf_init(self, source, *a, **k):
            _pfi(self, _remap(source), *a, **k)
        pq.ParquetFile.__init__ = _pf_init
        pd._pc_patched = True
    install()
    # chain to any other sitecustomize on the path
    import importlib.util as _u
    for _d in sys.path:
        _c = os.path.join(_d, 'sitecustomize.py')
        if _d and os.path.isfile(_c) and os.path.abspath(_d) != '/tmp/pc_site':
            _s = _u.spec_from_file_location('_orig_sitecustomize', _c); _m = _u.module_from_spec(_s)
            try:
                _s.loader.exec_module(_m)
            except Exception:
                pass
            break
"""))
os.environ['PSEUDO_COMP'] = _PCOMP; os.environ['PSEUDO_SRC'] = _SRC
os.environ['PYTHONPATH'] = '/tmp/pc_site' + (':' + os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else '')
sys.path.insert(0, '/tmp/pc_site')
import sitecustomize as _pcs_mod
if not hasattr(_pcs_mod, 'install'):
    import importlib.util as _u2
    _s2 = _u2.spec_from_file_location('pc_sitecustomize', '/tmp/pc_site/sitecustomize.py'); _pcs_mod = _u2.module_from_spec(_s2); _s2.loader.exec_module(_pcs_mod)
_pcs_mod.install()
'''

REBIND = r'''# ===== PSEUDO-TEST: rebind COMP to the pseudo competition directory =====
from pathlib import Path as _PcPath
COMP = _PcPath(os.environ['PSEUDO_COMP'])
print('[pseudo] COMP ->', COMP, '| IS_RERUN', globals().get('IS_RERUN'), flush=True)
'''

EXTLIB_FILTER = """  _pc_src = os.environ.get('PSEUDO_SRC')
  if _pc_src:
    from rdkit import Chem as _pcC
    _pc_ex = set(open(os.path.join(_pc_src, 'exclude_ik14.txt')).read().split())
    def _pc_key(r):
      if r[6]:
        return str(r[6])[:14]
      _m = _pcC.MolFromSmiles(str(r[7]))
      return _pcC.MolToInchiKey(_m)[:14] if _m is not None else ''
    _pc_n0 = len(refs)
    refs = [r for r in refs if _pc_key(r) not in _pc_ex]
    print('[pseudo] extlib reference spectra excluded', _pc_n0 - len(refs), flush=True)
  if not refs:
"""


def unpack(src):
    m = re.search(r"_v66ag_body = .*?b85decode\('([^']+)'\)", src)
    if m is None or 'exec(' not in src:
        return None, ''
    blob = m.group(1)
    return blob, lzma.decompress(base64.b85decode(blob)).decode()


def repack(src, blob, body):
    raw = body.encode()
    new_blob = base64.b85encode(lzma.compress(raw)).decode()
    old_sha = re.search(r"hexdigest\(\) == '([0-9a-f]{64})'", src).group(1)
    out = src.replace(blob, new_blob).replace(old_sha, hashlib.sha256(raw).hexdigest())
    return out


def main(base, out_dir, kernel_id, panel):
    slug = 'dhruvjyoti/casmi26-pseudo-panels'
    nb = json.load(open(base))
    cells = nb['cells']
    # external-library filter (packed cell containing the apex-extlib loader)
    hit = [i for i, c in enumerate(cells) if c['cell_type'] == 'code' and 'b85decode' in ''.join(c['source'])
           and '[apex-extlib] Total references after Source C' in unpack(''.join(c['source']))[1]]
    assert len(hit) == 1, hit
    src = ''.join(cells[hit[0]]['source']); blob, body = unpack(src)
    assert body.count('  if not refs:\n') == 1
    body = body.replace('  if not refs:\n', EXTLIB_FILTER)
    cells[hit[0]]['source'] = repack(src, blob, body)
    # COMP rebind after the session cell (the one that computes TEST_SIGNATURE)
    sess = [i for i, c in enumerate(cells) if c['cell_type'] == 'code' and 'b85decode' in ''.join(c['source'])
            and 'TEST_SIGNATURE' in unpack(''.join(c['source']))[1]]
    assert len(sess) == 1, sess
    mk = lambda text: dict(cell_type='code', execution_count=None, metadata={}, outputs=[], source=text)
    cells.insert(sess[0] + 1, mk(REBIND))
    first_code = next(i for i, c in enumerate(cells) if c['cell_type'] == 'code')
    cells.insert(first_code, mk(SETUP % dict(panel=panel)))
    for c in cells:
        if c['cell_type'] == 'code':
            c['outputs'] = []; c['execution_count'] = None
    os.makedirs(out_dir, exist_ok=True)
    name = kernel_id.split('/')[-1]
    json.dump(nb, open(os.path.join(out_dir, name + '.ipynb'), 'w'))
    meta = json.load(open(os.path.join(os.path.dirname(base), 'kernel-metadata.json')))
    meta.update(id=kernel_id, title=name.replace('-', ' '), code_file=name + '.ipynb', is_private=True)
    meta['dataset_sources'] = list(dict.fromkeys(meta['dataset_sources'] + [slug]))
    json.dump(meta, open(os.path.join(out_dir, 'kernel-metadata.json'), 'w'), indent=1)
    print('written', out_dir, 'cells', len(cells))


if __name__ == '__main__':
    main(*sys.argv[1:5])
