"""Build the labelled-v4 development run of the UNCHANGED 0.526 notebook v1 (59469723), full-pipeline mode.

Evaluation only; never submitted.  Starting point: kernels/fork_0526_v1_orig.ipynb (sha256 373dbb42...).  No XR cell.
Applied, in order:
  1. make_pseudo_v66.main  panel v4: test/sample/train remapped to the pseudo panel (train spectra of panel structures
     removed; external-library spectra of panel structures removed).  The test signature differs from the visible
     one, so the notebook sets IS_RERUN = True itself: full pipeline, no 12-molecule smoke limit in cell 36.
  2. patch_engine2_fallback   (validation runner: empty candidate window -> explicit empty entry; covered molecules
     untouched).  NO budget patches: every stage keeps its original budget and session guard.
  3. observation-only instrumentation (no list is changed):
     a. frozen cell 39: per molecule, the candidate that earned library_max (argmax of the engine's per-candidate
        lib_max feature) -> /kaggle/working/lib_best.json
     b. cell 36 (e160): export the V10/V9/CP/V11/ICE/GL score dicts, the formula-consensus lists (fusion input), the
        same-formula groups, the pre-FC top 25 and the audit -> globals E160_TRACE (read by the next cell)
     c. new cell after 36: writes e160_trace.parquet (molecule x candidate scores), e160_lists.json, a copy of
        submission.csv right after fusion (submission_post_e160.csv) and copies of the fuse modules for replay.
usage: python make_0526_v4.py <out_dir>
"""
import base64
import json
import os
import re
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import make_pseudo_v66 as mp
from patch_engine2_fallback import main as e2_main, patch_frozen

SRC = os.path.join(os.path.dirname(HERE), 'kernels', 'fork_0526_v1_orig.ipynb')
KID = 'dhruvjyoti/casmi26-0526-pseudo-v4'

LIB_OLD = "            lib_max = float(info.get('lib_max', 0.0))\n"
LIB_NEW = LIB_OLD + (
    "            try:   # observation only (0526 v4 dev run): which candidate earned lib_max\n"
    "                _lbi = list(FEATURES).index('lib_max')\n"
    "                if len(C.pid) and lib_max > 0:\n"
    "                    _lbj = int(np.argmax(X[:, _lbi]))\n"
    "                    LIB_BEST[str(mid)] = dict(smiles=str(C.smiles[_lbj]), key=str(C.key[_lbj]), cand_lib=float(X[_lbj, _lbi]), lib_max=lib_max,\n"
    "                                              n_tied=int((X[:, _lbi] >= X[_lbj, _lbi] - 1e-6).sum()))\n"
    "            except Exception as _lbe:\n"
    "                LIB_BEST[str(mid)] = dict(error=repr(_lbe))\n")
LOOP_OLD = "BASE, n_err = {}, 0\n"
LOOP_NEW = "BASE, n_err = {}, 0\nLIB_BEST = {}\n"
END_OLD = "print('errors', n_err, '| popularity re-ranked lists', n_pp)\n"
END_NEW = END_OLD + ("try:\n    import json as _lbjson\n    open('/kaggle/working/lib_best.json', 'w').write(_lbjson.dumps(LIB_BEST))\n"
                     "    print('[0526v4] lib_best.json', len(LIB_BEST), flush=True)\nexcept Exception as _lbe2:\n    print('[0526v4] lib_best failed', repr(_lbe2), flush=True)\n")

E160_OLD = "        _out_df = _sub_orig.copy()\n"
E160_NEW = ("        try:   # observation only (0526 v4 dev run)\n"
            "            _lc = locals()\n"
            "            globals()['E160_TRACE'] = {k: _lc.get(n) for k, n in (('v10', '_v10_out'), ('v9', '_v9_out'), ('cp', '_cp_out'), ('v11', '_v11_out'),\n"
            "                ('ice', '_ice_out'), ('gl', '_gl_out'), ('fc', '_fc_cands_by_mid'), ('fms', '_fms_by_mid'), ('top25_in', '_top25_by_mid'),\n"
            "                ('ice_mids', '_ice_cands_by_mid'), ('new_preds', '_new_preds'), ('audit', '_audit'))}\n"
            "            globals()['E160_TRACE']['gl_fuse_file'] = getattr(_lc.get('_gl_fuse'), '__file__', None)\n"
            "            globals()['E160_TRACE']['ice_fuse_file'] = getattr(_lc.get('_ice_fuse'), '__file__', None)\n"
            "        except Exception as _tre:\n"
            "            print('[0526v4] trace export failed', repr(_tre), flush=True)\n") + E160_OLD

TRACE_CELL = r'''# ===== 0526 v4 DEV RUN (observation only): save the fusion stage =====
import json as _tj, os as _to, shutil as _tsh
import pandas as _tpd
_W = '/kaggle/working'
try:
    _tsh.copyfile(_to.path.join(_W, 'submission.csv'), _to.path.join(_W, 'submission_post_e160.csv'))
    _T = globals().get('E160_TRACE') or {}
    _rows = []
    _f = lambda v: None if v is None else float(v)
    for _m, _cs in (_T.get('fc') or {}).items():
        for _r, _s in enumerate(_cs, 1):
            _rows.append(dict(molecule_id=str(_m), fc_rank=_r, smiles=_s, **{k: _f((_T.get(k) or {}).get(_m, {}).get(_s)) if isinstance((_T.get(k) or {}).get(_m), dict) else None
                                                                           for k in ('v10', 'v9', 'cp', 'v11', 'ice', 'gl')}))
    _tpd.DataFrame(_rows).to_parquet(_to.path.join(_W, 'e160_trace.parquet'), index=False)
    _tj.dump(dict(top25_in=_T.get('top25_in'), fc=_T.get('fc'), fms=_T.get('fms'), ice_mids=sorted(map(str, (_T.get('ice_mids') or {}).keys())),
                  audit=_T.get('audit')), open(_to.path.join(_W, 'e160_lists.json'), 'w'), default=str)
    for _k in ('gl_fuse_file', 'ice_fuse_file'):
        if _T.get(_k) and _to.path.isfile(_T[_k]):
            _tsh.copyfile(_T[_k], _to.path.join(_W, 'trace_' + _to.path.basename(_T[_k])))
    print('[0526v4] trace saved: rows', len(_rows), 'molecules', len(_T.get('fc') or {}), flush=True)
except Exception as _te:
    import traceback; traceback.print_exc()
    print('[0526v4] trace save failed', repr(_te), flush=True)
'''


def patch_e160(nb):
    c = nb['cells'][36]; s = ''.join(c['source'])
    m = re.search(r"_E160_CELL35_Z = '([^']+)'", s)
    code = zlib.decompress(base64.b64decode(m.group(1))).decode()
    assert code.count(E160_OLD) == 1
    code = code.replace(E160_OLD, E160_NEW)
    enc = base64.b64encode(zlib.compress(code.encode(), 9)).decode()
    c['source'] = s.replace(m.group(1), enc).splitlines(True)


def main(out):
    name = KID.split('/')[-1]
    tmp_base = os.path.join(out, '_base'); os.makedirs(tmp_base, exist_ok=True)
    nb = json.load(open(SRC))
    assert '# ===== Ours (XR)' not in json.dumps(nb)
    assert len(nb['cells']) == 40 and ''.join(nb['cells'][36]['source']).startswith('# Cell 36: e160')
    patch_e160(nb)                                                        # cell indices still those of v1 here
    nb['cells'].insert(37, dict(cell_type='code', execution_count=None, metadata={}, outputs=[], source=TRACE_CELL.splitlines(True)))
    p = os.path.join(tmp_base, 'base.ipynb'); json.dump(nb, open(p, 'w'))
    meta = json.load(open(os.path.join(os.path.dirname(HERE), 'kernels', 'fork_0526', 'kernel-metadata.json')))
    json.dump(meta, open(os.path.join(tmp_base, 'kernel-metadata.json'), 'w'))
    mp.main(p, out, KID, 'v4')
    k = os.path.join(out, name + '.ipynb')
    e2_main(k)
    patch_frozen(k, 39, LOOP_OLD, LOOP_NEW, 'lib_best init')
    patch_frozen(k, 39, LIB_OLD, LIB_NEW, 'lib_best record')
    patch_frozen(k, 39, END_OLD, END_NEW, 'lib_best dump')
    print('built', k)


if __name__ == '__main__':
    main(sys.argv[1])
