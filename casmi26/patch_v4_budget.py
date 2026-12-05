"""Full-completion runtime budget for the v4 validation run (evaluation only; never submitted).

Goal: every configured stage of both pipelines (frozen 0.465 inside V66AG, and V66AG 0.521) runs to completion on the
v4 panel, so the offline gap is not an artefact of session guards. Applied after make_pseudo_v66.py,
patch_engine2_fallback.py and patch_validation_budget.py (which already raises ICE 5400 -> 10800 s and inserts the
ICE-overrun clock shift).
Changes (all are caps: a stage that finishes earlier is unaffected):
  frozen cell 41   GL_BUDGET 4000 -> 12000 s; N1_BUDGET (rerun) 1200 -> 3600 s
  V66AG config     TIME_GUARD_HOURS 7.5 -> 11.0 (tail rescue); every *_BUDGET_S x3 (N1C_DL1, P5_TAIL, FR325, APRIOR,
                   UNIQ, UNIQ_FP, NPX, E180X)
  V66AG clock      new cell right after the ICE shift cell: REAL_NB_T0 keeps the true start; NB_T0 := now - 1 h, so all
                   late session guards (8.0-8.8 h, analog 6.5 h, VT 8.75 h) see 1 h + late-stage time and never trip
                   (late stages took < 3 h on v1). Real elapsed time is printed per stage by the log timestamps.
  VT               VT_CFG BUDGET_S 6000 -> 18000 s (the 900 s stall detector is unchanged)
  analog           subprocess timeout 3600 -> 7200 s
Kaggle's own 12 h session limit is NOT lifted: the panel is sized to finish well inside it.
usage: python patch_v4_budget.py <pseudo_kernel.ipynb>
"""
import json
import re
import sys

from make_pseudo_v66 import repack, unpack
from patch_engine2_fallback import patch_frozen

CLOCK_CELL = '''# VALIDATION ONLY (patch_v4_budget.py): lift every V66AG session guard so all configured stages complete.
import time as _v4_time
REAL_NB_T0 = NB_T0 - _vb_over                     # true session start (undo the ICE-overrun shift)
print('V4 FULL-BUDGET | real elapsed at end of frozen pipeline', round((_v4_time.time() - REAL_NB_T0) / 3600, 3), 'h', flush=True)
NB_T0 = _v4_time.time() - 3600.0
'''


def sub_once(text, old, new, label):
    n = text.count(old)
    assert n == 1, f'{label}: expected 1 occurrence, found {n}'
    return text.replace(old, new)


def main(path):
    patch_frozen(path, 41, 'GL_LAM, GL_BUDGET = {}, dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0), 1.0, 4000',
                 'GL_LAM, GL_BUDGET = {}, dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0), 1.0, 12000',
                 'v4 GL budget')
    patch_frozen(path, 41, 'N1_BUDGET = 1200.0 if IS_RERUN else 600.0', 'N1_BUDGET = 3600.0 if IS_RERUN else 600.0',
                 'v4 N1 budget')
    nb = json.load(open(path))
    assert not any('patch_v4_budget' in ''.join(c['source']) for c in nb['cells']), 'already patched'
    raw = [''.join(c['source']) for c in nb['cells']]
    srcs = [(unpack(s)[1] or s) if 'b85decode' in s else s for s in raw]     # searchable bodies

    def edit(i, fn):
        if 'b85decode' in raw[i] and unpack(raw[i])[0]:
            blob, body = unpack(raw[i]); new = fn(body)
            raw[i] = repack(raw[i], blob, new); srcs[i] = new
        else:
            raw[i] = srcs[i] = fn(srcs[i])
        nb['cells'][i]['source'] = raw[i].splitlines(True)

    cfg = [i for i, s in enumerate(srcs) if 'TIME_GUARD_HOURS = 7.5' in s]
    assert len(cfg) == 1, cfg

    def cfg_fn(s):
        s = sub_once(s, 'TIME_GUARD_HOURS = 7.5', 'TIME_GUARD_HOURS = 11.0', 'tail rescue guard')
        for name in ('N1C_DL1', 'P5_TAIL', 'FR325', 'APRIOR', 'UNIQ', 'UNIQ_FP', 'NPX', 'E180X'):
            m = re.findall(rf'^{name}_BUDGET_S = ([0-9.]+)', s, flags=re.M)
            assert len(m) == 1, (name, m)
            s = re.sub(rf'^{name}_BUDGET_S = [0-9.]+', f'{name}_BUDGET_S = {3 * float(m[0]):.1f}', s, flags=re.M)
        return s
    edit(cfg[0], cfg_fn)
    vt = [i for i, s in enumerate(srcs) if "VT_CFG = {'BUDGET_S': 6000," in s]
    an = [i for i, s in enumerate(srcs) if 'ANALOG_MAX_HOURS = 6.5' in s]
    assert len(vt) == 1 and len(an) == 1, (vt, an)
    edit(vt[0], lambda s: sub_once(s, "VT_CFG = {'BUDGET_S': 6000,", "VT_CFG = {'BUDGET_S': 18000,", 'VT budget'))
    edit(an[0], lambda s: sub_once(s, 'capture_output=True, text=True, timeout=3600)',
                                   'capture_output=True, text=True, timeout=7200)', 'analog timeout'))
    shift = [i for i, s in enumerate(raw) if 'patch_validation_budget.py' in s and 'NB_T0 += _vb_over' in s]
    assert len(shift) == 1, shift
    nb['cells'].insert(shift[0] + 1, dict(cell_type='code', metadata={}, execution_count=None, outputs=[],
                                          source=CLOCK_CELL.splitlines(True)))
    json.dump(nb, open(path, 'w'))
    print('v4 full-budget patch applied; clock cell after', shift[0])


if __name__ == '__main__':
    main(sys.argv[1])
