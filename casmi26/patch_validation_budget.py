"""Validation-runner fix for "ICE status 'budget'" (frozen cell 48 assertion; pseudo-test runs only, never submitted).

Root cause (v1 pseudo run, dhruvjyoti/casmi26-v66-pseudo-v1fix v1): the frozen 0.465 pipeline gives ICE a fixed 5400 s
(frozen cell 26). v1's molecules are heavier than the hidden test's (saponins, large glycosides): ICE scored 248 of 348
covered molecules (42523 predictions at 9.7/s) before the budget ran out, the pipeline then dropped ICE and GL entirely
(ICE/GL rerank molecules 0) and cell 48 asserted ICE status == 'ok'. On the hidden test that assertion passes, so ICE
completes there; a faithful validation run needs ICE to complete too. (v2 completed under the same 5400 s.)
Fix, two parts:
  1. frozen cell 26: ICE_BUDGET 5400 -> ICE_BUDGET_VAL (10800 s; a cap, ICE stops when done).
  2. a V66AG cell inserted right after `PIPELINE_DONE = run_public_pipeline()`: NB_T0 += max(0, ICE seconds - 5400).
     Every later V66AG session guard (P5 tail, FR3-25, APRIOR, UNIQ, NPX/NPF, E180X, overlay: 8.0-8.8 h after NB_T0)
     measures from NB_T0, so the time ICE spends beyond the hidden-run budget is not charged to those stages.
     Their own per-stage budgets are unchanged.
usage: python patch_validation_budget.py <pseudo_kernel.ipynb>   (in place; after make_pseudo_v66 + patch_engine2_fallback)
"""
import json
import sys

from make_pseudo_v66 import unpack
from patch_engine2_fallback import patch_frozen

HIDDEN_ICE_BUDGET = 5400
ICE_BUDGET_VAL = 10800
SHIFT_CELL = f'''# VALIDATION ONLY (patch_validation_budget.py): ICE may run past the hidden-run budget of {HIDDEN_ICE_BUDGET} s here.
# Shift the session clock by that overrun so every later session guard sees the time it would see on the hidden run.
import json as _vb_json, os as _vb_os
_vb_meta = '/kaggle/working/ice_work/ice_out.json.meta.json'
_vb_ice = _vb_json.load(open(_vb_meta)) if _vb_os.path.exists(_vb_meta) else {{}}
_vb_over = max(0.0, float(_vb_ice.get('seconds', 0.0)) - {HIDDEN_ICE_BUDGET})
NB_T0 += _vb_over
print('VALIDATION clock shift', round(_vb_over, 1), 's | ICE status', _vb_ice.get('status'),
      '| scored', _vb_ice.get('n_mols_scored'), 'of covered', _vb_ice.get('n_mols_covered'), flush=True)
'''


def main(path):
    patch_frozen(path, 26, f'TOPN, ICE_LAM, ICE_BUDGET, ICE_PC = 60, 1.0, {HIDDEN_ICE_BUDGET}, True',
                 f'TOPN, ICE_LAM, ICE_BUDGET, ICE_PC = 60, 1.0, {ICE_BUDGET_VAL}, True', 'validation ICE budget')
    nb = json.load(open(path))
    def body(c):
        s = ''.join(c['source'])
        return (unpack(s)[1] or '') if 'b85decode' in s else s
    hit = [i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code'
           and 'PIPELINE_DONE = run_public_pipeline()' in body(c)]
    assert len(hit) == 1, hit
    assert not any('patch_validation_budget' in ''.join(c['source']) for c in nb['cells']), 'already patched'
    nb['cells'].insert(hit[0] + 1, dict(cell_type='code', metadata={}, execution_count=None, outputs=[],
                                        source=SHIFT_CELL.splitlines(True)))
    json.dump(nb, open(path, 'w'))
    print('inserted the session-clock shift after cell', hit[0])


if __name__ == '__main__':
    main(sys.argv[1])
