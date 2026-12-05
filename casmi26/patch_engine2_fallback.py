"""Validation-runner fix for 'Engine 2 did not cover all active molecules' (pseudo-test runs only; never submitted).

Root cause (v1 pseudo run): Engine 2 (frozen 0.465 cell 32, eng_runner.py) builds each molecule's candidates from its pool
by neutral mass (10 ppm, fallback 30 ppm). Two v1 molecules (1528.65 / 1544.66 Da saponins) have no pool structure in
either window, so score_molecules skips them, they are absent from the blend and eng_runner writes no entry; frozen cell
48 then asserts coverage and the run aborts.
Fix: eng_runner writes {smiles: [], keys: [], fallback: 'zero_candidates'} ONLY for molecules whose candidate window is
empty. A molecule missing from the blend for any other reason is still left out (the cell 48 assertion still fires).
Covered molecules are untouched (same code path). Every downstream consumer of ENG (frozen cells 41/45/48/49/51/52/53)
already skips missing or empty entries; cell 50's non-empty check only runs when IS_RERUN is False (pseudo runs: True).
Mechanics: decode FROZEN_B64 in V66AG packed code cell 6, patch the escaped runner text in frozen cell 32, re-encode,
update FROZEN_SHA256 (its only pin), re-pack cell 6 with its own hash.

usage: python patch_engine2_fallback.py <pseudo_kernel.ipynb>   (in place; run after make_pseudo_v66.py)
"""
import base64
import hashlib
import json
import re
import sys

from make_pseudo_v66 import repack, unpack

OLD = "        if mid not in bl:\\\\n            continue\\\\n"
NEW = ("        if mid not in bl:\\\\n"
       "            if len(r[\\\\'cand\\\\']) == 0:   # validation fix: no pool structure in the 10/30 ppm windows\\\\n"
       "                res[str(mid)] = dict(smiles=[], keys=[], fallback=\\\\'zero_candidates\\\\')\\\\n"
       "            continue\\\\n")


def patch_frozen(path, cell, old, new, label):
    """Replace `old` (exactly once) by `new` in frozen-notebook code cell `cell`, inside the V66AG pseudo kernel at `path`;
    re-encode FROZEN_B64, move its only pin FROZEN_SHA256, re-pack the carrying cell with its own hash."""
    nb = json.load(open(path))
    hit = [i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code' and 'b85decode' in ''.join(c['source'])
           and "FROZEN_B64 = '" in (unpack(''.join(c['source']))[1] or '')]
    assert len(hit) == 1, hit
    src = ''.join(nb['cells'][hit[0]]['source']); blob, body = unpack(src)
    old_sha = re.search(r"FROZEN_SHA256 = '([0-9a-f]{64})'", body).group(1)
    m = re.search(r"FROZEN_B64 = '([^']+)'", body)
    raw = base64.b64decode(m.group(1))
    assert hashlib.sha256(raw).hexdigest() == old_sha
    fz = json.loads(raw)
    cs = ''.join(fz['cells'][cell]['source'])
    assert cs.count(old) == 1, f'{label}: text not found exactly once in frozen cell {cell}'
    fz['cells'][cell]['source'] = cs.replace(old, new)
    new_raw = json.dumps(fz, indent=1, ensure_ascii=False).encode()
    new_sha = hashlib.sha256(new_raw).hexdigest()
    assert body.count(old_sha) == 1
    body = body.replace(m.group(1), base64.b64encode(new_raw).decode()).replace(old_sha, new_sha)
    nb['cells'][hit[0]]['source'] = repack(src, blob, body)
    json.dump(nb, open(path, 'w'))
    print(f'patched frozen cell {cell} ({label}); FROZEN_SHA256', old_sha[:12], '->', new_sha[:12])


def main(path):
    patch_frozen(path, 32, OLD.replace('\\\\', '\\'), NEW.replace('\\\\', '\\'),
                 'Engine 2 zero-candidate fallback')


if __name__ == '__main__':
    main(sys.argv[1])
