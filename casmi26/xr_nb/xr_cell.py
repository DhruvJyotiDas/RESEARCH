# ===== Ours (XR): restricted V10 promotion, FROZEN rule casmi26/xr_rule.py @1d85699, applied after STRAT =====
# Per list (the final, STRAT-restored submission.csv): leader = rank 1, challengers = ranks 2-5 whose competition key
# (stereo removed -> tautomer canonical -> InChIKey14) differs from the leader's.  Pick = highest pooled V10 (cell 36's
# 2-checkpoint V10 store, joined by molecule_id and candidate SMILES) among challengers with a finite score; tie -> better
# rank.  Promote iff leader V10 finite, pick V10 > leader V10 strictly, and structural class(leader, pick) in
# {skeletal, different formula}.  No re-pick if the gate fails.  Promotion: pick -> rank 1, the leader and every
# candidate above the pick shift down one.  Anything missing or any error: the list is kept.  Runs after STRAT.
XR_ON = True
XR_RULE_COMMIT = '1d85699'


def _xr_key(s):
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    global _XR_TE
    if '_XR_TE' not in globals():
        _XR_TE = rdMolStandardize.TautomerEnumerator()
    if not isinstance(s, str):
        return None
    try:
        m = Chem.MolFromSmiles(s)
        if m is None:
            return None
        Chem.RemoveStereochemistry(m)
        return Chem.MolToInchiKey(_XR_TE.Canonicalize(m))[:14]
    except (ValueError, RuntimeError, TypeError):
        return None


def _xr_gscaf(m):
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    try:
        return Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(m)))
    except Exception:
        return 'murcko:' + Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))


def _xr_kind(a, b):
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    ma, mb = Chem.MolFromSmiles(a), Chem.MolFromSmiles(b)
    fa, fb = rdMolDescriptors.CalcMolFormula(ma), rdMolDescriptors.CalcMolFormula(mb)
    if fa != fb:
        return 'different formula'
    return 'positional' if _xr_gscaf(ma) == _xr_gscaf(mb) else 'skeletal'


def _xr_decide(lst, v10d, key=None):
    """lst: final candidate list; v10d: {smiles: pooled V10 or None} for this molecule.  Returns (new_list, info)."""
    import math
    key = key or _xr_key
    top = list(lst[:5])
    info = dict(n_top=len(top), sel_rank=None, sel_smiles=None, sel_v10=None, lead_v10=None, cls=None,
                v10_promote=False, promote=False)
    if len(top) < 2:
        return list(lst), info
    fin = lambda v: v is not None and isinstance(v, (int, float)) and math.isfinite(v)
    sc = [v10d.get(c) if v10d else None for c in top]
    sc = [float(v) if fin(v) else float('nan') for v in sc]
    keys = [key(c) for c in top]
    ch = [i for i in range(1, len(top)) if keys[i] != keys[0]]
    ok = [i for i in ch if math.isfinite(sc[i])]
    sel = min(ok, key=lambda i: (-sc[i], i)) if ok else None
    info['lead_v10'] = sc[0] if math.isfinite(sc[0]) else None
    if sel is None:
        return list(lst), info
    info.update(sel_rank=sel + 1, sel_smiles=top[sel], sel_v10=sc[sel])
    prom = math.isfinite(sc[0]) and sc[sel] > sc[0]
    info['v10_promote'] = bool(prom)
    try:
        k = _xr_kind(top[0], top[sel])
    except Exception:
        k = None
    info['cls'] = k
    if not (prom and k in ('skeletal', 'different formula')):
        return list(lst), info
    info['promote'] = True
    new = [lst[sel]] + list(lst[:sel]) + list(lst[sel + 1:])
    assert sorted(new) == sorted(lst) and len(new) == len(lst)
    return new, info


def _xr_apply(work='/kaggle/working'):
    import json, os, time
    import pandas as pd
    t0 = time.time()
    store = globals().get('XR_V10_OUT')
    sub_path = os.path.join(work, 'submission.csv')
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    col = 'smiles' if 'smiles' in sub.columns else 'predicted_smiles'
    if not isinstance(store, dict) or not store:
        print('[xr] no V10 store from cell 36: submission.csv kept', flush=True)
        assert globals().get('IS_RERUN'), 'V10 store missing in the commit run'
        return
    new, rows = [], []
    for m, x in zip(sub.molecule_id.astype(str), sub[col]):
        sep = ';' if ';' in x else (' ' if ' ' in x.strip() else ';')
        lst = [t.strip() for t in x.split(sep) if t.strip()]
        y = x
        try:
            out, info = _xr_decide(lst, store.get(m))
            if info['promote']:
                y = sep.join(out)
        except Exception as e:
            info = dict(error=repr(e), promote=False)
        info.update(molecule_id=m, scored=m in store)
        rows.append(info); new.append(y)
    res = sub.copy(); res[col] = new
    assert len(res) == len(sub) and (res.molecule_id == sub.molecule_id).all()
    for a, b in zip(sub[col], res[col]):
        sa, sb = [t for t in a.replace(' ', ';').split(';') if t], [t for t in b.replace(' ', ';').split(';') if t]
        assert sorted(sa) == sorted(sb) and 1 <= len(sb) <= 25 and (a == b or sa[0] != sb[0])
    sub.to_csv(os.path.join(work, 'submission_pre_xr.csv'), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(work, 'xr_decisions.csv'), index=False)
    res.to_csv(sub_path + '.xr_tmp', index=False); os.replace(sub_path + '.xr_tmp', sub_path)
    R = pd.DataFrame(rows)
    aud = dict(rule_commit=XR_RULE_COMMIT, molecules=len(sub), scored=int(R.scored.sum()),
               picked=int(R.sel_rank.notna().sum()) if 'sel_rank' in R else 0,
               v10_promote=int(R.get('v10_promote', pd.Series(dtype=bool)).fillna(False).sum()),
               promoted=int(R.promote.sum()), errors=int(R['error'].notna().sum()) if 'error' in R else 0,
               cls=R[R.promote].cls.value_counts().to_dict() if 'cls' in R else {}, seconds=round(time.time() - t0, 1))
    json.dump(aud, open(os.path.join(work, 'xr_audit.json'), 'w'))
    print('[xr] applied:', json.dumps(aud), flush=True)


if XR_ON:
    try:
        _xr_apply()
    except Exception:
        import traceback
        traceback.print_exc()
        if not globals().get('IS_RERUN'):
            raise
        print('[xr] failed in the scoring rerun: submission.csv kept', flush=True)
