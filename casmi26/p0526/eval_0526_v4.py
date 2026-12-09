"""Evaluate the unchanged 0.526 notebook v1 on labelled v4 (development panel; dev run casmi26-0526-pseudo-v4).
usage: python eval_0526_v4.py <kernel_output_dir>
Sections: A coverage of the full scorer path; B stage counts + fallback flags; C exact replay of the saved final stages
(fusion from the saved fusion input + saved scores; STRAT from the saved snapshot + weak group); D base metrics on the final
submission.csv; E library_max = 1.0 provenance; F emulator vs real top 5 (leader + four challengers).
"""
import glob
import importlib.util
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dupaudit as da

O = sys.argv[1]
D = '/home/user/data'
OUT = f'{D}/p0526_v4'
os.makedirs(OUT, exist_ok=True)
REP = {}


def rd(f):
    p = os.path.join(O, f)
    if not os.path.exists(p):
        return None
    S = pd.read_csv(p, dtype=str, keep_default_na=False)
    return {str(m): [t for t in re.split('[; ]', v) if t] for m, v in zip(S.molecule_id, S.smiles)}


def main():
    P = da.Panel('v4', f'{D}/v4_base_abl1.csv', f'{D}/pseudo_labels_v4.csv', '/home/user/kaggle_out/v4_log')
    T = pd.read_parquet(f'{D}/pseudo_v4/test.parquet', columns=['molecule_id', 'ionization_mode'])
    ids = sorted(P.truth)
    fin, pre_e160, post_e160, pre_strat, snap = (rd(f) for f in ('submission.csv', 'submission_pre_e160.csv',
                                                                 'submission_post_e160.csv', 'submission_pre_strat.csv',
                                                                 'submission_pre_overlay.csv'))
    L = json.load(open(os.path.join(O, 'e160_lists.json')))
    tr = pd.read_parquet(os.path.join(O, 'e160_trace.parquet'))
    aud = L['audit']
    # ---------------- A. full scorer path coverage
    elig = [m for m in ids if len(pre_e160.get(m, [])) >= 2]
    sc = {k: int(tr.groupby('molecule_id')[k].apply(lambda s: s.notna().any()).sum()) for k in ('v10', 'v9', 'cp', 'v11', 'ice', 'gl')}
    REP['A_coverage'] = dict(molecules=len(ids), eligible_ge2=len(elig), fusion_input_molecules=len(L['fc']),
                             top25_scored_molecules=len(L['top25_in']), scored_by=sc, ice_group_molecules=len(L['ice_mids']),
                             audit={k: aud.get(k) for k in ('status', 'is_rerun', 'n_total', 'n_v10_scored', 'n_v9_scored', 'n_cp_scored',
                                                            'n_v11_scored', 'n_ice_scored', 'n_gl_scored', 'n_pos_fused', 'n_neg_fused',
                                                            'n_5p_reranked', 'n_5p_r1_moved', 'fc_changed', 'fc_r1_moved', 'errors',
                                                            'session_left_s', 'elapsed_s')},
                             smoke_limit_lifted=len(L['top25_in']) > 12)
    # ---------------- B. stage counts + fallback flags
    st = {}
    for f in sorted(glob.glob(os.path.join(O, '*audit*.json'))) + [os.path.join(O, 'merge_report.json'), os.path.join(O, 'frozen_run_info.json')]:
        if os.path.exists(f):
            try:
                j = json.load(open(f))
            except Exception as e:
                st[os.path.basename(f)] = f'unreadable {e!r}'; continue
            st[os.path.basename(f)] = {k: v for k, v in j.items() if isinstance(v, (int, float, str, bool)) or v is None} if isinstance(j, dict) else f'list[{len(j)}]'
    eng = json.load(open(os.path.join(O, 'eng_lists.json'))) if os.path.exists(os.path.join(O, 'eng_lists.json')) else {}
    st['eng_lists'] = dict(entries=len(eng), zero_candidates=sum(1 for v in eng.values() if isinstance(v, dict) and v.get('fallback') == 'zero_candidates'))
    log = ''.join(open(f, errors='ignore').read() for f in glob.glob(os.path.join(O, '*.log')))
    st['log_flags'] = {k: len(re.findall(k, log)) for k in ('ICE NOT RUN', 'GL NOT RUN', "status': 'budget", 'skipped_session_guard',
                                                           'Traceback', 'fallback', 'FALLBACK', r'\[strat\] applied', 'budget')}
    st['strat_line'] = (re.findall(r'\[strat\] applied: ([^\n\\]*)', log) or [None])[0]
    lb = json.load(open(os.path.join(O, 'lib_best.json'))) if os.path.exists(os.path.join(O, 'lib_best.json')) else {}
    st['lib_best'] = dict(entries=len(lb), errors=sum('error' in v for v in lb.values()))
    REP['B_stages'] = st
    # ---------------- C. replay
    gfile = glob.glob(os.path.join(O, 'trace_gl_fuse*.py'))
    spec = importlib.util.spec_from_file_location('gl_fuse_replay', gfile[0]); gl = importlib.util.module_from_spec(spec); spec.loader.exec_module(gl)
    ice_m = set(L['ice_mids'])
    S = {k: {m: dict(zip(g.smiles, g[k].astype(object).where(g[k].notna(), None))) for m, g in tr.groupby('molecule_id')} for k in ('v10', 'v9', 'cp', 'v11', 'ice', 'gl')}
    fz_bad, fz_n = [], 0
    for m in ids:
        cands = L['fc'].get(m, [])
        if m not in ice_m or len(cands) < 2:
            exp = cands
        else:
            top = cands[:25]; fms = (L['fms'] or {}).get(m, [''] * len(top))
            d = {k: S[k].get(m, {}) for k in S}
            hi, hg = any(v is not None for v in d['ice'].values()), any(v is not None for v in d['gl'].values())
            if hi and hg:
                sd, lam = [d['ice'], d['gl'], d['v10'], d['v9'], d['cp'], d['v11']], [0.25, 0.25, 0.22, 0.10, 0.10, 0.08]
            elif hi:
                sd, lam = [d['ice'], d['v10'], d['v9'], d['cp'], d['v11']], [0.34, 0.26, 0.14, 0.14, 0.12]
            elif hg:
                sd, lam = [d['gl'], d['v10'], d['v9'], d['cp'], d['v11']], [0.34, 0.26, 0.14, 0.14, 0.12]
            else:
                sd, lam = [d['v10'], d['v9'], d['cp'], d['v11']], [0.48, 0.22, 0.16, 0.14]
            if len(top) > 2:
                rest = top[1:]
                o = gl.rerank_multi(rest, None, [1.0 / (i + 2) for i in range(len(rest))], fms[1:], sd, lam, top_n=len(rest), min_covered=2)
                exp = [top[0]] + [rest[i] for i in o] + cands[25:]
            else:
                exp = cands
        if m in post_e160:
            fz_n += 1
            if exp != post_e160[m]:
                fz_bad.append(m)
    # STRAT replay (cell logic, same files)
    lm = pd.read_parquet(os.path.join(O, 'frozen_candidate_evidence.parquet'), columns=['molecule_id', 'library_max']).groupby('molecule_id').library_max.max().to_dict()
    pr, cur, ref = rd('submission_pre_apex_extlib.csv') or {}, rd('submission_pre_uniq.csv') or {}, rd('submission_before_vt.csv') or {}
    po = T.assign(p=T.ionization_mode.astype(str).str.lower().str.startswith('pos')).groupby('molecule_id').p.all().to_dict()
    weak = set()
    for m, x in pre_strat.items():
        x0 = ref.get(m, x)
        if not lm.get(m, 0.0) >= 0.825 and (pr.get(m, x0)[:1] == cur.get(m, x0)[:1]) and bool(po.get(m, False)):
            weak.add(m)
    st_bad = []
    for m in ids:
        exp = (snap.get(m) or pre_strat[m])[:25] if m in weak and snap.get(m) else pre_strat[m]
        if exp != fin[m]:
            st_bad.append(m)
    REP['C_replay'] = dict(fusion_replayed=fz_n, fusion_mismatch=len(fz_bad), fusion_mismatch_ids=fz_bad[:10],
                           post_e160_equals_pre_strat=sum(post_e160[m] == pre_strat[m] for m in ids),
                           weak_group=len(weak), strat_changed=sum(pre_strat[m] != fin[m] for m in ids),
                           strat_mismatch=len(st_bad), strat_mismatch_ids=st_bad[:10],
                           final_reproduced=len(ids) - len(set(fz_bad) | set(st_bad)) if not set(fz_bad) - {m for m in ids if m in weak} else None)
    # ---------------- D. base metrics
    def met(lists):
        r = [da.official_rank(lists.get(m, []), *P.truth[m]) for m in ids]
        return dict(MRR=round(float(np.mean([da.rr(x) for x in r])), 5), top1=sum(x == 1 for x in r), r5=sum(x is not None and x <= 5 for x in r),
                    r25=sum(x is not None for x in r), n=len(ids))
    REP['D_metrics'] = {'final': met(fin), 'pre_strat': met(pre_strat), 'post_fusion': met(post_e160), 'pre_fusion(pre_e160)': met(pre_e160),
                        'abl1_base(prev V66AG v4 run)': met(P.lists)}
    # ---------------- E. library_max = 1.0 provenance
    rows = []
    for m in ids:
        if lm.get(m, 0.0) >= 1.0 - 1e-9:
            b = lb.get(m, {})
            s = b.get('smiles')
            ok = s is not None and da._official(s) in P.truth[m][0]
            k = da._official(s) if s else None
            pos = next((i + 1 for i, c in enumerate(fin[m][:25]) if k and da.okey(c) == k), None)
            rows.append(dict(molecule_id=m, library_max=lm[m], ref_smiles=s, ref_cand_score=b.get('cand_lib'), n_tied=b.get('n_tied'),
                             ref_matches_label=ok, ref_final_rank=pos, truth_final_rank=da.official_rank(fin[m], *P.truth[m])))
    E = pd.DataFrame(rows); E.to_csv(f'{OUT}/lib1_provenance.csv', index=False)
    REP['E_lib1'] = dict(n=len(E), ref_matches_label=int(E.ref_matches_label.sum()) if len(E) else 0,
                         ref_at_rank1=int((E.ref_final_rank == 1).sum()) if len(E) else 0,
                         ref_in_top25=int(E.ref_final_rank.notna().sum()) if len(E) else 0,
                         truth_rank1=int((E.truth_final_rank == 1).sum()) if len(E) else 0,
                         libmax_dist={'>=1.0': len(E), '>=0.825': sum(v >= 0.825 for v in lm.values()), 'all': len(lm)})
    # ---------------- F. emulator vs real
    from tf_score import emu_lists
    emu = emu_lists('v4')
    agree = []
    for m in ids:
        e, r = emu.get(m, []), fin[m]
        agree.append(dict(molecule_id=m, leader=e[:1] == r[:1], ch_set=set(e[1:5]) == set(r[1:5]), ch_exact=e[1:5] == r[1:5],
                          all5=e[:1] == r[:1] and set(e[1:5]) == set(r[1:5]),
                          input_top5_same=P.lists[m][:5] == pre_e160[m][:5], input_top25_same=P.lists[m][:25] == pre_e160[m][:25],
                          emu_vs_post_fusion_all5=e[:1] == post_e160[m][:1] and set(e[1:5]) == set(post_e160[m][1:5])))
    A = pd.DataFrame(agree); A.to_csv(f'{OUT}/emu_agreement.csv', index=False)
    REP['F_emulator'] = {k: int(A[k].sum()) for k in A.columns if k != 'molecule_id'} | dict(n=len(A))
    json.dump(REP, open(f'{OUT}/report.json', 'w'), indent=1, default=str)
    print(json.dumps(REP, indent=1, default=str))


if __name__ == '__main__':
    main()
