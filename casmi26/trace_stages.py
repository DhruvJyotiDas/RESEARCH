"""Per-molecule trace of the true structure through every saved stage of a V66AG pseudo run (labels: evaluation only).

usage: python trace_stages.py <labels.csv> <run_dir> <base.csv> <out_prefix>
  run_dir  : relayed outputs of a completed casmi26-v66-pseudo-* kernel (any subset; a missing file = UNKNOWN)
  base.csv : the working base list (V66AG final + formula_consensus replay, replay_rerank.py)

Matching: competition key (compare_channels.key = tautomer-canonical InChIKey14); keys cached across files. The analog
channel stores plain InChIKey14 only, so it is matched on the label's ik14 OR key. Ranks are the ORIGINAL 1-based
position of the FIRST entry whose key equals the truth (duplicates of a key keep their original positions); top-25
submission snapshots additionally get the metric rank (key-deduplicated, first 25 distinct keys).
Per molecule and stage, status is one of
  hit        truth found (rank recorded)
  absent     the stage's export is its complete candidate set for that molecule, truth not in it (observed absence)
  beyond_K   the export is a truncated top-K list, truth not in it: the strongest claim is "outside the exported top K"
  no_entry   the artifact exists but has no entry for that molecule (e.g. ICE not run for it)
  missing    the artifact is not in run_dir
Score-ranked pools (ICE, GLACIER, analog): rank = position by the stage's own score among scored entries
(ties: original order); a pool member without a finite score is 'unscored'.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_channels as cc

# Top-25 snapshot chain, in pipeline order (V66AG cell order; each pre_X is the list entering stage X).
CHAIN = [
    ('frozen_cell48_in', 'baseline_submission.csv'), ('frozen_reference', 'submission_reference.csv'),
    ('frozen_e004', 'submission_e004_control.csv'), ('frozen_e006', 'submission_e006_control.csv'),
    ('frozen_final_0465', 'submission_baseline0465.csv'), ('neural_V2', 'submission_control_V2.csv'),
    ('pre_mass_lead', 'submission_before_mass_lead.csv'), ('pre_n1c', 'submission_pre_n1c.csv'),
    ('pre_n1c_dl1', 'submission_pre_n1c_dl1.csv'), ('pre_dualsync', 'submission_pre_dualsync.csv'),
    ('pre_apex_extlib', 'submission_pre_apex_extlib.csv'), ('pre_p5tail', 'submission_pre_p5tail.csv'),
    ('pre_fr325', 'submission_pre_fr325.csv'), ('pre_aprior', 'submission_pre_aprior.csv'),
    ('pre_uniq', 'submission_pre_uniq.csv'), ('pre_npx', 'submission_pre_npx.csv'), ('pre_npf', 'submission_pre_npf.csv'),
    ('pre_e180x', 'submission_pre_e180x.csv'), ('pre_support', 'submission_pre_support.csv'),
    ('pre_vt', 'submission_before_vt.csv'), ('pre_agree', 'submission_before_agree.csv'), ('v66ag_final', 'submission.csv'),
]
# Upstream generators / pools: (name, consumed_by, loader). consumed_by = the first list in which the stage competes.
ENGINES = ['E1_base60', 'E1_p5_base', 'E1_p5_gen', 'E2_top40', 'PC_top25', 'ICE_pool', 'GL_pool', 'N1_pool',
           'analog', 'VT_top50', 'outsider_fusion_overflow', 'outsider_pubchem', 'outsider_engine2', 'outsider_main_tail']
CONSUMED_BY = {'E1_base60': 'prefusion25', 'PC_top25': 'prefusion25', 'ICE_pool': 'prefusion25', 'GL_pool': 'prefusion25',
               'N1_pool': 'prefusion25', 'E2_top40': 'fused40', 'E1_p5_base': 'pre_p5tail', 'E1_p5_gen': 'pre_p5tail',
               'analog': 'pre_support', 'VT_top50': 'pre_vt', 'outsider_fusion_overflow': 'neural_V2',
               'outsider_pubchem': 'neural_V2', 'outsider_engine2': 'neural_V2', 'outsider_main_tail': 'neural_V2'}


def jload(run, f):
    p = os.path.join(run, f)
    return json.load(open(p)) if os.path.exists(p) else None


def read_sub(p):
    S = pd.read_csv(p, dtype=str, keep_default_na=False)
    return {m: [s for s in v.split(';') if s] for m, v in zip(S.molecule_id, S.smiles)}


def load_stages(run, base):
    """-> {stage: (kind, truncated_depth or None, {mid: entries})}; entries = list of smiles (ranked) or
    list of (smiles|key, score) for score pools. kind in ranked | scored | keyscored."""
    st = {}
    e = jload(run, 'e004_candidate_inputs.json')
    if e:
        st['E1_base60'] = ('ranked', 60, e['base_tail'])
        st['prefusion25'] = ('ranked', 25, e['prefusion'])
    eng = jload(run, 'eng_lists.json')
    if eng:
        st['E2_top40'] = ('ranked', 40, {m: v.get('smiles') or [] for m, v in eng.items()})
    pc = jload(run, 'pc_lists.json')
    if pc:
        st['PC_top25'] = ('ranked', 25, {m: v.get('pc') or [] for m, v in pc.items()})
    for name, fin, fout in (('ICE_pool', 'ice_work/ice_in.json', 'ice_work/ice_out.json'),
                            ('GL_pool', 'gl_work/gl_in.json', 'gl_work/gl_out.json')):
        ii = jload(run, fin) or jload(run, os.path.basename(fin))
        oo = jload(run, fout) or jload(run, os.path.basename(fout)) or {}
        if ii:
            st[name] = ('scored', None, {it['mid']: [(s, (oo.get(it['mid']) or {}).get(s)) for s in it['cands']] for it in ii})
    n1 = jload(run, 'n1_work/n1_out.json') or jload(run, 'n1_out.json')
    if n1:
        st['N1_pool'] = ('ranked', None, {m: v.get('cands') or [] for m, v in n1.items()})
    p5 = jload(run, 'p5tail_e1.json')
    if p5 and 'molecules_data' in p5:
        md = p5['molecules_data']
        st['E1_p5_base'] = ('ranked', None, {m: [r[0] for r in v.get('base') or []] for m, v in md.items()})
        st['E1_p5_gen'] = ('ranked', None, {m: [r[0] if isinstance(r, list) else r for r in v.get('gen') or []]
                                            for m, v in md.items()})
    an = jload(run, 'analog_cands.json')
    if an:
        st['analog'] = ('keyscored', 200, {m: sorted((v.get('cands') or {}).items(), key=lambda kv: -kv[1])
                                          for m, v in an.items()})
    vt = jload(run, 'vt_lists.json')
    if vt:
        st['VT_top50'] = ('ranked', 50, {m: v.get('smiles') or [] for m, v in vt.items()})
    op = os.path.join(run, 'outsider_evidence.parquet')
    if os.path.exists(op):
        O = pd.read_parquet(op)
        for src, g in O.groupby('source'):
            st['outsider_' + src] = ('ranked', None, {m: list(h.sort_values('source_rank').smiles)
                                                      for m, h in g.groupby('molecule_id')})
    # fused list of the frozen two-engine fusion: frozen cell-48 input top 25 + fusion overflow ranks 26-40
    bs = os.path.join(run, 'baseline_submission.csv')
    if os.path.exists(bs) and os.path.exists(op):
        B = read_sub(bs); O = pd.read_parquet(op); ov = O[O.source == 'fusion_overflow']
        ovd = {m: list(h.sort_values('source_rank').smiles) for m, h in ov.groupby('molecule_id')}
        st['fused40'] = ('ranked', 40, {m: B[m] + ovd.get(m, []) for m in B})
    for name, f in CHAIN:
        p = os.path.join(run, f)
        if os.path.exists(p):
            st[name] = ('ranked', 25, read_sub(p))
    if base and os.path.exists(base):
        st['base_replay'] = ('ranked', 25, read_sub(base))
    return st


ORDER = ENGINES + ['prefusion25', 'fused40'] + [n for n, _ in CHAIN] + ['base_replay']


def trace(labels, run, base, outp):
    L = pd.read_csv(labels)
    if 'key' not in L:
        cc.warm(list(L.smiles)); L['key'] = [cc.key(s) for s in L.smiles]
    st = load_stages(run, base)
    smis = set()
    for kind, _, d in st.values():
        for v in d.values():
            if kind == 'ranked':
                smis.update(v)
            elif kind == 'scored':
                smis.update(s for s, _ in v)
    cc.warm(sorted(smis))
    rows = []
    for r in L.itertuples(index=False):
        mid, tk, ti = r.molecule_id, r.key, r.ik14
        row = dict(molecule_id=mid)
        for name in ORDER:
            if name not in st:
                row[name + '_rank'], row[name + '_status'] = np.nan, 'missing'; continue
            kind, K, d = st[name]
            v = d.get(mid)
            if v is None:
                row[name + '_rank'], row[name + '_status'] = np.nan, 'no_entry'; continue
            rank, status = np.nan, None
            if kind == 'ranked':
                keys = [cc.key(s) for s in v]
                if tk in keys:
                    rank, status = keys.index(tk) + 1, 'hit'
                if name in dict(CHAIN) or name in ('base_replay', 'prefusion25'):
                    dk = cc.dedup([k for k in keys if k])[:25]
                    row[name + '_mrank'] = dk.index(tk) + 1 if tk in dk else 0
            elif kind == 'scored':
                sc = [(s, x) for s, x in v if x is not None and np.isfinite(x)]
                order = [s for s, _ in sorted(sc, key=lambda t: -t[1])]
                pool_keys = [cc.key(s) for s, _ in v]
                if tk in pool_keys:
                    ks = [cc.key(s) for s in order]
                    rank, status = (ks.index(tk) + 1, 'hit') if tk in ks else (np.nan, 'unscored')
                row[name + '_n'] = len(v); row[name + '_nscored'] = len(sc)
            else:  # keyscored (analog: plain ik14 keys)
                ks = [k for k, _ in v]
                for t in (ti, tk):
                    if t in ks:
                        rank, status = ks.index(t) + 1, 'hit'; break
            if status is None:
                status = 'beyond_K' if (K is not None and len(v) >= K) or kind == 'keyscored' else 'absent'
            row[name + '_rank'], row[name + '_status'] = rank, status
            row[name + '_len'] = len(v)
        rows.append(row)
    T = pd.DataFrame(rows)
    T.to_parquet(outp + '_trace.parquet', index=False)
    return T, st


def summarise(T, st, labels):
    L = pd.read_csv(labels)
    n = len(T)
    out = []
    p = lambda *a: out.append(' '.join(str(x) for x in a))
    fin = 'base_replay' if 'base_replay_mrank' in T else 'v66ag_final'
    rk = T[fin + '_mrank'].fillna(0).astype(int)
    p(f'== base ({fin}) on {n} molecules (denominator = all labelled molecules)')
    for nm, m in (('top-1', rk == 1), ('recall@5', (rk >= 1) & (rk <= 5)), ('recall@25', rk >= 1)):
        p(f'  {nm:9s} {int(m.sum()):4d}/{n} = {m.mean():.3f}')
    p(f'  MRR@25    {np.where(rk > 0, 1 / rk.clip(lower=1), 0).mean():.4f}')
    p('== artifact availability:', {k: ('MISSING' if k not in st else len(st[k][2])) for k in ORDER})
    miss = T[rk == 0].copy()
    up = [e for e in ENGINES if e in st]
    R = miss[[e + '_rank' for e in up]]
    miss['best_up'] = R.min(axis=1)
    miss['best_up_stage'] = R.idxmin(axis=1).str.replace('_rank', '') if len(R.columns) else None
    miss['untraceable'] = miss.best_up.isna() & miss[[e + '_status' for e in up]].isin(['beyond_K', 'missing', 'no_entry',
                                                                                       'unscored']).any(axis=1)
    def band(x):
        if np.isnan(x):
            return 'not seen'
        return 'top5' if x <= 5 else '6-25' if x <= 25 else '26-100' if x <= 100 else '>100'
    miss['band'] = miss.best_up.map(band)
    p(f'== final misses: {len(miss)}; best observed upstream rank (each molecule once):', miss.band.value_counts().to_dict())
    p('   not seen anywhere upstream:', int((miss.band == 'not seen').sum()), '| of which untraceable (an upstream export'
      ' truncated / missing / unscored for it):', int(miss.untraceable.sum()))
    p('   stage giving the best rank:', miss[miss.band != 'not seen'].best_up_stage.value_counts().to_dict())
    chain = ['prefusion25', 'fused40'] + [c for c, _ in CHAIN] + ['base_replay']
    chain = [c for c in chain if c in st]
    def last_in_chain(r):
        last = None
        for c in chain:
            if r.get(c + '_status') == 'hit':
                last = c
        return last
    miss['last_chain'] = [last_in_chain(r) for r in miss.to_dict('records')]
    def lost_at(r):
        if r['last_chain'] is None:
            return 'never entered a top-25/40 list'
        i = chain.index(r['last_chain'])
        return f"{r['last_chain']} -> {chain[i + 1]}" if i + 1 < len(chain) else 'kept'
    miss['lost_at'] = [lost_at(r) for r in miss.to_dict('records')]
    seen = miss[miss.band != 'not seen']
    p('== where seen-upstream truths left the lists (last list holding the truth -> next):')
    for k, v in seen.lost_at.value_counts().items():
        p(f'   {v:4d}  {k}')
    later = [e for e in ('E1_p5_base', 'E1_p5_gen', 'analog', 'VT_top50', 'outsider_fusion_overflow', 'outsider_pubchem',
                         'outsider_engine2', 'outsider_main_tail') if e in st]
    miss['in_later_pool'] = miss[[e + '_status' for e in later]].eq('hit').any(axis=1) if later else False
    p('   misses whose truth sits in a pool a LATER stage reads (P5 / analog / VT / outsiders):',
      int(miss.in_later_pool.sum()), {e: int((miss[e + '_status'] == 'hit').sum()) for e in later})
    # cost of retention per engine and band: extra (non-final) keys carried per molecule vs truths recovered
    p('== retention cost: force-carry engine top-k into the final list (all molecules):')
    fin_keys = {m: set(cc.dedup([cc.key(s) for s in v])) for m, v in st[fin][2].items()} if fin in st else {}
    truth = dict(zip(L.molecule_id, L.key if 'key' in L else [cc.key(s) for s in L.smiles]))
    ik14 = dict(zip(L.molecule_id, L.ik14))
    for e in [x for x in ('E1_base60', 'E2_top40', 'PC_top25', 'ICE_pool', 'GL_pool', 'VT_top50', 'analog') if x in st]:
        kind, _, d = st[e]
        for k in (1, 3, 5):
            extra, rec, aff = 0, 0, 0
            for m, v in d.items():
                if m not in truth:
                    continue
                if kind == 'scored':
                    v = [s for s, x in sorted([t for t in v if t[1] is not None and np.isfinite(t[1])], key=lambda t: -t[1])]
                if kind == 'keyscored':   # plain ik14: the truth's ik14 is mapped to its competition key
                    ti = ik14.get(m)
                    ks = [truth[m] if kk == ti else kk for kk, _ in v][:k]
                else:
                    ks = cc.dedup([cc.key(s) for s in v])[:k]
                new = [x for x in ks if x not in fin_keys.get(m, set())]
                extra += len(new); aff += bool(new)
                rec += truth[m] in new
            p(f'   {e:10s} top{k}: truths recovered {rec:3d} | extra wrong candidates {extra - rec:5d} over {aff} molecules'
              f' ({(extra - rec) / max(aff, 1):.2f}/affected mol) | precision {rec / max(extra, 1):.3f}')
    return miss, out


if __name__ == '__main__':
    labels, run, base, outp = sys.argv[1:5]
    if '--summary-only' in sys.argv and os.path.exists(outp + '_trace.parquet'):
        T, st = pd.read_parquet(outp + '_trace.parquet'), load_stages(run, base)
    else:
        T, st = trace(labels, run, base, outp)
    miss, out = summarise(T, st, labels)
    miss.to_parquet(outp + '_misses.parquet', index=False)
    print('\n'.join(out))
    open(outp + '_summary.txt', 'w').write('\n'.join(out) + '\n')
