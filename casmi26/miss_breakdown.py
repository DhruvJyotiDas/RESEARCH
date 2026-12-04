"""Base-list metrics and a stage-by-stage account of the misses on a labelled pseudo panel (labels: evaluation only).

usage: python miss_breakdown.py <labels.csv> <base.csv> <run_dir> <out_prefix> [--no-edits]
run_dir: outputs of a V66AG pseudo run (any subset of: baseline_submission.csv, eng_lists.json, pc_lists.json,
analog_cands.json, frozen_candidate_evidence.parquet, neural_candidate_features.parquet, outsider_neural_features.parquet,
v66_final.csv = V66AG final list before the reranker). A table that is absent is reported as UNKNOWN, never as a miss.
Keys: competition key (compare_channels.key: tautomer-canonical InChIKey14); analog_cands stores plain InChIKey14 and is
matched on the label's ik14 or key. Denominator = every labelled molecule (absent list = miss).
Metrics: top-1, recall@5, recall@25, MRR@25 (counts and fractions).
Misses (truth not in base top 25) are split into
  generated   truth present in any upstream candidate table (the last stage that still held it is reported)
  edit-only   not generated, but the truth is a one-edit (2-switch type A/B) neighbour of a base top-5 structure
  neither     not generated and not one edit away
  unknown     a candidate table needed for the decision is missing for that molecule
with breakdowns by label source and training overlap (competition train InChIKey14; MassSpecGym fold).
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

import compare_channels as cc

STAGES = [  # (name, file, kind) in pipeline order; kind decides how candidate keys are read
    ('engine2_top40', 'eng_lists.json', 'eng'),
    ('pubchem_channel', 'pc_lists.json', 'pc'),
    ('analog_channel', 'analog_cands.json', 'analog'),
    ('frozen_candidates', 'frozen_candidate_evidence.parquet', 'table'),
    ('neural_candidates', 'neural_candidate_features.parquet', 'table'),
    ('outsiders', 'outsider_neural_features.parquet', 'table'),
    ('frozen_top25', 'baseline_submission.csv', 'list'),
    ('v66ag_top25', 'v66_final.csv', 'list'),
]


def read_lists(path):
    S = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {m: [s for s in v.split(';') if s] for m, v in zip(S.molecule_id, S.smiles)}


def load_stage(run, fname, kind):
    p = os.path.join(run, fname)
    if not os.path.exists(p):
        return None
    out = {}
    if kind == 'eng':
        for m, v in json.load(open(p)).items():
            out[m] = ('smiles', v.get('smiles') or [])
    elif kind == 'pc':
        for m, v in json.load(open(p)).items():
            out[m] = ('smiles', list(v.get('pc') or []))
    elif kind == 'analog':
        for m, v in json.load(open(p)).items():
            out[m] = ('ik14', list((v.get('cands') or {}).keys()))
    elif kind == 'table':
        T = pd.read_parquet(p, columns=['molecule_id', 'metric_key'])
        for m, g in T.groupby('molecule_id'):
            out[m] = ('key', list(g.metric_key.dropna().astype(str)))
    else:
        out = {m: ('smiles', v) for m, v in read_lists(p).items()}
    return out


def holds(entry, truth_key, truth_ik14, keyf):
    kind, vals = entry
    if kind == 'ik14':
        return truth_ik14 in vals or truth_key in vals
    if kind == 'key':
        return truth_key in vals
    return truth_key in {keyf(s) for s in vals}


def edit_hits(args):
    seeds, targets = args
    from edit_export import neighbours_smiles
    for s in seeds:
        _, nb = neighbours_smiles(s)
        if targets & set(nb):
            return True
    return False


def main(labels, base, run, outp, edits=True):
    L = pd.read_csv(labels)
    if 'key' not in L:
        cc.warm(list(L.smiles)); L['key'] = [cc.key(s) for s in L.smiles]
    B = read_lists(base)
    tables = {n: load_stage(run, f, k) for n, f, k in STAGES}
    smis = {s for v in B.values() for s in v[:60]}
    for t in tables.values():
        for kind, vals in (t or {}).values():
            if kind == 'smiles':
                smis.update(vals[:80])
    cc.warm(list(smis))
    tr = set(pd.read_parquet('/home/user/data/comp/train.parquet', columns=['inchikey14']).inchikey14.astype(str))
    msg = pd.read_parquet('/home/user/data/msg/msg_keys.parquet'); fold = dict(zip(msg.ik14, msg.fold))
    rows = []
    for r in L.itertuples(index=False):
        keys = cc.dedup([k for k in (cc.key(s) for s in B.get(r.molecule_id, [])) if k])[:25]
        rk = keys.index(r.key) + 1 if r.key in keys else 0
        row = dict(molecule_id=r.molecule_id, source=str(r.src).split(':')[0] + ':' + str(r.src).split(':')[1]
                   if ':' in str(r.src) else str(r.src), comp_train=r.ik14 in tr, msg_fold=fold.get(r.ik14, 'none'),
                   rank=rk, n_list=len(keys))
        last, unknown = None, []
        for n, _, _ in STAGES:
            t = tables[n]
            if t is None:
                unknown.append(n); row[n] = None; continue
            e = t.get(r.molecule_id)
            row[n] = bool(e is not None and holds(e, r.key, r.ik14, cc.key))
            if row[n]:
                last = n
        row['last_stage_with_truth'] = last
        gen_tables = [n for n, _, _ in STAGES if n not in ('frozen_top25', 'v66ag_top25')]
        row['generated'] = any(row[n] for n in gen_tables if row[n] is not None) or bool(row.get('frozen_top25')) \
            or bool(row.get('v66ag_top25'))
        row['gen_unknown'] = not row['generated'] and any(row[n] is None for n in gen_tables)
        row['seeds'] = [s for s in B.get(r.molecule_id, [])][:5]
        row['targets'] = {r.key, r.ik14}
        rows.append(row)
    R = pd.DataFrame(rows)
    miss = R[R['rank'] == 0].copy()
    todo = miss[~miss.generated]
    miss['edit_reachable'] = pd.Series([None] * len(miss), index=miss.index, dtype=object)
    if edits and len(todo):
        with Pool(4) as p:
            hit = p.map(edit_hits, [(s, t) for s, t in zip(todo.seeds, todo.targets)], chunksize=1)
        miss.loc[todo.index, 'edit_reachable'] = hit
    miss['bucket'] = np.select(
        [miss.generated, miss.gen_unknown, miss.edit_reachable.map(lambda v: v is True)],
        ['generated', 'unknown', 'edit-only'], 'neither')
    R = R.merge(miss[['molecule_id', 'bucket']], on='molecule_id', how='left')
    R.drop(columns=['seeds', 'targets']).to_parquet(outp + '_breakdown.parquet', index=False)
    n = len(R); rk = R['rank']
    print(f'molecules {n} (denominator) | base list present {int((R.n_list > 0).sum())}')
    for nm, m in (('top-1', rk == 1), ('recall@5', (rk >= 1) & (rk <= 5)), ('recall@25', rk >= 1)):
        print(f'  {nm:9s} {int(m.sum()):4d}/{n} = {m.mean():.3f}')
    print(f'  MRR@25    {np.where(rk > 0, 1 / rk.clip(lower=1), 0).mean():.4f}')
    print('stage availability:', {k: ('UNKNOWN' if v is None else len(v)) for k, v in tables.items()})
    m = R[R['rank'] == 0]
    print(f'misses (truth not in top 25): {len(m)}')
    print('  bucket:', m.bucket.value_counts().to_dict())
    print('  generated -> last stage holding the truth:', m[m.bucket == 'generated'].last_stage_with_truth.value_counts().to_dict())
    R['overlap'] = np.where(R.comp_train, 'comp-train', np.where(R.msg_fold != 'none', 'MSG-' + R.msg_fold, 'none-known'))
    for col in ('source', 'overlap'):
        T = pd.crosstab(R[col], R.bucket.fillna('in top25'), margins=True)
        print(f'\nby {col}:'); print(T.to_string())
    return R


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    main(*a[:4], edits='--no-edits' not in sys.argv)
