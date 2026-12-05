"""Candidate-level predicted spectra from the notebook's own ICEBERG / GLACIER runners (the notebook saves only scores).

usage (run with the simulators' interpreter, RDKit 2025.03.6):
  /home/user/data/sim/simenv/bin/python sim_peaks.py {ice|gl} <in.json> <out.json> [--threads N]
in.json : the runners' input format ([{mid, cands, spectra}], e.g. a subset of the notebook's ice_in.json / gl_in.json)
out.json: {mid: {"plan": [{adduct, instr, ce_bucket} per covered spectrum, input order of covered spectra],
                 "pred": {smiles: [[mz...], [it...]] | null per plan entry},       # what the runner compares
                 "score": {smiles: runner score (= ice_ex_mean / gl_ex_mean) | null}}}
Uses the runner module itself (setup_env, load_model, Predictor, molecule_plan/jobs, post/merge, score_molecule):
predictions are exactly what the runner scores (summed-CE prediction for spectra without a usable CE).
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np

PKG = {'ice': '/home/user/data/sim/casmi26-iceberg/ice_runner.py',
       'gl': '/home/user/data/sim/casmi26-glacier/gl_runner.py'}


def load_runner(model):
    spec = importlib.util.spec_from_file_location(f'{model}_runner', PKG[model])
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model', choices=['ice', 'gl']); ap.add_argument('inp'); ap.add_argument('out')
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args()
    R = load_runner(a.model)
    pkg = os.path.dirname(PKG[a.model])
    ra = R.parse([pkg, a.inp, a.out, '--device', 'cpu', '--site', 'none', '--threads', str(a.threads)])
    log = R.Log(False)
    rd = R.setup_env(ra, log)
    import torch
    torch.set_num_threads(a.threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    model = R.load_model(pkg, 'cpu', log)
    pred = R.Predictor(model, 'cpu', ra.bs, log)
    mols = json.load(open(a.inp))
    out = {}
    for mol in mols:
        mid = str(mol['mid'])
        cands = [c for c in mol['cands'] if R.smiles_ok(c)]
        plan = R.molecule_plan(mol)
        pred.predict(R.molecule_jobs(plan, cands), float('inf'))
        P = {}
        for c in cands:
            per = []
            for _, _, ad, ins, ceb in plan:
                if np.isfinite(ceb):
                    pr = pred.cache.get((c, ad, ins, ceb))
                else:
                    parts = [pred.cache.get((c, ad, ins, ce)) for ce in R.SUM_CE]
                    parts = [p for p in parts if p is not None]
                    pr = R.merge(parts) if len(parts) == len(R.SUM_CE) else None
                per.append(None if pr is None else [np.asarray(pr[0]).round(5).tolist(), np.asarray(pr[1]).round(6).tolist()])
            P[c] = per
        sims = {}                        # per-spectrum similarity, exactly the term score_molecule averages
        for c in cands:
            row = []
            for (qm, qp, *_), pr in zip(plan, P[c]):
                if pr is None:
                    row.append(None); continue
                pm, pp = R.prep_query(np.asarray(pr[0]), np.asarray(pr[1]), R.FLOOR, R.TOPK, R.POWER, R.ENTW)
                s = R.entropy_sim(qm, qp, pm, pp, R.TOL, R.PPM)
                row.append(float(s) if np.isfinite(s) else None)
            sims[c] = row
        out[mid] = dict(plan=[dict(adduct=ad, instr=ins, ce_bucket=None if not np.isfinite(ceb) else float(ceb))
                              for _, _, ad, ins, ceb in plan],
                        pred=P, sims=sims, score=R.score_molecule(plan, cands, pred.cache))
        log(f'{mid}: {len(cands)} cands x {len(plan)} spectra')
        json.dump(out, open(a.out, 'w'))
    log('done', len(out), 'molecules; rdkit', rd, '| predictions', pred.n_pred, 'failed', pred.n_fail)


if __name__ == '__main__':
    main()
