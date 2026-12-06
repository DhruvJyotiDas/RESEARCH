"""Score the base finalists of the labelled panels with the four new public scorers of the 0.526 notebook.

CPU port of jnliang e160 cell 35, sections 3A-3D (V10 2 checkpoints, V9, V7-CrossPhys on V7-G-XInst, V11 2 checkpoints
0.6/0.4), same tensors, same per-spectrum grouping, same aggregation. Only differences: CPU float32 (no autocast) and
checkpoints loaded with weights_only=True (restricted unpickler; all 12 load).

Label-free: reads the base lists + query spectra only; labels are joined later by newscore_eval.py.
Output: /home/user/data/newscore/scores_{tag}.parquet  (tag, molecule_id, rank, smiles, formula, v10, v9, cp, v11)

    python -I newscore.py score v4 [limit]
"""
import json
import math
import os
import sys
import time
from collections import defaultdict

KIT = '/home/user/untrusted/kits'
CK = '/home/user/untrusted/scorers'
sys.path.insert(0, KIT)

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog('rdApp.*')
import magma_v2_kit as _mk
import v6_phys_kit as _v6k
import v7_crossphys_kit as _v7c
import v7_xinst_kit as _v7k
import v9_fwdfrag_kit as _v9k
import v10_fwdfrag_kit as _v10k
import v11_isomer_crossphys_kit as _v11k

OUT = '/home/user/data/newscore'
PANELS = {'v1': ('/home/user/data/v1_base_abl1_submission.csv', '/home/user/data/pseudo/test.parquet'),
          'v2': ('/home/user/data/v2_base_abl1.csv', '/home/user/data/pseudo_v2/test.parquet'),
          'v4': ('/home/user/data/v4_base_abl1.csv', '/home/user/data/pseudo_v4/test.parquet')}
DEV = 'cpu'


def load(p):
    return torch.load(p, map_location=DEV, weights_only=True)


def formula(s):
    m = Chem.MolFromSmiles(s) if s else None
    return rdMolDescriptors.CalcMolFormula(m) if m is not None else ''


def spec_rows(rows, min_peaks=2):
    """(mz, it, prec, adduct, aid, pol_f, pol_i, cev, cek) for the usable spectra (first 32 rows, as upstream)."""
    out = []
    for r in rows[:32]:
        try:
            prec = float(r.precursor_mz)
            if not np.isfinite(prec) or prec <= 0:
                continue
            mz = _v6k.array_value(r.ms2_mzs).astype(np.float64)
            it = _v6k.array_value(r.ms2_normalized_intensities).astype(np.float64)
            if len(mz) != len(it) or len(mz) < min_peaks:
                continue
            ad = str(getattr(r, 'adduct', '') or '')
            pol_f = _v6k.parse_pol(getattr(r, 'ionization_mode', ''), ad)
            cev, cek = _v6k.parse_ce(getattr(r, 'collision_energy_ev', None))
            out.append((mz, it, prec, ad, _v6k.adduct_to_index(ad), pol_f, 1 if pol_f >= 0.0 else -1, cev, cek))
        except Exception:
            continue
    return out


class Caches:
    def __init__(self, smiles):
        self.f, self.f255, self.f256, self.f191, self.el, self.g, self.ft = {}, {}, {}, {}, {}, {}, {}
        for s in smiles:
            fi = _mk.enumerate_cleavage_v2(str(s), return_masks=True)
            self.f[s] = fi
            mol = Chem.MolFromSmiles(str(s))
            if fi is not None and mol is not None:
                self.el[s] = np.array([_v6k.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in mol.GetAtoms()][:int(fi['n_atoms'])],
                                      dtype=np.uint8)
            else:
                self.el[s] = np.zeros(1, dtype=np.uint8)
            self.g[s] = _v6k.smiles_to_graph(str(s), max_atoms=96)
        self.dummy = _v6k.smiles_to_graph('C', max_atoms=96)

    def graphs(self, cs):
        gs, vg = [], []
        for s in cs:
            g = self.g.get(s)
            gs.append(self.dummy if g is None else g); vg.append(g is not None)
        return gs, vg

    def capped(self, s, cap, store):
        fi = self.f.get(s)
        if fi is not None and len(fi['mass']) > cap:
            if s not in store:
                store[s] = _mk.enumerate_cleavage_v2(str(s), max_frags_out=cap, return_masks=True)
            fi = store[s]
        return fi


def cgroups(sp):
    g = defaultdict(list)
    for mz, it, prec, ad, aid, pol_f, pol_i, cev, cek in sp:
        g[(ad, aid, round(float(cev) / 5.0) * 5.0, int(cek > 0.5), pol_i, round(prec, 1))].append((mz, it, prec))
    return g


def cond(net, K, aid, cer, cki, pol_i, prr):
    return net.encode_condition(torch.full((K,), aid, dtype=torch.long), torch.full((K,), float(cer)),
                                torch.full((K,), float(cki)), torch.full((K,), float(pol_i)), torch.ones((K,)),
                                torch.full((K,), float(prr)))


def score_v10(jobs, C):
    acc = {}
    paths = [f'{CK}/casmi26-scorer-v10-fwdfrag/final_v10_fwdfrag.pt', f'{CK}/casmi26-scorer-v10-fwdfrag/best_validation_v10_fwdfrag.pt']
    for p in paths:
        ck = load(p); net = _v10k.V10TimsFwdFragGPS(ck['cfg']); net.load_state_dict(ck['state_dict'], strict=True); net.eval()
        with torch.inference_mode():
            for mid, cs, sp in jobs:
                gs, vg = C.graphs(cs)
                if sum(vg) < 2 or not sp:
                    continue
                K = len(cs)
                H, av, gm, adj, ae = net.encode_graphs(_v6k.collate_graphs(gs, torch.device(DEV)), edge_drop=0.0)
                Ag = H.shape[1]
                mr_l, ff_l, fm_l, el_l, fn_l = [], [], [], [], []
                for s in cs:
                    mr, ff, fm, fn = _v10k.build_frag_tensors_v10(C.capped(s, 255, C.f255), max_atoms=Ag, max_frags=256)
                    mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); el_l.append(C.el[s]); fn_l.append(fn)
                mk_ = max(max(fn_l), 1)
                mret = torch.zeros((K, mk_, Ag)); fft = torch.zeros((K, mk_, 11)); fvt = torch.zeros((K, mk_), dtype=torch.bool)
                for ci in range(K):
                    if fn_l[ci] > 0:
                        mret[ci, :fn_l[ci], :Ag] = torch.from_numpy(mr_l[ci][:, :Ag]); fft[ci, :fn_l[ci]] = torch.from_numpy(ff_l[ci])
                        fvt[ci, :fn_l[ci]] = True
                tot = np.zeros(K); nsp = 0
                for (ad, aid, cer, cki, pol_i, prr), spl in cgroups(sp).items():
                    _, ch = _v10k.get_ion_channel_offsets_v10(ad, pol_i)
                    pr = net.predict_from_graph_tokens(H, av, gm, adj, ae, mret, fft, fvt, cond(net, K, aid, cer, cki, pol_i, prr),
                                                       torch.from_numpy(ch).unsqueeze(0).expand(K, -1)).float().numpy()
                    fg = [_v10k.compute_frag_channel_gate(mr_l[ci], el_l[ci], ch)[0] if fn_l[ci] > 0 else None for ci in range(K)]
                    for mz, it, prec in spl:
                        for ci in range(K):
                            if fn_l[ci] == 0:
                                continue
                            _, c75, _, _ = _v10k.score_forward_v10_multi_metric(mz, it, prec, pol_i, ad, fm_l[ci], fg[ci],
                                                                               pr[ci, :fn_l[ci], :], ppm_tol=15.0, merge_da=0.003,
                                                                               obs_min_rel=0.002)
                            tot[ci] += c75
                        nsp += 1
                if nsp:
                    a = acc.setdefault(mid, {})
                    for i, s in enumerate(cs):
                        if vg[i]:
                            a[s] = a.get(s, 0.0) + float(tot[i] / nsp) / len(paths)
                        elif s not in a:
                            a[s] = None
        del net, ck
    return acc


def score_v9(jobs, C):
    out = {}
    ck = load(f'{CK}/casmi26-scorer-v9-fwdfrag/final_v9_fwdfrag.pt')
    net = _v9k.V9TimsFwdFrag(ck['cfg']); net.load_state_dict(ck['state_dict'], strict=True); net.eval()
    with torch.inference_mode():
        for mid, cs, sp in jobs:
            gs, vg = C.graphs(cs)
            if sum(vg) < 2 or not sp:
                continue
            K = len(cs)
            H, av, gm, adj = net.encode_graphs(_v6k.collate_graphs(gs, torch.device(DEV)), edge_drop=0.0)
            Ag = H.shape[1]
            mr_l, ff_l, fm_l, fn_l = [], [], [], []
            for s in cs:
                mr, ff, fm, fn = _v9k.build_frag_tensors_from_finfo(C.capped(s, 256, C.f256), max_atoms=Ag, max_frags=256)
                mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); fn_l.append(fn)
            mk_ = max(max(fn_l), 1)
            mret = torch.zeros((K, mk_, Ag)); fft = torch.zeros((K, mk_, 10)); fvt = torch.zeros((K, mk_), dtype=torch.bool)
            for ci in range(K):
                if fn_l[ci] > 0:
                    mret[ci, :fn_l[ci], :Ag] = torch.from_numpy(mr_l[ci][:, :Ag]); fft[ci, :fn_l[ci]] = torch.from_numpy(ff_l[ci])
                    fvt[ci, :fn_l[ci]] = True
            tot = np.zeros(K); nsp = 0
            for (ad, aid, cer, cki, pol_i, prr), spl in cgroups(sp).items():
                _, ch = _v9k.get_ion_channel_offsets(ad, pol_i)
                pr = net.predict_from_graph_tokens(H, av, gm, adj, mret, fft, fvt, cond(net, K, aid, cer, cki, pol_i, prr),
                                                   torch.from_numpy(ch).unsqueeze(0).expand(K, -1)).float().numpy()
                for mz, it, prec in spl:
                    for ci in range(K):
                        if fn_l[ci] == 0:
                            continue
                        c75, _, _ = _v9k.score_forward_merged_stein_scott(mz, it, prec, pol_i, ad, fm_l[ci], pr[ci, :fn_l[ci], :],
                                                                          ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002, mz_pow=0.75)
                        tot[ci] += c75
                    nsp += 1
            if nsp:
                out[mid] = {s: (float(tot[i] / nsp) if vg[i] else None) for i, s in enumerate(cs)}
    return out


def score_cp(jobs, C):
    out, P = {}, 48
    gck = load(f'{CK}/casmi26-scorer-v7-xinst/v7_g_xinst_final/final_model.pt')
    gnet = _v7k.V7GraphXInst(gck['cfg']); gnet.load_state_dict(gck['state_dict'], strict=True); gnet.eval()
    cpck = load(f'{CK}/casmi26-scorer-v7-crossphys/final_crossphys.pt')
    head = _v7c.V7CrossPhysHead(**cpck['cfg']); head.load_state_dict(cpck['state_dict'], strict=True); head.eval()
    with torch.inference_mode():
        for mid, cs, sp_all in jobs:
            recs = []
            for mz, it, prec, ad, aid, pol_f, pol_i, cev, cek in sp_all:
                if len(mz) < 3:
                    continue
                meta4 = _v6k.build_meta_v4(prec, cev, cek, pol_f)
                m48, i48 = mz, it
                if len(m48) > P:
                    top = np.argsort(-i48)[:P]; top.sort(); m48, i48 = m48[top], i48[top]
                L = len(m48); pk = np.zeros((P, 4), dtype=np.float32)
                if L > 0:
                    pk[:L, 0] = (m48 / 1000.0); pk[:L, 1] = np.sqrt(np.clip(i48, 0.0, 1.0))
                    pk[:L, 2] = np.log1p(100.0 * np.clip(i48, 0.0, 1.0)) / math.log1p(100.0); pk[:L, 3] = np.maximum(0.0, prec - m48) / 1000.0
                recs.append((pk, L, meta4, aid, m48, i48, prec, pol_i, ad))
                if len(recs) >= 16:
                    break
            if not recs:
                continue
            gs, vg = C.graphs(cs)
            if sum(vg) < 2:
                continue
            ha, av, _, _, _ = _v7c.extract_v7g_graph_tokens(gnet, _v6k.collate_graphs(gs, torch.device(DEV)))
            ha = ha.float(); K = len(cs); Ag = ha.shape[1]
            for s in cs:
                if s not in C.ft:
                    C.ft[s] = _v6k.parse_formula_targets([formula(s)])[0][0]
            ftc = torch.from_numpy(np.stack([C.ft[s] for s in cs])).float()
            x4 = torch.from_numpy(np.stack([v[0] for v in recs])); l4 = torch.tensor([v[1] for v in recs], dtype=torch.long)
            m4 = torch.from_numpy(np.stack([v[2] for v in recs])); a4 = torch.tensor([v[3] for v in recs], dtype=torch.long)
            hp, pv, _, _, _, fp, ql = _v7c.extract_v7g_tokens(gnet, x4, l4, m4, a4)
            wq = torch.softmax(ql.float(), dim=0).numpy()
            sc = np.zeros(K)
            for bi, (pk, L, meta4, aid, m48, i48, prec, pol_i, ad) in enumerate(recs):
                fl1 = (fp[bi:bi + 1].float() - ftc).abs().mean(dim=-1)
                pf_np = np.zeros((K, P, Ag, 6), dtype=np.float32); pp_np = np.zeros((K, P, 4), dtype=np.float32)
                ms_np = np.zeros((K, 4), dtype=np.float32); cm_np = np.zeros((K, 3), dtype=np.float32)
                for ci, s in enumerate(cs):
                    fi = C.f.get(s)
                    na = min(Ag, int(fi['n_atoms'])) if fi is not None else 0
                    ms_np[ci] = _mk.score_spectrum_magma_v2(m48, i48, prec, pol_i, ad, fi, ppm_sigma=7.0)
                    nf = float(len(fi['mass'])) if fi is not None else 0.0
                    nr = float(fi['n_rings']) if fi is not None else 0.0
                    cm_np[ci] = [math.log1p(max(na, 1)) / 4.5, math.log1p(nr) / 2.5, math.log1p(nf / max(prec - 55.0, 100.0))]
                    if L > 0 and na > 0:
                        pf, pp = _mk.build_peak_atom_cleavage_features(m48, prec, pol_i, ad, fi, int(fi['n_atoms']), ppm_sigma=7.0)
                        pf_np[ci, :L, :na, :] = pf[:, :na, :]; pp_np[ci, :L, :] = pp
                ms_t = torch.from_numpy(ms_np); cm_t = torch.from_numpy(cm_np)
                cphys = torch.cat([ms_t, (fl1.clamp_max(5.0) / 5.0).unsqueeze(-1), cm_t], dim=-1)
                s_, _ = head(hp[bi:bi + 1].float().expand(K, P, -1), pv[bi:bi + 1].expand(K, P), ha, av, torch.from_numpy(pf_np),
                             torch.from_numpy(pp_np), cphys, ms_t[:, 0])
                sc += float(wq[bi]) * s_.float().numpy()
            out[mid] = {s: (float(sc[i]) if vg[i] else None) for i, s in enumerate(cs)}
    return out


def score_v11(jobs, C):
    sm, ws = {}, {}
    for p, w in ((f'{CK}/casmi26-scorer-v11-isomercross/best_validation_v11_isomercross.pt', 0.60),
                 (f'{CK}/casmi26-scorer-v11-isomercross/final_v11_isomercross.pt', 0.40)):
        ck = load(p); net = _v11k.V11MultiSpecIsomerCrossPhys(ck['cfg']); net.load_state_dict(ck['state_dict'], strict=True); net.eval()
        with torch.inference_mode():
            for mid, cs, sp in jobs:
                if not sp or len(cs) < 2:
                    continue
                gs, vg = C.graphs(cs)
                if sum(vg) < 2:
                    continue
                K = len(cs)
                aids = [x[4] for x in sp]; pols = [x[6] for x in sp]; ces = [x[7] for x in sp]
                sel = _v11k.select_diverse_spectra_indices(aids, pols, ces, [1] * len(aids), max_specs=4, rng=None)
                sps = [(sp[i][0], sp[i][1], sp[i][2], sp[i][4], sp[i][6], sp[i][7], sp[i][8], 1.0) for i in sel]
                pk = _v11k.pack_multi_spectra_peaks(sps, max_specs=4, peaks_per_spec=32, obs_min_rel=0.002)
                mpl = max(int(pk['pk_valid'].sum()), 1)
                sb = {k: torch.from_numpy(v[:mpl]).unsqueeze(0) for k, v in pk.items()}
                gb = _v6k.collate_graphs(gs, torch.device(DEV))
                fr = [_v11k.build_v11_frag_arrays(C.capped(s, 191, C.f191), max_atoms=96, max_frags=192) for s in cs]
                mf = max(max(f[4] for f in fr), 1)
                mr = torch.zeros((K, mf, 96)); fm = torch.zeros((K, mf)); fc = torch.zeros((K, mf))
                fd = torch.zeros((K, mf), dtype=torch.uint8); fv = torch.zeros((K, mf), dtype=torch.bool)
                for ci, (a, b, c, d, fn) in enumerate(fr):
                    if fn > 0:
                        mr[ci, :fn] = torch.from_numpy(a); fm[ci, :fn] = torch.from_numpy(b); fc[ci, :fn] = torch.from_numpy(c)
                        fd[ci, :fn] = torch.from_numpy(d); fv[ci, :fn] = True
                lg, _, _ = net.forward_slates(sb, gb, mr, fm, fc, fd, fv, K=K, edge_drop=0.0)
                s11 = lg[0].float().numpy()
                a = sm.setdefault(mid, {}); wc = ws.setdefault(mid, {})
                for i, s in enumerate(cs):
                    if vg[i] and math.isfinite(float(s11[i])):
                        a[s] = a.get(s, 0.0) + w * float(s11[i]); wc[s] = wc.get(s, 0.0) + w
                    elif s not in a:
                        a[s] = 0.0; wc[s] = 0.0
        del net, ck
    return {m: {s: (d[s] / ws[m][s] if ws[m][s] > 0 else None) for s in d} for m, d in sm.items()}


CH = 40


def score(tag, limit=None, chunk=None):
    t0 = time.time()
    torch.set_num_threads(int(os.environ.get('NS_THREADS', '2')))
    base, tq = PANELS[tag]
    S = pd.read_csv(base, dtype=str, keep_default_na=False)
    T = pd.read_parquet(tq)
    q = defaultdict(list)
    for r in T.itertuples(index=False):
        q[str(r.molecule_id)].append(r)
    jobs = []
    for m, v in zip(S.molecule_id.astype(str), S.smiles):
        raw = str(v); sep = ';' if ';' in raw else ' '
        cs = [c.strip() for c in raw.split(sep) if c.strip()][:25]
        if len(cs) >= 2 and m in q:
            jobs.append((m, cs, spec_rows(q[m])))
    if limit:
        jobs = jobs[:int(limit)]
    if chunk is not None:                              # resumable chunks of CH molecules
        jobs = jobs[chunk * CH:(chunk + 1) * CH]
        dst = f'{OUT}/chunks/{tag}_{chunk:03d}.parquet'
        if os.path.exists(dst) or not jobs:
            return
    C = Caches({s for _, cs, _ in jobs for s in cs})
    print(f'[{tag}] molecules {len(jobs)}, candidates {sum(len(c) for _, c, _ in jobs)}, caches {time.time() - t0:.0f}s', flush=True)
    res = {}
    for name, fn in (('v10', score_v10), ('v9', score_v9), ('cp', score_cp), ('v11', score_v11)):
        t1 = time.time(); res[name] = fn(jobs, C)
        print(f'[{tag}] {name}: {len(res[name])} molecules {time.time() - t1:.0f}s', flush=True)
    rows = []
    for m, cs, sp in jobs:
        pols = {x[6] for x in sp}
        for r, s in enumerate(cs, 1):
            rows.append(dict(tag=tag, molecule_id=m, rank=r, smiles=s, formula=formula(s),
                             pol='pos' if pols == {1} else ('neg' if pols == {-1} else ('mixed' if pols else 'none')),
                             **{k: res[k].get(m, {}).get(s) for k in res}))
    os.makedirs(OUT, exist_ok=True)
    if chunk is not None:
        os.makedirs(f'{OUT}/chunks', exist_ok=True)
        pd.DataFrame(rows).to_parquet(dst + '.tmp', index=False); os.replace(dst + '.tmp', dst)
    else:
        pd.DataFrame(rows).to_parquet(f'{OUT}/scores_{tag}{"_smoke" if limit else ""}.parquet', index=False)
    print(f'[{tag}] done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'score':
        score(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    elif sys.argv[1] == 'worker':                      # worker i of n: chunks i, i+n, ... over all panels
        i, n = int(sys.argv[2]), int(sys.argv[3])
        todo = [(t, c) for t, nm in (('v4', 235), ('v2', 292), ('v1', 416)) for c in range((nm + CH - 1) // CH)]
        for t, c in todo[i::n]:
            score(t, None, c)
    elif sys.argv[1] == 'merge':
        import glob
        for t in ('v1', 'v2', 'v4'):
            fs = sorted(glob.glob(f'{OUT}/chunks/{t}_*.parquet'))
            pd.concat([pd.read_parquet(f) for f in fs]).to_parquet(f'{OUT}/scores_{t}.parquet', index=False)
            print(t, len(fs), 'chunks')
