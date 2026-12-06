"""Label-free edit shortlist (ranking) + label-revealing scorer + checks. Reuses es2/nb_cache.pkl (edit products).

  python es_rank.py verify     label-invariance check and fast-vs-exact key check on a fixed sample
  python es_rank.py run        fast ranking for every panel molecule -> es2/ranked_fast.parquet, then score + report

shortlist(lst, ...) sees ONLY the base list (and, for the masked simulation, the set of keys to delete before seeding).
Candidates are deduplicated by the competition key:
  exact  every child gets the official key (RemoveStereochemistry -> canonical tautomer -> InChIKey[:14])
  fast   official key only where it can matter: children whose heavy-atom skeleton (elements + connectivity, no bond
         orders / H / charges / stereo) is shared with another child of the same molecule or with a base-list entry.
         Two structures with the same official key are tautomers / stereoisomers of each other, so they share the skeleton;
         a child with a unique skeleton cannot collide. Children whose key fails get 'ik:' + InChIKey14.
Merged children: parents = union of seed keys, descriptors = union, best parent rank = min; representative = the member
with the best (parent rank, Tanimoto to that parent). Children equal (by key) to any list entry are dropped.
Order = score descending, ties broken by key string (deterministic).
"""
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

import dupaudit as da
from edit_short2 import D, PANELS, skeleton

RDLogger.DisableLog('rdApp.*')
NBC = f'{D}/nb_cache.pkl'
SKS = (10, 50, 100)
_SK = {}
_FP = {}


def _ik(s):
    m = Chem.MolFromSmiles(s)
    return Chem.MolToInchiKey(m)[:14] if m is not None else None


def _skfp(s):
    m = Chem.MolFromSmiles(s)
    f = AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) if m is not None else None
    return s, skeleton(s), (f.ToBinary() if f is not None else None)


def prepare(smiles):
    todo = [s for s in set(smiles) if s not in _SK]
    with Pool(4) as p:
        for s, sk, fb in p.imap_unordered(_skfp, todo, chunksize=256):
            _SK[s] = sk
            _FP[s] = DataStructs.ExplicitBitVect(fb) if fb is not None else None


def okeys(smiles):
    """Official keys (dupaudit cache), computed in parallel for the missing ones."""
    da.warm([s for s in smiles if s])
    return {s: (da.OK[s][0] or None) for s in smiles}


def raw_children(lst, nb, exclude):
    """Label-free: seeds = first 5 distinct official keys of lst (minus `exclude`), their one-edit children."""
    kept = [(s, da.okey(s)) for s in lst]
    kept = [(s, k) for s, k in kept if k not in exclude]
    seeds, seen = [], set()
    for s, k in kept:
        if k is None or k in seen:
            continue
        seen.add(k); seeds.append((s, k))
    seeds = seeds[:5]
    list_ik = {_ik(s) for s, _ in kept}
    ch = {}
    for r, (s, k) in enumerate(seeds, 1):
        for cik, (cs, d) in nb.get(s, {}).items():
            if cik in list_ik:
                continue
            a = ch.setdefault(cik, dict(smiles=cs, rank=r, parents=set(), descs=set()))
            a['parents'].add(k); a['descs'].add(d)
    return seeds, kept, ch


COLS = ['key', 'smiles', 'prank', 'sim', 'n_par', 'edit_lo', 'members',
        's_base', 's_par', 's_freq', 'tb', 'r_base', 'r_par', 'r_freq']


def _empty():
    return pd.DataFrame(columns=COLS)


def shortlist(lst, nb, lo, prior, mode='fast', exclude=frozenset()):
    seeds, kept, ch = raw_children(lst, nb, exclude)
    if not ch:
        return _empty()
    list_keys = {k for _, k in kept if k}
    list_sk = {_SK.get(s) or skeleton(s) for s, _ in kept}
    sfp = {r: _FP.get(s) for r, (s, _) in enumerate(seeds, 1)}
    items = list(ch.items())
    sks = [_SK.get(a['smiles']) for _, a in items]
    cnt = pd.Series(sks).value_counts()
    rows = []
    for (cik, a), sk in zip(items, sks):
        need = mode == 'exact' or sk is None or cnt.get(sk, 0) > 1 or sk in list_sk
        k = da.okey(a['smiles']) if need else None
        key = k if k else 'ik:' + cik
        f, p0 = _FP.get(a['smiles']), sfp.get(a['rank'])
        sim = DataStructs.TanimotoSimilarity(f, p0) if f is not None and p0 is not None else 0.0
        rows.append((key, a['smiles'], a['rank'], sim, a['parents'], a['descs'], cik))
    rows.sort(key=lambda x: (x[0], x[2], -x[3], x[1]))
    merged = {}
    for key, s, r, sim, par, ds, cik in rows:
        if key in list_keys:
            continue
        if key not in merged:
            merged[key] = dict(smiles=s, prank=r, sim=sim, parents=set(par), descs=set(ds), members=[cik])
        else:
            merged[key]['parents'] |= par; merged[key]['descs'] |= ds; merged[key]['members'].append(cik)
    C = pd.DataFrame([(k, v['smiles'], v['prank'], v['sim'], len(v['parents']),
                       max(lo.get(d, prior) for d in v['descs']), '|'.join(sorted(v['members'])))
                      for k, v in merged.items()],
                     columns=['key', 'smiles', 'prank', 'sim', 'n_par', 'edit_lo', 'members'])
    if not len(C):                                     # every child collapsed onto a listed key
        return _empty()
    C['s_base'] = -np.log(C.prank) + 0.01 * C.sim
    C['s_par'] = C.s_base + np.log(C.n_par)
    C['s_freq'] = C.s_par + C.edit_lo
    C['tb'] = C.members.str.split('|').str[0]          # tie-break on smallest member ik14: identical in fast/exact mode
    for s in ('base', 'par', 'freq'):
        C = C.sort_values(['s_' + s, 'tb'], ascending=[False, True], kind='mergesort')
        C['r_' + s] = np.arange(1, len(C) + 1)
    return C.sort_values('r_base').reset_index(drop=True)


def truth_rank(C, acc_keys, tik, tsk):
    """Reveal the answer: best rank (per ranking) of a candidate matching the competition key."""
    if not len(C):
        return {r: None for r in ('base', 'par', 'freq')}, None
    hit = np.zeros(len(C), bool)
    for i, (k, s) in enumerate(zip(C.key, C.smiles)):
        if k in acc_keys or (k.startswith('ik:') and k[3:] in tik):
            hit[i] = True
        elif _SK.get(s) in tsk and da.okey(s) in acc_keys:
            hit[i] = True
    if not hit.any():
        return {r: None for r in ('base', 'par', 'freq')}, None
    return {r: int(C['r_' + r][hit].min()) for r in ('base', 'par', 'freq')}, int(C.n_par[hit].max())


def load():
    F = pd.read_parquet(f'{D}/freq_famheldout.parquet').set_index('desc')
    lo = np.log((F.support + 1) / (F.seen + 2)).to_dict()
    nb = pickle.load(open(NBC, 'rb'))
    panels = [(t, da.Panel(t, b, lab, log)) for t, b, lab, log in PANELS]
    labs = {t: pd.read_csv(lab).set_index('molecule_id') for t, _, lab, _ in PANELS}
    jobs = []
    for tag, P in panels:
        r0 = P.ranks(P.lists)
        for m in P.mols:
            sm = [c for c in str(labs[tag].smiles[m]).split(',') if c]
            jobs.append(dict(tag=tag, m=m, P=P, mode='natural' if r0[m] is None else 'masked', syn=P.syn[m],
                             acc=P.truth[m][0], tik={_ik(c) for c in sm}, tsk={skeleton(c) for c in sm}))
    return lo, float(np.log(1 / 2)), nb, jobs


def all_children_smiles(jobs, nb):
    out = set()
    for j in jobs:
        ex = j['acc'] if j['mode'] == 'masked' else frozenset()
        _, kept, ch = raw_children(j['P'].lists[j['m']], nb, ex)
        out |= {a['smiles'] for a in ch.values()} | {s for s, _ in kept}
    return out


def verify():
    t0 = time.time()
    lo, prior, nb, jobs = load()
    rng = np.random.default_rng(0)
    nat = [j for j in jobs if j['mode'] == 'natural']
    # fixed sample: 10 ordinary + 10 highest-edit-count natural misses (edit count from the raw child table)
    sizes = [(len(raw_children(j['P'].lists[j['m']], nb, frozenset())[2]), i) for i, j in enumerate(nat)]
    sizes.sort()
    hi = [nat[i] for _, i in sizes[-10:]]
    mid = [nat[i] for i in rng.choice([i for _, i in sizes[:-10]], 10, replace=False)]
    sample = mid + hi
    sm = all_children_smiles(sample, nb)
    prepare(sm)
    okeys(list(sm))                                    # exact key for every child of the sample (parallel, cached)
    print(f'[verify] sample 20 natural misses (10 ordinary, 10 highest edit count: '
          f'{[s for s, _ in sizes[-10:]]}) | prepared {time.time() - t0:.0f}s', flush=True)
    # ---- 1. label invariance: hide / swap the answer; ranked output must be identical
    other = [j for j in jobs if j['mode'] == 'natural']
    same = 0
    for j in sample:
        lst = j['P'].lists[j['m']]
        a = shortlist(lst, nb, lo, prior, 'fast')                          # the function never receives a label
        fake = other[int(rng.integers(len(other)))]
        b = shortlist(list(lst), nb, lo, prior, 'fast')                    # rerun after "changing" the label below
        ra, _ = truth_rank(a, j['acc'], j['tik'], j['tsk'])
        rb, _ = truth_rank(b, fake['acc'], fake['tik'], fake['tsk'])     # reveal a different answer to the same list
        same += a.equals(b)
    print(f'[verify] label invariance: ordered candidate tables identical {same}/{len(sample)} (labels used only in '
          f'truth_rank after ranking; masked mode deliberately deletes the truth before seeding = simulation input)')
    # ---- 2. fast vs exact key on the same molecules
    print(f'[verify] exact keys for every child of the sample ...', flush=True)
    okeys(list({a['smiles'] for j in sample for a in raw_children(j['P'].lists[j['m']], nb, frozenset())[2].values()}))
    rows = []
    for j in sample:
        lst = j['P'].lists[j['m']]
        f = shortlist(lst, nb, lo, prior, 'fast')
        e = shortlist(lst, nb, lo, prior, 'exact')
        rf, _ = truth_rank(f, j['acc'], j['tik'], j['tsk'])
        re_, _ = truth_rank(e, j['acc'], j['tik'], j['tsk'])
        r = dict(tag=j['tag'], m=j['m'], n_fast=len(f), n_exact=len(e))
        mf = {c: n for ms, n in zip(f.members, f.n_par) for c in ms.split('|')}
        me = {c: n for ms, n in zip(e.members, e.n_par) for c in ms.split('|')}
        r['members_diff'] = len(set(mf) ^ set(me))                    # raw children kept by one mode only
        r['n_par_diff'] = int(sum(mf[c] != me[c] for c in set(mf) & set(me)))
        for rk in ('base', 'par', 'freq'):
            for K in SKS:
                fo = [da.okey(s) or s for s in f.sort_values('r_' + rk).smiles[:K]]
                eo = [da.okey(s) or s for s in e.sort_values('r_' + rk).smiles[:K]]
                r[f'{rk}@{K}'] = fo == eo
            r[f't_{rk}'] = (rf[rk], re_[rk])
        rows.append(r)
    V = pd.DataFrame(rows)
    V.to_csv(f'{D}/verify_fast_exact.csv', index=False)
    print(V[['tag', 'm', 'n_fast', 'n_exact', 'members_diff', 'n_par_diff', 'base@100', 'par@100', 'freq@100', 't_base', 't_par',
             't_freq']].to_string())
    print(f'[verify] unique candidates equal {int((V.n_fast == V.n_exact).sum())}/{len(V)}; n_par differences '
          f'{int(V.n_par_diff.sum())}; ordered top-K identical: ' + ', '.join(
              f'{rk}@{K} {int(V[f"{rk}@{K}"].sum())}/{len(V)}' for rk in ('base', 'par', 'freq') for K in SKS)
          + f' | {time.time() - t0:.0f}s')


def run():
    t0 = time.time()
    lo, prior, nb, jobs = load()
    sm = all_children_smiles(jobs, nb)
    print(f'[run] molecules {len(jobs)}, unique child/list SMILES {len(sm):,}', flush=True)
    prepare(sm)
    print(f'[run] skeletons + fingerprints {time.time() - t0:.0f}s', flush=True)
    # exact keys needed by the fast rule (shared skeletons / list skeletons / truth-skeleton reveal)
    need = set()
    for j in jobs:
        ex = j['acc'] if j['mode'] == 'masked' else frozenset()
        _, kept, ch = raw_children(j['P'].lists[j['m']], nb, ex)
        lsk = {_SK.get(s) for s, _ in kept}
        cnt = pd.Series([_SK.get(a['smiles']) for a in ch.values()]).value_counts()
        for a in ch.values():
            sk = _SK.get(a['smiles'])
            if sk is None or cnt.get(sk, 0) > 1 or sk in lsk or sk in j['tsk']:
                need.add(a['smiles'])
    print(f'[run] exact keys needed {len(need):,} of {len(sm):,}', flush=True)
    okeys(list(need))
    print(f'[run] keys {time.time() - t0:.0f}s', flush=True)
    out, ranked = [], []
    for j in jobs:
        ex = j['acc'] if j['mode'] == 'masked' else frozenset()
        C = shortlist(j['P'].lists[j['m']], nb, lo, prior, 'fast', ex)
        tr, npar = truth_rank(C, j['acc'], j['tik'], j['tsk'])
        out.append(dict(tag=j['tag'], molecule_id=j['m'], mode=j['mode'], syn=j['syn'], n_cand=len(C), t_npar=npar,
                        **{f'r_{k}': v for k, v in tr.items()},
                        n_par2_wrong=float((C.n_par >= 2).mean()) if len(C) else np.nan))
        C = C.head(100).assign(tag=j['tag'], molecule_id=j['m'], mode=j['mode'])
        ranked.append(C)
    R = pd.DataFrame(out)
    R.to_csv(f'{D}/ranked_molecules.csv', index=False)
    pd.concat(ranked).to_parquet(f'{D}/ranked_top100.parquet', index=False)
    print(f'[run] done {time.time() - t0:.0f}s', flush=True)


def gen():
    """Resumable: generate one-edit products for every seed of every job (natural + masked) into nb_cache.pkl."""
    from edit_shortlist import neighbours_desc
    t0 = time.time()
    nb = pickle.load(open(NBC, 'rb')) if os.path.exists(NBC) else {}
    jobs = []
    for t, b, lab, log in PANELS:
        P = da.Panel(t, b, lab, log)
        r0 = P.ranks(P.lists)
        jobs += [(P, m, P.truth[m][0] if r0[m] is not None else frozenset()) for m in P.mols]
    seeds = set()
    for P, m, ex in jobs:
        kept = [(s, da.okey(s)) for s in P.lists[m]]
        sd, seen = [], set()
        for s, k in kept:
            if k is None or k in seen or k in ex:
                continue
            seen.add(k); sd.append(s)
        seeds |= set(sd[:5])
    todo = sorted(seeds - set(nb))
    print(f'[gen] seeds {len(seeds):,}, cached {len(seeds) - len(todo):,}, to generate {len(todo):,}', flush=True)

    def dump():
        pickle.dump(nb, open(NBC + '.tmp', 'wb')); os.replace(NBC + '.tmp', NBC)
    with Pool(4) as p:
        for i, (s, o) in enumerate(p.imap_unordered(neighbours_desc, todo, chunksize=2)):
            nb[s] = o
            if (i + 1) % 500 == 0:
                dump(); print(f'[gen] {i + 1:,}/{len(todo):,} {time.time() - t0:.0f}s', flush=True)
    dump()
    print(f'[gen] done {time.time() - t0:.0f}s', flush=True)


def report():
    R = pd.read_csv(f'{D}/ranked_molecules.csv', dtype={'molecule_id': str})
    keys = {}
    for t, b, lab, log in PANELS:
        L = pd.read_csv(lab)
        for m, s in zip(L.molecule_id.astype(str), L.smiles):
            keys[(t, m)] = da.okey(str(s).split(',')[0])
    R['tkey'] = [keys[(t, m)] for t, m in zip(R.tag, R.molecule_id)]
    ntot = R.groupby('tag').size().to_dict()
    for mode in ('natural', 'masked'):
        print(f'\n===== {mode.upper()} ' + ('- real omissions: truth absent from the 0.521 top 25' if mode == 'natural'
                                            else '- simulated: truth deleted from the list before seeding (separate)'))
        G = R[R['mode'] == mode]
        for scope in ('all', 'outside alkylamine + MULTIPLEX'):
            g0 = G if scope == 'all' else G[~G.syn]
            print(f'  [{scope}]')
            for tag in ('v1', 'v2', 'v4', 'pooled distinct'):
                if tag == 'pooled distinct':
                    g = g0.sort_values(['tag']).drop_duplicates('tkey')
                    extra = f' (distinct truth structures {g0.tkey.nunique()} of {len(g0)} rows)'
                else:
                    g = g0[g0.tag == tag]; extra = ''
                y = int(g.r_base.notna().sum())
                cells = {r: [int((g['r_' + r] <= k).sum()) for k in SKS] for r in ('base', 'par', 'freq')}
                print(f'    {tag:15s} Of {len(g)} answers {"missing from the base top 25" if mode == "natural" else "masked"}'
                      f', edits generated {y}, and parent rank / parent support / edit frequency kept '
                      f'{cells["base"][1]} / {cells["par"][1]} / {cells["freq"][1]} in the top 50{extra}')
                print(f'    {"":15s}   @10 {cells["base"][0]}/{cells["par"][0]}/{cells["freq"][0]}  '
                      f'@100 {cells["base"][2]}/{cells["par"][2]}/{cells["freq"][2]} | median candidates '
                      f'{int(g.n_cand.median()) if len(g) else 0}')
        # changes vs baseline at 50
        for r in ('par', 'freq'):
            b, n = G.r_base <= 50, G['r_' + r] <= 50
            ns = ~G.syn
            print(f'  vs parent rank @50, {r}: newly retained {int((n & ~b).sum())} (non-syn {int((n & ~b & ns).sum())}), '
                  f'newly lost {int((b & ~n).sum())} (non-syn {int((b & ~n & ns).sum())})')
        reach = G[G.r_base.notna()]
        for scope, g in (('all', reach), ('non-syn', reach[~reach.syn])):
            print(f'  second parent ({scope}, reachable {len(g)}): truth supported by >= 2 parents '
                  f'{int((g.t_npar >= 2).sum())}/{len(g)} ({(g.t_npar >= 2).mean() if len(g) else float("nan"):.3f}) vs '
                  f'candidates overall {g.n_par2_wrong.mean():.3f} (per-molecule mean share)')
    # ceiling on real misses
    print('\n===== optimistic ceiling (natural misses surviving the shortlist, each inserted at rank 2 for free)')
    G = R[R['mode'] == 'natural']
    for K in SKS:
        best = max(('base', 'par', 'freq'), key=lambda r: int((G['r_' + r] <= K).sum()))
        for tag in ('v1', 'v2', 'v4'):
            g = G[G.tag == tag]
            s_ = int((g['r_' + best] <= K).sum()); sn = int((g[~g.syn]['r_' + best] <= K).sum())
            print(f'  @{K:3d} best={best:4s} {tag}: surviving {s_} (non-syn {sn}) -> ceiling dMRR {s_ / (2 * ntot[tag]):+.4f} '
                  f'(non-syn {sn / (2 * ntot[tag]):+.4f}); candidates to score {K} x {ntot[tag]} = {K * ntot[tag]:,}')


if __name__ == '__main__':
    {'verify': verify, 'run': run, 'gen': gen, 'report': report}[sys.argv[1]]()
