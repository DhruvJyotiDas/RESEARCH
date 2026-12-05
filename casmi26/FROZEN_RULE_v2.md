# Frozen rule for the single v2 evaluation (committed BEFORE any v2 output or label is opened)

Selected on v1: **distinctive-peak rank-1/rank-2 swap**, pre-registered point (distinctive_peaks.py PARAMS).
Not selected: r1_rule.py (Engine 2 + simulator majority vote) -- its 5 v1 swaps are a strict subset of this rule's 24.

## Rule
- Base: final notebook list + formula_consensus replay (`replay_rerank.py <final submission.csv> <test.parquet> <out>`).
- Eligibility: base top-2 DISTINCT metric keys (A = rank 1, B = rank 2) have the same molecular formula and the
  molecule has >= 1 spectrum covered by the simulators (positive mode, [M+H]+ / [M+Na]+).
- Evidence: ICEBERG and GLACIER predicted spectra of A and B (runner preprocessing, tolerance max(0.01 Da, 20 ppm),
  summed CE 20+40+60 when CE is missing). Distinctive peaks of X = predicted peaks of X not within tolerance of the
  other candidate's predicted peaks. support(X) = matched distinctive weight / total distinctive weight (summed over
  spectra); evidence(X) = total distinctive weight.
- Decision (MODEL='both', EMIN=0.05, DELTA=0.10): with sup = mean over ICE and GL, ev = min over ICE and GL,
  swap A and B iff ev(A) >= 0.05 and ev(B) >= 0.05 and sup(B) - sup(A) >= 0.10. No distinctive peaks -> no swap.
- Fallback: missing predictions, non-finite support or any error -> base order kept for that molecule.
- Code: distinctive_peaks.py (sha256 prefix 068b0a403df22a9a), sim_peaks.py (098cefd93edbb4ad),
  replay_rerank.py (2b141e2ce3fcc331); simulator packages from casmi26-attributed-v4g-reproduction-assets,
  CPU venv rdkit 2025.03.6.

## v2 procedure (once)
1. Fetch v2fix outputs; verify 420 ids once; record stage completion / guard skips.
2. Base = replay formula_consensus on v2 final submission.csv; report MRR / top1 / r@5 / r@25.
3. `distinctive_peaks.py pairs` -> `sim_peaks.py ice|gl` -> `distinctive_peaks.py score` with pseudo_labels_v2.csv.
   Read ONLY the pre-registered row for the decision; report gained / lost / neither / dMRR and the CE-shuffled result.

## Success criterion (declared now)
Credible on v2 iff rank-1 gained - lost >= +3 (dMRR >= +0.0036) AND lost <= 2. Otherwise: no leaderboard slot.
Even if credible, a submission still requires the runtime plan below to be implemented and its cost measured.

## v1 evidence (degraded final: analog/agree/p5tail/tail rescue skipped, VT 126/420)
Base MRR 0.4182 / top1 141. Rule: 24 swaps, +9 / -0 / 15 neither, dMRR +0.0107. CE shuffled: +7 / -0, +0.0083.
8 of 9 gains in multi-CE molecules; neighbouring grid points 0 losses, +0.007..+0.012.

## Runtime (to be measured before any submission)
~268 molecules x 2 candidates, ~1.5k predictions per model: at Kaggle T4 rates (ICE 9.7/s, GL 66/s) ~160 s + ~25 s
+ model loads (~1 min). Must run after formula_consensus at the end of the notebook. V66AG's VT overlay takes
whatever session time remains (budget = session-adaptive), so the time must be RESERVED (e.g. VT budget - 420 s),
not guarded, or the step will always be skipped. That VT change is a confound not testable offline.
