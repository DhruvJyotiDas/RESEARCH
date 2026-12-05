# v4 holdout — evaluation criteria (written and committed BEFORE any v4 pipeline output or label-based result exists)

Base commit: cadfa42 (branch claude/friendly-clarke-10yyz4). Competition base: submission 59317895 (public MRR 0.521).
No Kaggle submission and no leaderboard slot is used by anything below.

## 1. What is run
One Kaggle validation run of the V66AG notebook on panel v4 (make_pseudo_v66.py -> patch_engine2_fallback.py ->
patch_validation_budget.py -> patch_v4_budget.py). V66AG executes the frozen 0.465 notebook first, so both baselines are
produced on identical molecules, inputs and hardware in the same session.
- **0.465 baseline** = `submission_baseline0465.csv` (the frozen 0.465 notebook's own final submission, copied at export).
- **0.521 base** = V66AG final `submission.csv` + formula_consensus replay (`replay_rerank.py`) = the 59317895 configuration.
  The raw V66AG final (public 0.517 configuration) is reported alongside.
- Runtime: every session guard lifted and every stage cap raised (patch_v4_budget.py); Kaggle's 12 h limit stays.
  For every stage the log records ran / skipped / timed out / stopped by its own cap, and its real start time.
  A stage counts as "would have been skipped on a hidden-length run" if the real session clock at its start exceeds the
  original guard (tail rescue 7.5 h, P5 8.0 h, analog 6.5 h, FR3-25 8.2 h, APRIOR 8.65 h, UNIQ 8.75 h, NPX 8.72 h,
  E180X 8.8 h, VT 8.75 h - 900 s) or its run time exceeds the original cap (ICE 5400 s, GL 4000 s, N1 1200 s,
  P5 5400 s, FR3-25 2400 s, APRIOR 1500 s, UNIQ 1800 s, NPX 1200 s, E180X 900 s, VT 6000 s).

## 2. Metric and statistics (all comparisons)
- MRR@25 over all N panel molecules with the metric key (compare_channels.key = chem.score_key); truth absent from
  the top 25 distinct keys -> 0. Rank-1 accuracy = truth is the first distinct key.
- Paired 95% CI of a difference: bootstrap over molecules, 10,000 resamples, seed 0, percentile interval.
- Rank-1 flips: C->W (correct first guess lost), W->C (gained); one-sided exact sign test on W->C vs C->W.

## 3. Baseline gap (0.521 base vs 0.465)
Reported as observed: dMRR with its paired CI, rank-1 W->C / C->W, by chemical family. The public +0.056 is context only;
the offline number is not adjusted toward it and no threshold is attached to it.

## 4. Frozen distinctive-peak rule — single evaluation
Rule exactly as FROZEN_RULE_v2.md (distinctive_peaks.py PARAMS MODEL='both', EMIN=0.05, DELTA=0.10; code hashes
listed there), applied to the 0.521 base. Only the pre-registered row decides.
Reported: MRR@25 and rank-1 accuracy with and without the rule; C->W and W->C; paired CI of dMRR; sign test; and every
changed prediction (molecule ID, truth rank before -> after, both candidate keys, source family).

PASS iff ALL of:
1. net = W->C - C->W >= T(N) = max(3, ceil(0.01 * N)).
   A rank-2 -> rank-1 flip changes MRR by 0.5/N, so T(N) is the smallest net that moves MRR by >= +0.005 (and never
   fewer than 3 flips, the v2 bar). Larger panels therefore need proportionally more flips; e.g. N = 300 -> T = 3,
   N = 450 -> T = 5.
2. C->W <= max(2, floor(0.25 * W->C)).
3. one-sided exact sign test on flips p <= 0.05 (with zero losses this needs >= 5 gains).
4. lower bound of the paired 95% bootstrap CI of dMRR > 0.
Panel-size note: conditions 3-4 do not scale with N; at small N they are the binding conditions (a +3/-0 result
passes 1-2 but fails 3). The rule's yield was 9 gains / 268 eligible on v1 and 2 / 199 on v2, so for N ~ 300-450 the
expected gain count is roughly 2-10; a FAIL at this size is weak evidence of no effect, a PASS is real evidence.
FAIL -> recorded, not re-tuned; no pooling with v1/v2 can overturn it. Either way: no submission.

## 5. Stage attribution and family concentration
- For each consecutive pair in the saved stage chain (cell48 input -> ... -> frozen 0.465 -> V2 -> ... -> V66AG final
  -> formula_consensus), report paired dMRR with CI, rank-1 W->C / C->W, and the stage's run status.
- Chemical family: (a) source family (library/institution group; alkylamine amides separate); (b) NPClassifier
  pathway from the natural-product knowledge table (exact inchikey14 match; else nearest table structure by Morgan-2
  Tanimoto >= 0.6; else "unassigned / non-NP-like").
- A stage's gain is called "concentrated" if one family holds > 50 % of its net rank-1 flips, or if excluding that
  family turns its dMRR to <= 0.
- The follow-up recommendation must name the stage-level result it rests on. If the frozen rule is proposed for
  bundling, the bundle must carry the ablation: base, base + change, base + rule, base + change + rule, all on the same
  run's lists (the rule is a post-hoc reorder, so its contribution is measured by replaying it with and without the
  change, on identical molecules), with the rule's contribution = (change + rule) - (change) and its flips listed.
