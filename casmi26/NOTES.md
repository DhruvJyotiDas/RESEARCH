# CASMI26 working notes

## State (2026-11-22)
- Public frontier: best public notebooks are repackagings of the 0.500 stack. LB top 0.552; dense pack 0.51–0.53 (public = ~125 molecules, one rank-1 flip ~= 0.004).
- Our base: fork of the 0.500 stack (`dhruvjyoti/casmi26-base0500-repro`), submitted; score pending.
- Kaggle throughput is the bottleneck: 2 concurrent GPU sessions, and submission reruns appear to hold them for hours (kernels pushed before the two submissions ran immediately; after, they sat QUEUED for 3h+).

## Leak-free validation
Pseudo-tests are external spectra (MassBank-harmonized, GNPS-full extlib) of structures absent from train, run through the
whole stack on Kaggle with those structures removed from the external-library overlay.
- v1: 420 non-train molecules (36% in the COCONUT/LOTUS pool). v2: 293, mostly MULTIPLEX synthetics (dropped from the GPU
  plan: truth in PubChem window 17%). v3: 320 class-1 (train structures queried with external spectra, cos<0.98 to every
  train spectrum of the structure) + 32 non-train. External non-train supply is exhausted after v1/v2.
- Leakage traps found: PubChem depositor bit `src_b0` ("spectral library") is set for every pseudo truth by construction ->
  removed from all learned feature sets. External analog references inflate pseudo-test scores through same-source congener
  series (Eawag cyanopeptides) -> leave-source-out (LOSO) evaluation.

## PubChem-tier recall channel (channel.py)
All 105.9M tier structures within +-10 ppm of the neutral mass (adduct is given), Morgan-2 fingerprints, query-centric
analog propagation against the train library (modified cosine with mass shift), MS2 formula plausibility (explained
intensity by subformulae), formula-delta to analogs, PubChem documentation priors. ~250 s / 420 molecules on 4 cores.

| pseudo set | pop only | hand z(ap)+0.4 pop+NP+formula | learned (OOF, conservative feats) |
|---|---|---|---|
| v1 (non-train) | 0.131 | 0.243 | 0.365 (in-pool 0.679, top1 0.553, hit25 0.907; out-of-pool 0.189) |
| v3 (class 1) | 0.394 | 0.658 | 0.717 |

- Formula plausibility: true formula has the maximal explained fraction (ties incl.) in 79% of molecules.
- External references (extlib+MBH): non-LOSO v1 0.353 (spurious), LOSO 0.274 hand / 0.378 learned (+0.013) -> not used.

## Merger (make_merger_kernel.py)
Runs after the stack: features for stack candidates + channel top-K, LightGBM lambdarank trained on pseudo runs, score
z(-log final rank) + alpha * z(model), top-25 over the union, optional leader-keep margin. Validated locally end to end
(531 s on 400 molecules incl. ~140 s library build, peak RSS 5.2 GB). Waiting for pseudo v1/v3 stack outputs to train.

## Leaderboard probes (2026-11-22)
base0500 repro 0.500 | shuffled top-25 0.093 (Hit@25 ~0.61) | rank-1 only 0.456.

## Stack vs channel (compare_channels.py, OOF channel scores, 2026-12-01)
v1 = 0.465-stage stack (the v1 kernel died in a later final pass: "Engine 2 did not cover all active molecules"),
v3 = final stack. Coverage of truth in the PubChem window: v1 259/420 = 61.7% (147 out of window, 14 empty windows),
v3 88.4%; 144/147 v1 out-of-window truths are absent from the 106M tier at any mass (mostly BMDMS-NP / GNPS alkylamine
synthetics); the COCONUT/LOTUS pool holds 4 of them.

| MRR@25 | v1 (420) | v3 (352) |
|---|---|---|
| stack | 0.4169 | 0.7473 |
| channel | 0.3665 | 0.6700 |
| per-molecule oracle | 0.4871 | 0.8066 |
| keep1_interleave (frozen on v1) | +0.0118 | +0.0094 |
| promote ch#1 if OOF margin >= 1 | +0.0109 (+5/-3) | +0.0170 (+6/-1) (post hoc, small n) |
Swap test: low-margin overrides lose (v3 <0.25: ch 11 vs stack 29); stack ranking ch#1 at 6-25 means the stack is right
(v1 11:1). Channel top-3 on stack misses: 16/178 (v1), 5/52 (v3).
Submitted kernel dhruvjyoti/casmi26-base0500-pcch-interleave (rule mode, ch_top 60); local end-to-end on v3 0.7473 ->
0.7557, 581 s.

## Learned union merger (merger_cv.py, 2026-12-01)
LambdaRank over stack top-25 U channel top-60 (stack rank, channel OOF score/gap/z, agreement, channel evidence).
| MRR@25 | stack | interleave | learned | learned keep1 |
|---|---|---|---|---|
| cv5 v1 | 0.4173 | 0.4287 | 0.4496 | 0.4348 |
| cv5 v3 | 0.7473 | 0.7567 | 0.7643 | 0.7577 |
| v1->v3 | 0.7473 | 0.7567 | 0.6596 | 0.7545 |
| v3->v1 | 0.4173 | 0.4287 | 0.4342 | 0.4279 |
Pooled CV looks good but transfer v1->v3 collapses (-0.09): v1's stack is the 0.465 stage, so "stack rank" means
something else there, and v1 is synthetic-heavy. Not submittable until it transfers to an unseen final-stack set:
pseudo v2 pushed 2026-12-01 17:10 for a v3->v2 test. Top features: stack rank, channel score (scale-dependent: OOF vs
full model on Kaggle).

## Next
1. pseudo v1/v3 outputs -> `analyze_pseudo.py` (stage ranks) -> `prep_merger_data.py` (OOF channel scores) ->
   `train_merger.py` -> stack vs merged OOF MRR, by in_pool and class.
2. If merged > stack by a margin that survives CV: build merger kernel (`--channel_model`), submit, compare with 0.500.

### Learned merger robustness (merger_robust.py, cross-set transfer only)
The v1->v3 collapse (0.6596) was over-fitting, not a feature bug: at 100 iterations the full feature set transfers at
0.7596 (+0.0029 over interleave); at 300 iterations it drops to 0.7022. Constrained variants (num_leaves 7, monotone on
ranks/scores) give, relative to keep1_interleave:

| variant | v1->v3 | v3->v1 |
|---|---|---|
| full, 100 it | +0.0029 | +0.0062 |
| rank+score mono, 100 it | +0.0020 | +0.0089 |
| ranks only mono, 100 it | +0.0009 | +0.0119 |
| ranks+gap mono, 300 it | +0.0004 | +0.0136 |
| any variant, keep stack rank 1 | -0.0015..+0.0018 | -0.0014..+0.0018 |

On the final-stack set (v3) every variant is within +-0.003 of interleave, i.e. about 2 rank-1 flips of 352: noise.
The v1 gains come from reordering a weaker (0.465-stage) stack and do not apply to the submitted stack. Verdict: the
learned merger adds nothing over the interleave on a final-stack list; v3->v2 is the last check before dropping it.

### Pseudo v2 (293 mol, synthetic-heavy) + promote-then-interleave rule
The v2 kernel ended in ERROR on Kaggle; only the 0.465-stage `baseline_submission.csv` exists (same failure as v1), so
v2 is a third *0.465-stage* set, not the final-stack transfer set that was planned. Stack MRR 0.0856, hit25 0.164.

New rule `promote_il{t}`: channel top-1 moved to rank 1 when its OOF margin over channel #2 exceeds t, the rest (and
every other molecule) is keep1_interleave. Delta vs stack (rank-1 gained/lost):

| rule | v1 (420) | v3 final (352) | v2 (293) |
|---|---|---|---|
| keep1_interleave (submitted, 59215342) | +0.0118 | +0.0094 | +0.0075 |
| promote_margin1.0 (else keep1_ch@2) | +0.0109 (+5/-3) | +0.0170 (+6/-1) | +0.0114 (+3/-0) |
| promote_il0.75 | +0.0142 (+7/-5) | +0.0222 (+10/-1) | +0.0160 (+5/-0) |
| **promote_il1.0** | +0.0142 (+5/-3) | +0.0165 (+6/-1) | +0.0126 (+3/-0) |
| promote_il1.5 | +0.0142 (+2/-0) | +0.0109 (+1/-0) | +0.0109 (+2/-0) |

t=1.0 is the threshold frozen from v1 before v3/v2 were seen, and it beats the interleave on all three sets
(+0.0024 / +0.0071 / +0.0051). 0.75 looks better but was picked after seeing all three sets. Fraction of molecules with
OOF margin > 1.0: v1 15.5%, v3 25.5%, v2 10.0%. The full channel model uses the same params and the median CV iteration
count, so its margin scale should match OOF. Kernel builder: `make_merger_kernel.py ... --rule promote_il --promote_margin 1.0`.

### LB result: keep1_interleave = 0.491 (submission 59215342) — offline gain did not transfer
Public 0.491 vs 0.500 baseline (-0.009), with rank 1 unchanged on all 400 molecules, so the whole loss is in ranks 2-25.
Offline predicted +0.0075..+0.0118 on three pseudo-tests. Decomposition from the LB probes: top-1 0.456 so ranks 2-25 of
the stack are worth 0.044; interleaving pushes stack #k to slot 2k-1, which alone would cost ~0.015-0.02 if the channel
contributed nothing. So the channel recovered only ~0.006-0.01 on the hidden set, far less than on the pseudo-tests:
the pseudo-tests over-state channel value (likely: their molecules are PubChem-indexed/train-adjacent, while the hidden
set's truth is less often in the +-10 ppm PubChem window or ranked high by the channel).

Submitted next as a probe: promote_il1.0 kernel (ref 59235727). On the public test 117/400 molecules (29%) were promoted
(pseudo sets: 10-25%). score(59235727) - 0.491 measures the rank-1 promotion effect on the hidden set directly; if it is
positive, a stack-order + promotion-only kernel (no interleave) is expected at ~0.500 + that delta.

### [RETRACTED] Distribution shift: promoted picks on the public test are all outside the stack's top-25
**Artifact, not a finding.** The stack output of Kaggle interactive runs is a placeholder: the base notebook's fast-commit
mode writes dummy SMILES (CO;CCO;CCCO...) on the visible test, which is made of *training* examples, and runs the full
pipeline only on the hidden rerun. The 117 'absent' picks were compared against alcohol placeholders. Hidden-rerun
outputs are invisible; diagnose only via pseudo-tests or board scores. The 0.491 interleave score is valid.

promote_only kernel (dhruvjyoti/casmi26-base0500-pcch-promote-only) completed: 117/400 promoted, and keyed against the
stack lists, **all 117 promoted channel #1s are absent from the stack's top-25**. Offline, margin>1 disagreements were
rare and mostly inside the stack list: v1 28/420 (7 absent), v3 11/352 (3 absent), v2 18/293 (6 absent); the "absent"
group totals 16 molecules (1.5%) with 3 channel wins / 0 stack wins. On the public test that group is 29% of molecules.
The pseudo-tests do not represent the hidden set for the channel: on the hidden set it is confidently proposing
structures the stack never considers, consistent with the interleave losing 0.009. Expect 59235727 below 0.491; do not
submit promote_only unless 59235727 > 0.491.

### Error taxonomy of the final stack (v3) -> strategy pivot (see STRATEGY.md)
Rank-1 formula correct 98.9%; median distinct formulas in a top-25 list = 1; 104/108 rank-1 errors are same-formula
isomer confusion; 96% of misses have the truth formula in the list. Bottleneck = isomer discrimination + isomer recall,
not formula and not database coverage. New base: private fork of V66AG (0.517, `dhruvjyoti/casmi26-v66ag-base`).

### 2-switch edit reach oracle (edit_reach.py; top-5 same-formula seeds, one formula-preserving edit)
v3: misses 24/43 reachable (56%), nbhd median 3,591; rank-1 errors 43/51 (84%) are one-edit isomers of the truth.
v1: misses 60/180 (33% of all, 49% of those with same-formula seeds), nbhd 2,103; rank-1 errors 80/99 (81%).

### E0 submitted (2026-12-02 07:41 UTC)
`dhruvjyoti/casmi26-v66ag-base` v1 (unchanged V66AG, 0.517 by its author) -> submission 59243028, pending hidden rerun.

### LB: promote_il1.0 = 0.487 (59235727) — PubChem channel closed
Promotion of channel #1 to rank 1 (margin > 1.0, ~29% of molecules) on top of the interleave: 0.491 -> 0.487. The
high-margin rank-1 promotions are net harmful on the hidden set (offline: +0.005..+0.007 over interleave). The promote_only
kernel is not submitted. Third consecutive offline->board sign flip for the PubChem channel: drop it.

### LB: E0 V66AG fork = 0.517 (59243028) — reproduced; new anchor

### A/B isomer gate on Enveda-180 (ab_isomer_test.py; [M+H]+ CE20/40, scaffold-family held out)
| rival | n | coverage real | calibrated-LLR real | coverage wrong-spectrum | LLR wrong-spectrum |
|---|---|---|---|---|---|
| random same-formula | 1420 | 0.941 | 0.930 | 0.525 | 0.519 |
| nearest-Tanimoto same-formula (of <=40) | 1425 | 0.855 | 0.845 | 0.485 | 0.458 |
Bond-cleavage fragment coverage carries strong, spectrum-specific isomer signal (wrong-spectrum control at chance). The
simple logistic occurrence calibration adds nothing over raw coverage. Caveats: drug-like chemistry; rivals are not
one-edit isomers; V66AG already contains a <=2-bond-cleavage scorer (frag_rescore/parallax), so the deciding test is
coverage vs V66AG's own evidence on its actual rank-1..5 finalists (needs the pseudo port).

### V66AG pseudo-test port (make_pseudo_v66.py), runs pushed 2026-12-02
Setup cell: copy pseudo test/sample to /tmp/pcomp, write train.parquet minus spectra of excluded inchikey14 (P3: 56,783
spectra of 250 structures dropped), sitecustomize redirect for pandas/pyarrow reads (inherited by subprocesses; verified
locally in- and out-of-process), COMP rebound after the session cell, apex-extlib refs of excluded structures dropped.
Structures remain in candidate databases. Weight exposure not removed (FPNet/scorers trained on full train; MIST on MSG).
Runs: dhruvjyoti/casmi26-v66-pseudo-p3 (250 np-examples, held-out panel), dhruvjyoti/casmi26-v66-pseudo-v1 (dev).
v3 kernel built, queued for a free slot.
Experiment-2 assets: V66AG uses its own FPNet (A/B/fold0), not MIST -> MIST is distinct. Offline checkpoints:
ahmedberatozer/casmi26-mist-msg-v1 (official MassSpecGym MIST; run batch size 1, MIST batching-mask bug),
ahmedberatozer/casmi26-fiora-os-v1 (FIORA-OS, MSnLib-only).

## 2026-12-03 — P3 (np-examples, spectra-only leave-structure-out) scored: P3 IS INVALID AS A HOLDOUT
Outputs fetched via relay kernel `dhruvjyoti/casmi26-relay-p3v1` (kernel_sources mount; direct output listing of the big
pseudo kernels 429s persistently, small kernels list fine). Script: kaggle_relay.py.

| list (P3, 250 mols) | MRR@25 | top-1 | hit@25 |
|---|---|---|---|
| frozen 0.465 pipeline (baseline_submission.csv) | 0.924 | 0.872 | 1.000 |
| V66AG final (submission.csv) | 0.842 | 0.740 | 1.000 |
V66AG final buckets: rank1 185 | 2 42 | 3-5 11 (none at 4-5) | 6-25 12 | absent 0 | absent from top-5 12.
Oracle rank1<->2..5: +0.113 (53 mols); per swap 0.002.

Why invalid: each P3 structure has ~227 train spectra (riken 26k, gnps 10k, massbank 6.5k, mona 5k, ... np-examples only
1,184 of 56,783). These are class-1 library compounds that every pretrained model in the stack was trained on. Spectra-only
exclusion removes library lookup but not weight memorisation: engine main channel has truth at rank 1 for 94.4% while
library_max median is only 0.61. Direction check: on LB V66AG > frozen (0.517 vs 0.465); on P3 V66AG < frozen (0.842 vs
0.924). P3 is anti-correlated with the LB at the stage level -> it cannot select or validate a rule.
v1/v3 panels share the defect (built from train-derived visible-test molecules).

Join check: neural_candidate_features (6,246 rows) = frozen-pipeline candidates only. Union with outsider_neural_features
covers 823/1250 (66%) of final top-5 (mol, key) pairs; 34% of finalists come from later V66AG stages with no exported model
score. V66AG's own <=2-bond fragment score is not exported at all -> Exp1 (coverage vs V66AG frag score) needs a patched export.
Label-free raw coverage for P3 top-5: /home/user/data/p3_frag_cov.parquet (available 96.4%). Labels not touched.
v1 pseudo run: ERROR after frozen stage (baseline_submission for 420 mols written); log unreachable (errored kernels
cannot be mounted as kernel_sources; output listing 429s). Likely wall-time (P3 frozen stage alone 9,655 s for 250 mols).

## 2026-12-03 — Rule R1 (coverage swap, coverage_swap.py) pre-registered, then NOT submitted
Rule (frozen in commit before any evaluation): [M+H]+/[M-H]- acquisitions; challenger = same-formula, different-ik14 candidate
at ranks 2-5; per-acquisition coverage gain >= 0.05 = support, <= -0.05 = conflict; multi-acquisition needs support >= 2 and
no conflict, single needs support 1; best mean gain wins; one swap per molecule.
Change count (label-free, P3 lists): 226/250 molecules have a same-formula challenger; 53 swaps (21%), by rank 2:10 3:16
4:15 5:12; 36 on multi-acquisition molecules. Runtime 8 s / 250 mols.
Diagnostic on P3 after freezing (P3 leaked toward rank 1, so not decisive): MRR 0.842 -> 0.737, top-1 0.740 -> 0.588.
Swaps: gained first place 3, lost 41, neither 9. Challenger precision 3/53 = 6% ~ chance (21% of mols have truth in 2-5,
~3.5 challengers each). Coverage among V66AG finalists carries no usable signal: the A/B result (0.86 vs nearest rival)
does not transfer to finalists already filtered by spectrum models. Break-even needs P(challenger) > P(rank 1); even at
hidden top-1 ~0.45 this is far negative. Decision: slot not spent; no FPNet-agreement variant (would only subset a
chance-level selector).

## 2026-12-03 — Opposite-polarity retrieval with MS2DeepScore (xpol_retrieval.py, ms2ds_np.py): dead end for the LB
Checkpoint: ranjithch/casmi26-ms2deepscore-model = official MS2DeepScore 2.5.3 dual-polarity model (settings embedded:
ionisation_mode both, trained 2025-08-18 on merged GNPS/MassBank/MoNA; CC0). Pickle holds only OrderedDict + float
tensors; loaded with a restricted unpickler; numpy forward pass (torch index blocked here). Sanity on 300 train structures:
same-polarity same-structure AUC 0.980, cross-polarity 0.795 (optimistic: public structures likely in its training set).
P3 two-polarity experiment (380 query directions, truth's same-polarity refs hidden, competitors = mass-matched train
structures within 10 ppm, median 14 candidates, <=12 refs per structure/polarity, score = max cosine):
  truth has opposite-polarity refs 91.6%; evaluable 348.
  xpol exact top1 0.210, top3 0.546 | same-polarity control top1 0.693, top3 0.882 | V66AG top1 0.733, top3 0.945.
  V66AG rank-1 misses 93 directions: xpol exact top1 7, top3 38. V66AG top-3 misses: NEW exact xpol top-3 hits 2 of 11 mols.
Availability on an ordinary panel (public refs = train non-Enveda + extref libraries):
  enveda-180 (182,941 structures): same-polarity ref 1.26%, OPPOSITE-ONLY 0.005% (9), no public ref 98.7%.
  enveda-np-examples: opposite-only 0.8% (2/250).
Expected hidden-test gain ~ 400 x 5e-5 x 0.5 ~ 0 molecules. Not submitted.

## 2026-12-03 — Edit neighbourhoods from V66AG top-5 + MIST pilot (in progress)
edit_export.py (2-switch type A/B edits of the first 5 distinct keys of V66AG's final list; dedup by InChIKey14; minus
the seeds), eval_edits.py, mist_pilot_kernel.py (Kaggle GPU; dataset dhruvjyoti/casmi26-mist-pilot, no labels).
Generation on P3 (CPU 4 cores): 1.34M edits, median 3,689/molecule, 14 min for 250 molecules (~3.5 s/mol).
Generation recall on V66AG (0.517 base) — P3:
  natural misses (truth not rank 1): 65, all already in V66AG's list (P3 hit@25 = 1.0); truth at ranks 2-5 is itself a
  seed (excluded), at ranks 6-25 regenerated 5/12. New-structure opportunity on natural P3 misses = 0.
  masked panel (truth deleted from V66AG's list, seeds = remaining top-5): regenerated 191/250 (76%) [v3 lists: 56%].
  Optimistic: 185 of these truths were V66AG's own #1, so the remaining seeds are its closest isomers (148/185 regen).
  Parent-baseline ranking of edits (parent rank, Tanimoto to parent): recall@3 0.092, @10 0.168, @25 0.228 (all 250).
MIST training overlap: P3 truths in MassSpecGym train 214/250, val 11, test 10, absent 15 -> clean subset 36
(23 with MIST-supported [M+H]+/[M+Na]+ spectra). 216/250 P3 molecules have supported spectra.

## 2026-12-03 — MIST pilot (CPU, user-approved separate runner MistCPU; all checkpoint/source pins kept): NOT USEFUL
Kernels: dhruvjyoti/casmi26-mist-smoke (3 mols), dhruvjyoti/casmi26-mist-cpu (60 mols). GPU pilot
dhruvjyoti/casmi26-mist-edit-pilot sat QUEUED >2 h (fallback, unused). RDKit installed from the V66AG offline wheel.
Runtime: 60 molecules, 414k candidates, 576 s on Kaggle CPU (~1.4 ms/candidate fingerprint; predictions negligible).
Failures: 278 unsupported-adduct spectra (negative mode), 18 subformula-cap candidates, 2 charged/multifragment.
Masked panel, exact recall among edits (all misses incl. never-generated):
  clean = truth not in MSG train, MIST-supported spectra: n=23 (11 generated): top-3 parent 0, MIST 0; @10 0 vs 2;
    @25 0 vs 3; median MIST rank of generated truth 1,581.  Excluding MSG val too: n=15, top-3 0 vs 0.
  truth in MSG train, supported: n=20 (17 generated): top-3 parent 4, MIST 14 (median rank 1) = memorisation.
Natural P3 misses: no new structures possible (truth always in V66AG list); MIST/parent top-3 0.
Decision: no insertion policy (no genuinely new correct hits near the top on unseen structures). Slot goes to the
strongest provenance-checked runnable alternative: fork of kozykappa/casmi26-lb-0-521-isomer-fusion-as355
(V66AG + documentation reranker + ICEBERG/GLACIER isomer fusion; identical datasets and kernel source to our 0.517 fork).
Submission 59311873 (2026-12-03 17:15 UTC): fork dhruvjyoti/casmi26-fork-as355 v1 of kozykappa AS355, unchanged. PENDING.
Submission 59313367 (2026-12-03 18:01 UTC): fork dhruvjyoti/casmi26-fork-gli v1 of
koushikrudra/lb-0-521-casmi-overlay-gli (adds analog rank-2 insert; GL policy H1N1). Both: same datasets + kernel source
as the 0.517 fork (popwenman/casmi26-scorer-train-v80). Forks must drop the source's id_no and use competition slug
'enveda-CASMI26-molecule-id-mass-spectra' or the push is 403.
AS355 dependency check: cell 34 (documentation reranker, formula_consensus) rewrites submission.csv in place, reordering
each top-25 only; cell 35 (ICE/GL fusion) reads that file and uses 1/(rank+1) as its base prior -> fusion inherits
cell 34's order. Planned first ablation if AS355 wins: AS355 minus cell 35. If GLI wins: GLI minus analog rank-2 insert.

## Ablations of the 0.521 forks (queued 2026-12-03 ~20:10 UTC, while 59311873 / 59313367 score)
Cell diff (1-based code cells; V66AG = kaggle_kernels/v66ag, 35 cells):
- AS355 = V66AG cells 1-34 + c35 reranker (apply_overlay mode **formula_consensus**, rewrites submission.csv) + c36 ICE/GL
  fusion (policy AS355; base 1/(i+1) on the incoming top-25). V66AG's c35 (proof/hash asserts only) is dropped.
- GLI = V66AG with c32 analog channel edited (loop wall cap 2700 s / 7.25 h, top-5 smiles dumped for AN2; same output
  unless the cap binds) + c35 same reranker wrapped in a session guard/fail-closed + c36 AN2 analog rank-2 insert +
  c37 same fusion but ICEGL_GL_POLICY='H1N1' (adds [M+NH4]+/[M-H2O+H]+ proxy spectra to GLACIER).
- Fusion only runs when ICEBERG/GLACIER packages are found under /kaggle/input; commit outputs contain ice_site/gl_work,
  so it ran (packages come via the attached kernel source / datasets).
Metadata of all ablations identical to the forks (datasets, kernel source, docker image, T4). Kaggle cannot pin dataset
versions; every input's lastUpdated <= 2026-11-27, i.e. unchanged since the forks were pushed.
- ABL1 dhruvjyoti/casmi26-abl-as355-nofusion v1: AS355 minus c36 (reranker only).
- ABL2 dhruvjyoti/casmi26-abl-v66-fusion v1: AS355 minus c35 (V66AG order -> fusion, AS355 policy).
- ABL3 dhruvjyoti/casmi26-abl-gli-noan2 v1: GLI with AN2_ON=False. Not equivalent to any other run: it equals
  "ABL0 = AS355 with GL policy H1N1" (+ inert analog cap / reranker guard), so it needs its own slot.
Orchestrator abl_orchestrate.sh submits in order 1 -> 2 -> 3 (GPU batch cap is 2 concurrent sessions).
Caveat: commit runs score the visible test only (every molecule has a direct library match; AN2 runs dry), so commit
outputs say little about hidden-set rank changes; hidden outputs are never returned.
Submitted: ABL1 casmi26-abl-as355-nofusion v1 -> 59317895 (20:52 UTC); ABL2 casmi26-abl-v66-fusion v1 -> 59317986
(20:57 UTC); 1 submission left on 2026-12-03 UTC. ABL3 casmi26-abl-gli-noan2 v1 pushed 20:52, committing.
Overnight: abl_orchestrate.sh and the per-submission pollers were stopped; overnight_supervisor.py is the single process
that submits (exact-version tag check against history before any submit; state in overnight_state.json).
ABL3 casmi26-abl-gli-noan2 v1 commit COMPLETE 21:42 UTC -> submitted 59319051 (0 submissions left on 2026-12-03 UTC).

### Scores
- AS355 fork casmi26-fork-as355 v1, sub 59311873: **0.521** (+0.004 vs 0.517 = ~1 rank-1 flip on ~125 public molecules).
  New public best; reproduces the public notebook's 0.521. Not assumed to transfer to private.
- Overlay+GLI fork casmi26-fork-gli v1, sub 59313367: **0.521** (ties AS355; +0.004 vs 0.517).
- ABL1 casmi26-abl-as355-nofusion v1 (V66AG + formula_consensus reranker, no fusion), sub 59317895: **0.521** (= AS355; fusion adds 0.000 after the reranker at 3-decimal resolution).
- ABL2 casmi26-abl-v66-fusion v1 (V66AG order -> ICE/GL fusion, AS355 policy, no reranker), sub 59317986: **0.516** (-0.001 vs 0.517: fusion on V66AG's order is neutral-to-slightly-negative; sub-flip noise level).
- ABL3 casmi26-abl-gli-noan2 v1 (GLI with AN2_ON=False), sub 59319051: **0.520**.

### Morning report (2026-12-04 05:05 UTC): all six configurations scored, no errors, no retries
| Config | Kernel (version) | Sub | Public | vs 0.517 |
|---|---|---|---|---|
| V66AG | casmi26-v66ag-base v1 | 59243028 | 0.517 | 0 |
| V66AG + fusion (ABL2) | casmi26-abl-v66-fusion v1 | 59317986 | 0.516 | -0.001 |
| V66AG + reranker (ABL1) | casmi26-abl-as355-nofusion v1 | 59317895 | 0.521 | +0.004 |
| AS355 = reranker + fusion(AS355) | casmi26-fork-as355 v1 | 59311873 | 0.521 | +0.004 |
| GLI - AN2 = reranker + fusion(H1N1) (ABL3) | casmi26-abl-gli-noan2 v1 | 59319051 | 0.520 | +0.003 |
| GLI = reranker + AN2 + fusion(H1N1) | casmi26-fork-gli v1 | 59313367 | 0.521 | +0.004 |
Attribution: the formula_consensus reranker carries the whole +0.004 (~1 rank-1 flip). Fusion: -0.001 on V66AG order,
0.000 (AS355 policy) / -0.001 (H1N1) on the reranked order -> no gain on either order. AN2: +0.001 on GLI -> below one
flip (0.004); not distinguishable from zero. One-flip resolution: none of the 0.001 deltas is evidence.
Pick: ABL1 (fewest moving parts, same score; drops a GPU simulator stage with no measured value). Keep AS355 as second
final pick only if a private-robustness argument for fusion appears. Rank-change counts: not available — hidden-run lists
are never returned; commit-run outputs (visible test, all direct library matches, AN2 dry) were not downloaded after the
rate limit and would not measure hidden-set changes.

## 2026-12-04 — Working base = ABL1 (59317895, 0.521). Reranker replay + two-list ensemble ceiling
**v1 pseudo failure recovered** (kernel log now downloadable; kaggle_out/v66_v1_err): NOT wall time (the earlier guess was
wrong). The frozen 0.465 stage finished (13,371 s, 420 mols, ICE/GL "NOT RUN" health but scored 248/336), then frozen
pipeline cell 48 raised `AssertionError: Engine 2 did not cover all active molecules` -> V66AG's run_public_pipeline
aborted. Latest usable intermediate: 0.465-stage lists (submission.csv == baseline_submission.csv), eng_lists.json,
pc_lists.json. No V66AG/ABL1 list exists for v1, v2 or v3; P3 (250) is the only labelled panel with a base list.
**Reranker replay (replay_rerank.py)**: AS355 cell 35 executed verbatim (final call line stripped) against a local asset
tree (data/pool/pool_meta.parquet, data/prior/{pubchemlite_annotations.parquet,pool_*.npy}, v4b chem.py). Inputs are the
top-25 list + precursor mass/adduct + catalogue priors; no model scores. Check on a completed run: replay of ABL2's commit
V66AG list (submission_pre_icegl2.csv, fetched via relay kernel dhruvjyoti/casmi26-relay-abl) == ABL1 commit
submission.csv for 400/400 lists, diagnostics identical (10 lists changed, 1 leader). Upstream is deterministic too
(ABL1 commit == AS355 pre-fusion list). 8 s per replay instead of a ~7 h notebook rerun. Weak point: the visible test
exercises only 10 reorderings; on P3 the replay reorders 244/250 lists, 27 leaders.
**Ceiling (ensemble_ceiling.py, P3, labels for evaluation only)**. Base = replay(V66AG P3 final) MRR 0.903 (V66AG 0.842).
Overlap split = MassSpecGym fold of the truth; NB every P3 structure is in the competition train set, so "not-MSG-train"
is less leaked, not clean.
| alt | group | n | base | alt | oracle gain | rank-1 disagreements: base ok / alt ok / neither | base miss@25 -> alt top5 |
|---|---|---|---|---|---|---|---|
| frozen 0.465 (V66AG's own upstream) | all | 250 | 0.903 | 0.924 | +0.051 | 37: 13 / 22 / 2 | 0 -> 0 |
| | MSG-train | 214 | 0.901 | 0.939 | +0.058 | 30: 8 / 21 / 1 | 0 |
| | not-MSG-train | 36 | 0.914 | 0.838 | +0.014 | 7: 5 / 1 / 1 | 0 |
| engine-2 list (internal, top-40) | all | 250 | 0.903 | 0.680 | +0.025 | 107: 85 / 10 / 12 | 0 |
| | MSG-train | 214 | | | +0.029 | 90: 71 / 10 / 9 | 0 |
| | not-MSG-train | 36 | | | 0.000 | 17: 14 / 0 / 3 | 0 |
| V66AG pre-rerank | all | 250 | 0.903 | 0.842 | +0.0005 | 27: 24 / 0 / 3 | 0 |
Base hit@25 = 1.0 on P3, so "alt finds it in top 5 when base misses all 25" has 0 eligible molecules (untestable here).
Frozen's 22 rank-1 wins: all are V66AG later-stage demotions (truth at base rank 2 in 18), none caused by the reranker;
21/22 in MSG-train. The base's 13 wins are all created by the reranker. P3 rewards memorising stages (frozen 0.465 is
0.052 WORSE on the LB) -> the +0.051 is the known P3 direction artifact, not ensemble upside.
**Decision: no two-list selector.** The less-leaked ceiling is +0.014 (n=36, one alt win; 1 molecule = 0.028 there),
engine-2 adds 0 there, and there are no separate labelled molecules with a base list to test a frozen rule on (v1/v2/v3
have no V66AG output; P3 was the only panel). Move to a different model; any new candidate source needs a panel without
competition-train structures before it can be judged.

## 2026-12-04 — v1 "Engine 2 did not cover all active molecules": root cause, validation-runner fix, v1/v2 reruns
Artifacts: kaggle_out/v66_v1_err (log, baseline_submission.csv, eng_lists.json, pc_lists.json, ice/n1 work).
- Expected active IDs (te.molecule_id) = 420 = labels; Engine 2 output (eng_lists.json) = 418 entries, none empty, none
  extra; identical to the base0500 v1 run's Engine 2 output. Missing: m_140e54, m_301ded (one [M+H]+ spectrum each;
  triterpenoid saponins, neutral 1528.65 / 1544.66 Da; sources ext:mona / ext:ms2deepscore).
- First step where they disappear: Engine 2 compute_channels -> pool_window(target, 10 ppm), fallback 30 ppm -> empty
  cand -> score_molecules skips (`if not len(r["cand"]): continue`) -> absent from blend -> eng_runner `if mid not in bl:
  continue` writes no entry. That is the ONLY path to a missing entry (no filter/join/batch path exists in the runner).
  Corroboration: the local reference pool (pool_meta, 710,701 structures, 2,016 > 1400 Da) has 0 structures within 30
  ppm of either mass. The frozen 0.465 list still has 25 candidates for both (truth-mass isomers at 3.4 / -7.0 ppm from
  other channels). => legitimate zero candidates, not a processing bug.
- Fix (validation runner only; patch_engine2_fallback.py, applied after make_pseudo_v66.py): eng_runner writes
  {smiles: [], keys: [], fallback: 'zero_candidates'} only when the molecule's candidate window is empty; any other gap still
  trips the cell 48 assertion. Covered molecules use the unchanged code path. Every ENG consumer (frozen cells 41, 45, 48,
  49, 51, 52, 53; V66AG cells 10, 13, 28, 34) reads entries through .get(..) / `or []`; cell 50's non-empty check runs
  only when IS_RERUN is False (pseudo runs: IS_RERUN True). Mechanics: FROZEN_B64 decoded from V66AG packed cell 8, frozen
  cell 32 runner text patched (only frozen cell changed), FROZEN_SHA256 (its only pin) updated d1e757c2 -> b42ef862.
- Resume: the in-memory scope after frozen cell 47 (FUSION_OVERFLOW, PREFUSION_LISTS, ICE_SCORES, ...) is not saved, so
  no partial resume is possible; full rerun dhruvjyoti/casmi26-v66-pseudo-v1fix v1 pushed 2026-12-04 18:21 UTC.
- Held-out panel for frozen rules: v2 (293 mols; 0 in competition train, 2 in MassSpecGym; disjoint from v1 by ik14;
  >50% MULTIPLEX synthesis library) added to dhruvjyoti/casmi26-pseudo-panels; dhruvjyoti/casmi26-v66-pseudo-v2fix v1 pushed
  (same fix). v1 overlap: 0 in competition train (pseudo setup dropped 0 train spectra), MassSpecGym train 11, val 2.
- Tools: miss_breakdown.py (metrics + generated / edit-only / neither / unknown buckets, last stage holding the truth,
  by source and overlap); checked on P3 (MRR 0.9030 = ensemble_ceiling value).

## 2026-12-05 — v1fix v1 ERROR #2: ICE budget (frozen cell 48, second assertion); Engine 2 fix verified
Artifacts: kaggle_out/v1fix_log (kernel log, submission_pipeline.log, eng_lists.json, pc_lists.json, baseline_submission.csv).
- Engine 2 fix verified on the real run: 420 entries; the 418 previously covered are identical to the failed run's
  (smiles, keys and every other field); m_140e54 / m_301ded = {smiles: [], fallback: 'zero_candidates'}. Cell 48's
  coverage assertion passed.
- New failure, same cell, next line: `assert _stage_meta['ice'].get('status') == 'ok'` -> status 'budget'. ICE got the
  hidden-run budget of 5400 s (frozen cell 26) and scored 248 of 348 covered molecules (413 sent, 23,740 candidates,
  42,523 predictions at 9.7/s; first chunks 900-990 s for 18-28 molecules). With status != ok the pipeline drops ICE and GL
  completely (ICE/GL rerank molecules 0; CLAW "ICE NOT RUN | GL NOT RUN"). Not a processing bug: v1 is heavier than the
  hidden test (where the assertion passes, i.e. ICE completes) — v2 completed under the same budget.
- Fix (validation runner only; patch_validation_budget.py, after patch_engine2_fallback.py): ICE_BUDGET 5400 -> 10800 (a
  cap) in frozen cell 26, and a V66AG cell after `PIPELINE_DONE = run_public_pipeline()` that shifts NB_T0 by ICE's
  overrun beyond 5400 s, so the later session guards (8.0-8.8 h after NB_T0) see hidden-run time. Per-stage budgets
  unchanged. patch_engine2_fallback.py refactored to patch_frozen(); regression: re-applied to the unpatched v1 notebook it
  reproduces the v1fix v1 notebook exactly (38/38 cells).
- No resume possible (same reason as before) -> dhruvjyoti/casmi26-v66-pseudo-v1fix v2 pushed 2026-12-05 00:02 UTC.
- v2fix (held-out) COMPLETED 23:21 UTC under the original budgets; outputs deliberately not fetched or scored until a rule
  is frozen on v1.

## 2026-12-05 — Candidate-loss audit, INTERMEDIATE (failed v1fix v1 run; ICE dropped there; final lists pending)
Stage compared: the top-25 list entering frozen cell 48 ("cell48"), not the final base. trace_stages.py / retain_extra.py.
- Overlap by molecule: Engine 2 top-5 holds the truth for 191; 190 of them already have it in the cell48 top 25 (1
  missing: m_939ec5, E2 rank 5). E2 rank 6-25: 33 -> 29 present / 4 missing; 26-40: 5 -> 4 / 1. Engine 2 can rescue
  ~1 molecule, not dozens. E2 rank 1 but cell48 rank > 1: 13 (an ordering, not a retention, question).
- cell48 misses 178: best observed upstream rank 1-5 for 10, 6-25 for 8, not seen in any saved upstream list for 160.
  The 10: 8 PubChem rank 1-4 (7 of them GNPS ALKYLAMINES library) + m_939ec5 (E2 5) + ... ; ALL 8 PubChem ones sit in
  the gated merge's lib_max >= 0.9 branch, where PubChem candidates are blocked entirely (frozen cell 43, LIB_TAU 0.9).
- That branch on v1: 67 molecules (64 gnps2); main-list rank-1 correct 4/67, in top 25 17/67. Unblocking PubChem
  top-1 there: 5 truths for 53 wrong extras (58 molecules); top-2: 7 for 111. Retaining PubChem top-1 everywhere:
  5 for 89 wrong (94 molecules). A fingerprint-margin gate (fz_top - best_pool_fz) does not separate them.
- Retention ceiling with the reranker's real movement limits (window 25+k, extras at index >= 25, rank-1 protection),
  on the cell48 list as a stand-in for the final list:
    PC k=1: 5 truths among extras, earliest ranks 4,4,6,6,7 -> ceiling dMRR <= +0.0023; actual replay +0.0005
    PC k=3: 8 truths, ranks 4-7 -> ceiling <= +0.0035; actual +0.0006 (5 new top-25 hits, 0 displaced, 0 rank-1 change)
    E2 k=3/5: 4 truths, ranks 4,4,4,9 -> ceiling <= +0.0021; actual +0.0006
  score_key == compare_channels.key (195/195), so the cached key is used; k=0 still reproduces the replay 250/250.

## 2026-12-05 — Rank-1 disagreements, LIB_TAU replay, count reconciliation (INTERMEDIATE: cell48 list of failed v1fix v1)
- Reconciliation: overlap table counts truths in RAW Engine 2 top 5 missing from cell48 (1: m_939ec5). retain_extra's
  "E2 k=3/5" takes the first k NOVEL keys scanning the whole E2 list (skipping keys already in the list), which reaches
  raw rank 8-17. Its 4 truths sit at raw E2 ranks 5, 8, 8, 8 (m_939ec5, m_a4853a, m_c4e2b5, m_f30e19). Both counts hold.
- Rank-1 disagreements (E2 key-dedup top 1 != cell48 metric top 1): 203. E2 correct 13, cell48 correct 45, neither 145.
  A blanket override nets -32 rank-1. By E2 pick's rank in cell48: r2 9/23/23 (E2/c48/neither), r3 2/6/17, r4 1/7/26,
  r5 0/2/25, r>=6 1/7/54. Oracle ceiling for all 13: ~+0.018 MRR. Table: /home/user/data/trace/v1_prelim_r1_disagree.csv.
- LIB_TAU branch opened (libtau_replay.py: cell 43 merge/promote verbatim on the 67 untouched molecules, applied to the
  cell48 list as a stand-in): all 420 dMRR +0.0038 (rank-1 +1/-1, 8 improved / 8 worsened, 7 new top-25);
  excluding GNPS-ALKYLAMINES* (64 molecules): dMRR -0.0012 (rank-1 0/-1, 1 improved / 6 worsened). The gain is the
  alkylamine family -> BRANCH CLOSED, no threshold tuning.
- Independent-signal swap test (r1_vote.py, rule pre-registered before outputs): per-spectrum ICEBERG and GLACIER
  entropy similarities for both picks (sim_peaks.py now emits per-spectrum 'sims', the exact term score_molecule averages),
  160/203 disagreements have a covered spectrum. ICE+GL count as ONE vote (same simulator family, both already inside
  cell 41 / fusion, so not independent of cell48). Rule: E2 pick at cell48 rank 2, >= 2 covered spectra, both simulators
  favour E2's pick on a strict majority of spectra -> swap. Result: 34 eligible (E2 5 / c48 18 / neither 11), 0 swaps,
  dMRR 0.0000; null (per-spectrum label flips) net -1.5 [-4, +1].
  Why: simulators favour E2's pick on only 3/160 (E2-correct 1/9). Mean per-spectrum sim(E2) - sim(c48): E2-correct
  +0.010/+0.011 (ICE/GL), c48-correct -0.122/-0.139, neither -0.042/-0.046. The simulators already decided cell48's
  leader; they protect cell48's correct answers (veto) but do not identify Engine 2's. Post-hoc relaxations
  (mean diff >= 0 / -0.02 / -0.05) give E2:c48 1:3, 3:5, 3:9 -> none net-positive. No other per-spectrum signal is
  saved (E2 exports only aggregated lists). RANK-1 SWAP CLOSED on the intermediate list; repeat counts on final v1.

## 2026-12-05 — v1fix v2 (validation run) ERROR at 8.81 h; final-list evaluation on the saved snapshots
- Failure: the final V66AG cell asserts analog_cands.json; the analog channel was skipped by its session time guard
  (8.23 h raw, 7.92 h after the 972 s validation clock shift). Also: tail rescue skipped (7.55 h, frozen-pipeline guard
  sees the raw clock incl. the extra ICE time), p5tail Engine-1 rerun timed out, VT stopped at 126/420 (budget), agree
  failed (no analog file). ICE completed 348/348 (status ok). All 420 ids present exactly once in every snapshot.
  The v1 "final" is therefore a DEGRADED replay of the 0.521 pipeline (analog/agree/VT-full/p5tail/tail-rescue missing).
- Stage chain on v1 (MRR / top1 / r@5 / r@25): cell48 input .4198/144/221/242; frozen 0.465 .4169/145/221/247;
  V2 .4162; pre_dualsync .4224; pre_p5tail .4137; before_vt .4162; final .4137/138/222/249.
  The LB ladder 0.465 -> 0.521 is NOT reproduced on v1 (flat to -0.006): v1 cannot validate the late stages.
- Base (final + formula_consensus replay): MRR 0.4182, top1 141, r@5 221, r@25 249 (before_vt variant .4169).
- Rank-1 disagreements on the base: 234 (E2 19 / base 50 / neither 165); E2 pick at base rank 2: 12/12/26. Of the 13
  E2-correct at cell48, 10 still disagree with E2 correct, 3 fixed; 9 new E2-correct disagreements (late-stage demotions).
- Pre-registered simulator vote (r1_vote.py, rule unchanged) on the base: 31 eligible (E2 10 / base 11 / neither 10),
  5 swaps, rank-1 +4 / -0 / neither 1, dMRR +0.0048; label-flip null net -0.4 [-3,+2], P(>= +4) = 0.001.
  Base-correct eligible: ICE favours E2 1/11, GL 0/11, both 0/11. Demoting stage of the 4 gains: apex_extlib (m_33bf08),
  uniq (m_0b73b0, m_27df37), formula_consensus (m_aacdac). Standalone r1_rule.py reproduces it end to end with fresh
  simulator runs (31 molecules, 253 predictions per model; CPU ICE 258 s / GL 42 s at 2 threads).
- Distinctive peaks on the v1 base (pre-registered MODEL both, EMIN 0.05, DELTA 0.10): 268 eligible, 24 swaps,
  +9 / -0 / 15 neither, dMRR +0.0107; CE shuffled (cyclic within adduct/instrument, 121 multi-CE molecules): +7 / -0,
  +0.0083. 8 of 9 gains in multi-CE molecules (MBH Eawag/MUI). r1_rule swaps are a strict subset (5 of 24).
  SELECTED and frozen in FROZEN_RULE_v2.md (commit 16b03c9) before any v2 file was opened.
- Final-list candidate-loss audit (v1 base): misses 171/420; best upstream rank top5 7, 6-25 6, not seen 158 (all 158
  flagged untraceable because analog / outsider / P5 exports are missing in this run). Best-rank stage: PubChem 9,
  E2 2, E1 1, GL 1; 12 never entered a top-25/40 list (PubChem lib_max>=0.9 block). Retention: PubChem top1 3 truths
  for 99 wrong (0.97 per affected molecule); E2 top5 1 for 164.

## 2026-12-05 — v2 single evaluation of the frozen rule (FAILED the declared criterion)
- v2fix: 293 molecules, all stages completed in 4.02 h (analog 151 molecules, VT 293/293, agree ran).
- Base (final + formula_consensus): MRR 0.1038, top1 17, r@5 45, r@25 69 (pre-replay 0.1035). Much harder panel.
- Rule: 199 eligible (truth = B in 15, = A in 8), 31 swaps, +2 / -0 / 29 neither, dMRR +0.0034. CE shuffled: identical.
- Criterion (gained - lost >= +3 and lost <= 2): NOT met (+2). -> no leaderboard slot. Not re-tuned.
  (Non-pre-registered rows are not decision inputs.) Pooled v1+v2: 55 swaps, +11 / -0: safe but small, and v2 recall
  of available rank-2 truths 2/15 vs v1 9/34.

## 2026-12-05 — v4 holdout (235 mol): baselines, stage attribution, frozen rule (single evaluation per PREREG_V4.md)
Run: kernel casmi26-v66-pseudo-v4 v1, real session 3.02 h, every stage applied, 0 errors. No stage exceeded an
ORIGINAL cap or started past an ORIGINAL guard (frozen pipeline 2.06 h; ICE 1350 s/5400, GL 483 s/4000, N1 28 s/1200;
tail rescue at 2.05 h/7.5 h, 4183 outside cands for 233 mol; P5 826 s/5400 at ~2.2 h; analog at 2.60 h/6.5 h, 159 mol,
299 s; VT 235/235, 1254 s/6000, started ~2.7 h). => no gain below depends on the lifted budget.

Baselines (MRR@25, rank-1/235, truth in top-25): 0.465 = 0.4781, 94, 154 | V66AG final = 0.4732, 94, 158 |
0.521 base (final + formula_consensus) = 0.4686, 92, 158.
GAP 0.465 -> base: dMRR -0.0095 [-0.0360, +0.0166], W->C 7 / C->W 9, sign p 0.77. Sim-scorable n=210: -0.0105
[-0.0390, +0.0177]. NP-classified n=44: -0.0028 [-0.054, +0.050]; unclassified n=191: -0.0110.
By source: MassBank -0.030 (109), GNPS-LIB -0.034 (41), NEXUS -0.007 (44), alkylamines +0.053 (35), DMIM +0.23 (5).
Public +0.056 is NOT reproduced; offline the 0.521 stack is indistinguishable from (point estimate below) 0.465.

Late stages (paired dMRR, 95% CI, rank-1 W->C/C->W):
 n1c +0.0071 [+0.0007,+0.0149] 2/0 | n1c_dl1 +0.0023 [-0.0001,+0.0049] | dualsync +0.0038 [+0.0011,+0.0072] |
 apex_extlib -0.0021 0/1 | p5tail -0.0008 | fr325 +0.0052 [+0.0011,+0.0097] | aprior -0.0006 | uniq 0 (7 sunk, no
 rank effect) | NPX -0.0183 [-0.0315,-0.0073] 0/4 | npf -0.0001 | e180x(+support/analog; pre_support snapshot
 absent) +0.0012 | VT -0.0036 [-0.0135,+0.0073] | agree 0 | formula_consensus -0.0046 [-0.0153,+0.0062] 2/4.
 NPX concentration: entire loss on NP-unclassified truths (-0.0225 on 191; exactly 0.0000 on the 44 NP-classified);
 all 4 C->W MassBank synthetic/environmental structures. An NP prior penalising non-NP truths is working as designed;
 this result does not transfer to Enveda NP chemistry. v4 cannot validate NP-prior stages.
 Recall: truth-in-top-25 is 154 at the 0.465 output and 158 at the end — 15 late stages add +4 recall; 77/235 (33%)
 truths never enter the final top 25.

Frozen distinctive-peak rule (MODEL=both, EMIN=0.05, DELTA=0.10) on the base, evaluated once:
 159 pairs eligible; 21 swaps; W->C 7, C->W 5; MRR 0.4686 -> 0.4729 (+0.0043 [-0.0106,+0.0191]); rank-1 92 -> 94;
 sign p 0.387. Sim-scorable n=210: +0.0048 [-0.0119,+0.0214].
 PRE-REGISTERED: net 2 < 3, C->W 5 > 2, p > 0.05, CI lower < 0 ==> FAIL (all four conditions fail).
 4 of the 7 gains are synthetic alkylamine amides; without that family: W->C 3, C->W 5.
 Changes (old->new truth rank, dMRR contrib): C->W 1->2 -0.00213 each: m_1a3e85, m_b73211, m_bd7e4d, m_c45835,
 m_f4368f; W->C 2->1 +0.00213 each: m_1ecf5d, m_23319d, m_36934e, m_8abd63, m_b6a181, m_ced62a, m_ee7d71;
 truth neither candidate (0): m_02ea46, m_06fa8c, m_41c6dc, m_ad9033, m_b90ca8, m_cd8bb8, m_daa4c4, m_dad451, m_dc3112.
 Rule record across holdouts: v1 (selection), v2 FAIL +2/-0, v4 FAIL +7/-5. Closed. Leaderboard slot NOT used.

## 2026-12-05 (evening) — AI2 frozen + replay reconciliation; isomer-pair and edit-shortlist experiments
### AI2 (frozen: analog_insert.py sha256 a0b846cd..., commit bf306b1)
Analog channel's top-1 (analog_audit.csv top_smiles) inserted at rank 2 iff its InChIKey14 is not in the list; last
step after formula_consensus; no direct gate / pred floor / share cap. Slot 2 and "new only" chosen after inspecting
v4 and v2 (both are now development panels); no fresh holdout exists -> limitation recorded.
Kernel dhruvjyoti/casmi26-ai2-analog-insert v1 = ABL1 (59317895) notebook cells 1-35 unchanged + one AI2 cell
(fails closed in the rerun); internet off, same datasets/image/T4. Notebook cell == offline replay byte-for-byte (v4).
Commit v1 COMPLETE 19:10 UTC (in-notebook asserts: unique IDs, ID set unchanged, 1..25 per list).
Replay reconciliation (reconcile_ai2.py, per-molecule CSVs /home/user/data/ai2_reconcile_{v2,v4}.csv):
"new" is judged by InChIKey14 (tautomer-sensitive) but the metric key is tautomer-insensitive, so an analog top-1 that
is a tautomer of a list member is inserted and acts as a PROMOTION of that member to rank 2. The earlier report called
these "moved up". Sums over all molecules:
  v2 (n=293): entered 6 (+0.01024), truth promoted from within list 5 (ranks 12/20/15/2/13 -> 2; +0.00588), moved down
  10 (-0.00154) => +0.01458 (= reported +0.0146). v4 (n=235): entered 8 (+0.01702), promoted 2 (+0.00188), moved down
  24 (-0.00610) => +0.01280. Notebook behaviour = frozen rule; reporting error only.
Trace of the 11 analog-only v4 misses (ai2_trace11.csv): existing pipeline uses analog only via the VT agreement cell;
9 of 11 blocked there by direct >= 0.80, 1 by VT outside stratum, 1 by no VT key overlap. AI2 recovers the 5 at analog
rank 1 (all GNPS alkylamine amides) at rank 2 = final rank; the 6 at analog ranks 2/2/2/4/14/31 are not eligible.
Family source: v4 entries 7/8 alkylamine; v4 without alkylamines -0.0020 (200 mols); v2 gain from alkylamine +
MULTIPLEX synthetic libraries; outside synthetic families ~0. GLI AN2 replay (direct<0.80 gate, pred>=-0.5, top 50 %,
moves too): v4 6 lists, +0.0028; v2 2 lists, 0.0000. The genuine difference = AI2 acts on direct>=0.80 molecules.

### Isomer pairs (isomer_coverage.py, iso_pairs.py)
Coverage A (Enveda-180, competition key): 4,824,788 same-formula pairs sharing an (adduct, CE) condition over 172,962
structures; replicate-backed (>=2 spectra per side under the shared condition) only 210 pairs / 282 structures / 135
generic scaffold families -> "reproducibly distinguishing peaks" has almost no training support.
Coverage B (base rank-1/rank-2 same-formula disputes with references for both finalists under the query's
adduct+CE): v4 174 disputes -> Enveda-180 0 / all-train 0 both (13 one side); v2 240 -> 0 / 0 (5 one side).
Exact-reference version: max gain 0 (panel truths and hidden truths are novel) -> CLOSED.
Transferable model: 724 Enveda-180 pairs (one anchor per scaffold family; rival = nearest same-formula, median
Tanimoto 0.34, i.e. easier than real disputes), [M+H]+ single CE, GLACIER predictions (2,896 examples, 41 min CPU).
5-fold family-held-out accuracy: whole-spectrum GL similarity 0.903, distinctive rule (GL) 0.866, pairwise logistic
0.905 (dominated by d_sim). On real disputes (threshold 0.5): v4 W->C 12 / C->W 18 (-0.0128); v2 8/0 (+0.0137, 7 of
9 swaps' gains synthetic; outside synthetic 2/0); v1 (previously used for rule selection) 15/13 (+0.0024).
Pooled 35/31 -> no transferable signal beyond whole-spectrum similarity (already used by ICE/GL fusion). CLOSED.

### Edit shortlist (edit_shortlist.py; training edit frequency from 1,500 scaffold families, 533 supported descriptors)
v4, seeds = base top-5, ~3.8k edits/molecule. Truth kept in shortlist @10/@50/@100 (baseline = parent rank + Tanimoto;
freq = edit log-odds + log #parents - log parent rank):
  natural base misses n=77 (truth generated 22): base 1/3/5, freq 6/12/15; outside alkylamines n=57 (gen 4): base 1/1/1,
  freq 0/1/1; NP-classified n=8 (gen 5): base 1/1/1, freq 2/3/5.
  masked (truth deleted before seeding; simulated omission) n=235 (gen 92): base 12/28/35, freq 13/34/43; outside
  alkylamines n=200 (gen 60): base 12/24/27, freq 4/14/19 (worse); NP-classified n=44 (gen 25): base 3/6/6, freq 4/10/13.
  Training overlap: none (v4 truths not in train). Gain is alkylamine-driven; not material outside -> no simulator time.

### AI2 submission record (2026-12-05)
- Kernel dhruvjyoti/casmi26-ai2-analog-insert **v1** (commit COMPLETE 19:10 UTC), rule analog_insert.py commit **bf306b1**
  (sha256 a0b846cd4e5cbbab…), base = 59317895 config. Kaggle submission ID **59412103** (23:17 UTC), tag
  `[k=casmi26-ai2-analog-insert v=1]`.
- Behaviour that ran = frozen rule (InChIKey14 novelty check, rank-2 insert, no gates); notebook cell equals the offline
  replay on v4. The tautomer "promotions" are a property of this rule under the metric key, not a notebook deviation.
- Verification limitation: `kernels output` returned HTTP 429 on every attempt 18:20–23:00 UTC (other endpoints fine),
  so submission.csv was NOT inspected as a file. Relied on the in-notebook asserts (unique IDs, unchanged ID set,
  1..25 SMILES per list), which raise in a commit run; cell 32 writes analog_audit.csv unconditionally, so the silent
  "skipped" path is not expected. IS_RERUN is not defined in the notebook, so an AI2 failure in the scoring rerun
  raises (submission error) instead of falling back to the base — any such error would be terminal, not silent.
- No fresh validation panel: v4 was used for diagnosis (design-time), v2 previously used. Limitation recorded.

### Direct-match ambiguity experiment (2026-12-06; development work, v1/v2/v4 all previously inspected)
Code: ambig.py (library + all direct hits, CPU, 73 s build + 15 s/panel), amb_eval.py. Data: /home/user/data/amb.
- Runner-up scores were never saved (only the scalar `direct`), so all direct hits were regenerated with the notebook's
  exact matching (same adduct, prec tol, mass check, modcos, >= 4 matched peaks) on train minus each panel's exclusions.
  Recomputed direct == saved direct on 151/151 (v2) and 159/159 (v4) analog-dumped molecules.
- v1 has no analog dump (pre-V66AG run): v1 gives the cutoffs only. Strong (direct >= 0.80) with known gap n=71:
  small <= 0.3807 < middle <= 0.6433 < large.
- Central result: among strong matches the library winner is right 1/94 (v1), 0/99 (v2), 0/46 (v4), and the truth key is
  among the hits 0 times on v2/v4. Panels exclude truths from the library by construction, so a "strong" match is
  always a near neighbour. The gap cannot predict library errors here (no variance) - the panels cannot measure
  library correctness at all; only the hidden test can.
- Disagreements (library winner != analog winner), lib right / analog right / neither, by gap group:
  v2 small 22: 0/5/17, middle 18: 0/5/13, large 18: 0/5/13, unknown 17: 0/6/11.
  v4 small 13: 0/3/10, middle 12: 0/5/7, large 5: 0/1/4, unknown 10: 0/4/6.
  Outside alkylamine+MULTIPLEX: v2 4 disagreements, analog right 1; v4 11, analog right 1. Gap does not predict analog
  correctness either. 93 % (v2) / 76 % (v4) of strong matches are synthetic-family molecules.
- Targeted replay AI2-T (AI2 action only on strong & small gap): v2 10 lists changed, 0 entries, 2 moved down,
  dMRR -0.0003; v4 8 lists, 1 entry (rank 2), 2 moved down, +0.0020. Unconditional AI2: v2 +0.0146, v4 +0.0128.
  AI2's gain sits outside the small-gap group. AI2-T is CLOSED.
- v2 row reconciliation (ai2_reconcile_v2.csv; rank recomputation matches 293/293, baseline = v2_base_abl1.csv, MRR
  0.10381 -> 0.11839): 6 entries (+0.01024), 4 truths promoted from within the list because the inserted structure had a
  new InChIKey14 but an existing metric key (+0.00588), 10 moved down (-0.00154), 2 changed lists with unchanged truth
  rank. 7 inserts were key-duplicates in total (4 truth, 1 truth already at rank 2, 2 non-truth). Explanation supported:
  different structure key (InChIKey14 vs tautomer-insensitive metric key) -> promotions; not a baseline mismatch. The
  earlier note's "5 promotions" was a miscount; the correct count is 4 (same dMRR).

### Official metric check + duplicate audit + AI2 split (2026-12-06; development work on v1/v2/v4)
- Pulled the official metric (kaggle kernels pull metric/casmi-mean-reciprocal-rank; evaluation page). Two differences
  from our local evaluator: rank = RAW position in the submitted list (duplicates occupy slots; no dedup), and the key
  strips stereo BEFORE tautomer canonicalization (RDKit pinned 2026.03.3 = our local version). The solution field may
  hold several comma-separated accepted SMILES. dupaudit.py reimplements it (incl. the heavy-atom gate);
  cache /home/user/data/official_keys.pkl.
- Base (0.521 config) under the official metric equals the local numbers: v1 0.4182, v2 0.1038, v4 0.4686.
- Duplicate audit of the base: 0 molecules with a repeated official key on v1 (420), v2 (293), v4 (235); 0 redundant
  slots; 0 failed key conversions. Dedup replay and dedup+tail-fill replay: no list changes, dMRR 0 (closed).
  Visible-test 0.521 lists unavailable (kernel output 429; submission download 403) -> not audited.
- Frozen AI2 itself CREATES duplicates: it fires on InChIKey14 novelty, so a tautomer/stereo variant of a list member is
  inserted while the member stays further down (v2 7 lists, v4 6). Under the official metric that copy occupies a slot:
  AI2 v4 official +0.0124 (local estimate was +0.0128), v2 +0.0146 (unchanged). The submitted 59412103 has this.
- AI2 split (same base, rank 1 fixed), official dMRR, all / outside alkylamine+MULTIPLEX:
  v2 A insert-iff-key-absent: 75 lists, 6 entries (all rank 2), 10 down, +0.0087 / -0.0001 (4 lists)
     B promote existing key to rank 2 (when AI2 fires): 6 lists, 4 truths up, 0 down, +0.0059 / 0 (0 lists)
     A+B: +0.0146 / -0.0001
  v4 A: 112 lists, 8 entries (rank 2), 24 down, +0.0109 [-0.0005,+0.0238] / -0.0039 (95 lists, 1 entry, 22 down)
     B: 4 lists, 1 truth up, 0 down, +0.0019 / +0.0019 (2 lists)
     A+B: +0.0128 / -0.0020  (A+B >= frozen AI2 on both panels: it never wastes a slot on a duplicate)
- Diagnostic B' (promote the analog top-1 key whenever it already sits at rank >= 3, regardless of AI2 firing):
  v2 41 lists, truth 10/41 (all synthetic), +0.0109; outside synthetic 0/4, -0.0003.
  v4 29 lists, truth 4/29, +0.0026 [-0.0028,+0.0088]; outside synthetic 2/19, +0.0010.
  Analog agreement identifies the right in-list candidate mostly in synthetic families; outside them ~1 in 10.

## AI2 public score (2026-12-06 06:1x UTC)
- 59412103 (casmi26-ai2-analog-insert v1, frozen analog_insert.py bf306b1 on the 59317895 config): **public 0.515**,
  vs 0.521 base = **-0.006**. Scoring took ~7 h (PENDING 23:17 -> COMPLETE by 06:12 UTC), no error.
- Offline panels predicted +0.0146 (v2) / +0.0124 (v4, official metric) but ~0 / -0.0020 outside the synthetic
  alkylamine/MULTIPLEX families. The public test evidently behaves like the non-synthetic slice (or worse): the insertion
  displaces answers at rank 2+ more than it adds new hits. Consistent with ABL3 (AN2 off) 0.520 ~ 0.521 and the
  A/B split (insertion transfers poorly; promotion B affects too few lists to matter).
- Decision: AI2 rejected. Working base stays **59317895 (0.521)**. Do not retry insertion variants (A, A+B, AI2-T)
  on the LB; B alone (+0.0019/+0.0059 offline, 0 displaced) is too small to resolve on a public split.
- Team best unchanged at 0.521; not in the top 300 rows of the public LB (leader 0.575; 300th row still > 0.521).

## Paired library-retrieval benchmark (bench.py; CPU; 2026-12-06)
Queries: LOTUS/NPAtlas natural products with a timsTOF / Q-TOF-class acquisition (>= 2 CEs, cut to <= 3 CEs low/mid/high
like the test) and >= 1 reference of the same key+adduct in ANOTHER library. Copies excluded in both runs (identical
peak hash or m/z set: 5,771 spectra on 1,434 molecules; near-copies score >= 0.995 & >= 90% peaks matched: 2,160 hits on
1,019 queries, 2,137 of them truth-key). Present run = library minus query's own source acquisition minus copies;
absent run = also minus every truth-key spectrum (competition key). Dev/eval split by generic Murcko family.
- Eligible 2,866 molecules, 899 families (dev 1,536 / 458, eval 1,330 / 441); queries LC-ESI-QTOF 2,092, QTOF 617,
  timsTOF 121 (enveda-np-examples only), other 36; independent reference spectra 83,213 (73,576 unique peak lists),
  20,652 independent acquisitions; 2,499 molecules with refs in >= 2 other libraries.
- Top guess differs between runs: dev 979/1,536, eval 874/1,330. Present leader correct: eval 874/991.
- CE agreement vs best score (eval, held out; AUC correct vs wrong leader, family bootstrap):
  present: s1 0.643, gap 0.818, support 0.666, agree 0.648; AUC(support)-AUC(s1) +0.023 [-0.034,+0.087],
  AUC(agree)-AUC(s1) +0.006 [-0.066,+0.076] (dev had +0.073/+0.056: did NOT survive).
  vs wrong leaders of both runs: s1 0.758, agree 0.635 -> agreement -0.122 [-0.181,-0.083]: convincing wrong siblings
  agree across CEs about as often as correct hits (absent eval: 220/460 protected).
- Rules at equal dev protection (72.4% of correct leaders), eval, swap ranks 1-2 when flagged:
  agree: present protect 648/874, flag 65/117 wrong, challenger (runner-up = truth) wins 28, dRR/query -0.0350;
  s1<0.882: flag 61/117, wins 19, -0.0237; gap<0.182: flag 83/117, wins 50, -0.0485. Absent run: library challenger
  can never win (0 by construction); flags 240/460 (agree), 338/460 (s1), 184/460 (gap).
- Absent gain on real 0.521 lists (v1/v2/v4, inspected): agree +0.0062/query, s1 +0.0044, gap +0.0011 (mean) ->
  break-even present share 0.150 (agree), 0.156 (s1), 0.022 (gap).
- Present-share calibration: visible test leader rate 61/400 = 0.15 (strong 10/400) vs benchmark absent 0.38
  (timsTOF-only: present 0.99, absent 0.52) -> visible test looks even less matchable than reference-absent; implied
  present share ~0 (estimate is confounded by novelty, but no sign of many present molecules).
- Decision: the CE-agreement signal does not survive on held-out molecules, so NO full 0.521 replay. A flag rule is only
  worth anything if the hidden test is ~all reference-absent, and then the gain is <= +0.006/query on inspected panels.
- Swap reconciliation from per-query rows (leaders_{present,absent}.parquet). A swap executes only when the flagged leader
  has a runner-up; displaced = flagged correct leader with a runner-up (-0.5 each); promoted = runner-up is the truth
  (+0.5 each). 0.5*(promoted - displaced)/n reproduces every reported dRR exactly. Eval (n 1,330), present:
  agree flags 291, with runner 169, swaps 169, displaced 121, promoted 28 -> -0.0350;
  s1<0.882 flags 321, with runner 122, swaps 122, displaced 82, promoted 19 -> -0.0237;
  gap<0.182 flags 262, with runner 262 (gap is s1 when no runner, never < 0.182), displaced 179, promoted 50 -> -0.0485.
  Absent: agree 240 flags / 128 swaps, s1 338 / 140, gap 184 / 184; 0 displaced, 0 promoted. Earlier "flagged correct
  226" counted flags, not executed swaps (121). Break-even shares unchanged (0.150 / 0.156 / 0.022). Agreement rule closed.

## 2026-12-06 (evening) — 0.526 reproduction (Track 1) and new-scorer rank-1 diagnostic (Track 2)
### Track 1: fork of the public 0.526 code
- Attached "casmi26-0-522-explained-ice-gl-rank-1-lock" v20 == jnliang/casmi-e160-0524-strat-keep1-6p-h1n1
  (Kaggle current_version_number 2 at 18:40 UTC; a newer run of theirs was QUEUED): all 39 code cells byte-identical.
- Our fork dhruvjyoti/casmi26-fork-0526-h1n1 v1 (pushed 18:5x UTC), notebook sha256 373dbb42de22dc18…, metadata = theirs
  (23 datasets, kernel source popwenman/casmi26-scorer-train-v80, same docker sha, T4, internet off, private).
- Dataset versions at push (Kaggle cannot pin): scorer-v10-fwdfrag v2 (2026-12-02), v11-isomercross v1 (12-03),
  v9-fwdfrag v1 (12-01), v7-crossphys v1 (12-01), v7-xinst v2 (11-30), glacier v1, iceberg v1, vt0 v1, vtlp v2,
  vtpid v1, extlib-gnps-full v1, pubchem-popularity-prior v13, attributed-v4g-reproduction-assets v9, rdkit wheel v1.
  v20's own pinned datasetVersion ids are in the uploaded notebook metadata.
- Code checks (cell 35 decoded as text, not executed): V10 = final + best_validation (2 ckpts, mean); V11 = 0.6 best_val +
  0.4 final; V9 / CrossPhys(V7-G-XInst final) single; fusion KEEP1 (ranks 2-25 only, assert rank 1 unchanged);
  pos weights ICE .25 GL .25 V10 .22 V9 .10 CP .10 V11 .08, neg V10 .48 V9 .22 CP .16 V11 .14; commit run limited to 12
  molecules (not rerun); rerun fails closed.
- NIST trace of the four new scorers: no training kernel public, dataset descriptions empty. Evidence: kit docstrings
  ("trained ... inside train.parquet"), checkpoint metadata (val sets TimNP-CV-500, enp206 = enveda-np-examples,
  val1000, mw300; neg_source strict_same_formula_first_train_ids_only; final ckpts 'full_refit'). train.parquet
  ingest_lib has no NIST library. Conclusion: no evidence of NIST; not independently verifiable (author metadata only).
- All 12 checkpoints load with torch weights_only=True; kits = torch/numpy/rdkit only (no I/O, exec or network).

### Track 2: new scorers at the protected rank-1 decision (newscore.py / newscore_eval.py)
CPU port of cell 35 sections 3A-3D on the actual 0.521 base (ABL1) top 25 of v1/v2/v4 (948 molecules, 23.4k candidates;
labels joined afterwards). Leader = base rank 1; rivals = same-formula members of the top 25 (the only candidates the
fusion can exchange); challenger = rival with max sum lam*z (notebook weights; ICE/GL not scored).
gain = scorers prefer the correct challenger over a wrong leader; loss = prefer a wrong challenger over a correct leader.
| polarity class | panel | n | with rivals | gain | loss | neither correct, swap |
|---|---|---|---|---|---|---|
| positive-only | v1 / v2 / v4 | 271 / 273 / 155 | 249 / 260 / 148 | 19 / 9 / 13 | 22 / 3 / 25 | 137 / 175 / 69 |
| positive-only | pooled | 699 | 657 | **41** | **50** | 381 |
| negative-containing | v1 / v2 / v4 | 145 / 19 / 80 | 130 / 19 / 72 | 10 / 3 / 2 | 22 / 5 / 12 | 59 / 10 / 33 |
| negative-containing | pooled | 244 | 221 | **15** | **39** | 102 |
Outside alkylamine/MULTIPLEX: positive-only 25 / 50, negative-containing 15 / 39 (v2's positive net comes from synthetic
libraries: outside them 2 / 3). Single scorers pooled (pos; neg): V10 44/46; 12/38 — V9 42/58; 20/38 — CP 38/78; 9/46 —
V11 24/75; 13/51. With the base-rank z included (rerank_multi as if unlocked, ICE/GL absent) rank 1 never moves (0/0).
Net at rank 1 if unlocked: 56 gains vs 89 losses (outside synthetic 40 vs 89). The KEEP1 lock is necessary; the new
scorers' value (if any) is confined to ranks 2-25. Caveat: panel spectra are not all timsTOF; v1/v2/v4 are dev panels.

### Edit shortlist on real omissions — final (es_rank.py; fast key verified == exact key on 20 misses)
Verification: label invariance 20/20 identical ordered tables; fast vs exact competition key 20/20 identical unique
counts, parent support and ordered top 10/50/100 for all three rankings (after fixing a key-string tie-break that
differed between modes; tie-break now = smallest member ik14).
Natural misses (truth absent from 0.521 top 25), @50 parent rank / parent support / edit frequency:
- v1: of 171, generated 49, kept 14 / 18 / 26; v2: of 224, generated 89, kept 32 / 41 / 36; v4: of 77, generated 22,
  kept 3 / 10 / 10. Pooled (472 distinct truths): generated 160, kept 49 / 69 / 72 (@10 18/35/38, @100 75/86/98).
- Outside alkylamine + MULTIPLEX: v1 119 -> generated 4, kept 2/3/1; v2 17 -> 1, 0/0/1; v4 57 -> 4, 1/1/0.
  Pooled 193 -> generated 9 (4.7 %), kept 3 / 4 / 2 @50 (@100 3/4/3).
- vs parent rank @50: support +24 / -4 (non-syn +1 / -0); frequency +48 / -25 (non-syn +1 / -2).
- Second parent: truth >= 2 parents 36/160 reachable (0.225) vs 0.014 of candidates (non-syn 4/9).
Masked (simulation, separate): pooled 476 -> generated 233, kept 79 / 130 / 98 @50; non-syn 412 -> 176, 68 / 103 / 66.
Optimistic ceiling (surviving natural misses inserted at rank 2, best = frequency @50): v1 +0.031, v2 +0.061, v4 +0.021
overall, but non-syn +0.0012 / +0.0017 / 0.0000; cost 50 candidates x every eligible query (21,000 / 14,650 / 11,750).
Decision: all retained recall is alkylamine/MULTIPLEX synthetic chemistry (not the hidden NP test); outside it one-edit
neighbours of the top 5 reach 9 of 193 answers. Shortlist does not earn simulator/GPU time. Stopped before GPU stage.
The binding constraint for natural products is generation reach (one edit from the top 5), not shortlist ranking.

### 0.526 fork submission (2026-12-07)
Commit v1 COMPLETE (queued ~5 h). Audit e160_0524_strat_k1_6p_h1n1_audit.json: status applied, errors 0, n_v10_seeds 2,
n_v11_seeds 2, step6_keep1 True, n_5p_r1_moved 0, V10/V9/CP/V11 scored 12 (smoke limit), ICE/GL 11, gl_policy H1N1,
pos lams .25/.25/.22/.10/.10/.08, neg .48/.22/.16/.14, AN2 eligible 52 chosen 26 (not live in commit).
Submitted unchanged: Kaggle submission **59469723** (02:15 UTC), tag `[k=casmi26-fork-0526-h1n1 v=1]`. Comparison: 59317895 (0.521).

## Universe audit of the 193 outside-family misses (universe_audit.py, 2026-12-07)
Misses = truth not in base top 25, outside alkylamine/MULTIPLEX, pooled v1/v2/v4.
- 103/193 are label artefacts (salt/hydrate/[2H]/charged label; precursor m/z computed from the salt form). Unwinnable. Plus
  3 more in bucket A not caught by the '.' rule: 2 Selleckchem covalent `[O][Na]` salts, 1 Cr siderophore complex.
- 100/193 parent structures appear in competition train (panel-construction leak; panels overstate difficulty there).
- 90 clean misses: A absent from all indexes 29 (26 after the 3 extra artefacts; 11 of them are one BAFG sulfonated
  polyacrylonitrile oligomer series), B mass/adduct 3, C reached a scorer 15, D in pool not exported 1,
  E in PubChem tier / NP table but not in the 710k Engine-2 pool 42.
- E: 25 Eawag, 11 Qingdao; PubChem formula bucket median 355 (IQR 158-3728); literature-count rank median 25
  (<=10: 18, <=50: 28); formula already in base top1/5/25 = 24/29/35.
- Measured parents (one analog edit, independent library): A 3, E 9, C 2.
- "Absent" = absent from our PubChem tier subset, not necessarily from full PubChem.
Decision: retrieval-source expansion (PubChem bucket beyond the pool, literature-ranked) > generation. Ceiling is
E/948 = 0.044 recall, realistic MRR gain far lower since only ~18 are top-10 by literature within buckets of ~355.

## Formula-bucket retrieval pilot (fb_pilot / fb_pick / fb_score / fb_eval, 2026-12-07)
Pass 1 (label-free gen, frozen cands.parquet sha 0f8e65b1, 328,760 rows, 927 mol, 4182 buckets, cap 200 by
PubMed > patent > depositors). Reach over the 42 E cases: in tier 41, formula in base top-5 29 (ext arm +6), truth in
literature top 200 19, absent from base 42, in train 0 -> K = 15 (Qingdao 8 all v1, Eawag 6, other 1), K_ext = 4.
Ceiling K/1896 = 0.0079 (0.0100 with ext). No E case is NP-only. Losses: 13 at top-5 formula gate, 22 at the cap.
Ext arm: median 1 extra formula per query (mean 2.75, 35 % none), doubles outsider rows -> +4 reachable for +100 % compute.
Pass 2 (63 matched hits + 42 E, real; 63 hits + 15 K, shuffled spectra from same-formula / nearest-mass donors).
Discrimination, truth rank inside its formula group (~200 cands):
  truth outsider (K=15): lit med 15 MRR .16 | V10 med 5 MRR .39 | V9V10 med 5 MRR .36 | shuffled V10 med 82 MRR .08
  truth finalist (hits): lit med 9 MRR .31 | V10 med 1 MRR .74 | V9V10 med 1 MRR .75 | shuffled V10 med 57 MRR .16
  -> spectra beat popularity and the shuffled control decisively; stop rule on discrimination NOT triggered.
Action (protected rank 1, eligible outsider inserted at rank 2), base ref, real:
  V10 margin 0: E +1.50 (3 correct of 36 inserted, all Eawag v2/v4; Qingdao/v1 0), hits -0.99 (35/63 lists changed)
  V10 margin 1.5 SD: E +1.50, hits -0.72; V9V10 best +1.00 / -0.77; lit +0.50 / -0.89. Fork ref ~identical.
  Shuffled V10: E 0, hits -1.39 (real spectra limit damage but do not create net gain).
Full-panel scaling (extrapolation, NOT a replay): 476 hits in base top 25 (226 at rank >= 2), pilot cost -0.0114 RR
per hit -> ~ -5.4 RR vs +1.5 RR gain -> ~ -0.004 MRR. Even all 15 K inserted correctly (+7.5) would not pay at the
pilot's hit-insertion rate (~44 %). Rank-2 insertion is structurally negative: precision 3/36 per inserted E list.
Decision: no full-panel replay, no merger. Scorer signal is real; the action/position is the problem. Only viable
variant: deep insertion (rank k >= 10, cost confined to truths at >= k) or insertion gated on base-list uncertainty.

### Follow-ups on cached scores (fb_diag.py, 2026-12-07); reference = 59469723 (0.526)
0.526 ordering is not available on the panels (its run covers only the hidden test); "0526emu" = fork_order emulation
(V10/V9/CP/V11 + base within formula, rank 1 locked, no ICE/GL). Broad rank-2 outsider insertion: CLOSED.
1. Frozen V10 rule, position 10 instead of 2 (0526emu): E +0.300 (m_183334, m_f2812d, m_daa4c4, all v4 Eawag, each
   NaN -> 10), controls -0.026 (6 lists, ranks 12-21 pushed by one). Base ref: +0.300 / -0.038. The upside is exactly
   the three rank-2 successes -> branch CLOSED, no position sweep.
2. Bucket evidence per finalist: correct finalists median bucket pct 1.00 (top of ~207 in 56 %) vs wrong 0.74 (1.9 %).
   Decision test on ranks 2-25: only 5 within-formula base-vs-V10 disagreements with one side correct (V10 right 4);
   AUC shortlist V10 diff .75 = pct diff .75, bucket margin .50 -> no evidence the bucket adds to the top-25 margin;
   n too small to say more (bucket scores exist for 105 pilot molecules only). Cross-formula pairs (pilot, 92 pairs /
   10 mol): raw V10 1.00, bucket pct .95, base .75 -> percentile is worse than raw V10. Full panel check with cached
   top-25 V10 (1451 truth-vs-wrong-other-formula pairs, ranks 2-25, 136 mol): base .936/.880/.766 vs V10 .870/.809/.996
   (v1/v2/v4); the pilot's 1.00 was v4/Eawag selection. Adjacent pairs (63): base .571, V10 .921 (untested hypothesis).
3. Qingdao 8 reachable misses (all v1, organophosphates): all 8 "V10 prefers a wrong isomer". Truth V10 rank within its
   formula 2, 4, 6, 14, 14, 42, 95, 135 (of 23-201); rank across all searched formulas equals within-formula except
   one (229) -> no cross-formula or merger loss. Literature rank 2, 6, 13, 15, 15, 28, 103, 142. More generation compute
   would not help; the binding failure is isomer resolution inside alkyl-phosphate buckets.

### Frozen cross-formula adjacent swap (fb_xswap.py, frozen in dedc56a before replay; development evidence)
Rule: from rank 2, adjacent pair with different known formulas and both raw V10 present, V10 strictly prefers the lower
-> swap, skip both. All 948 lists; official metric. 0526emu = EMULATED 0.526 order (no ICE/GL); v1 DEGRADED.
| ref | panel | lists changed | swaps | truth up / down | ΔMRR | gain ranks 2-5 / 6-25 |
| 0526emu | v1 (degraded) | 276/420 | 1246 | 5 / 1 | +0.00151 | 0.633 / 0.000 |
| 0526emu | v2 | 169/293 | 642 | 2 / 1 | +0.00066 | 0.217 / -0.024 |
| 0526emu | v4 | 146/235 | 583 | 12 / 0 | +0.00196 | 0.333 / 0.127 |
| 0526emu | all | 591/948 | 2471 | 19 / 2 | +0.00136 | 1.183 / 0.103 |
| base | all | 558/948 | 2347 | 20 / 2 | +0.00135 | 1.183 / 0.100 |
Eawag excluded (0526emu): 719 mol, 6 up / 1 down, +0.00073 (v1 +0.00072, v2 +0.00079, v4 +0.00062), 2-5: 0.517,
6-25: 0.008. Eawag supplies 0.762 of 1.286 RR (59 %; 13 of 19 moves). Largest molecule 13 %, top 3 39 %. Non-Eawag
movers are one molecule each from GNPS alkylamines, Enamine DISC, MSnLib, Qingdao, GNPS library, NEXUS (+) and
ms2deepscore training (-). Every move is one place; no move touches rank 1, so a molecule gains at most 0.167.
Decision: CLOSED. Majority of the gain is Eawag; the non-Eawag remainder is +0.0007 MRR from 6 single molecules (2 from
synthetic libraries), far below one public-LB rank-1 flip (~0.004), so no independent replay could resolve it at a
cost worth paying. Kept fact: direction is consistent (19 up / 2 down) -> raw V10 orders adjacent cross-formula
candidates at ranks 2-5 better than the base, but the reachable MRR from adjacent swaps is ~0.001.

## Leader error vs never listed (2026-12-07); fb_xswap CLOSED, no submission
### Inventory of independent natural-product evaluation molecules
- Paired-library benchmark (bench/queries.parquet): 2,866 molecules (timsTOF 121, all enveda-np-examples; other Q-TOF
  2,745). Competition-training overlap (inchikey14 or competition key): 2,866 / 2,866 (enveda-np-examples 121, riken
  1,036, mona 927, massbank 594, msdial 188) -> **0 independent molecules, timsTOF 0, other Q-TOF 0**. The query
  spectra are themselves competition-train library spectra. Copy/rule-use filtering is moot.
- Checkpoint overlap: every benchmark structure is in train.parquet, so V9/V10/V11/CP (trained inside train.parquet)
  have seen them; third-party scorers (ICE, GL, FPNet, MIST) have UNKNOWN training overlap.
- Other sources: build_panel_v4 already exhausted non-train public NPs (64,465 frame structures -> 879 after train /
  MassSpecGym / panel / key exclusions -> 235 kept; remaining were spectral duplicates of train or synthetic amides).
  v1/v2/v4 have all been used to choose rules. Reserved untouched portion: none exists. No GPU run launched.
### Development opportunity table (inspected panels; fb_opp.py, data/fb/opportunity.csv)
0.521 base lists = actual; 0.526 = EMULATED (no ICE/GL, rank 1 locked); v1 DEGRADED. idx = PubChem tier (105.9 M).
| subset (emu0526) | N | r1 | r2-5 (oracle) | r6-25 (oracle) | idx: n / mass-ok / formula top-5 / gross@2 filtered | absent |
| all | 948 | 250 | 163 (+0.106) | 63 (+0.059) | 80 / 77 / 65 / +0.034 | 392 |
| non-Eawag non-synthetic | 376 | 125 | 73 (+0.123) | 22 (+0.051) | 33 / 30 / 25 / +0.033 | 123 |
| NP (LOTUS/NPAtlas) | 147 | 89 | 44 (+0.173) | 7 (+0.041) | 6 / 4 / 4 / +0.014 | 1 |
| NP non-Eawag | 42 | - | 19 | - | 2 filtered | - |
Base0521 rows: all r2-5 146 (+0.093), r6-25 80 (+0.076), idx identical. Difference (r2-5 oracle - idx filtered
gross@2), molecule bootstrap: all +0.072 [+0.053,+0.090]; non-Eawag non-syn +0.089 [+0.060,+0.120]; NP +0.159
[+0.113,+0.208]; NP non-Eawag (n=42) +0.256 [+0.148,+0.364]. NP subset is 105/147 Eawag.
Reading: leader choice among ranks 2-5 is the larger opportunity on every slice; index-present omissions are ~1/3 of it
overall and ~1/10 on NPs. Both are oracle/gross ceilings; previous rank-1 selectors (V10 unlocked, coverage swap, CE
agreement) all failed to realise the 2-5 ceiling. Not measured on independent NPs: none exist locally.

### Correction (2026-12-08): Eawag grouping was case-sensitive
'Eawag' in src missed 10 'MassBank:EAWAG' records (all NP; v1 9, v2 1). Fixed in fb_opp/fb_xswap/fb_diag/fb_eval/fb_pilot.
Corrected: non-Eawag non-synthetic N 366 (r2-5 71, +0.123; idx filtered 25), diff +0.089 [+0.057,+0.120];
NP non-Eawag N 32 (r2-5 17; idx filtered 2), diff +0.304 [+0.169,+0.435]; NP Eawag 115. xswap: emu0526 unaffected;
base-ref Eawag-excluded sum 0.548 -> 0.524 (m_d16b76 is Eawag). fb pilot reach / Qingdao unaffected.

## Where the correct first guess was lost (leader_audit.py, leader_struct.py; 2026-12-08; development evidence)
Chain: prefusion25 -> 0.465 frozen snapshots -> V66AG late-stage snapshots -> V66AG final -> base0521 (actual) ->
emu0526 (EMULATED; rank 1 locked, so it never changes the leader). A transition is attributed to the stage that runs
between two snapshots (pre_X -> next = stage X). v1 DEGRADED (p5tail errored, parent kept; analog/agree absent).
A. 44 NP truths at final ranks 2-5: **34 never led at any saved stage** (Eawag 18, other 16); 10 led and were replaced:
   apex_extlib 5 (4 Eawag microcystin variants m_b928d5/m_b38ed2/m_dbbd48/m_0935ad replaced by other microcystins;
   1 GNPS phthalate m_596495), uniq 2, frozen fusion 2, post-V2 pre-mass_lead 1. 9 of the 10 are Eawag.
B. Every leader change, all 948 molecules (lost / gained / neither; restore = promote pre-stage leader in final list):
   frozen fusion 362: 23/94/245, restore -38.67 | apex_extlib 144: 9/0/135, +4.60 (9 up, 3 down) | mass_lead 74: 0/7,
   -2.87 | formula_consensus 59: 6/7, -0.50 | npx 20: 7/0, +4.99 (all non-NP truths, as on v4 before) | vt 30: 1/0,
   +0.50 | uniq 15: 3/3, -0.67 | post-V2 15: 3/3, 0 | e006 11: 0/2 | e180x 8: 0/1 | n1c 4: 0/3 | others <= 5 changes.
   NP Eawag: apex_extlib 4/0 (+1.98), uniq 3/1; NP non-Eawag: apex_extlib 1/0, frozen fusion 0/3; nothing else loses.
   apex_extlib's 0 gains are BY CONSTRUCTION on these panels (the run drops extlib references of panel structures), so
   its benefit on the hidden test (answers present in extlib) cannot be measured here; its NP damage is one family.
C. The 34 never-led pairs (truth vs final leader): same formula 33/34; positional/substituent isomer (same generic
   Murcko scaffold) 15, skeletal isomer 18, different formula 1. Tanimoto median 0.66 / 0.42. V10 prefers the truth in
   19/34 (positional 9/15, skeletal 9/18): chance level, many differences < 0.01. 18 of 34 are Eawag cyanopeptides.
Decision: no rollback rule. The dominant failure is "never led": same-formula isomers the stack never ranked first,
which no stage reversal can rescue. apex_extlib is the only stage with a one-sided record, but it is unmeasurable on
panels and its NP losses are one microcystin family. Next: held-out same-formula isomer pairs (positional vs skeletal)
built without the truth's rank, testing measured evidence (V10, fragment coverage, CE agreement) per difference type.
### Fresh-standard metadata check
- LEAFBot: already in both local GNPS snapshots (gnpscc0 756 spectra, open 498; 285 InChIKey14). Training overlap 281,
  MassSpecGym 234, inspected panels 73 (overlapping) -> **0 survivors**. Acquisition Orbitrap (1,243 of 1,254 spectra;
  11 Q-TOF) - not timsTOF/Q-TOF compatible anyway.
- WEIZMASS: not in local snapshots. Literature: 3,540 standards / 3,308 unique structures, acquired as 177 pools of 20
  standards. Access, terms, label files and acquisition mode NOT verified: nature.com and PMC are blocked by this
  environment's network policy. Pooled acquisition means compound-spectrum assignment is inferred, a label-quality risk.

## Frozen top-five replay: V10 vs fragment coverage vs CE agreement (tf_score.py frozen in 91e2275; tf_eval.py)
Same leader + same challengers (emulated 0.526 top 5; duplicate-key challengers skipped). Preferred challenger = best
pooled score (tie: better rank); promote iff strictly better than the leader (CE agree: beats the leader on every one of
>= 2 spectra, per-spectrum V10); missing leader score keeps the leader; promotion = challenger to rank 1, ranks above it
shift down one. Rank-2 control = always pick rank 2 (selection only). Development evidence; slot saved.
| set | method | truth selected / recoverable | truth promoted | correct leaders displaced | promotions | ΔMRR |
| NP 147 | rank-2 control | 29/44 | - | - | 0 | 0 |
| NP 147 | V10 | 23/44 | 15 | 18/89 | 63 | -0.0158 |
| NP 147 | CE agree | 22/44 | 4 | 3/89 | 17 | +0.0006 |
| NP 147 | coverage | 15/44 | 7 | 24/89 | 42 | -0.0584 |
| NP non-Eawag 32 | rank-2 / V10 / CE / cov | 7 / 6 / 6 / 6 of 17 | V10 4, CE 0, cov 2 | V10 1, CE 0, cov 4 of 9 | | V10 +0.043, CE -0.003, cov -0.031 |
| all 948 | rank-2 / V10 / CE / cov | 80 / 103 / 99 / 72 of 163 | V10 78, CE 27, cov 48 | V10 71, CE 19, cov 89 of 250 | V10 522, CE 134, cov 429 | V10 +0.0080, CE +0.0055, cov -0.0196 |
Structural class of executed promotions (leader vs selected challenger), all 948, ΣΔRR: V10 positional 217 (-6.27),
skeletal 198 (+7.97), different formula 107 (+5.85); CE 50 (-2.00) / 49 (+3.03) / 35 (+4.17); coverage 170 (-0.93) /
171 (-11.77) / 88 (-5.87). NP: V10 positional 36 (-3.73), skeletal 23 (+0.92), formula 4 (+0.50).
Shuffled spectra (same leader formula + adduct donors): only 68 molecules qualify (NP 13, all Eawag). On those 68:
truth selected real/shuf/rank-2 = V10 12/7/7, CE 10/6/7, cov 8/7/7; ΔMRR real vs shuf V10 +0.012/-0.067. Too small to
carry weight, but direction says V10's selection signal is spectrum-specific.
Decision: on natural products no method selects the right challenger more often than the existing rank 2 (V10 23,
CE 22, coverage 15 vs 29 of 44); the base order already holds the information these scorers add. Calibrating promotion
has no upside for NP. Across all 948 V10 does beat rank 2 (103 vs 80) and its gains sit in skeletal/different-formula
decisions while positional promotions lose - a post-hoc split, recorded as a hypothesis only. Nothing built; no slot.

## Submission status + holdout check (2026-12-08)
- Best scored: **59469723, public 0.526**, kernel dhruvjyoti/casmi26-fork-0526-h1n1 **v1** (unchanged fork of
  jnliang e160 0524 STRAT KEEP1 6P H1N1; notebook sha256 373dbb42de22dc18..., local copy kernels/fork_0526/).
  Next: 59317895 / 59311873 / 59313367 at 0.521.
- "emu0526" is an offline approximation of that notebook on our panels (its V10/V9/CP/V11 within-formula fusion on
  the 0.521 base, ICE/GL omitted). The real ordering with ICE/GL IS 59469723 (already submitted). Packaging the
  emulation would mean a variant notebook with ICE/GL removed - a strictly reduced version, not built, not submitted.
- Independent NP holdout: none exists. Paired benchmark 0/2,866 survive (all competition-train), LEAFBot 0/285,
  v4 build exhausted public non-train NPs, v1/v2/v4 all inspected, WEIZMASS unverifiable (hosts blocked; pooled
  acquisition). Size needed: per-molecule ΔRR SD of V10 promotion is 0.22 (all) / 0.26 (NP) -> ~480-670 molecules for
  a +-0.02 MRR 95% CI, ~1,900-2,700 for +-0.01. Reranking experiment STOPPED; the skeletal/formula-restricted V10
  rule was not evaluated (948 = development only). Base stays 59469723; slot unused.

## Restricted V10 rule replay (xr_rule.py frozen 1d85699 before labels; xr_eval.py) - DEVELOPMENT evidence, emulated 0.526
Rule: frozen V10 pick (best pooled V10 among ranks 2-5, distinct key, tie -> better rank) and frozen threshold
(pick > leader strictly); promote only if class(leader, pick) = skeletal or different formula (tf_eval.kind); no
re-pick; pick to rank 1, ranks above it shift down one. Paired molecule bootstrap 95% CI.
| set | rule | promotions | gained / lost / neither | ΔMRR [95% CI] |
| all 948 | V10 unrestricted | 522 | 78 / 71 / 373 | +0.0080 [-0.0053, +0.0226] |
| all 948 | restricted | 305 | 42 / 21 / 242 | +0.0146 [+0.0050, +0.0241] |
| v1 (degraded) | restricted | 129 | 21 / 11 / 97 | +0.0175 [+0.0018, +0.0331] |
| v2 | restricted | 101 | 6 / 2 / 93 | +0.0090 [-0.0020, +0.0212] (unrestricted +0.0254) |
| v4 | restricted | 75 | 15 / 8 / 52 | +0.0163 [-0.0035, +0.0369] (unrestricted -0.0053) |
| NP 147 | restricted | 27 | 8 / 5 / 14 | +0.0096 [-0.0153, +0.0368] (unrestricted -0.0158) |
| NP non-Eawag 32 | restricted | 9 | 2 / 0 / 7 | +0.0339 [-0.0130, +0.0990] |
| non-Eawag all 709 | restricted | 241 | 26 / 12 / 203 | +0.0137 [+0.0039, +0.0245] |
By class (all): skeletal 198, 29/17, +7.97; different formula 107, 13/4, +5.85 (positional, excluded: 217, 36/50, -6.27).
NP: skeletal 23, 7/5, +0.92; different formula 4, 1/0, +0.50.
Sources: spread (top molecule 3 % of positive ΔRR, top 5 16 %); MassBank 2611 Eawag +3.58, MSnLib-pos +3.27, MUI +2.62,
NEXUS +1.50, mbh Eawag +0.50; losses GNPS-LIBRARY -1.17 and singletons. Not one family.
Caveat: the class gate was chosen after seeing these 948 lists, so the CIs overstate certainty. Decision: GAINS on
development, not concentrated -> RETAINED FROZEN (xr_rule.py @1d85699) for an external check. Not submitted.

## External deposit: plant metabolite mzVault library (Zenodo 10.5281/zenodo.6916522; GNPS MSV000090829)
zenodo.org added to the environment allowlist (user-approved). File MD5 993ad3bf4fa6f24b4547b999893f57b2 verified;
CC BY 4.0. Parsed read-only (sqlite): 506 compounds, 1,897 spectra, all Thermo Q Exactive (Plus/HF) Orbitrap, HCD,
CE 20-80, +/- ESI. Not timsTOF / Q-TOF. Not present as a library in the local GNPS snapshots.
Filters (distinct competition keys): 506 -> 433 with a structure (73 name-only, 64 with PubChem IDs; unresolved,
PubChem not reachable) -> 419 keys -> not in competition train 24 (395 overlap = KNOWN checkpoint-training exposure
for V9/V10/V11/CP) -> not MassSpecGym 24 (335 overlap; known for MIST, unknown for other third-party scorers) ->
not inspected panels 24 -> not local reference libraries 22 -> after counterion/charge normalisation **2**:
4'-prenyloxyresveratrol (deposit SMILES is a C-prenyl stilbene) and "l-canavanine" (deposit SMILES CC(=N)NOCC...,
methyl instead of amino: structure label error). Reserved before any model run:
data/ext_zen6916522/survivors_parent.csv. Far below the ~500 molecules needed; Orbitrap acquisition. No holdout.

## Leaderboard test of the frozen restricted V10 rule (user-approved, ONE submission; 2026-12-08)
Base: exact 59469723 notebook (dhruvjyoti/casmi26-fork-0526-h1n1 v1, sha256 373dbb42...; local backup
kernels/fork_0526_v1_orig.ipynb). Changes in **v2** (sha256 afbeff54...), nothing else:
1. cell 36 (e160, decoded): one line after the V10 store is built, `globals()['XR_V10_OUT'] = _v10_out` (read-only export
   of the 2-checkpoint pooled V10, molecule_id -> {candidate SMILES: score or None}).
2. new cell 39 (before the proof cell) = xr_nb/xr_cell.py: frozen rule xr_rule.py @1d85699 applied to the FINAL
   STRAT-restored submission.csv (leader = its rank 1, challengers = its ranks 2-5, competition key differs from the
   leader's; V10 joined by molecule_id + exact SMILES; finite only; tie -> better rank; promote iff leader finite,
   pick > leader strictly and class in {skeletal, different formula}; no re-pick; pick -> rank 1, entries above shift
   down). No store / no score / unparsable / any error -> list kept. Writes submission_pre_xr.csv, xr_decisions.csv,
   xr_audit.json. Commit run (no store) asserts; rerun failure keeps submission.csv.
Parity (xr_nb/parity.py, xr_nb/xr_parity.json): notebook function vs standalone frozen script on cached inputs:
948/948 decisions identical (sel, class, V10 promote, final promote, reordered list), 305 promotions; unscored lists
unchanged; selected score and class verified to belong to the candidate now at that rank. STRAT-restored fixture
(base 0.521 order = the pre-fusion order STRAT restores, same store joined by SMILES): 948/948 identical, 488 with a
different top 5 from the fused order, 287 promotions. Key function identical to the official key on every top-5
candidate. Fixtures present: skeletal promotion, different-formula promotion, positional rejection, pick below
leader, leader score missing, STRAT-restored promotion and kept. Synthetic: store missing, leader NaN, challengers
missing, ties, rank 6+ ignored, unparsable pick, same-key skip, rank-5 pick shift. Driver CSV path on v1: 129/129
changed lists = frozen promotions, 0 errors, 244 s for 420 lists.
Commit run (v2, completed ~10:12 UTC after ~5 h in the Kaggle queue): STRAT applied (weak 270, changed 0 in the commit
run); XR: 400 lists, 12 scored (smoke limit), 12 picks, 10 V10 promotions, **7 promoted** (skeletal 4, different
formula 3), 3 positional rejections, 0 errors, 1.2 s. submission.csv: 400 rows = sample IDs, 1-25 per list, no empty
or duplicate tokens, permutation of submission_pre_xr.csv per list, the 7 reorders exactly pick -> 1 with shifts,
proof sha256 d3e5254b... matches. Submitted kernel v2 once: **submission 59540801** (rule commit 1d85699).

## What drove the +0.0146 development gain (xr_decomp.py; frozen decisions, emulated 0.526, all 948)
Per-molecule ΔRR over 305 changed lists sums to +13.817 = +0.01457 x 948; 643 unchanged lists contribute 0. Mechanism
reproduces every measured ΔRR (0 duplicate-key exceptions): gain (pick correct) 42 lists +25.42; loss (leader correct)
21 lists -10.50; shift (truth at 2..k-1 pushed down one, neither leader nor pick correct) 10 lists -1.10; inert 232.
By challenger rank: r2 87 promotions +8.00 (58 % of net; 22 gain / 6 loss); r3 72 +2.17 (10/9); r4 76 +1.17
(5/4, 5 shifts -0.58); r5 70 +2.48 (5/2, 5 shifts -0.52).
By class: skeletal 198 +7.97 (29/17, shifts -1.02); different formula 107 +5.85 (13/4, shift -0.08).
Weakest cell: skeletal from rank 4, 50 promotions, net +0.17. Strongest: skeletal from rank 2, 54, +5.50.
Panels: v1 +7.33, v2 +2.65, v4 +3.83.
Reading: mostly a rank-2 leader swap (rank 2 vs rank 1 at 2:1+ wins); deeper picks add +5.8 net on 6 % precision
(15 gains in 218 promotions); shifts are a small cost. Gate chosen on these lists -> optimistic.

## RESULT: submission 59540801 = **0.493** public (notebook v2, rule 1d85699) vs 0.526 -> **Δ -0.033**. CLOSED.
Scored 2026-12-08 ~20:00 UTC (rerun ~9 h). Decision (pre-set rule): below 0.526 -> **59469723 / v1 remains the public
best and the working notebook**. No threshold / class / rank variant will be selected from this score.
The drop is outside the development CI (+0.0050, +0.0241) by ~0.04: the dev replay did not transfer.
Unverified lead (commit-run data only, 12 scored lists): all 12 have library_max = 1.0 in frozen_candidate_evidence
(an exact spectral-library match exists), and the rule still promoted 7 of them (4 picked from rank 4). The notebook
itself guards library-matched lists (_LIB_GUARD in e160); the frozen rule had no such gate and the emulated dev panels
are not library-matched in the same way, so the dev evidence likely measured a different population than the hidden
test. Also: the real final order already contains V10 (0.22-0.48 weight in the ranks 2-25 fusion) plus ICE/GL/STRAT,
so the emulated order is not the order the rule acted on. Neither cause can be separated on the public board without
another submission.

## Post-mortem audit of 59540801 on the visible commit run (xr_vis_audit.py; SMOKE RUN: 12 scored of 400) - CLOSED
Labels: visible test = training examples (data/smoke_run/labels.csv); official key + heavy-atom gate.
**1. The 7 real promotions** (all library_max = 1.0, all non-weak -> STRAT restored none; STRAT changed 0 lists in the
commit run):
| molecule | class, from rank | truth old -> new | old leader correct | ΔRR |
| m_005e53 | skeletal, 3 | absent | no | 0 |
| m_01e922 | skeletal, 2 | absent | no | 0 |
| m_0259d4 | skeletal, 3 | absent | no | 0 |
| m_02d188 | diff formula, 4 | absent | no | 0 |
| m_0318b5 | diff formula, 4 | 4 -> 1 (pick correct) | no | +0.75 |
| m_068354 | skeletal, 3 | absent | no | 0 |
| m_06e13d | diff formula, 4 | 11 -> 11 | no | 0 |
Exposure: 7/7 promotions on library-matched (library_max 1.0) lists. Damage: **0 correct leaders displaced**; 1 gain;
sum ΔRR +0.75 (+0.0019 over 400). None of the 12 leaders is correct (truth absent from 9 of 12 lists), so on the
visible run library_max = 1.0 did not mean a correct leader. The "library-matched leaders were overridden" lead from
the result entry is NOT supported by visible data; it remains untested on the hidden set (visible run cannot show it).
The visible run cannot explain the -0.033 public drop: it moved MRR in the other direction on its 12 lists.
**2. Emulation fidelity, same 12 molecules** (emulated = fork_order on the real fusion input submission_pre_e160.csv
with CPU V10/V9/CP/V11; frozen rule on its top 5; vs the notebook's real final list and real XR decision):
leader differs 1/12; challenger SET at ranks 2-5 differs 10/12 (mean 2.83 of 4 shared); challenger order differs
11/12; promote/no-promote differs 2/12 (7 vs 7 promotions, different molecules); rank-1 winner after the rule differs
4/12. Scores are not the cause: notebook vs CPU V10 of the leader agree within 6e-4 on all 12. The divergence is in
the ORDER the rule acts on (ICE/GL fusion terms, later stages), which the emulation omits. On m_0318b5 the emulated
list has the truth at 10 (real 4) and misses the real gain.
Reading: the development replay evaluated the rule on a materially different top 5 (one in three winners differ on
fixed molecules), so the +0.0146 was not a measurement of the rule the notebook ran. 12 molecules: diagnostic only.
**Audit closed. Baseline for future experiments: 59469723 (notebook v1, public 0.526).**

## Unchanged 0.526 notebook v1 on labelled v4, full pipeline (dev panel; kernel casmi26-0526-pseudo-v4 v1; 2026-12-09)
Build p0526/make_0526_v4.py: v1 notebook (sha 373dbb42) + pseudo-panel swap (v4) + Engine-2 empty-window fix; NO budget
patches (original stage budgets and guards); observation-only traces (lib_best.json from frozen cell 39; e160 scorer
dicts / fusion input / post-fusion copy). No XR cell, nothing submitted. Session ~3.3 h (03:49-07:10 UTC).
Outputs: /home/user/kaggle_out/p0526_v4; analysis p0526/eval_0526_v4.py -> data/p0526_v4/report.json.
A. Full scorer path: IS_RERUN true, 235/235 eligible molecules entered e160 (smoke limit lifted); V10/V9/CP/V11 235/235;
   ICE 210, GL 212 (the rest have no scorable isomer group); fused pos 214 / neg 21; FC changed 221 (r1 moved 13);
   6P reranked 230 (r1 moved 0, KEEP1); errors 0; 5.7 h session left at e160.
B. Stages: every audit json 'applied'; Engine 2 235 entries, 0 zero-candidate fallbacks; no budget/session-guard skip, no
   traceback. 'CLAW STAGE HEALTH | ICE NOT RUN | GL NOT RUN' is a default label only overwritten on FAILURE (frozen cell
   41; BASE_ICE False) -> not a fallback (CLAW scored ice 210 / gl 208; same line in the earlier v4 run). E006 ICE
   fallback rows 2 (by design); one 'BUNDLE FALLBACK candidates 1' line in bootstrap.
C. Replay: fusion rebuilt from the saved fusion input + saved scores with the run's own gl_fuse = post-fusion lists
   235/235 exact; post-fusion == pre-STRAT 235/235; STRAT replay (weak 115, changed 114) = final 235/235 exact.
D. Metrics (official key, MRR@25, n 235): final **0.4800, top1 94, r@5 133, r@25 158**; pre-STRAT = post-fusion 0.4792
   92/133/159; pre-fusion 0.4732 94/127/158; earlier V66AG v4 base (ABL1) 0.4686 92/130/158.
E. Library match: no v4 molecule reaches 1.0 (max 0.981; by construction the panel structures' own spectra are removed
   from train/extlib). For library_max >= 0.825 (37 molecules): the earning reference candidate is recorded for all 37
   (score consistent 37/37); it matches the label 0/37; it sits at final rank 1 in 29, rank 2 in 3, outside 25 in 5;
   truth at rank 1 in 1/37. On this panel a strong library score names a wrong structure that the pipeline then leads
   with. Caveat: that is forced by the exclusion; on the hidden test the true reference may be in the library.
F. Emulator (emu_lists v4 = fork_order on the earlier ABL1 base + CPU scores) vs real final, same 235 molecules:
   leader agrees 230; leader AND the same four challengers (ranks 2-5 as a set) **116/235 (49 %)**; exact ranks 1-5
   75. Cause is mainly the input: ABL1 base vs this run's real fusion input agree on the top 5 in 123 and on the top
   25 in only 14; emulator vs real post-fusion all-five 124. => Prior emulated top-5 diagnostics (tf_score, xr_rule,
   xr_decomp) are NOT reusable as statements about the real pipeline; the real-run trace above replaces them.

## Stage-boundary finding: 'before fusion' -> 'after fusion' on v4 (exact traces; not a defect)
The two snapshots bracket THREE operations inside cell 36 (e160), not one rank-1-locked reorder:
submission_pre_e160.csv (cell 36 input) -> [step 4 formula consensus, lock_r1=False, w_spec=0 (prior-only: formula
vote over the top 10 + citation/LOTUS/source priors; the computed V10/V9/CP z-sum is not used)] -> [step 4.5 AN2 analog
rank-2 insert, rank 1 untouched] -> [step 6 6P fusion, KEEP1, ranks 2-25] -> submission_post_e160.csv.
Leaders: FC moved rank 1 in 13 lists (audit fc_r1_moved 13; 6P moved 0). Correct leaders lost 4 (m_1ecf5d, m_22dcb4,
m_ac5f4f, m_ced62a: truth 1 -> 2), gained 2 (m_41d59e, m_4fb86c: 2 -> 1) -> 94 -> 92. The other 7 moves have a wrong leader
either way. 3 of the 13 have library_max >= 0.825: cell 36 computes _lib_protected_mids (37 molecules, audited as
n_lib_protected) but never uses it, so FC is not library-guarded (upstream design: _FORCE_LOCK_R1 False; dead variable,
not a crash).
Top-25 membership: +1 = m_39c78d, AN2 inserted an analog at rank 2 that is the truth (absent -> 2; the scored set had 26
entries, the 25th was dropped). AN2: 20 eligible, 10 chosen, 4 inserted, 2 moved. No other membership change.
STRAT then restores the pre-overlay snapshot for its weak group, which brings leaders back to 94.

## Measured-isomer pilot: opportunity table (exact v4 final lists, label-free inventory first)
Training pairs (iso/iso_pairs.py): permitted train spectra, condition = instrument family|adduct|10-eV CE bin. v4 truths
were already absent from train at ik14 (0 spectra removed) and are also excluded by official key. 275,810 structures,
1.40M structure-conditions. 14.4M same-formula same-condition pairs (with condition repeats); 3.65M distinct structure
pairs (sampled in groups >60). Median min_spec per pair = 2, so the pairs are thin per condition.
Family = generic-Murcko relation + differing RDKit fr_* counts (iso/iso_struct.py). 97% of pairs are skeletal+fg:
different scaffold plus several group changes, i.e. "any isomer", not a recurring difference. Reported separately.
Inventory (iso/iso_v4_inventory.py; written to data/iso/v4_pairs.parquet before labels are read): 938 leader-challenger
pairs at ranks 2-5 with a distinct official key; 668 same-formula across 198 lists. Covered = family has >=30 train pairs
over >=5 scaffold groups.

| slice | train pairs | held-out scaffold groups | families | eligible v4 lists | recoverable truths (of 39) | correct leaders exposed (of 94) | max ΔMRR (oracle) |
|---|---|---|---|---|---|---|---|
| all covered | 2,776,469 | 35,839 | 161 | 194 | 29 | 80 | 0.0718 |
| recurring only (positional / group-swap / skeletal) | 79,911 | 6,727 | 51 | 119 | 21 | 49 | 0.0530 |
| positional (same scaffold, same groups) | 29,485 | 3,198 | 1 | 61 | 11 | 26 | 0.0273 |
| group-swap (same scaffold) | 35,966 | 2,089 | 49 | 91 | 9 | 35 | 0.0236 |
| skeletal (scaffold differs, same groups) | 14,460 | 4,243 | 1 | 12 | 1 | 8 | 0.0021 |
| skeletal+fg (catch-all) | 2,696,558 | 35,361 | 110 | 141 | 8 | 63 | 0.0188 |

Of the 39 recoverable answers: 31 are same-formula with the leader, 29 covered, 8 differ in formula (out of scope).
All 39 recovered = 0.0972. Largest single family is positional (11 truths, 0.027). Rows overlap across slices per list.
Break-even (one flipped correct leader ≈ -0.5/235; truth at r gains (1-1/r)/235): at a 50% hit rate on recoverable
truths, the rule must flip fewer than 21% (all covered) / 25% (recurring) of the exposed correct leaders. Illustrative:
recurring, hit 50%, false flip 10% -> ~+0.016.
Decision: the ceiling (0.053 recurring) justifies the small regularized model and the held-out A/B gate. It does not
justify a large training run: the exposure ratio (49 correct leaders vs 21 truths) means deployment value hinges on
false-flip rate, which only the A/B both-correct count and the shuffled-spectra control can establish.

## 0.531 reproduction (sanpier/casmi26-lb-0-531-neural-rank-1-swap)
- Scored version = v1: kernel version id 243197922, scriptVersionId (run) 379153727, COMPLETE 2026-12-07 00:11 UTC.
  v2 (version 243404244, run 379316491) is docs-only, run CANCEL_ACKNOWLEDGED; all 40 code cells hash-identical to v1.
  Score attribution to v1 rests on the author's v2 text ("Version 1 of this notebook scored 0.531"); Kaggle does not expose
  another user's submission score. Notebook v1 sha256 69a1ae445005887b…; 41 cells.
- Verified in v1 code: cell 39 swap: C2_ARM='a', C2_CAP 15, C2_LIB_GUARD 0.825, agreement = raw V10, V9, CP, V11 ALL above the
  leader (4/4), margin = min_k z_k(c)-z_k(leader) over the final top 25; rerun only (commit = dry run, guard open).
  Cell 31 embedded analog_core.py: TOP_NEIGHBOURS = 12. (The 3-of-4 v3 "explained" notebook was not used.)
- Inputs: v1 pinned dataset versions saved in p0531/sanpier_v1_settings.json (docker 31523, T4). Every input's lastUpdated
  predates the v1 run (latest 2026-12-03), so the current versions a push resolves to are the pinned ones.
- Fork dhruvjyoti/casmi26-fork-0531-swap v1 pushed 11:23 UTC 2026-12-09: notebook byte-identical to v1 (sha256 69a1ae44…),
  metadata = theirs (23 datasets, kernel source popwenman/casmi26-scorer-train-v80, docker sha fc720c15…, T4, internet off), private.

## REPLAY of the 0.531 swap on our 0.526 v4 candidate lists (not the 0.531 pipeline)
Rule code executed verbatim (p0531/c2cell_v1.py, _c2_neural arm a) on rebuilt state: exact post-STRAT submission.csv,
e160 member scores (e160_trace.parquet), library_max = max(frozen evidence, lib_best). Our lists come from the 8-neighbour
pipeline; 0.531 uses 12. Script p0531/replay_c2_v4.py; output data/p0531/replay_c2_v4.{csv,json}.
| condition | lists remaining |
|---|---|
| all v4 lists | 235 |
| neither ICEBERG nor GLACIER scored a candidate | 21 |
| library_max < 0.825 | 21 |
| same-formula challenger with a different competition key | 18 |
| all four neural scorers prefer it | 7 |
| selected by agreed margin, cap 15 | 7 (cap does not bind) |
Selected: challenger ranks 2,2,4,6,7,8,13. Truth in top 25 for 3 of the 7: m_59925a 2->1 (gain), m_6ecbcd 1->2 and
m_e71150 1->2 (losses; both had the smallest agreed margins, 0.010 and 0.007). The other 4 have the truth outside the top 25.
Correct leaders +1/-2; MRR 0.4800 -> 0.4778, ΔMRR -0.0021 on the whole panel.
Reading: on v4 the ICE-blind pool is 21/235 (9%); 0.531's +0.004 is about half a public molecule net, so neither result is
statistically distinguishable from zero. The library guard never binds on v4's blind lists. Low-margin fires are the losers here.

## Measured-isomer A/B pilot (research; separate from the 0.531 reproduction; no submission)
iso/iso_ab.py (stages data/resplit/train/v10/report; report copied to iso/ab_report.json).
Pairs: positional + group-swap families (same generic scaffold), 96,606 pairs at the shared condition with most replicates;
skeletal pairs dropped (union-find over scaffolds chained them into one group holding 77% of pairs; 1 v4 truth).
Split by generic scaffold (structures and replicate spectra never cross folds): train 36,522 / val 6,423 / test 32,523
(20% of cyclic scaffold groups) + test_acyclic 21,138 (the empty-scaffold group, never trained on, reported apart).
Model: antisymmetric rank-32 bilinear <U x, V (phi1-phi2)> + w.(phi1-phi2); x = 1-Da fragment + neutral-loss bins,
phi = Morgan r2 counts + fr_* counts; AdamW wd 3e-4, early stop on val; candidate order randomised.
| A/B test (spectrum of A, then of B, same 2 candidates) | pairs | acc | both-correct |
|---|---|---|---|
| model, cyclic test | 32,523 | 0.668 | 40.6% |
| shuffled-spectra control, cyclic test | 32,523 | 0.496 | 6.7% (advantage destroyed) |
| model, acyclic held-out | 21,138 | 0.480 | 21.5% (below chance: no transfer) |
| model, V10 subsample (seeded 1,500; 1,492 scored) | 1,492 | 0.687 | 42.9% |
| **V10 (CPU port), same subsample** | 1,492 | **0.877** | **78.3%** |
| ↳ positional: model / V10 | 289 | 0.573 / 0.728 | 22.5% / 53.6% |
| ↳ group-swap: model / V10 | 1,203 | 0.715 / 0.913 | 47.8% / 84.2% |
Paired both-correct: model only 59, V10 only 587.
Caveat: V10 was trained on competition train spectra, probably including these pairs, so its numbers are optimistic. Even
so, a 10x discordance ratio leaves no room: the small model is not complementary to V10 on measured isomers.
Decision: the pilot fails its gate. No frozen deployment evaluation, no 37-case or reference-present runs for this model.
A fair re-test would need a V10-unseen pair set (e.g. pairs whose both structures are outside V10's training split), which is
not available; the v4 panel itself (structures absent from train) is the only clean ground, and it is too small for training.
- Commit run of the fork COMPLETE ~12:19 UTC (visible = dry run): e160 applied on the 12 smoke molecules; c2 arm a: 1 ICE-blind
  list, no isomer, 0 fired, submission.csv unchanged (fallback_unchanged). Proof sha256 02d82175…; the top-level submission.csv
  could not be listed (output has ~1,700 files, API 429), but c2_real_dryrun.csv has the identical sha256 and was validated:
  400 rows = sample ids exactly once, 1-25 candidates, no empty tokens.
- Submitted once: **59603073** (2026-12-09 13:14 UTC, kernel dhruvjyoti/casmi26-fork-0531-swap v1). Baseline stays 59469723 (0.526).
- **Scored: 59603073 public 0.531** (COMPLETE, seen at the 21:18 UTC check; still PENDING at 19:17, so hidden rerun + scoring took
  6-8 h). Reproduces sanpier's 0.531 exactly. Δ vs 59469723 (0.526) = **+0.005**. New confirmed best = 59603073.
  Attribution caution: the fork differs from our 0.526 in more than the swap (TOP_NEIGHBOURS 12 vs 8, 4/4 swap rule), and the
  replay of the swap alone on our 0.526 v4 lists was ΔMRR −0.0021 (7 swaps, +1/−2 leaders). So the +0.005 should not be credited
  to the C2 swap without a single-factor test (e.g. nb12 without swap); on the public split, 0.005 is ~2 molecules of MRR mass.
