# CASMI26 strategy v2 (2026-12-02; deadline 2026-12-14 23:59 UTC)

v2 merges our own measurements with the external plan (`CASMI_2026_research_plan.md`, GPT). Where the two disagree,
measured numbers decide.

## 0. Hard constraints
- **NIST is disqualifying.** The host's clarification (discussion 744470): "any solution using or trained on NIST will be
  disqualified". The same thread says MassSpecGym is allowed, and noncommercial licences are fine.
- **Lineage audit of what we use** (dataset descriptions read 2026-12-02):
  - ICEBERG 2.1 (`ahmedberatozer/casmi26-iceberg`) and GLACIER (`.../casmi26-glacier`) are MassSpecGym checkpoints: OK.
  - The virtual tier `ishankarnick/casmi26-vt0` is built from the candidate pool only, with no NIST: OK.
  - `taeyangg4/casmi26-extlib-gnps-full` holds 117 rows from GNPS's public NIST14-MATCHES library. These are not NIST
    spectra, but they are a grey zone; drop those rows for the prize run.
  - `sanpier/casmi-spectrum-model-v1`, `bgunshui/casmi26-scorer-v2-model` and `sanpier/catalogue-experiment-saner` have no
    provenance text. Their training data must be traced (kernel versions that produced them) before the final selection.
    Also log non-null simulator scores by adduct; a public audit found silently disabled ICEBERG/GLACIER.
- **Platform:** offline, 9 h limit (target < 7 h). We have 2 GPU sessions, 4 local CPU cores and no local GPU. About 5
  submissions/day.
- **Hidden reruns are invisible.** Interactive runs score a *placeholder* stack (fast-commit dummy SMILES on a visible
  test made of training examples). All diagnosis therefore comes from labelled pseudo-panels or from board scores.

## 1. Where the score is (measured on labelled final-stack lists)

| | v3: final 0.500 stack, 352 molecules (class-1-like) | v1: 0.465 stage, 420 molecules (non-train) |
|---|---|---|
| MRR | 0.747 | 0.417 |
| truth at rank 1 / 2 / 3–5 / 6–25 / absent | 0.693 / 0.065 / 0.068 / 0.026 / 0.148 | 0.338 / 0.098 / 0.088 / 0.052 / 0.424 |
| oracle: swap rank 1 ↔ truth if at rank 2 | +0.033 | +0.049 |
| oracle: swap rank 1 ↔ truth if at ranks 2–5 | **+0.082** | **+0.113** |
| oracle: swap rank 1 ↔ truth if at ranks 2–25 | +0.105 | +0.159 |
| rank-1 formula correct; errors that are same-formula isomers | 98.9%; 104/108 | 74.8%; 172/278 |
| misses with the truth's formula in the list | 96% | 68% |

**Read-outs:**
- Reorderable headroom sits in ranks 2–5. Ranks 6–25 add only +0.02–0.05 even with an oracle.
- The board probes on the 0.500 stack give top1 0.456 and hit25 ≈ 0.61, so 15.4% of molecules have the truth buried
  — about the same share as v3's 15.9%.
- **Effect size needed.** To get from about 0.517 to 0.56 with rank-1↔2 swaps alone takes 8.6 more rescues than harms
  per 100 molecules; the 0.573 leader needs 11.2 (the external plan's arithmetic, which we accept).
- **Correction.** Our earlier "fix a third of the buried hits ≈ +0.05" was optimistic. A swap 1↔r gains (1 − 1/r) per
  molecule, so a third of the 2–5 band on v3 is ≈ +0.027.
- **Ceiling with rank 1 frozen.** Every public notebook ≥ 0.509 does this, giving
  MRR ≤ top1 + (hit25 − top1)/2 ≈ 0.53–0.55. 0.56 requires rank-1 changes (ranks 2–5) and/or new candidates.
- **Small branches, counted:**

  | branch | visible test | enveda-np-examples |
  |---|---|---|
  | negative-mode-only molecules (the cap for opposite-polarity retrieval) | 27/400 = 6.8% | 18/250 = 7.2% |
  | water-loss adduct spectra | 0 | 33/1151 |

  The opposite-polarity branch is capped at a few thousandths of MRR. The MS³ water-loss route is dropped.

## 2. Why the PubChem merge failed, and what that says about validation
The channel model was trained on labels from the same pseudo-panels it was then evaluated on (out-of-fold by molecule,
but the same distribution). On the hidden set it ran out of distribution.

v1 and v3 **recommended** the interleave (+0.008/+0.012), which then lost 0.009 on the board. Under the external plan's
negative-control rule, that makes v1/v3 untrustworthy for list-merging decisions. New rules:
1. Every learned component is trained on data disjoint from, and differently sourced than, the panels that evaluate it.
2. Each panel must reproduce the failed interleave as a loss (negative control) before it may approve a merge-type
   change.
3. Report per panel, then the mixture-sensitivity curve (gain as the class-1/2/3 shares vary) and where its sign flips.
4. Public-board scores only confirm frozen policies. At 125 public molecules the SE of a paired delta is ≈ √k/125 (k =
   changed rank-1s).

**Panels:**
- P1 = v3 (existing).
- P2 = v1 re-run through the new anchor (after fixing the kernel crash).
- **P3 = `enveda-np-examples` leave-structure-out.** All spectra of the 250 structures are withheld from every lookup
  index and from supervised fitting; same instrument and pipeline as the test.
- P4 = masked-pool generation panel: the truth is removed from every searchable structure source; used only for E2.

## 3. Main bet (E1): an instrument-calibrated A-vs-B evidence model with an abstaining swap among ranks 1–5
This merges GPT's "fragments that separate the finalists" with our isomer-discrimination finding. Our change: decouple
**representation learning** (large, cheap, local, from training data) from **policy calibration** (small, needs anchor
runs). A model trained only on anchor disputes would have about 1,000 labelled molecules. That is the regime where our
learned merger collapsed across sets (v1→v3: −0.09).

1. **Fragment proposer (simulator-free, eligibility-safe).**
   - For each candidate, enumerate bond cleavages (≤ 2, plus ring double cleavages) with ±1/±2 H shifts.
   - Produce adduct-aware fragment ion masses.
   - This is MAGMa-like and similar in spirit to the stack's `frag_rescore`, but kept per fragment rather than as a
     scalar.
2. **timsTOF observation model.** A LightGBM model of P(fragment observed | cleavage type, bond/heteroatom context,
   fragment mass fraction, H shift, collision energy, adduct, precursor m/z).
   - Fitted on `enveda-180` (1.15M spectra on the same timsTOF), whose chemistry differs from the test, plus
     RIKEN/GNPS/MSDIAL natural products for chemistry.
   - Split by connectivity, with scaffold-cluster holdout.
   - This is a learned, instrument-specific peak-occurrence likelihood (CFM-like in spirit, cheap to fit). It turns
     "coverage" into a likelihood.
3. **Pairwise evidence for (A, B)** on each scan, then aggregated by distinct (adduct, collision energy):
   - signed explained intensity unique to A, unique to B, shared, and neither;
   - the log-likelihood ratio under the observation model;
   - Δ GLACIER and Δ ICEBERG similarity (MassSpecGym checkpoints);
   - Δ fingerprint Bernoulli log-likelihood;
   - Δ priors (popularity, natural-product likeness, mass error);
   - candidate size and number of plausible fragment matches, controlling the bias toward large, flexible structures.

   Scans of one molecule are pooled, not multiplied: errors cluster by molecule (ICC 0.74 in arXiv 2611.28096).
4. **Training pairs (large).** Truth vs hard same-formula rivals for thousands of training structures.
   - Rivals are the PubChem tier's isomers within ±10 ppm, ranked by our existing channel model. These look like anchor
     finalists: same formula, high prior.
   - Include cases where the "anchor" pick is correct, so keeping it is learned.
   - Model: L2 logistic regression on feature differences with antisymmetric pairs, then a shallow GBM benchmark.
5. **Policy (small, calibrated on anchor-labelled panels).** Swap anchor #1 with the best challenger c ∈ ranks 2–5 iff
   (1 − 1/r_c)·[P(c) − P(#1)] > τ.
   - τ is cross-fitted on P1–P3; every other row stays identical to the anchor.
6. **Controls (all must be passed before any submission):**
   - the anchor's existing ICE/GL scalar on identical candidates;
   - a coverage-only model;
   - wrong-spectrum substitution (query spectra swapped between different molecules with the same adduct and mass,
     anchor fixed). A gain that survives substitution is a prior, not isomer discrimination.
7. **Ship rule:** the paired gain is positive on P1, P2 and P3, rank-1 rescues:harms ≥ 2:1, and the gain beats the ICE/GL
   control. Then freeze and submit once.

**Expected:** capturing 20–35% of the 2–5 band gives +0.015–0.03 on the panels, and probably +0.01–0.02 on the board.
P(real gain) ≈ 0.45.

## 4. Second bet (E2): new candidates, gated by a measured oracle
- **E2a: formula-preserving isomer edits (GEMS 2-switch).** No public notebook does this. **Measured reach**
  (`edit_reach.py`, v3 final-stack lists, valid type-A and type-B 2-switch neighbours of the top-5 same-formula seeds, no
  new 3- or 4-membered rings):

  | v3 molecules | truth exactly one edit from the seeds | neighbourhood size (median) |
  |---|---|---|
  | misses (truth absent from top 25) | **24/43 (56%)** | 3,591 |
  | rank-1 errors (truth at ranks 2–25) | 43/51 (84%) | 1,859 |
  | v1 (non-train, 0.465 stage) misses | 60/180 = 33% of all (49% of the 123 with same-formula seeds) | 2,103 |
  | v1 rank-1 errors | 80/99 (81%) | 1,035 |

  - So recall is reachable in one edit for most misses; the problem is ranking about 3.6k neighbours.
  - The 84% says the stack's wrong #1 is usually a one-edit (positional) isomer of the truth. Fragment *masses* often
    coincide for such pairs, so E1 must lean on intensity and collision-energy response (observation model, GLACIER,
    ICEBERG), not mass coverage alone.
  - **Proposed scorer (novel):** a learned *plausibility prior* over edit neighbourhoods, then spectral evidence.
    - Train a positive–unlabelled classifier: real structures (COCONUT, LOTUS, PubChem natural-product-like) against
      their random one-edit neighbours that are absent from PubChem.
    - Use it to cut ~3.6k neighbours to ~50.
    - Rank those with the E1 evidence model plus fingerprint log-likelihood.
    - Caveat: class-3 truths are absent from PubChem by definition, so validate on P4 with the truth masked from every
      pool.
  - Known weak point: the fingerprint model ranks the right structure first for only 33% of never-seen natural products
    (fold-safe FPNet card).
  - GEMS also shows fingerprint error is the bottleneck: 69% vs 30% H@1 with exact vs predicted fingerprints.
  - So E2a scoring must use the E1 evidence model, not fingerprints alone.
- **E2b: localized one-edit analog generation** (GPT §5). This is largely already in the public lineage: the 47.7M
  one-step derivatives plus parent-spectrum evidence, worth +0.003 on the board. The unexploited piece is **site
  localization** from shifted vs unshifted fragments (ModiFinder logic). Do it only if E1's fragment proposer makes it
  nearly free.
- **E2c: opposite-polarity retrieval** (MS2DeepScore 2.0 dual-mode). Capped at ~7% of molecules (negative-only); worth a
  2-hour count, not a pipeline.

## 5. Fusion of public engines (deprioritised)
A per-family oracle needs labelled runs of every engine. Most public forks share the 0.465 engine and differ only in
post-processing, so one representative per family and a disagreement-only policy is enough. The cost is one GPU run per
family per panel, so it waits for E1.

## 6. Timeline

| dates | deliverable | decision |
|---|---|---|
| Dec 2 | E0: V66AG fork running → submit; lineage audit; action oracles (done); E2a reach oracle (running); port the pseudo kernel to V66AG and fix the crash | anchor = V66AG unless it fails to reproduce |
| Dec 3 | launch V66AG on P2 (v1) and P3 (np-examples leave-structure-out), one per GPU slot; build the fragment proposer and observation-model training data | — |
| Dec 3–5 | observation model; pairwise features; offline E1 on P1 with the three controls | kill E1 if it does not beat the ICE/GL control on P1 |
| Dec 5–7 | ICE/GL feature kernel on panel finalists; fit the policy on P1–P3; freeze; **submit E1** | ship rule in §3.7 |
| Dec 7–10 | E2a, if reach is material; E2c count | — |
| Dec 10–12 | full offline rehearsal (< 7 h, rare adducts, high mass); one ablation submission per surviving mechanism | — |
| Dec 13–14 | final pick: (1) safest validated, (2) the challenger with different validated rescues | — |

## v2.1 amendments (2026-12-02, after external review)
- **The validation hook removes spectra, not structures.** For P3 (np-examples), the target's measured spectra are removed
  from every reference index and derived cache, and its structure stays in the candidate databases (a ranking
  experiment). Verify on a small labelled batch that each target survives or disappears exactly at the intended stage.
  Report pretrained-weight exposure separately.
- **Cheap A/B gate before the full fragment model** (`ab_isomer_test.py`):
  - Enveda-180 [M+H]+ at CE 20/40, truth vs a same-formula Enveda-180 rival.
  - Compare raw fragment coverage with a calibrated fragment likelihood, the calibration fitted on scaffold families
    held out from evaluation.
  - Wrong-spectrum control: a same-formula, same-collision-energy spectrum from a third structure.
  - Note: "intensity unique to A minus unique to B" equals the coverage difference (shared peaks cancel). The non-trivial
    contrast is therefore calibrated likelihood vs raw coverage.
  - Next: add the anchor's ICE/GL score on the same pairs (Kaggle), then V66AG five-candidate lists with absent truths.
- **Label-free edit recall.** Generate 2-switch edits from the V66AG top 5 without the label, deduplicate with the metric
  key, score them with the A/B fragment scorer, and report exact-key recall at 5, 20 and 100 new candidates among the
  misses. Also check whether those keys were already deeper in V66AG.
- **Ship accounting.** Report paired ΔMRR, rescued first guesses, displaced first guesses and molecules changed. On 250
  molecules, one net rank-1/rank-2 swap is +0.002.
