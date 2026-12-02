# CASMI26 strategy (2026-12-02, 12 days left)

## 1. What the problem actually is (measured, not assumed)

**Task facts that shape everything** (competition data page):
- Hidden test: ~400 molecules, ~1,500 timsTOF spectra.
- The public board covers about 30% of that, roughly 125 molecules. One rank-1 to rank-2 flip on the public board is worth about 0.004.
- Three novelty classes, with the mix hidden:
  1. The structure has public reference spectra.
  2. The structure is in PubChem or COCONUT but has no public spectra.
  3. The structure is in no database and must be built de novo.
- `enveda-np-examples` (250 natural products, same instrument and processing pipeline as the test) is the only data matched to the test's domain.
- `enveda-180` is drug-like chemistry, a different region of chemical space from the test.

**Error taxonomy of the final stack** (pseudo-test v3, 352 molecules with real final-stack lists):

| measurement | value |
|---|---|
| rank-1 formula correct | 98.9% |
| distinct formulas among the top 25 (median) | 1 |
| rank-1 errors that are the right formula but the wrong isomer | 104 / 108 (96%) |
| misses (truth not in the top 25) where the truth's formula is in the list | 96% |

**Conclusion.** The formula is essentially solved. The two remaining failure modes are:
- **Isomer discrimination:** the truth is in the list at ranks 2–25 but loses to another isomer.
- **Isomer recall:** the right formula is in the list, but the right isomer was never generated.

Retrieval channels that add more structures of the right formula, like our PubChem channel, attack neither failure directly. That is why our channel work did not transfer.

**Ceiling of the public design.** Every public notebook ≥0.509 keeps rank 1 fixed ("sacred invariant") and reorders only ranks 2–25. With rank 1 frozen, the best possible score is

  MRR ≤ top1 + (hit25 − top1)/2.

Our leaderboard probes on the 0.500 stack gave top1 = 0.456 and hit25 ≈ 0.61, so the bound is 0.533. For the 0.517 stack it is probably about 0.55. **0.56+ requires changing rank 1 (isomer discrimination) or adding recall (isomer and de novo generation).** Further reordering of ranks 2–25 cannot get there.

**Our failures, diagnosed:**
- **Interleave (0.491 on the board).** It pushed stack ranks 2–25 down to make room for a channel whose candidates are mostly more isomers of the same formula.
- **Pseudo-test v1.** It came from the 0.465-stage stack: its kernel died in the final pass, as did v2's. A merger trained there learned "stack rank" semantics that do not exist in the final stack (v1→v3 dropped 0.09).
- **Placeholder lists.** Stack output from Kaggle's interactive runs is a placeholder: fast commit writes dummy SMILES (CO;CCO;CCCO…). Any diagnosis must come from the hidden-test rerun (invisible to us) or from pseudo-tests.

## 2. Evidence from the literature (Nov 2026)

- **Forward spectrum models are the strongest single isomer discriminator.** On MassSpecGym v1.5 (formula known, mass-compatible candidates):

  | method | rank-1 (R@1) |
  |---|---|
  | GLACIER | 39.5% |
  | ICEBERG | 36.2% |
  | MIST 4M-aug | 40.3% |
  | FLARE | 22.7% |
  | JESTR | 11.8% |

  Source: Liu et al., *MassSpecGym in the Wild*, arXiv 2606.19624, Table 3.
- **Learned aggregation beats fixed rules by a wide margin.** MS-AGG (Wang, Chen, Hassoun, arXiv 2611.40614), on formula pools:
  - LambdaMART over ICEBERG, FLARE and JESTR plus 16 "neighborhood" features: 47.0% R@1, against 35.9% for the best single tool and 30.4% for global z-mean fusion.
  - The neighborhood features alone add +9.05 points (CI +6.2 to +12.8). They are query-centered library neighbors scored by Tanimoto to the candidate, and candidate-centered library spectra scored by cosine to the query.
  - The public stack is exactly fixed-rule fusion: reciprocal-rank fusion and z-scores with about 50 hand-set weights.
- **An exact-mass prior inside the ±10 ppm window adds 6.8–12 points of R@1** (Xue et al., arXiv 2611.28096, Table 6). The public stack already has a timsTOF mass prior (center −1.5 ppm, weight 0.15), so this lever is partly spent.
- **Formula-preserving isomer editing recovers structures absent from PubChem.** GEMS (Acikalin et al., arXiv 2610.23617):
  - From the top 5 PubChem isomers with the target removed, three edit rounds reach the target for 58% of NPLIB1 molecules.
  - Hit@1 is 29.6% with MIST fingerprints, and 69% with exact fingerprints (so fingerprint error is the bottleneck).
  - Even the training-free version (Enumerate & Score: every 2-switch neighbor scored by fingerprint Bernoulli log-likelihood) reaches 25.4% H@1 and 43.8% H@10 on NPLIB1 at beam 1.
  - No public CASMI26 notebook edits isomers. The virtual tier enumerates formula-*changing* one-step derivatives.
- **Rank-1 errors are per-molecule, not per-spectrum.** Intraclass correlation is 0.74 (Xue et al.), so extra replicate spectra are not independent evidence. Fuse a molecule's spectra by intensity-weighted pooling, not by multiplying likelihoods as if independent.
- **Candidate priors are huge.** PubChem default order alone gives 50% R@1 on MassSpecGym (Liu et al.). A prior fitted to the wrong population (PubChem-popular vs Enveda natural-product chemistry) is the plausible reason our pseudo-tests did not transfer.

## 3. Plan, by expected leaderboard gain per day

### E0 — Base (day 0, running)
Private fork of V66AG (`dhruvjyoti/casmi26-v66ag-base`), verified at 0.517 by its author. Submit once to confirm.
Expected: +0.017 over our 0.500. Probability ~0.85.

### E1 — Learned isomer reranker over the stack's same-formula top K (days 1–4)
- **Data:** stack lists with labels, computed by the final stack on three sets:
  - v3, which already exists locally;
  - v1 re-run with the crash fixed;
  - **v5 = `enveda-np-examples` with leave-structure-out.** Every spectrum of each of its 250 structures is removed from all reference libraries, which turns them into class-2 cases on the test instrument.
  - Fix the pseudo-kernel's "Engine 2 did not cover all active molecules" crash first, porting `make_pseudo_kernel.py` to the V66AG base.
- **Features:**
  - GLACIER and ICEBERG similarity of every candidate to each of the molecule's spectra, conditioned on collision energy and adduct, pooled by intensity weight, plus max;
  - fingerprint Bernoulli log-likelihood from the stack's fold-safe fpnet;
  - MS-AGG neighborhood features (cheap: the library is already indexed);
  - stack rank and score;
  - prior features (popularity, natural-product likeness, mass error).
- **Model:** LambdaRank with monotone constraints and few leaves.
  - Evaluate only across sets (v3↔v1↔v5), never pooled CV: that is what fooled us before.
  - Output a calibrated softmax posterior (temperature fitted on held-out sets).
  - Change rank 1 only when P(new) − P(stack #1) > δ, with δ chosen on held-out sets.
- **Gate to submit:** beats V66AG on all three held-out directions, with rank-1 gains/losses ≥ 2:1.
- **Expected:** ceiling on v3 within the list is +0.105 (top1 0.693 → hit25 0.852). Capturing 15–25% gives +0.015–0.025 offline, about +0.01–0.02 on the board. Probability of a real gain ~0.5.

### E2 — Isomer recall: GEMS-style formula-preserving edit search (days 3–9)
- **Seeds:** the stack's top 5 (right formula in 99% of cases).
- **Search:**
  - Enumerate type-A and type-B 2-switch edits with RDKit.
  - Chemistry filters: valence, no new 3- or 4-membered rings unless the seed has them, no peroxides or N–N=O groups, a minimum natural-product-likeness.
  - Score by fpnet log-likelihood; depth 2, beam 4 (Enumerate & Score, no learned policy).
  - Shortlist the top 20 for GLACIER and ICEBERG scoring.
  - Rank with the E1 ranker.
- **Placement:** by posterior; in practice ranks 2–8 unless the evidence dominates.
- **Validation:** target-excluded reach and H@k on v5, v1 and v3. Remove the truth from the seeds and from every list, so success requires an edit.
- **Expected:** if ~10–20% of misses become reachable at rank ≤5 on the board, the gain is +0.01–0.03. Probability ~0.35. Compute: about 1 h CPU plus 30 min T4 per 400 molecules, which fits the 9 h limit.

### E3 — Leaderboard probes for low-dimensional calibration only (parallel, 1 per day)
- Probe A: stack lists kept only where the best library cosine is ≥ 0.9 (the rest empty). This measures the class-1 share of the score.
- Probe B: E1's rank-1 changes applied alone. This measures their precision on the hidden test directly.
- Never tune more than one scalar per probe. At 125 molecules the standard error of a paired delta is about √k/125 for k changed rank-1s; for example, 20 changes have SE ≈ 0.036.

### E4 — Cheap, principled tweaks (only if E1/E2 slip)
- **Test-set uniqueness constraint:** two molecules rarely share a 2D skeleton. On duplicated rank-1 keys, keep the higher posterior at rank 1 and swap the other molecule's rank 1 and 2. Risk: stereoisomers measured separately.
- **Collision-energy-aware spectrum merging** for the forward-model features.

## 4. What we will not do
- More PubChem or COCONUT retrieval channels: they add more candidates of the right formula, and the bottleneck is discrimination.
- Any merge or ranker selected on pooled CV, or on pseudo-tests built from a different stack stage.
- De novo generators trained from scratch (DiffMS, MADGEN): at most 1–9% top-1 on MassSpecGym, and not trainable to that level in 12 days.

## 5. Final-submission policy
Two picks:
1. **Safe:** the best variant whose offline gain holds on all three held-out sets.
2. **Aggressive:** it adds E2 generation.

Ignore public-board differences below ~0.02 when choosing; the private board is the other ~275 molecules.
