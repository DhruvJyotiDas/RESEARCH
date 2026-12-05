# Panel v4 — fresh labelled holdout (built 2026-12-05, build_panel_v4.py)

Labels: /home/user/data/pseudo_labels_v4.csv (local only). Uploaded to the private dataset dhruvjyoti/casmi26-pseudo-panels/v4:
spectra (pseudo_test.parquet), a CCO sample submission, and exclude_ik14.txt (used only by the run's setup cell to drop
the panel structures' spectra from train.parquet and from the external-library overlay).

## Selection
1. Frame (1,110,126 spectra / 64,465 structures): MassBank-harmonized LC-ESI MS2, the external GNPS-collection library
   (v1's frame), GNPS community CC0 snapshot (2026-11-13), open MassBank/GNPS2/MultiMS2 compilation (2026-10-07),
   MassBank 2026.11 release. MULTIPLEX synthesis-library spectra excluded everywhere.
2. Spectrum checks: competition adducts only; peaks <= precursor + 2 Da, >= 3 peaks; precursor within 20 ppm of the
   structure -> 1,047,787 spectra / 63,180 structures.
3. Structure exclusions by inchikey14: competition train 61,537; MassSpecGym (all folds) 26,220; panels p3/v1/v2/v3
   1,128; MS2DeepScore training/test sets 283 (overlapping) -> 1,000 structures.
4. Exclusion by tautomer-insensitive metric key (stereo / tautomer variants that the metric scores as the same answer):
   train 120, MassSpecGym 12 -> 879. (Every "fresh" Tuebingen-NP, lichen, MIADB, Berkeley and NEO-MSMS structure
   was such a variant of a train structure.)
5. Spectral duplicates (same polarity, precursor within 0.01 Da, cosine >= 0.95 at 0.01 Da on sqrt intensities):
   a molecule is dropped if any of its spectra duplicates a train spectrum (554 molecules), a p3/v1/v2/v3 spectrum (8)
   or a spectrum of another candidate molecule (44). 429,953 train spectra fell inside a query precursor window.
6. Composition: the single synthetic alkylamine-amide family (GNPS-ALKYLAMINES*) capped at 15 % (35 of 117,
   deterministic sample); all 200 other molecules kept.
7. Per molecule <= 6 spectra, one per (adduct, CE/10 bucket); timsTOF instrument label and the competition's median
   base-peak intensity, as in v1/v2.
8. Overlay leak check: of 743 MassBank-harmonized / external-library reference structures sharing a panel formula, 0
   share a panel molecule's metric key under a different inchikey14 (same-inchikey14 references are dropped by the run).

## Result: 235 molecules, 833 spectra
| source family | molecules |
|---|---|
| MassBank 2026.11 new records (Eawag 89, BAFG 19, MSSJ 1) | 109 |
| MultiMS2 NEXUS | 44 |
| GNPS-LIBRARY (community submissions) | 41 |
| GNPS alkylamine amides (synthetic, capped) | 35 |
| DMIM drug metabolites | 5 |
| other | 1 |

NP pathway (NPClassifier labels of the natural-product knowledge table; exact match 9, nearest structure with Morgan-2
Tanimoto >= 0.6: 35): unassigned / non-NP-like 191, shikimates & phenylpropanoids 12, alkaloids 10, fatty acids 9,
terpenoids 8, polyketides 4, amino acids & peptides 1.

Adducts (spectra): [M+H]+ 601, [M-H]- 203, [M-H2O+H]+ 11, [M+Na]+ 7, [M+NH4]+ 6, [M+Cl]- 3, [M-H2O-H]- 2; positive 75 %.
Spectra per molecule: 1: 84, 2: 16, 3: 29, 4: 1, 5: 4, 6: 101 (mean 3.54). Simulator-covered ([M+H]+/[M+Na]+): 210.
Neutral mass median 374 Da (IQR 293-468). Visible competition test, for comparison: 400 molecules, 3.03 spectra per
molecule, 79 % [M+H]+, 81 % positive.

## Limits (read before using any number from v4)
- Chemistry: 81 % of the panel is not natural-product-like (environmental contaminants and transformation products
  from Eawag/BAFG, drugs, synthetic amides). The hidden test is Enveda natural-product chemistry. Non-train natural
  products in public libraries are exhausted: every candidate either is in train / MassSpecGym / an earlier panel, or
  is a stereo/tautomer variant of a train structure. v4 measures generalisation to new, mostly non-NP structures.
- Weight exposure: models trained on competition train or MassSpecGym cannot have seen v4 structures, but third-party
  scorers bundled by V66AG have undocumented training data; MassBank 2026.11 / GNPS 2026 records post-date them.
- Spectral-duplicate exclusion (554 molecules) removes structures with near-identical spectra in train; v4 is
  therefore harder than a panel that keeps isomer look-alikes.
- N = 235: one rank-1 flip moves MRR by 1/235 = 0.0043 (rank 2 -> 1: 0.0021).
