# Archived result records

These result records support the manuscript tables, figures and supplementary diagnostics. The archive contains original experiment outputs and the tables used for the final numerical summaries.

## Main figure and table mapping

| File | Role |
| --- | --- |
| `clock_replays_by_seed.csv` | Table II and S2 clock policy results: C (content), P (reporting), OR (union), and separate calibration variants. Rural clock diagnostics are post hoc. |
| `clock_family_by_seed.csv` | Attack-family discovery/early-hit records supporting Table II and S2C. |
| `clock_calibration_budgets.csv` | Archived training notification budget diagnostics used for Supplementary S2. |
| `normal_prediction_by_seed.csv` | Archived normal Confirmation predictor results for within-delivery, common-support and same-receipt comparisons; supports Fig. 3, Table IV(B) and Supplementary S3. |
| `sustained_interventions_by_seed.csv` | Archived full, fixed and branch-removal ranking/activation summaries, with deltas relative to the full score; supports Tables III–V and S4. |
| `within_event_support_summary.csv` | Within-event receipt-age/coverage contrasts supporting Supplementary S3B. |
| `figure_3_paired_replays.csv` | Derived, matched 30-row table joining within-delivery normal MAE to archived fixed/full sustained-ranking records by site and delivery case. Each record includes both scores, deltas, actual eligibility, seed, and the Rural post-hoc marker. |
| `table_II.csv`, `rural_dual_clock_summary.csv` | Original archived event and normal notification summaries; independent cross-check of union results and Rural clock breakdown. |
| `table_III.csv`, `fold_scores_*.csv` | Operational ranking summaries and fold scores for external baselines and detector variants. |
| `figure_3.csv` | Earlier production archive of paired fixed/adaptive ranking differences. |
| `figure_3_mae_01_02.csv`, `figure_3_mae_03_rural.csv` | Earlier MAE records. The complete set of 30 pairs is in `figure_3_paired_replays.csv`. |
| `figure_5.csv`, `event_02_per_event_metrics.csv` | Semiurban DriftOff event 34 trace and archived event-level metrics (Fig. 5). |
| `table_IV_family_and_rural_posthoc.csv`, `rural_communication_weights.csv` | Attack-family and Rural diagnostics from an earlier revision. |
| `table_V_operating_fold_counts.csv` | Selected 216 frozen fold-level counts for Table V(A) and (B): clean adaptive strict/reference operating points and fixed/adaptive strict thresholds under loss25. `added_normal` is normalized from the original `new_normal` (01/02) or `extra_normal` (03) field. |
| `supp_low_fpr_operating.csv` | Operating recall and low-FPR archive, relevant to Table V and supplementary S4. |
| `supp_timing_s5.csv` | Timing and RSS summaries (Supplementary S5 and Fig. S2). |

## Provenance of the revision data

Six source tables come from the REV-03 manuscript archive; the B/C seed tables also match REV-04 byte-for-byte:

| Archived source name | Repository filename |
| --- | --- |
| `A_seed.csv` | `clock_replays_by_seed.csv` |
| `A_family.csv` | `clock_family_by_seed.csv` |
| `budgets.csv` | `clock_calibration_budgets.csv` |
| `B_seed.csv` | `normal_prediction_by_seed.csv` |
| `B2_mean.csv` | `within_event_support_summary.csv` |
| `C_seed.csv` | `sustained_interventions_by_seed.csv` |

`figure_3_paired_replays.csv` selects `support=within` from the B table and `arm=Fixed` from the C table, for `loss25` and `loss75`. The two records are joined by site and case (five archived seeds per site/loss cell). The C table's `auc_full` / `ap_full` columns are the adaptive/full-model scores; the corresponding `auc` / `ap` columns are fixed-ridge scores. The MAE reduction is 100 × (1 − adaptive/fixed); the ranking deltas are adaptive minus fixed. Values retain archived precision. Seeds within each cell share the same underlying attacks.

The Table V counts are a direct selection of archived `01-points.csv`, `02-points.csv` (HOW-S10 final integration) and `03-points.csv` (reserved Rural evaluation). For each grid, clean evaluation pools the six folds; under 25% block loss the script pools all folds within each seed, then gives the five seeds equal weight. The `blind` and `back` columns are eligible and covered silent attack seconds. Added normal activations during known silence use the dedicated `added_normal` counts.

Run `python scripts/reproduce_tables.py` for the seven numeric panels of main-paper Tables II–V, and `python scripts/reproduce_figures.py` for SVG redraws of Figs. 3–5. The baseline-ranking panels and Fig. 4 average original outer-fold results within each delivery case, then average equally over seeds. The generators cross-check those summaries against the archived values.

The audit verifies the complete pairs, reductions, win counts, selected Table II/III and Fig. 5 metrics, and split manifests. Ranking metrics are summarized from recorded fold scores. Mean and win-count comparisons are descriptive.
