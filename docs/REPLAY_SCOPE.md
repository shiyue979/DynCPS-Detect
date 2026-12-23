# Raw-data replay requirements

The `src/` tree contains source and interface declarations from the frozen experiments. The executable archive-verification and result-generation tools are in `scripts/`.

## Included assets

- Receiver reconstruction, test eligibility, dual-clock integration, branch features, logistic heads, calibration/fusion and evaluation source.
- Adaptive predictor, local Rural projection, integrated replay and online inference interfaces.
- Frozen row indices, event/group manifests, device and measurement mapping tables, fixed configuration values, archived results and the supplementary implementation settings.

## Pre-publication implementation interfaces

| Interface | Role |
| --- | --- |
| `src/subset_adaptive_ridge/ridge_ee.pyi` | Basic/Semiurban subset-adaptive predictor fitting and evaluation |
| `src/subset_adaptive_ridge/features_rural.pyi` | Rural local fitting and relationship-feature transformation |
| `src/tier2_fusion/integrate_01_02.pyi` | Adaptive prediction, calibration and integrated replay |
| `src/tier2_fusion/online.pyi` | Online receiver inference and timing |

These declarations preserve the archived function and class signatures. Their corresponding implementation bodies remain outside the pre-publication release.

## Source dependencies

Full replay from raw Sherlock recordings requires restoring the original inter-stage dependencies. The following table identifies the principal additional modules and assets:

| Source area | Additional dependencies referenced by the scripts |
| --- | --- |
| Preprocessing / split generation | `splits`, `reconstruct`, original dataset audit manifest and representation data |
| Evidence contract | `study_inputs`, `transfer_study`, `transfer_core`, `replay_performance`, `report_study`, `scan_probe`, `minimal_detector`, original frozen representation assets |
| Dual-clock replay | `report_clock`, `resume_study`, `common`, `reference_coverage`, `s02_shared`, `receipt_perturbations` |
| Ridge and feature projection | `core`, `replay_b`, `evaluate_b`, `inputs`, `normal_inputs_b`, `dynamics`, `probes`, `state_model`, `nonlinear_c` |
| Fusion and assessment | `core`, `eb`, `attribute`, `mechanism`, `valcore`, legacy `integrate` imports, archived run artifacts |

Further dependencies include derived evidence arrays, model banks, per-run calibration artifacts and platform-specific timing utilities. Raw Sherlock recordings, intermediate bundles and trained checkpoints are outside this repository.

`preprocessing/build_representation.py` uses `SHERLOCK_WORKSPACE_DIR` and `LEGACY_PREPROC_DIR` for the original audit/preprocessing directories and requires `jsonschema`. Configure these directories separately from the raw Sherlock archive location.

## Full replay requirements

End-to-end replay requires the four implementation modules, complete source dependency graph, receiver data ingestion, calibration inputs and a clean-environment execution check against the frozen results. The benchmark environments are listed in the [main README](../README.md).
