# DynCPS-Detect: Research Artifact

**DynCPS-Detect: Decoupling Event Discovery and Sustained Attack Assessment in Smart Grids**

Shiyue Tang (first author) and Jing Li (corresponding author), Member, IEEE — School of Computing and Data Science, Xiamen University Malaysia.

DynCPS-Detect decouples event discovery from sustained attack assessment in IEC 60870-5-104 smart-grid telemetry. Its receiver-side evidence contract distinguishes fresh receipts, valid cached measurements, and observable reporting deadlines. Complementary content and reporting clocks discover events; an independent assessment combines state, visible-peer relationships, and traffic evidence.

This pre-publication research artifact provides algorithm source, selected implementation interfaces, frozen event-disjoint splits, experimental configurations, device and semantic mappings, result records, and supplementary material. It supports independent checks of the archived results and regeneration of the principal numerical tables and experimental figures. Full raw-data replay requires additional implementation modules and dependencies described in [Replay scope](docs/REPLAY_SCOPE.md).

## Quick start

### Verify the experiment archive

Run from the repository root with Python 3.10 or later:

```bash
python scripts/check_integrity.py
python scripts/audit_splits_and_metrics.py
```

The integrity check verifies the file manifest. The standard-library audit checks all 18 outer folds, 54 inner train/validation partitions and the principal archived result summaries. To check the binary row indices as well:

```bash
python -m pip install numpy
python scripts/audit_splits_and_metrics.py --check-npz
```

NPZ verification checks row-index uniqueness, bounds, ownership, train/evaluation disjointness and separate normal reference partitions.

### Regenerate the paper's tables and figures

Generate the numeric panels of Tables II–V and redraw Figs. 3–5 from the supplied result archives using Python 3.10+:

```bash
python scripts/reproduce_tables.py
python scripts/reproduce_figures.py
```

Outputs: `generated/tables/` (seven CSV panels for Tables II–V) and `generated/figures/` (SVG redraws of Figs. 3–5). Use `--output-dir PATH` to select an output directory.

## Key findings

| Metric | Result |
| --- | --- |
| Event discovery under recorded delivery, content only → union | 55/75 → 70/75 |
| Early discovery, within 120 s | 43/75 → 63/75 |
| Normal notifications, content only → union | 204 → 204 (same archived notification times; 81,624 eligible normal seconds) |
| Sustained AUROC, Basic / Semiurban / Rural | 0.7874 / 0.7676 / 0.4656 |
| Lower normal prediction MAE under block loss | 30/30 replays |
| Paired sustained AP / AUROC improvement | 15/30 / 20/30 replays |

The dual-clock union discovers 15 additional attacks while preserving the normal notification times. Consistent normal-prediction gains and mixed sustained-ranking gains establish the distinction between prediction accuracy and attack discrimination. Rural is evaluated on a reserved grid with local fitting; its additional clock, predictor and mechanism analyses are post hoc.

## Repository layout

```text
DynCPS-Detect/
├── README.md
├── LICENSE                             # MIT license
├── CITATION.cff                        # Citation metadata
├── SHA256SUMS.txt                      # File-integrity manifest
├── requirements.txt                   # Archived core timing environment
├── requirements-baselines.txt         # Recorded additional baseline dependencies
├── supplementary/                     # Supplementary material
├── splits/                            # Group manifests, roles and frozen NPZ indices
├── configs/                           # Frozen protocol, thresholds and seed manifests
├── src/                               # Algorithm source and interfaces
│   ├── evidence_contract/
│   ├── dual_clock/
│   ├── subset_adaptive_ridge/
│   └── tier2_fusion/
├── preprocessing/                     # Device/semantic mapping and split-generation reference
├── baselines/                         # Frozen external baseline settings
├── results/                           # Archived result tables and matched replay data
├── data/README.md                     # Official data acquisition and placement guidance
├── docs/REPLAY_SCOPE.md               # Raw-data replay requirements
└── scripts/
    ├── check_integrity.py                # SHA-256 archive verification
    ├── audit_splits_and_metrics.py      # Read-only archive checks
    ├── reproduce_tables.py              # Tables II–V numeric CSV panels
    └── reproduce_figures.py             # Figs. 3–5 vector redraws
```

## Paper-to-source map

Source identifiers: `M1` = content clock; `P2-SC` = reporting clock; `A1` = subset-adaptive ridge/full model; `BRF30` = fixed-ridge comparison.

| Manuscript component | Mathematical role | Source reference |
| --- | --- | --- |
| C1 — Runtime evidence contract (IV-A) | Receipt identity, session validity, fresh receipt $f_v$, valid state $m_v$ (29 s), observable deadline $q_j$ | `src/evidence_contract/reconstruct.py`, `pipeline.py`, `evidence.py` |
| Device and semantic representation | Device registry and IOA mappings for voltage, power, current and reactive power | `preprocessing/` |
| Event-disjoint protocol (V-B, S1) | 209 s pre-guard, 10 s post-guard, merged events, six outer folds (seed 81407), three inner folds | `preprocessing/generate_splits.py`, `configs/boundary_config.json`, `splits/` |
| C2 — Tier 1 discovery (IV-B) | Content and reporting clocks, rising edge and shared 15 s suppression (Eq. 9) | `src/dual_clock/clock_rural.py`, `integration_how08d.py`, `replay_s10.py` |
| Relationship branch (IV-C2) | Visible-subset ridge: $(\Sigma_{OO} + (3/N) I)w_{v\mid O}=\Sigma_{Ov}$ (Eq. 13), versus fixed masked ridge (Eq. 10) | `src/subset_adaptive_ridge/ridge_ee.pyi`, `features_rural.pyi`, `linear_c.py` |
| Tier 2 branches (IV-C1–3) | State $B$, relationship residual $R$, communication $F$ (15 s rolling average) | `src/subset_adaptive_ridge/enriched_b.py`, `physical_ee.py`, `communication_b.py`, `data_c.py` |
| Tier 2 heads and fusion (IV-C4, S2) | Logistic heads: $C\in\{0.0003,0.003,0.03\}$ for B/R; $C=0.003$ for F. Calibration alignment, positive fixed-share sum (1/3 per branch, Eq. 15), 30 s median, 1% and 5% operating targets | `src/tier2_fusion/heads.py`, `ec.py`, `integrate_01_02.pyi`, `integrate_03_rural.py` |
| Runtime (VII-C, S5) | 1 Hz receiver replay, timing and RSS benchmark | `src/tier2_fusion/online.pyi`, `results/supp_timing_s5.csv` |

## Results and experimental protocol

[`results/README.md`](results/README.md) maps the result files to the manuscript. `figure_3_paired_replays.csv` contains all 30 matched site/loss/seed records, and `clock_replays_by_seed.csv` contains the content-only, reporting-only and union policy results.

The underlying Sherlock v3 dataset is described by Wagner et al., ACM CODASPY 2025. Obtain the recordings from the [official dataset project](https://sherlock.wattson.it/getting-started/), and see [`data/README.md`](data/README.md) for placement guidance. [Supplementary Material](supplementary/DynCPS_Detect_Supplementary_Material.pdf) documents the receiver settings, split protocol, baseline hyperparameters and additional diagnostics.

## Reproduction scope and environment

Four modules covering the adaptive predictor, Rural feature projection, integrated replay and online inference are provided as interface declarations (`.pyi`). The `src/` tree preserves the archived research implementations and their original dependencies; the self-contained entry points for this release are the scripts in Quick start. See [`docs/REPLAY_SCOPE.md`](docs/REPLAY_SCOPE.md) for full raw-data replay requirements.

Recorded environments: Windows 11, Python 3.14.2 for the S5 online timing benchmark (`requirements.txt`); Python 3.12.2 and PyTorch 2.10.0 for external baselines (`requirements-baselines.txt`). These dependency manifests document the experimental environments.

## Citation and license

Cite DynCPS-Detect using [`CITATION.cff`](CITATION.cff). The [MIT License](LICENSE) applies to original DynCPS-Detect software and its associated software documentation. Sherlock data retain their [CC BY 4.0 license and attribution](data/README.md); third-party material, the manuscript and supplementary PDF retain their respective rights.
