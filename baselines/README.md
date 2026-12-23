# Baseline configurations

Table III and Fig. 4 compare DynCPS-Detect with GeCo, GDN, MLP and TabM. `baseline_configs.json` records the matched experiment settings. Supplementary Section S5 specifies training, preprocessing, scoring and selection.

## Matched evaluation

All methods share the same event-disjoint evaluation groups and receiver delivery realizations: recorded delivery, 25% and 75% block loss with seeds 11, 23, 37, 53, 71, uniform 5 s delay, and jitter (seed 26091). Each method retains its specified evidence gates and inputs.

| Baseline | Type | Key recorded settings |
| --- | --- | --- |
| GeCo | Normal-trained linear residual and CUSUM | k=0; epsilon=1e-10 |
| GDN | Graph Deviation Network | embeddings 64; history 50 s; 30 neighbors; stride 10; batch 8; fifth epoch; Adam lr 0.001; seed 5 |
| MLP | Supervised multilayer perceptron | three blocks of width 256; dropout 0.1; AdamW lr 0.002; up to 12 epochs; seed 42 |
| TabM | Parameter-sharing tabular ensemble | 32 members; same width/dropout/optimizer as MLP; up to three epochs; seed 42; TabM 0.0.3 |

MLP and TabM select the earliest epoch maximizing mean sustained AUROC across the three inner folds before outer refitting. The repository provides configurations and [recorded results](../results/README.md). For environment and source dependencies, see [`requirements-baselines.txt`](../requirements-baselines.txt) and [`docs/REPLAY_SCOPE.md`](../docs/REPLAY_SCOPE.md).
