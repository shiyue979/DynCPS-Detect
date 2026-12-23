# Sherlock v3 dataset

DynCPS-Detect uses Sherlock v3 telemetry from the Basic, Semiurban and Rural grids.

## Official source

Download the exact v3 release from [Zenodo, DOI 10.5281/zenodo.18467070](https://zenodo.org/records/18467070) or consult the [Sherlock dataset project](https://sherlock.wattson.it/download/). The study uses `01-Basic`, `02-Semiurban`, and `03-Rural`.

Dataset attribution: Eric Wagner, Lennart Bader, Konrad Wolsing, and Martin Serror, *Sherlock: A Dataset for Process-aware Intrusion Detection Research on Power Grid Networks*, v3, Zenodo, 2026. The v3 dataset record specifies the [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/). The repository includes Sherlock-derived device/semantic mappings, event records and experimental split indices under the dataset attribution requirements. The original DynCPS-Detect software uses MIT.

## Local placement

Download the raw recordings separately, preserve the original archive structure and keep the recordings outside Git. Example layout:

```text
data/
  sherlock_v3/
    01-Basic/
    02-Semiurban/
    03-Rural.zip  # or the unpacked archive
```

For raw-data replay, configure the historical workspace and preprocessing assets described in [`docs/REPLAY_SCOPE.md`](../docs/REPLAY_SCOPE.md).

The [Quick start](../README.md#quick-start) verifies splits and regenerates results using the repository archives.
