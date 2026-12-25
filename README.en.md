# K-Shape Factor Clustering

[Simplified Chinese](README.md) | English

`skill-kshape-factor-clustering` clusters standardized Train IC and layer-spread curves with a declared two-channel shared-lag shape distance, multiple restarts, iterative shape centers, and real-factor representatives.

## Scope

- Use when normalized temporal shape matters and a common lead/lag is acceptable.
- Requires a regular shared Train calendar; do not use when magnitude or irregular timing is the primary signal.
- IC and spread share one integer lag.
- Alignment, centers, clustering, and selection are Train-only.

## Pipeline

```mermaid
flowchart LR
 A[Train IC / spread] --> B[Audit and orient]
 B --> C[Per-factor channel z-score]
 C --> D[FFT joint cross-correlation]
 D --> E[Shared integer lag]
 E --> F[Zero-padded alignment]
 F --> G[Per-channel SVD center]
 G --> H{Stable labels?}
 H -->|No| D
 H -->|Yes| I[Best stable restart]
 I --> J[Real representatives and receipts]
```

## Shape geometry

For factor/channel:

```text
Z[i,t,c] = (X[i,t,c] - mean_t X[i,t,c]) / std_t(X[i,t,c], ddof=0)
SBD(i,center) = clip(1 - max_lag NCC_joint(i,center,lag), 0, 2)
```

FFT evaluates integer lags jointly across IC and spread. Positive lag moves the factor right. Alignment uses zero padding, not circular wraparound. Each cluster center is extracted per channel from the leading right-singular vector of aligned centered members, with deterministic sign fixing and re-standardization.

Empty-cluster restarts are discarded. At least one restart must reach unchanged assignments within `max_iter`; otherwise the run fails.

## Representatives, parameters, and artifacts

Each factor records assigned shared lag and distance to its shape center. A real representative maximizes 80% robust Train quality plus 20% shape-distance centrality.

Key parameters are curves, repeatable K, `n_init`, `max_iter`, optional manifest, imputation policy, seed, and Train bounds. Artifacts include `ranked_factor_set.json`, `cluster_assignments.csv`, `train_shapes.npy`, `shape_centroids.npy`, `train_distance.npy`, metadata, receipts, and factor order.

## Failure policy, complexity, and limitations

Constant two-channel factors, invalid restart settings, impossible K, empty clusters in every restart, lack of stable assignments, invalid shape distance, failed curve audits, and unsafe outputs are hard failures. Runtime grows with factors, K, Train length, restarts, iterations, FFT matching, and SVD updates. Standardization discards magnitude, and zero padding creates edge effects. This is a declared shared-lag multichannel variant.

See [algorithm details](references/algorithm.md).

## Research disclosure

Record provenance, regular-grid assumption, orientation, shared-lag rule, zero padding, K, restart settings, seed, Train bounds, limitations, and hashes. Outputs are for research and education only.

## Runnable implementation

```bash
python -m pip install -r requirements.txt
python scripts/run_kshape.py \
  --curves /path/to/train_curves.csv \
  --n-clusters 20 \
  --n-init 3 \
  --max-iter 50 \
  --output-dir /path/to/output \
  --train-start 2020-01-01 \
  --train-end 2023-12-31 \
  --random-state 7
python -m pytest -q
```

## Entrypoints and status

- `SKILL.md`: canonical instructions and QuantSkills frontmatter.
- `references/algorithm.md`: shared lag, alignment, centers, convergence.
- `references/protocol.md`: temporal, input-audit, and output contract.
- Catalog `02.factor-selection`; validation `runnable`; license `GPL-3.0-only`.

