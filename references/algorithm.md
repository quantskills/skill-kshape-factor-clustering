# Shared-lag two-channel K-Shape algorithm

## 1. Train-only curve representation

Each factor supplies aligned daily IC and layer-spread curves. Train-mean IC determines orientation, then each factor/channel is standardized through time:

```text
Z[i,t,c] = (X[i,t,c] - mean_t X[i,t,c]) / std_t(X[i,t,c], ddof=0)
```

Both channels use one shared integer lag. No alignment may use observations outside the Train calendar.

## 2. Shape distance and alignment

FFT cross-correlation evaluates all integer lags for the joint two-channel curve. The best normalized correlation defines:

```text
SBD(i, center) = clip(1 - max_lag NCC_joint(i, center, lag), 0, 2)
```

Positive lag moves the factor curve right. Alignment uses zero padding rather than circular wraparound, so edge regions contain less information and may affect short samples.

## 3. Shape-center extraction

For each cluster, member curves are aligned with their chosen shared lags. Each channel is centered and its dominant right-singular vector becomes the channel shape. Sign is fixed against aggregate member projection, and the combined center is standardized again.

Multiple seeded restarts choose the lowest squared-distance objective. Empty-cluster restarts are discarded. At least one restart must reach unchanged assignments within `max_iter`; otherwise the run fails rather than publishing an unstable partition.

## 4. Representatives and audit

The Skill saves standardized Train shapes, shape centers, symmetric factor-to-factor shape distance, per-factor assigned lag, distance to assigned shape center, objective, iterations, assignments, hashes, and ranked factor set. Representatives remain original factors chosen by 80% robust Train quality plus 20% shape-distance centrality.

## 5. Complexity and limitations

FFT matching reduces lag search relative to direct convolution, but repeated factor/center matching, alignment, and SVD remain material. The method assumes regular spacing, emphasizes shape rather than magnitude, and uses zero padding. It is a declared multichannel shared-lag K-Shape variant, not an interchangeable implementation of every K-Shape library.

## 6. Implementation map

| File | Responsibility |
|---|---|
| `scripts/run_kshape.py` | CLI entrypoint |
| `scripts/temporal_methods.py` | FFT matching, lag alignment, center extraction, restarts |
| `scripts/curve_runtime.py` | Train audit, quality, real representatives, outputs |
| `tests/test_smoke.py` | determinism, distance invariants, lag fields, convergence parameters |
