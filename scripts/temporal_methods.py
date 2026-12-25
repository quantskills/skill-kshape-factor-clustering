"""Train-only banded multichannel DTW and shared-lag K-Shape."""
import numpy as np
from scipy.fft import irfft, next_fast_len, rfft

from curve_runtime import Result, zscore_rows


def configure(method, parser):
    if method == 'dtw':
        parser.add_argument('--window', type=int, default=10, help='Sakoe–Chiba radius in Train observations')
        parser.add_argument('--workers', type=int, default=4, help='Numba worker threads')
    else:
        parser.add_argument('--n-init', type=int, default=3)
        parser.add_argument('--max-iter', type=int, default=50)


def dtw_distance_matrix(x, window, workers):
    from numba import config, get_num_threads, njit, prange, set_num_threads

    @njit
    def pair(a, b, w):
        # Slot w+1 is the diagonal (j-i == 0), with one sentinel at either edge.
        prior = np.full(2 * w + 3, np.inf)
        current = np.empty_like(prior)
        prior[w + 1] = 0.0
        for i in range(1, len(a) + 1):
            current[:] = np.inf
            for j in range(max(1, i-w), min(len(b), i+w) + 1):
                slot = w + 1 + j - i
                v0 = a[i-1, 0] - b[j-1, 0]
                v1 = a[i-1, 1] - b[j-1, 1]
                current[slot] = (v0*v0 + v1*v1 + min(prior[slot], prior[slot+1], current[slot-1]))
            prior, current = current, prior
        return np.sqrt(prior[w+1])

    @njit(parallel=True)
    def pairwise(values, w):
        n = len(values)
        matrix = np.zeros((n, n))
        for i in prange(1, n):
            for j in range(i):
                distance = pair(values[i], values[j], w)
                matrix[i, j] = distance
                matrix[j, i] = distance
        return matrix

    if not 1 <= workers <= config.NUMBA_NUM_THREADS:
        raise ValueError(f'workers must be between 1 and {config.NUMBA_NUM_THREADS}')
    previous = get_num_threads()
    set_num_threads(workers)
    try:
        return pairwise(x, window)
    finally:
        set_num_threads(previous)


def shift_zeros(x, lag):
    y = np.zeros_like(x)
    if lag > 0:
        y[lag:] = x[:-lag]
    elif lag < 0:
        y[:lag] = x[-lag:]
    else:
        y[:] = x
    return y


def shape_match(x_fft, x_norm, target, fft_n):
    n_days = len(target)
    # corr(target, x): positive lag moves x to the right to align with target.
    raw = irfft((rfft(target, n=fft_n, axis=0) * x_fft.conj()).sum(axis=2), n=fft_n, axis=1)
    corr = np.concatenate((raw[:, -(n_days - 1):], raw[:, :n_days]), axis=1)
    chosen = corr.argmax(axis=1)
    denom = x_norm * np.linalg.norm(target)
    best = np.divide(corr[np.arange(len(corr)), chosen], denom, out=np.zeros(len(corr)), where=denom > 1e-12)
    return np.clip(1 - best, 0, 2), chosen - (n_days - 1)


def extract_shape(aligned, fallback):
    center = np.zeros_like(fallback)
    for channel in range(aligned.shape[2]):
        block = aligned[:, :, channel].copy()
        block -= block.mean(axis=1, keepdims=True)
        if np.linalg.norm(block) <= 1e-12:
            center[:, channel] = fallback[:, channel]
            continue
        # Leading vector of Q^T S^T S Q via thin SVD; avoids a days × days eigensolve.
        _, _, vt = np.linalg.svd(block, full_matrices=False)
        vector = vt[0]
        center[:, channel] = vector if np.sum(block @ vector) >= 0 else -vector
    return zscore_rows(center[None])[0]


def kshape(x, k, seed, n_init, max_iter):
    n, t, _ = x.shape
    fft_n = next_fast_len(2 * t - 1)
    x_fft = rfft(x, n=fft_n, axis=1)
    norms = np.linalg.norm(x, axis=(1, 2))
    if (norms <= 1e-12).any():
        raise ValueError('K-Shape cannot normalize factors whose IC and spread are both constant')
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        centers = x[rng.choice(n, k, replace=False)].copy()
        previous = None
        for it in range(1, max_iter + 2):
            match = [shape_match(x_fft, norms, c, fft_n) for c in centers]
            distance, lag = (np.stack(part, axis=1) for part in zip(*match))
            labels = distance.argmin(axis=1)
            if len(np.unique(labels)) != k:
                break  # failed initialization, not a fabricated cluster
            objective = float(np.square(distance[np.arange(n), labels]).sum())
            stable = previous is not None and np.array_equal(labels, previous)
            if best is None or objective < best[0] - 1e-12 or (stable and not best[-1] and abs(objective - best[0]) <= 1e-12):
                best = objective, labels.copy(), centers.copy(), min(it, max_iter), stable
            if stable or it > max_iter:
                break
            previous = labels
            for c in range(k):
                members = np.flatnonzero(labels == c)
                aligned = np.stack([shift_zeros(x[j], lag[j, c]) for j in members])
                centers[c] = extract_shape(aligned, centers[c])
    if best is None:
        raise ValueError(f'K-Shape failed to find {k} nonempty clusters in {n_init} restarts')
    objective, labels, centers, steps, stable = best
    if not stable:
        raise ValueError(f'K-Shape did not reach stable assignments in {n_init} restarts and {max_iter} iterations')
    matches = [shape_match(x_fft, norms, center, fft_n) for center in centers]
    center_distance, center_lag = (np.stack(part, axis=1) for part in zip(*matches))
    assigned_distance = center_distance[np.arange(n), labels]
    assigned_lag = center_lag[np.arange(n), labels]
    dist = np.stack([shape_match(x_fft, norms, c, fft_n)[0] for c in x], axis=1)
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist, 0)
    if (not np.isfinite(dist).all() or (dist < -1e-12).any()
            or not np.allclose(dist, dist.T, atol=1e-12, rtol=0)
            or not np.allclose(np.diag(dist), 0.0, atol=1e-12, rtol=0)
            or (dist > 2 + 1e-12).any()):
        raise ValueError('K-Shape produced an invalid shape-distance matrix')
    return labels, centers, dist, objective, steps, assigned_distance, assigned_lag


def fit_temporal(method, data, k, args):
    x = np.ascontiguousarray(zscore_rows(data.values[:, :, :2]))
    params = {'channels': ['IC', 'layer_spread'], 'standardization': 'Train per-factor per-channel z-score'}
    if method == 'dtw':
        from hierarchical_methods import tree_labels
        if args.window < 0:
            raise ValueError('window must be nonnegative')
        w = min(args.window, x.shape[1]-1)
        dist = dtw_distance_matrix(x, w, args.workers)
        labels, tree = tree_labels(dist, k, 'average', precomputed=True)
        params.update(window=w, window_requested=args.window, workers=args.workers, linkage='average',
                      local_cost='squared joint Euclidean', terminal_cost='sqrt accumulated cost')
        return Result(labels, params, distance=dist, arrays={'linkage': tree})
    if args.n_init < 1 or args.max_iter < 1:
        raise ValueError('n-init and max-iter must be positive')
    labels, centers, dist, objective, iterations, assigned_distance, assigned_lag = kshape(
        x, k, args.random_state, args.n_init, args.max_iter)
    params.update(n_init=args.n_init, max_iter=args.max_iter, iterations=iterations, stable_assignments=True,
                  objective=objective, lag='one shared integer lag per IC/spread pair; zero padding; Train only',
                  shape_extraction='dominant eigenvector per channel after shared-lag alignment')
    return Result(labels, params, distance=dist,
                  arrays={'train_shapes': x, 'shape_centroids': centers},
                  fields={'assigned_lag': assigned_lag,
                          'distance_to_shape_centroid': assigned_distance})
