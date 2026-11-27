"""Diagonal Gaussian HMM used for the regional EEG analyses."""

from __future__ import annotations

from dataclasses import dataclass
import math
import zlib

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
from sklearn.cluster import MiniBatchKMeans

ROI_NAMES = ("occipital", "frontal", "central", "parietal", "temporal")
BASE_SEED = 20260916
EPS = 1e-12


def stable_seed(*parts: object) -> int:
    text = "|".join(map(str, parts))
    return (BASE_SEED + zlib.crc32(text.encode("utf-8"))) % (2**32 - 1)



@dataclass
class HMMModel:
    n_states: int
    startprob: np.ndarray
    transmat: np.ndarray
    means: np.ndarray
    variances: np.ndarray
    log_likelihood: float
    n_iter: int
    converged: bool
    seed: int


def emission_log_probability(X: np.ndarray, model: HMMModel) -> np.ndarray:
    flat = X.reshape(-1, X.shape[-1]).astype(np.float64, copy=False)
    variances = np.maximum(model.variances, 1e-5)
    inv = 1.0 / variances
    quadratic = (
        (flat * flat) @ inv.T
        - 2.0 * flat @ (model.means * inv).T
        + np.sum(model.means * model.means * inv, axis=1)[None, :]
    )
    normalizer = X.shape[-1] * math.log(2.0 * math.pi) + np.sum(
        np.log(variances), axis=1
    )
    return (-0.5 * (quadratic + normalizer[None, :])).reshape(
        X.shape[0], X.shape[1], model.n_states
    )


def forward_backward(
    X: np.ndarray, model: HMMModel, need_posteriors: bool = True
) -> tuple[float, np.ndarray | None, np.ndarray | None, np.ndarray]:
    log_b = emission_log_probability(X, model)
    n_sequences, length, n_states = log_b.shape
    log_start = np.log(np.maximum(model.startprob, 1e-300))
    log_trans = np.log(np.maximum(model.transmat, 1e-300))
    alpha = np.empty_like(log_b)
    alpha[:, 0, :] = log_start[None, :] + log_b[:, 0, :]
    for t in range(1, length):
        alpha[:, t, :] = log_b[:, t, :] + logsumexp(
            alpha[:, t - 1, :, None] + log_trans[None, :, :], axis=1
        )
    sequence_ll = logsumexp(alpha[:, -1, :], axis=1)
    total_ll = float(sequence_ll.sum())
    if not need_posteriors:
        return total_ll, None, None, sequence_ll

    beta = np.zeros_like(log_b)
    for t in range(length - 2, -1, -1):
        beta[:, t, :] = logsumexp(
            log_trans[None, :, :]
            + log_b[:, t + 1, None, :]
            + beta[:, t + 1, None, :],
            axis=2,
        )
    log_gamma = alpha + beta - sequence_ll[:, None, None]
    gamma = np.exp(log_gamma)
    gamma /= np.maximum(gamma.sum(axis=2, keepdims=True), EPS)
    xi_sum = np.zeros((n_states, n_states), dtype=np.float64)
    for t in range(length - 1):
        log_xi = (
            alpha[:, t, :, None]
            + log_trans[None, :, :]
            + log_b[:, t + 1, None, :]
            + beta[:, t + 1, None, :]
            - sequence_ll[:, None, None]
        )
        xi_sum += np.exp(log_xi).sum(axis=0)
    return total_ll, gamma, xi_sum, sequence_ll


def initialize_hmm(X: np.ndarray, n_states: int, seed: int) -> HMMModel:
    flat = X.reshape(-1, X.shape[-1]).astype(np.float64, copy=False)
    rng = np.random.default_rng(seed)
    sample_size = min(len(flat), 60_000)
    sample_indices = rng.choice(len(flat), size=sample_size, replace=False)
    sample = flat[sample_indices]
    cluster = MiniBatchKMeans(
        n_clusters=n_states,
        random_state=seed,
        n_init=1,
        max_iter=120,
        batch_size=4096,
        reassignment_ratio=0.01,
    )
    labels = cluster.fit_predict(sample)
    means = np.asarray(cluster.cluster_centers_, dtype=np.float64)
    global_variance = np.maximum(sample.var(axis=0, ddof=1), 0.1)
    variances = np.empty_like(means)
    for state in range(n_states):
        local = sample[labels == state]
        variances[state] = (
            np.maximum(local.var(axis=0, ddof=1), 0.05)
            if len(local) >= 20
            else global_variance
        )
    transmat = np.full((n_states, n_states), 0.10 / max(n_states - 1, 1))
    np.fill_diagonal(transmat, 0.90)
    transmat /= transmat.sum(axis=1, keepdims=True)
    return HMMModel(
        n_states=n_states,
        startprob=np.full(n_states, 1.0 / n_states),
        transmat=transmat,
        means=means,
        variances=variances,
        log_likelihood=-np.inf,
        n_iter=0,
        converged=False,
        seed=seed,
    )


def fit_hmm(
    X: np.ndarray,
    n_states: int,
    seed: int,
    max_iter: int,
    tolerance_per_sample: float = 2e-6,
) -> HMMModel:
    model = initialize_hmm(X, n_states, seed)
    flat = X.reshape(-1, X.shape[-1]).astype(np.float64, copy=False)
    flat_squared = flat * flat
    previous = -np.inf
    stable_iterations = 0
    n_observations = flat.shape[0]
    for iteration in range(1, max_iter + 1):
        ll, gamma, xi_sum, _ = forward_backward(X, model, need_posteriors=True)
        assert gamma is not None and xi_sum is not None
        gamma_flat = gamma.reshape(-1, n_states)
        weights = np.maximum(gamma_flat.sum(axis=0), 1e-8)
        means = (gamma_flat.T @ flat) / weights[:, None]
        second = (gamma_flat.T @ flat_squared) / weights[:, None]
        variances = np.maximum(second - means * means, 0.03)
        startprob = gamma[:, 0, :].sum(axis=0) + 1.0
        startprob /= startprob.sum()
        trans_prior = np.ones((n_states, n_states), dtype=float)
        np.fill_diagonal(trans_prior, 4.0)
        transmat = xi_sum + trans_prior
        transmat /= transmat.sum(axis=1, keepdims=True)
        model = HMMModel(
            n_states=n_states,
            startprob=startprob,
            transmat=transmat,
            means=means,
            variances=variances,
            log_likelihood=ll,
            n_iter=iteration,
            converged=False,
            seed=seed,
        )
        if np.isfinite(previous):
            improvement = (ll - previous) / n_observations
            stable_iterations = stable_iterations + 1 if improvement < tolerance_per_sample else 0
            if stable_iterations >= 3:
                model.converged = True
                break
        previous = ll
    final_ll, _, _, _ = forward_backward(X, model, need_posteriors=False)
    model.log_likelihood = final_ll
    return model


def reorder_model(model: HMMModel) -> HMMModel:
    n_regions = len(ROI_NAMES)
    theta = model.means[:, :n_regions].mean(axis=1)
    alpha = model.means[:, n_regions : 2 * n_regions].mean(axis=1)
    beta = model.means[:, 2 * n_regions :].mean(axis=1)
    order = np.lexsort((beta, alpha, theta))
    return HMMModel(
        n_states=model.n_states,
        startprob=model.startprob[order],
        transmat=model.transmat[np.ix_(order, order)],
        means=model.means[order],
        variances=model.variances[order],
        log_likelihood=model.log_likelihood,
        n_iter=model.n_iter,
        converged=model.converged,
        seed=model.seed,
    )


def viterbi(X: np.ndarray, model: HMMModel) -> tuple[np.ndarray, np.ndarray]:
    log_b = emission_log_probability(X, model)
    n_sequences, length, n_states = log_b.shape
    log_start = np.log(np.maximum(model.startprob, 1e-300))
    log_trans = np.log(np.maximum(model.transmat, 1e-300))
    delta = np.empty_like(log_b)
    psi = np.zeros((n_sequences, length, n_states), dtype=np.int16)
    delta[:, 0, :] = log_start[None, :] + log_b[:, 0, :]
    for t in range(1, length):
        candidate = delta[:, t - 1, :, None] + log_trans[None, :, :]
        psi[:, t, :] = np.argmax(candidate, axis=1)
        delta[:, t, :] = log_b[:, t, :] + np.max(candidate, axis=1)
    path = np.zeros((n_sequences, length), dtype=np.int16)
    path[:, -1] = np.argmax(delta[:, -1, :], axis=1)
    sequence_indices = np.arange(n_sequences)
    for t in range(length - 2, -1, -1):
        path[:, t] = psi[sequence_indices, t + 1, path[:, t + 1]]
    scores = np.max(delta[:, -1, :], axis=1)
    return path, scores



def align_state_means(reference: np.ndarray, candidate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    corr = np.corrcoef(reference, candidate)[: len(reference), len(reference) :]
    rows, cols = linear_sum_assignment(-corr)
    ordered_cols = cols[np.argsort(rows)]
    return ordered_cols, corr[np.arange(len(reference)), ordered_cols]
