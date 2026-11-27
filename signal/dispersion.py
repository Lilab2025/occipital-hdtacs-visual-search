"""Recompute Figure 4 regional response dispersion from the original 15-feature sequences."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def compute(features, times_ms, meta):
    if features.shape != (len(meta), len(times_ms), 15) or not np.isfinite(features).all():
        raise ValueError("Expected finite features of shape (trials, times, 15).")
    if not np.array_equal(meta.sequence_index, np.arange(len(meta))):
        raise ValueError("The metadata rows must match the trial sequence in the feature array.")
    keys = ["participant", "condition", "visit"]
    identity = keys + ["trial_index"]
    if meta[identity].isna().any().any() or meta.duplicated(identity).any():
        raise ValueError("Missing or duplicated trial identifiers.")
    recordings = meta.groupby(keys)
    if not recordings.trial_index.apply(lambda ix: set(ix) == set(range(1, 81))).all():
        raise ValueError("Expected trial indices 1 through 80 for every recording.")
    visits = meta[keys].drop_duplicates().groupby("participant")
    if not (visits.size().eq(2) & visits.condition.nunique().eq(2) & visits.visit.nunique().eq(2)).all():
        raise ValueError("Expected one visit for each of two conditions per participant.")
    post = (times_ms >= 0) & (times_ms < 800)
    if post.sum() != 100 or not np.allclose(np.diff(times_ms), 8):
        raise ValueError("Expected a regular 8-ms grid and 100 samples in the post-array window.")

    rows = []
    for training_parity in (1, 0):
        train = meta.trial_index.to_numpy() % 2 == training_parity
        standardized = np.empty_like(features, dtype=np.float64)
        for _, ix in meta.groupby("participant").indices.items():
            x_train = features[ix[train[ix]]].reshape(-1, 15)
            center = x_train.mean(axis=0)
            scale = x_train.std(axis=0, ddof=1)
            if np.any(scale <= 0):
                raise ValueError("A training feature has zero variance.")
            standardized[ix] = (features[ix] - center) / scale

        training = standardized[train].reshape(-1, 15)
        origin = training.mean(axis=0)
        rms = np.sqrt(np.sum((training - origin) ** 2, axis=1).mean())
        # The original embeddings were stored in single precision and analyzed in double precision.
        embedding = ((standardized - origin) / rms).astype(np.float32)
        for (participant, condition, visit), ix in recordings.indices.items():
            test = embedding[ix[~train[ix]]][:, post].astype(np.float64)
            residual = test - test.mean(axis=0, keepdims=True)
            variance_by_time = np.sum(residual ** 2, axis=(0, 2)) / (len(test) - 1)
            rows.append({
                "participant": participant, "condition": condition, "visit": visit,
                "training_parity": "odd" if training_parity else "even",
                "dispersion": np.sqrt(variance_by_time.mean()),
            })
    folds = pd.DataFrame(rows)
    recording_mean = folds.groupby(keys, as_index=False).dispersion.mean()
    return folds, recording_mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features", type=Path, required=True,
        help="NPZ with X (trial × time × 15 band-envelope features) and times_ms",
    )
    parser.add_argument(
        "--metadata", type=Path, required=True,
        help="CSV: sequence_index (zero-based), participant, condition, visit, trial_index (one-based)",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    meta = pd.read_csv(args.metadata)
    if "participant" not in meta and "subject_id" in meta:
        meta = meta.rename(columns={"subject_id": "participant"})
    with np.load(args.features, allow_pickle=False) as source:
        features = source["X"].astype(np.float64)
        times_ms = source["times_ms"]
    folds, recordings = compute(features, times_ms, meta)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    folds.to_csv(args.output_dir / "dispersion_by_fold.csv", index=False)
    recordings.to_csv(args.output_dir / "recording_dispersion.csv", index=False)


if __name__ == "__main__":
    main()

