"""Compute the 15 regional log-amplitude features used for response dispersion and state modeling."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal
from scipy.ndimage import gaussian_filter1d

from gaussian_hmm import ROI_NAMES

BANDS = {"theta_4_7": (4, 7), "alpha_8_12": (8, 12), "beta_13_25": (13, 25)}
FEATURES = [f"{band}|{region}" for band in BANDS for region in ROI_NAMES]


def regional_features(data, times, target_ms, smoothing_sd=0):
    if data.ndim != 3 or data.shape[1:] != (5, len(times)) or not np.isfinite(data).all():
        raise ValueError("Expected finite regional data shaped (trials, 5, time).")
    if times.shape != (302,) or not np.allclose(times, np.arange(-1204, 1205, 8) / 1000):
        raise ValueError("Expected 302 regional samples from -1.204 to +1.204 seconds at 125 Hz.")
    sample_ids = np.rint((target_ms - times[0] * 1000) / 8).astype(int)
    parts = []
    for limits in BANDS.values():
        sos = signal.butter(4, limits, btype="bandpass", fs=125, output="sos")
        filtered = signal.sosfiltfilt(sos, np.asarray(data, float), axis=-1)
        amplitude = np.abs(signal.hilbert(filtered, axis=-1))
        log_amplitude = np.log(np.maximum(amplitude, 1e-12))
        if smoothing_sd:
            log_amplitude = gaussian_filter1d(log_amplitude, smoothing_sd, axis=-1, mode="nearest")
        parts.append(log_amplitude[:, :, sample_ids])
    return np.concatenate(parts, axis=1).transpose(0, 2, 1).astype(np.float32)


def load_recordings(manifest, target_ms, smoothing_sd=0):
    records = pd.read_csv(manifest, dtype=str)
    if records.empty or records[["participant", "condition", "file"]].isna().any().any():
        raise ValueError("Every recording needs a participant code, condition and relative file path.")
    if records.duplicated(["participant", "condition"]).any() or records.file.duplicated().any():
        raise ValueError("Supply a different file for each participant and condition.")
    if set(records.condition) != {"Active", "Sham"} or not records.groupby("participant").size().eq(2).all():
        raise ValueError("Supply one Active recording and one Sham recording per participant.")
    metadata, tensors = [], []
    for row in records.itertuples(index=False):
        path = Path(row.file)
        if path.is_absolute():
            raise ValueError("Use file names relative to the manifest directory.")
        with np.load(manifest.parent / path, allow_pickle=False) as data:
            x = regional_features(data["data"], data["times"], target_ms, smoothing_sd)
            trials = data["original_trial_index"] if "original_trial_index" in data else np.arange(1, len(x) + 1)
            if trials.shape != (len(x),) or len(np.unique(trials)) != len(x):
                raise ValueError("Trial indices must be unique within each recording.")
            metadata.extend((row.participant, row.condition, int(trial)) for trial in trials)
            tensors.append(x)
    return np.concatenate(tensors), pd.DataFrame(metadata, columns=["participant", "condition", "trial"])


def standardize(x, metadata, scaler_file):
    scaled = np.empty_like(x)
    scalers = []
    frozen = None
    if scaler_file is not None:
        frozen = pd.read_csv(scaler_file, dtype={"participant": str}).set_index(["participant", "feature"])
        if frozen.index.has_duplicates:
            raise ValueError("Expected one frozen scaler row per participant and feature.")
    for person, indices in metadata.groupby("participant").indices.items():
        local = x[indices].astype(float)
        if frozen is None:
            center = local.mean(axis=(0, 1))
            sd = np.maximum(local.std(axis=(0, 1), ddof=1), 1e-6)
        else:
            rows = frozen.loc[person].loc[FEATURES]
            center, sd = rows["mean"].to_numpy(), rows["sd"].to_numpy()
        if not (np.isfinite(center).all() and np.isfinite(sd).all() and (sd > 0).all()):
            raise ValueError("All centers and scales must be finite and scales must be positive.")
        scaled[indices] = np.clip((local - center) / sd, -8, 8)
        scalers.extend(zip([person] * len(FEATURES), FEATURES, center, sd))
    return scaled, pd.DataFrame(scalers, columns=["participant", "feature", "mean", "sd"])


def main():
    parser = argparse.ArgumentParser(description="Prepare the 15-feature sequences used in Figure 4b.")
    parser.add_argument("--manifest", required=True, type=Path,
                        help="CSV with participant,condition,visit,file; file is a relative recording path")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    records = pd.read_csv(args.manifest, dtype=str)
    visits = records[["participant", "condition", "visit"]]
    if visits.isna().any().any() or not visits.groupby("participant").visit.nunique().eq(2).all():
        parser.error("Each participant requires a distinct visit label for each of the two recordings.")
    times = np.arange(-500, 800, 8)
    raw, trials = load_recordings(args.manifest, times, smoothing_sd=1.5)
    x, _ = standardize(raw, trials, None)
    trials = trials.rename(columns={"trial":"trial_index"}).merge(visits, validate="many_to_one", sort=False)
    trials.insert(0, "sequence_index", np.arange(len(trials)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "features.npz", X=x, times_ms=times, feature_names=np.array(FEATURES))
    trials.to_csv(args.output_dir / "trials.csv", index=False)


if __name__ == "__main__":
    main()


