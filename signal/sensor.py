"""Extract 5-Hz evoked fraction and occipital power variability from one cleaned recording."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def epochs_from_recording(source):
    import mne

    readers = {".fif": mne.io.read_raw_fif, ".set": mne.io.read_raw_eeglab}
    reader = readers.get(source.suffix.lower())
    if reader is None:
        raise ValueError("The cleaned continuous recording must be a FIF or EEGLAB SET file.")
    with reader(source, preload=True, verbose="ERROR") as raw:
        raw.pick("eeg")
        events, event_ids = mne.events_from_annotations(raw, verbose="ERROR")
        stimulus_ids = [code for label, code in event_ids.items() if "STON" in label.upper()]
        onset = events[np.isin(events[:, 2], stimulus_ids)]
        onset = onset[np.argsort(onset[:, 0])]
        if len(onset):
            gap = int(round(0.05 * raw.info["sfreq"]))
            onset = onset[np.r_[True, np.diff(onset[:, 0]) > gap]].copy()
        if len(onset) != 80:
            raise ValueError(f"Expected 80 search-array onsets; found {len(onset)}.")
        onset[:, 2] = 1
        epochs = mne.Epochs(
            raw, onset, event_id={"STON": 1}, tmin=-1.5, tmax=2.2, baseline=None,
            preload=True, reject_by_annotation=False, detrend=None, verbose="ERROR",
        )
        if not np.isclose(epochs.info["sfreq"], 250):
            epochs.resample(250, npad="auto", verbose="ERROR")
        return (np.asarray(epochs.get_data(copy=True), dtype=np.float32) * 1e6,
                epochs.times.copy(), epochs.ch_names)


def summarize_sensors(epochs_uv, times_s, channels):
    import mne

    if epochs_uv.shape != (80, 101, len(times_s)) or len(channels) != 101 or len(set(channels)) != 101:
        raise ValueError("Expected 80 trials, 101 unique EEG channels, and matching epoch times.")
    if not np.isfinite(epochs_uv).all() or not np.allclose(np.diff(times_s), 1 / 250):
        raise ValueError("Expected finite, regularly sampled 250-Hz EEG epochs.")
    center = (times_s >= -.8 - 1e-12) & (times_s <= -.2 + 1e-12)
    centered = (epochs_uv - epochs_uv[:, :, center].mean(axis=2, keepdims=True)).astype(np.float32)

    def morlet(series):
        return mne.time_frequency.tfr_array_morlet(
            series, sfreq=250, freqs=[5.0], n_cycles=[2.0], output="complex",
            zero_mean=True, decim=2, n_jobs=1, verbose="ERROR",
        )[:, :, 0, :]

    coeff = morlet(centered)
    times_ms = np.rint(times_s[::2] * 1000).astype(int)
    baseline = (times_ms >= -650) & (times_ms <= -250)
    post = (times_ms >= 0) & (times_ms < 800)
    display = (times_ms >= -200) & (times_ms < 800)
    if not np.array_equal(times_ms[display], np.arange(-196, 800, 8)) or baseline.sum() != 50:
        raise ValueError("Wavelet times do not match the study windows.")
    total = np.mean(abs(coeff) ** 2, axis=0, dtype=np.float64)
    evoked = abs(np.mean(coeff, axis=0)) ** 2
    channel_point_ef = evoked / np.maximum(total, 1e-12)
    whole_head = channel_point_ef.mean(axis=0)
    course = pd.DataFrame({
        "time_ms": times_ms[display],
        "whole_head_ef_change_pp": 100 * (whole_head[display] - whole_head[baseline].mean()),
    })

    def window_fraction(mask):
        return evoked[:, mask].mean(axis=1) / np.maximum(total[:, mask].mean(axis=1), 1e-12)

    post_fraction = window_fraction(post)
    baseline_fraction = window_fraction(baseline)
    sensors = pd.DataFrame({
        "channel": channels, "post_ef": post_fraction, "baseline_ef": baseline_fraction,
        "ef_change_pp": 100 * (post_fraction - baseline_fraction),
    })
    del coeff

    # Equal weights for left and right occipital waveforms before power is calculated.
    positions = mne.channels.make_standard_montage("GSN-HydroCel-129").get_positions()["ch_pos"]
    left = [i for i, ch in enumerate(channels) if ch in positions
            and positions[ch][1] <= -.045 and positions[ch][0] < -.005]
    right = [i for i, ch in enumerate(channels) if ch in positions
             and positions[ch][1] <= -.045 and positions[ch][0] > .005]
    if not left or not right:
        raise ValueError("Left and right occipital sensors are required in the study montage.")
    groups = np.stack([centered[:, ix].mean(axis=1) for ix in (left, right)], axis=1)
    bilateral = groups.mean(axis=1, keepdims=True)
    occipital = morlet(bilateral)[:, 0, :]
    power = np.mean(abs(occipital[:, post]) ** 2, axis=1)
    if np.any(power <= 0):
        raise ValueError("Log-power variability requires positive mean trial power.")
    log_power = np.log(power)
    trials = pd.DataFrame({"trial_index": np.arange(1, len(power) + 1), "log_occipital_power": log_power})
    early = course.loc[course.time_ms.between(0, 199), "whole_head_ef_change_pp"]
    metrics = pd.DataFrame([{
        "whole_head_ef_change_pp": sensors.ef_change_pp.mean(),
        "early_whole_head_ef_change_pp": early.mean(),
        "occipital_log_power_sd": log_power.std(ddof=1),
    }])
    return {"sensor_fractions": sensors, "timecourse": course, "trial_power": trials, "recording_metrics": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, required=True, help="Cleaned post-stimulation FIF or EEGLAB SET")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for four recording-level tables")
    args = parser.parse_args()
    results = summarize_sensors(*epochs_from_recording(args.recording))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, data in results.items():
        data.to_csv(args.output_dir / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()

