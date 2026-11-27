"""Post-stimulation state associations in Figures 5d and 5e."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment

KEYS = ["participant", "condition"]


def state_trials(states_dir):
    trials = pd.read_csv(states_dir / "trials.csv", dtype={"participant": str})[KEYS + ["trial"]]
    if (trials.isna().any().any() or trials.duplicated(KEYS + ["trial"]).any() or
            not trials.groupby("participant").condition.apply(lambda s: set(s) == {"Active", "Sham"}).all()):
        raise ValueError("Expected unique trials and paired Active and Sham recordings.")
    if not all(np.array_equal(np.sort(g.trial), np.arange(1, 81)) for _, g in trials.groupby(KEYS)):
        raise ValueError("Each post-stimulation recording must contain trials 1 through 80.")
    with np.load(states_dir / "decoding.npz", allow_pickle=False) as decoding:
        time_ms = decoding["time_ms"]
        posterior = decoding["posterior"]
    if (time_ms.shape != (126,) or not np.allclose(time_ms, np.arange(-500, 501, 8)) or
            posterior.shape != (len(trials), 126, 4) or not np.isfinite(posterior).all() or
            (posterior < 0).any() or not np.allclose(posterior.sum(axis=2), 1, atol=1e-5)):
        raise ValueError("Expected four posterior probabilities on the post-stimulation -500..500 ms grid.")
    occupancy = posterior[:, time_ms > 0].mean(axis=1, dtype=float)
    trials["dominant_state"] = 1 + occupancy.argmax(axis=1)
    trials["state2_occupancy"] = occupancy[:, 1]
    return trials, time_ms


def pair_trials(recording):
    """Match each State 2-dominant trial once within this recording."""
    group = recording.sort_values("trial").copy()
    state2 = group.loc[group.dominant_state.eq(2), "trial"].to_numpy()
    other = group.loc[group.dominant_state.ne(2), "trial"].to_numpy()
    group["group"] = "unused"
    group["matched_trial"] = pd.Series(pd.NA, index=group.index, dtype="Int64")
    if 0 < len(state2) < len(other):
        distance = np.abs(state2[:, None] - other[None, :])
        blocks = np.abs((state2[:, None] - 1) // 10 - (other[None, :] - 1) // 10)
        cost = 1000 * blocks + distance + 1e-6 * distance**2 + 1e-9 * other[None, :]
        left, right = linear_sum_assignment(cost)
        partners = dict(zip(state2[left], other[right]))
        partners.update(zip(other[right], state2[left]))
        group["matched_trial"] = group.trial.map(partners).astype("Int64")
        group.loc[group.trial.isin(state2), "group"] = "state2_dominant"
        group.loc[group.trial.isin(other[right]), "group"] = "matched_other"
    return group


def recording_coefficients(path):
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as cache:
            return cache["trial_index"], cache["wavelet_times"], cache["analytic_5hz_lr"]

    if not __package__:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from analysis.signal.sensor import epochs_from_recording
    import mne

    eeg, times, channels = epochs_from_recording(path)
    mont = mne.channels.make_standard_montage("GSN-HydroCel-129").get_positions()["ch_pos"]
    center = (times >= -.8 - 1e-12) & (times <= -.2 + 1e-12)
    centered = eeg - eeg[:, :, center].mean(axis=2, keepdims=True)
    hemispheres = []
    for side in [-1, 1]:
        indices = [i for i, ch in enumerate(channels) if ch in mont and
                   mont[ch][1] <= -.045 and side * mont[ch][0] > .005]
        if not indices:
            raise ValueError("Both left and right occipital regions require sensors.")
        hemispheres.append(centered[:, indices].mean(axis=1))
    regional = np.stack(hemispheres, axis=1).astype(np.float32)
    coeff = mne.time_frequency.tfr_array_morlet(
        regional, sfreq=250, freqs=[5.0], n_cycles=[2.0], output="complex",
        zero_mean=True, decim=2, n_jobs=1, verbose="ERROR")[:, :, 0, :]
    return np.arange(1, len(eeg) + 1), times[::2], coeff


def trial_log_power(path):
    trial, times, coeff = recording_coefficients(path)
    window = (times >= 0) & (times <= .5)
    if (times.ndim != 1 or coeff.shape != (80, 2, len(times)) or not np.iscomplexobj(coeff) or
            not np.array_equal(np.sort(trial), np.arange(1, 81)) or
            window.sum() != 63 or not np.allclose(times[window], np.arange(4, 501, 8) / 1000)):
        raise ValueError("Expected 80 trials and bilateral 5-Hz coefficients at 4..500 ms in 8-ms bins.")
    power = np.mean(np.abs(coeff[:, :, window].mean(axis=1))**2, axis=1)
    if not np.isfinite(power).all() or not (power > 0).all():
        raise ValueError("Mean bilateral power must be finite and positive for every trial.")
    return pd.Series(np.log(power), index=trial)


def matched_power(trials, manifest):
    files = pd.read_csv(manifest, dtype={"participant": str}).set_index(KEYS)
    cells = trials.groupby(KEYS)
    if (files.index.has_duplicates or set(files.index) != set(cells.groups) or
            files.file.isna().any() or files.file.duplicated().any()):
        raise ValueError("Supply one distinct coefficient file or cleaned recording for each participant and condition.")
    rows, counts = [], []
    for (person, condition), recording in cells:
        relative = Path(files.loc[(person, condition), "file"])
        if relative.is_absolute():
            raise ValueError("Use recording paths relative to the manifest.")
        group = pair_trials(recording)
        group["log_power_0_500"] = group.trial.map(trial_log_power(manifest.parent / relative))
        rows.append(group)
        n_state2 = int(group.dominant_state.eq(2).sum())
        n_matched = int(group.group.eq("matched_other").sum())
        counts.append((person, condition, n_state2, len(group) - n_state2, n_matched))
    counts = pd.DataFrame(counts, columns=KEYS + ["n_state2", "n_other", "matched_pairs"])
    people = counts.loc[counts.matched_pairs.ge(10)].groupby("participant").size()
    cohort = people[people.eq(2)].index
    counts["included"] = counts.participant.isin(cohort)
    grouped = pd.concat(rows, ignore_index=True)
    selected = grouped[grouped.participant.isin(cohort) & grouped.group.ne("unused")]
    if len(cohort) < 2:
        raise ValueError("Fewer than two participants have at least ten matched pairs in both visits.")
    sd = selected.groupby(KEYS + ["group"]).log_power_0_500.agg(["size", "std"]).reset_index()
    values = sd.groupby(["participant", "group"])["std"].mean().unstack()
    delta = values.state2_dominant - values.matched_other
    test = stats.ttest_rel(values.state2_dominant, values.matched_other)
    half = stats.t.ppf(.975, len(delta) - 1) * stats.sem(delta)
    result = dict(n=len(delta), state2_mean=values.state2_dominant.mean(), other_mean=values.matched_other.mean(),
                  difference=delta.mean(), ci_low=delta.mean() - half, ci_high=delta.mean() + half,
                  t=test.statistic, df=len(delta) - 1, p=test.pvalue)
    return result, {"matching_counts": counts, "matched_trials": selected,
                    "recording_variability": sd, "participant_variability": values.reset_index()}


def occupancy_dispersion(trials, time_ms, features_path, visits):
    x = np.load(features_path, mmap_mode="r", allow_pickle=False)
    if x.shape != (len(trials), len(time_ms), 15) or not np.isfinite(x).all():
        raise ValueError("Expected the row-aligned standardized post-stimulation HMM feature tensor.")
    flat = x.reshape(-1, 15).astype(float)
    center = flat.mean(axis=0)
    eigenvalues, vectors = np.linalg.eigh(np.cov(flat, rowvar=False))
    basis = vectors[:, np.argsort(eigenvalues)[::-1]][:, :5]
    rows = []
    for (person, condition), idx in trials.groupby(KEYS).indices.items():
        scores = (x[idx][:, time_ms > 0].astype(float) - center) @ basis
        residual = scores - scores.mean(axis=0, keepdims=True)
        radius = np.sqrt(np.sum(residual**2) / (scores.shape[1] * (len(idx) - 1)))
        rows.append((person, condition, trials.iloc[idx].state2_occupancy.mean(), radius))
    recordings = pd.DataFrame(rows, columns=KEYS + ["state2_occupancy", "pca_dispersion"])
    wide = recordings.pivot(index="participant", columns="condition", values=["state2_occupancy", "pca_dispersion"])
    change = wide.xs("Active", level="condition", axis=1) - wide.xs("Sham", level="condition", axis=1)
    order = pd.read_csv(visits, dtype={"participant": str}).set_index("participant").active_visit_second
    if (order.index.has_duplicates or set(order.index) != set(change.index) or set(order.unique()) != {0, 1}):
        raise ValueError("Provide one binary active_visit_second value for every participant, with both orders represented.")
    change["active_visit_second"] = order
    design = np.column_stack([np.ones(len(change)), change.active_visit_second])
    values = np.column_stack([change.state2_occupancy * 100, change.pca_dispersion])
    adjusted = values - design @ np.linalg.lstsq(design, values, rcond=None)[0]
    change["adjusted_occupancy_difference_pp"], change["adjusted_dispersion_difference"] = adjusted.T
    if len(change) < 4 or np.any(np.std(adjusted, axis=0) == 0):
        raise ValueError("Partial correlation requires at least four participants and nonconstant residuals.")
    r = stats.pearsonr(adjusted[:, 0], adjusted[:, 1]).statistic
    df = len(change) - 3
    t = r * np.sqrt(df / (1 - r**2))
    return dict(n=len(change), partial_r=r, df=df, t=t, p=2 * stats.t.sf(abs(t), df)), {
        "recording_dispersion": recordings, "participant_changes": change.reset_index()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="analysis", required=True)
    power = sub.add_parser("matched-power", help="Fig. 5e, matched trial power variability")
    power.add_argument("--manifest", type=Path, required=True, help="CSV: participant,condition,file (relative paths)")
    dispersion = sub.add_parser("dispersion", help="Fig. 5d, five-PC dispersion and occupancy")
    dispersion.add_argument("--features", type=Path, required=True, help="Standardized post model features.npy")
    dispersion.add_argument("--visits", type=Path, required=True, help="CSV: participant,active_visit_second (0/1)")
    for parser in [power, dispersion]:
        parser.add_argument("--states-dir", type=Path, required=True, help="Post model outputs: trials.csv and decoding.npz")
        parser.add_argument("--output", type=Path, help="Optional directory for intermediate tables and the test")
    args = p.parse_args()
    trials, time_ms = state_trials(args.states_dir)
    if args.analysis == "matched-power":
        result, tables = matched_power(trials, args.manifest)
    else:
        result, tables = occupancy_dispersion(trials, time_ms, args.features, args.visits)
    summary = pd.DataFrame([result])
    print(summary.to_string(index=False))
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        for name, table in {**tables, "statistics": summary}.items():
            table.to_csv(args.output / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
