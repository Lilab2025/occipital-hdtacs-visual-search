"""Recompute participant-level EEG contrasts and associations for Figures 3–6."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from source_data import SourceData


def paired(frame, left="active", right="sham"):
    difference = (frame[left] - frame[right]).to_numpy(float)
    test = stats.ttest_1samp(difference, 0)
    ci = test.confidence_interval()
    return dict(n=len(difference), estimate=difference.mean(), df=int(test.df),
                statistic=test.statistic, p=test.pvalue, ci_low=ci.low, ci_high=ci.high)


def partial(frame, x, y, controls, ranked=False):
    values = frame[[x, y, *controls]].to_numpy(float)
    if ranked:
        values = stats.rankdata(values, axis=0)
    design = np.column_stack([np.ones(len(frame)), values[:, 2:]])
    residual = values[:, :2] - design @ np.linalg.lstsq(design, values[:, :2], rcond=None)[0]
    r = np.corrcoef(residual.T)[0, 1]
    df = len(frame) - np.linalg.matrix_rank(design) - 1
    t = r * np.sqrt(df / (1 - r * r))
    return dict(n=len(frame), estimate=r, df=df, statistic=t, p=2 * stats.t.sf(abs(t), df))


def paired_rank_intervals(conditions, resamples=None):
    """Bootstrap participants jointly across visits and recompute all ranks in every draw."""
    people = conditions[0].index.sort_values().to_numpy(dtype=str)
    if resamples is None:
        indices = np.random.default_rng(2026102206).integers(len(people), size=(10000, len(people)))
    else:
        with np.load(resamples, allow_pickle=False) as design_file:
            people = design_file["participant"]
            indices = design_file["indices"]
        if (len(np.unique(people)) != len(people)
                or any(set(people) != set(period.index) for period in conditions)
                or indices.dtype.kind not in "ui" or indices.shape != (10000, len(people))
                or indices.min() < 0 or indices.max() >= len(people)):
            raise ValueError("The resampling file must contain 10,000 valid paired draws for this cohort.")
    visits_by_condition = [period.loc[people].to_numpy(float) for period in conditions]
    draws = len(indices)
    samples = np.empty((draws, 2))
    for start in range(0, draws, 500):
        selection = indices[start:start + 500]
        for column, visits in enumerate(visits_by_condition):
            values = visits[selection]
            ranks = stats.rankdata(values[:, :, :3], axis=1)
            design = np.stack([np.ones(selection.shape), ranks[:, :, 2], values[:, :, 3]], axis=2)
            xy = ranks[:, :, :2]
            residual = xy - design @ (np.linalg.pinv(design) @ xy)
            numerator = np.sum(residual[:, :, 0] * residual[:, :, 1], axis=1)
            denominator = np.sqrt(np.prod(np.sum(residual ** 2, axis=1), axis=1))
            samples[start:start + len(selection), column] = numerator / denominator
    contrasts = np.column_stack([samples, samples[:, 0] - samples[:, 1]])
    return np.quantile(contrasts, [0.025, 0.975], axis=0).T


def results(book, resamples=None):
    block = book.block
    rows = []

    def record(panel, measure, result):
        rows.append(dict(panel=panel, measure=measure, **result))

    record("3", "Evoked fraction, active minus sham (percentage points)",
           paired(block("Fig. 3", "Baseline-adjusted"), "active_pp", "sham_pp"))
    record("3d", "Early evoked fraction and fixation-latency benefit (partial Spearman)",
           partial(block("Fig. 3d", "Observed differences"), "mean_ef_active_minus_sham_pp",
                   "latency_benefit_sham_minus_active_ms",
                   ["pre_latency_active_minus_sham_ms", "visit2_indicator_active_minus_sham"],
                   ranked=True))
    record("4a", "Occipital power variability, active minus sham",
           paired(block("Fig. 4a", "Bilateral occipital 5-Hz power variability by participant")))
    record("4b", "Regional dispersion, active minus sham",
           paired(block("Fig. 4b", "Regional amplitude dispersion, 0\u2013800 ms by participant")))
    record("4c", "Power variability and dispersion (partial Pearson)",
           partial(block("Fig. 4c", "Visit-order-adjusted"), "power_active_minus_sham",
                   "dispersion_active_minus_sham", ["active_visit_second"]))
    for state, frame in block("Fig. 5a", "Mean posterior occupancy").groupby("state"):
        record("5a", f"State {state} occupancy, active minus sham (percentage points)", paired(frame))
    record("5d", "State 2 occupancy and dispersion (partial Pearson)",
           partial(block("Fig. 5d", "Posterior occupancy"), "raw_occupancy_difference_fraction",
                   "raw_dispersion_difference", ["active_visit_second"]))
    record("5e", "Power variability, State 2-dominant minus matched other",
           paired(block("Fig. 5e", "Power variability in State"), "state2_dominant", "matched_other"))

    periods = []
    estimates = []
    columns = ["mean_pre_state2_dwell_ms", "post_fixation_latency_ms",
               "pre_fixation_latency_ms", "second_visit"]
    for panel, condition in [("6c", "Active"), ("6d", "Sham")]:
        frame = block("Fig. " + panel, condition + " baseline").set_index("participant", verify_integrity=True).sort_index()
        periods.append(frame[columns])
        estimates.append(partial(frame, columns[0], columns[1], columns[2:], ranked=True))
    if not periods[0].index.equals(periods[1].index):
        raise ValueError("Figure 6 requires both visits from the same participants.")
    intervals = paired_rank_intervals(periods, resamples)
    difference = dict(n=len(periods[0]), estimate=estimates[0]["estimate"] - estimates[1]["estimate"])
    for panel, label, result, (low, high) in zip(
        ("6c", "6d", "6e"), ("Active", "Sham", "Active minus sham"),
        [*estimates, difference], intervals
    ):
        record(panel, f"{label}: baseline dwell and fixation latency (partial Spearman)",
               dict(**result, ci_low=low, ci_high=high))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-data", type=Path, required=True, help="Indexed Source_Data.xlsx")
    parser.add_argument("--resamples", type=Path,
                        help="External figure6_resamples.npz for the exact manuscript bootstrap draws")
    parser.add_argument("--output", type=Path, help="Optional destination CSV")
    args = parser.parse_args()
    table = results(SourceData(args.source_data), args.resamples)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.output, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
