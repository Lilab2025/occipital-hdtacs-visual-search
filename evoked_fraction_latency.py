"""Relate time-resolved changes in whole-scalp 5-Hz evoked fraction to fixation-latency benefit."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from eeg_statistics import partial
from source_data import SourceData


def analyze(courses, behavior):
    grid = courses.pivot(index="participant", columns=["condition", "time_ms"], values="ef_pp")
    change = (grid["Active"] - grid["Sham"]).sort_index(axis=1)
    times = change.columns.to_numpy()
    if not np.array_equal(times, np.arange(-196, 800, 8)):
        raise ValueError("Expected the study's 125 evoked-fraction samples at 8-ms spacing.")
    outcome = "latency_benefit_sham_minus_active_ms"
    covariates = ["pre_latency_active_minus_sham_ms", "visit2_indicator_active_minus_sham"]
    frame = behavior.set_index("participant", verify_integrity=True)[[outcome, *covariates]]
    if set(frame.index) != set(change.index) or frame.isna().any().any() or change.isna().any().any():
        raise ValueError("Time courses and behavioral data must contain complete pairs for the same participants.")
    rows = []

    def test(values, interval, first, last, count):
        frame["ef_change"] = values
        fit = partial(frame, "ef_change", outcome, covariates, ranked=True)
        z = np.arctanh(fit["estimate"])
        half_width = 1.96 / np.sqrt(fit["n"] - len(covariates) - 3)
        low, high = np.tanh([z - half_width, z + half_width])
        rows.append(dict(interval=interval, start_ms=first, stop_ms=last, samples=count,
                         n=fit["n"], rho=fit["estimate"], two_sided_p=fit["p"],
                         fisher_ci95_low=low, fisher_ci95_high=high))

    for time in times:
        test(change[time], "sample", time, time, 1)
    for start in range(-200, 800, 50):
        mask = (times >= start) & (times < start + 50)
        test(change.loc[:, mask].mean(axis=1), "50-ms window", start, start + 50, mask.sum())
    early = (times >= 0) & (times < 200)
    test(change.loc[:, early].mean(axis=1), "early window", 0, 200, early.sum())
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--source-data", type=Path, help="Indexed manuscript Source_Data.xlsx")
    inputs.add_argument("--timecourses", type=Path, help="CSV: participant,condition,time_ms,ef_pp")
    parser.add_argument("--behavior", type=Path, help="CSV with behavioral benefit and both covariates (Figure 3d schema)")
    parser.add_argument("--output", type=Path, help="Optional CSV for all 125 samples and window tests")
    args = parser.parse_args()
    if bool(args.timecourses) != bool(args.behavior):
        parser.error("Use --source-data alone or supply both --timecourses and --behavior.")
    if args.source_data:
        book = SourceData(args.source_data)
        courses = book.block("Fig. 3b", "Individual whole-scalp")
        behavior = book.block("Fig. 3d", "Observed differences")
    else:
        courses = pd.read_csv(args.timecourses, dtype={"participant": str})
        behavior = pd.read_csv(args.behavior, dtype={"participant": str})
    table = analyze(courses, behavior)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.output, index=False)
    print(table.loc[table.interval != "sample"].to_string(index=False))


if __name__ == "__main__":
    main()
