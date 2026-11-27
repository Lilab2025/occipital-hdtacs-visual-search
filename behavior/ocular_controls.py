"""Recompute the six Figure 2d oculomotor and physiological controls."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from eye_cells import CELL, align_events, grouped_values, read_trials, save_models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", required=True, type=Path, help="Trial table linking trial_row to visits and periods")
    parser.add_argument("--eye-trials", required=True, type=Path, help="Eye export with pupil, blink and onset measures")
    parser.add_argument("--saccades", required=True, type=Path, help="Search-window saccade events")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    trials = read_trials(args.trials)
    eye = read_trials(args.eye_trials, ["pupil_post_diam", "pupil_baseline_diam", "blink_rate_hz", "first_saccade_latency_ms"])
    keys = CELL + ["TrialIndex"]
    links = trials[keys].merge(eye[keys], on=keys, how="outer", indicator=True, validate="one_to_one")
    if not links._merge.eq("both").all():
        raise ValueError("Trial keys differ between the trial table and the eye export.")
    columns = {"duration_ms": "Search saccade duration", "amplitude_deg": "Search saccade amplitude",
               "peak_velocity_dps": "Search saccade peak velocity"}
    events = pd.read_csv(args.saccades, usecols=["trial_row", *columns])
    events = align_events(events, trials)

    parts = [grouped_values(events, col, measure, method="median") for col, measure in columns.items()]
    # The eye export contains diameter equivalents for the pre-array and 200–1000 ms post-array windows.
    with np.errstate(divide="ignore", invalid="ignore"):
        eye["pupil_response"] = 100 * (eye.pupil_post_diam / eye.pupil_baseline_diam - 1)
    for col, measure in [("pupil_response", "Pupil response"), ("blink_rate_hz", "Blink rate"),
                         ("first_saccade_latency_ms", "First-saccade onset")]:
        parts.append(grouped_values(eye, col, measure))
    save_models(parts, args.output_dir, "Fig. 2d")


if __name__ == "__main__":
    main()

