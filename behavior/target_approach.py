"""Estimate the four Figure 2b target-approach effects from trials and fixation sequences."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from eye_cells import CELL, PROBABILITY, grouped_values, read_trials, save_models


def calculate(trials, fixations, saccades):
    if (trials.trial_row.duplicated().any() or not fixations.trial_row.isin(trials.trial_row).all()
            or not saccades.trial_row.isin(trials.trial_row).all()):
        raise ValueError("Mismatched trial and eye-event keys.")
    # Acquisition ends the exported sequence. A hit with no preceding fixation or saccade has count zero.
    target = fixations.loc[fixations.hit.eq(1), ["trial_row", "start_ms"]]
    if target.trial_row.duplicated().any():
        raise ValueError("Fixation sequences must stop at the first selected-target fixation.")
    trials = trials.merge(target.rename(columns={"start_ms": "latency_ms"}), on="trial_row", how="left")
    trials["hit"] = trials.latency_ms.notna()
    hit = trials.loc[trials.hit].copy()
    hit["n_pretarget_fixations"] = hit.trial_row.map(fixations.groupby("trial_row").size()) - 1
    hit["n_saccades"] = hit.trial_row.map(saccades.groupby("trial_row").size()).fillna(0)
    parts = [grouped_values(hit, "n_pretarget_fixations", "Pre-target fixations"),
             grouped_values(hit, "n_saccades", "Pre-target saccades")]

    # The stored first fixation may span array onset. Its start time is clipped to zero.
    # Counting back from the end recovers the first *new* fixation, as in the original extraction.
    ordered = fixations.sort_values(["trial_row", "index"])
    if ordered.duplicated(["trial_row", "index"]).any():
        raise ValueError("Duplicate within-trial fixation index.")
    ordered = ordered.merge(
        trials[["trial_row", *CELL, "initial_hit", "n_search_fixations"]], on="trial_row", validate="many_to_one"
    )
    groups = ordered.groupby("trial_row")
    first_new = groups["index"].transform("size") - ordered.n_search_fixations
    eligible = ordered.initial_hit.eq(0) & ordered.n_search_fixations.ge(1)
    landing = ordered.loc[eligible & groups.cumcount().eq(first_new)]
    parts.append(grouped_values(landing, "distance_px", "First-landing distance"))

    outcomes = trials.assign(attained=trials.hit.eq(1) & trials.latency_ms.le(1000))
    rates = outcomes.groupby(CELL).attained.agg(success_count="sum", valid_count="size").reset_index()
    rates["value"] = rates.success_count / rates.valid_count
    rates["model_value"] = np.log((rates.success_count + .5) / (rates.valid_count - rates.success_count + .5))
    parts.append(rates.assign(measure=PROBABILITY))
    return parts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", required=True, type=Path, help="Trial table identifying initial hits and post-onset fixations")
    parser.add_argument("--fixations", required=True, type=Path, help="Ordered search-window fixation sequence")
    parser.add_argument("--saccades", required=True, type=Path, help="One row per search-window saccade")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    trials = read_trials(args.trials, ["initial_hit", "n_search_fixations"])
    fixations = pd.read_csv(args.fixations, usecols=["trial_row", "index", "distance_px", "start_ms", "hit"])
    saccades = pd.read_csv(args.saccades, usecols=["trial_row"])
    save_models(calculate(trials, fixations, saccades), args.output_dir, "Fig. 2b")


if __name__ == "__main__":
    main()

