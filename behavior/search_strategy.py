"""Reconstruct the distance-state search strategy and its matched random-choice null (Figure 2c)."""

import argparse
from ast import literal_eval
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

from eye_cells import CELL, DURING, POST, PRE, read_trials, save_models


def classify(distance, radius):
    # The ordered states are target, near and far.
    return np.where(distance <= radius, 0, np.where(distance <= 3 * radius, 1, 2))


def transitions(trials, fixations):
    if trials.trial_row.duplicated().any() or not fixations.trial_row.isin(trials.trial_row).all():
        raise ValueError("Mismatched trial and fixation keys.")
    if fixations.duplicated(["trial_row", "index"]).any():
        raise ValueError("Duplicate within-trial fixation index.")
    lookup = trials.set_index("trial_row")
    pieces = []
    for trial, fixes in fixations.sort_values(["trial_row", "index"]).groupby("trial_row"):
        if len(fixes) < 2:
            continue
        row = lookup.loc[trial]
        positions = np.asarray(literal_eval(row.ItemPositions), dtype=float).reshape(-1, 2)
        center = np.array([(row.display_x0 + row.display_x1) / 2, (row.display_y0 + row.display_y1) / 2])
        positions = positions * [1, -1] + center
        target = np.array([row.AOI1_center_x_px, row.AOI1_center_y_px])
        # The original distance coding assigns unavailable selected-target distances to "far".
        item_states = classify(np.linalg.norm(positions - target, axis=1), row.aoi_radius_px)
        states = classify(fixes.distance_px.to_numpy(), row.aoi_radius_px)
        items = fixes.item.to_numpy(dtype=int)
        starts = fixes.start_ms.to_numpy()
        for i, (src, dst) in enumerate(zip(states[:-1], states[1:])):
            if starts[i + 1] <= 0 or src == 0:
                continue
            candidates = np.ones(len(positions), dtype=bool)
            if len(positions) > 1 and 0 <= items[i] < len(positions):
                candidates[items[i]] = False
            q = np.zeros(3)
            if candidates.any():
                for state in item_states[candidates]:
                    q[state] += 1 / candidates.sum()
            else:
                q[2] = 1
            pieces.append((trial, int(src), int(dst), *q))
    columns = ["trial_row", "src", "dst", "q_target", "q_near", "q_far"]
    result = pd.DataFrame(pieces, columns=columns)
    return result.merge(trials[["trial_row", *CELL]], on="trial_row", validate="many_to_one")


def strategy_cells(steps, trials):
    # Use original acquisition-row order, so changing participant codes does not change null draws.
    subject_order = trials.groupby("participant").trial_row.min().rank().astype(int)
    steps = steps.assign(person_order=steps.participant.map(subject_order),
                         phase_order=steps.period.map({DURING: 0, POST: 1, PRE: 2}))
    rng = np.random.default_rng(20260907)
    records = []
    for _, frame in steps.groupby(["person_order", "visit", "phase_order", "condition"], sort=True):
        effect_sum = 0.0
        n_total = 0
        for source in [1, 2]:
            part = frame.loc[frame.src.eq(source)]
            n = len(part)
            if not n:
                continue
            counts = np.bincount(part.dst.to_numpy(), minlength=3)
            observed = (counts + 0.5) / (n + 1.5)
            expected = part[["q_target", "q_near", "q_far"]].sum().to_numpy(float)
            expected = np.clip(expected / expected.sum(), 1e-12, None)
            expected /= expected.sum()
            actual = jensenshannon(observed, expected, base=2)
            null_counts = rng.multinomial(n, expected, size=3000)
            simulated = (null_counts + .5) / (n + 1.5)
            midpoint = (simulated + expected) / 2
            null = np.sqrt(0.5 * np.sum(simulated * np.log2(simulated / midpoint), axis=1)
                           + 0.5 * np.sum(expected * np.log2(expected / midpoint), axis=1))
            effect_sum += n * (actual - null.mean())
            n_total += n
        value = effect_sum / n_total
        records.append(dict(**frame.iloc[0][CELL].to_dict(), measure="Excess Jensen-Shannon distance",
                            value=value, model_value=value, valid_count=n_total))
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", required=True, type=Path, help="Search trial table with stable trial_row")
    parser.add_argument("--fixations", required=True, type=Path, help="Fixation sequence ending at target acquisition or trial end")
    parser.add_argument("--eye-trials", required=True, type=Path, help="Array geometry and selected target center per trial")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    trials = read_trials(args.trials)
    layout_columns = ["ItemPositions", "display_x0", "display_x1", "display_y0", "display_y1",
                      "AOI1_center_x_px", "AOI1_center_y_px", "aoi_radius_px"]
    layout = read_trials(args.eye_trials, layout_columns)
    keys = CELL + ["TrialIndex"]
    trials = trials.merge(layout[keys + layout_columns], on=keys, validate="one_to_one", how="outer", indicator=True)
    required_geometry = [name for name in layout_columns if not name.startswith("AOI1_center")]
    if (not trials._merge.eq("both").all() or trials[required_geometry].isna().any().any()
            or not trials.AOI1_center_x_px.isna().equals(trials.AOI1_center_y_px.isna())):
        raise ValueError("Expected a matching layout and trial key for each trial.")
    fixations = pd.read_csv(args.fixations, usecols=["trial_row", "index", "distance_px", "start_ms", "item"])
    steps = transitions(trials, fixations)
    save_models([strategy_cells(steps, trials)], args.output_dir, "Fig. 2c")


if __name__ == "__main__":
    main()

