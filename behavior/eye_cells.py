"""Shared input alignment, cell aggregation and adjusted contrasts for the eye analyses."""

from pathlib import Path

import numpy as np
import pandas as pd

from figure2 import CONTRAST_NAMES, DURING, POST, PRE, PROBABILITY, contrast, fit_model


CELL = ["participant", "visit", "condition", "period"]
SESSION = {"SES-PRE": PRE, "SES-DUAR": DURING, "SES-POST": POST}
UNITS = {
    "Pre-target fixations": "count", "Pre-target saccades": "count",
    "First-landing distance": "pixels", PROBABILITY: "proportion",
    "Excess Jensen-Shannon distance": "distance",
    "Search saccade duration": "ms", "Search saccade amplitude": "degrees",
    "Search saccade peak velocity": "degrees/s", "First-saccade onset": "ms",
    "Pupil response": "percentage points", "Blink rate": "Hz",
}


def read_trials(path, fields=()):
    """Accept either native or released labels in these eye data exports."""
    headers = pd.read_csv(path, nrows=0).columns
    participant = "participant" if "participant" in headers else "subject_folder"
    period = "period" if "period" in headers else "session"
    columns = [participant, period, "visit", "condition", "TrialIndex", *fields]
    if "trial_row" in headers:
        columns.append("trial_row")
    frame = pd.read_csv(path, usecols=columns).rename(columns={participant: "participant", period: "period"})
    frame["period"] = frame.period.astype(str).map(lambda x: SESSION.get(x.upper(), x))
    frame["condition"] = frame.condition.replace({"T": "Active", "N": "Sham"})
    key = CELL + ["TrialIndex"]
    if (frame[key].isna().any().any() or frame.duplicated(key).any()
            or not frame.period.isin([PRE, DURING, POST]).all()
            or not frame.condition.isin(["Active", "Sham"]).all()):
        raise ValueError("Unexpected visit, condition or period labels, or missing/repeated trial keys.")
    return frame


def align_events(events, trials):
    if trials.trial_row.isna().any() or trials.trial_row.duplicated().any():
        raise ValueError("The trial table needs a unique trial_row for each trial.")
    if not events.trial_row.isin(trials.trial_row).all():
        raise ValueError("An event refers to a trial_row outside the trial table.")
    return events.merge(trials[["trial_row", *CELL]], on="trial_row", validate="many_to_one")


def grouped_values(frame, column, measure, method="mean"):
    clean = frame.loc[np.isfinite(frame[column])]
    values = clean.groupby(CELL)[column].agg([method, "count"]).reset_index()
    values = values.rename(columns={method: "value", "count": "valid_count"})
    return values.assign(measure=measure, model_value=values.value)


def save_models(parts, output_dir, panel):
    cells = pd.concat(parts, ignore_index=True)
    if cells.duplicated(CELL + ["measure"]).any():
        raise ValueError("Each measure must have one value per participant, visit and period.")
    cells["unit"] = cells.measure.map(UNITS)
    first = cells[cells.visit.isin(["visit-01", "1", 1])][["participant", "condition"]].drop_duplicates()
    first["sequence"] = first.condition + " first"
    cells = cells.merge(first[["participant", "sequence"]], on="participant", validate="many_to_one", how="left")
    if cells.sequence.isna().any():
        raise ValueError("Use visit-01 or 1 to identify the first crossover visit.")
    visit_key = ["participant", "visit", "condition", "measure"]
    pre = cells[cells.period.eq(PRE)][visit_key + ["model_value"]].rename(columns={"model_value": "baseline_model_value"})
    cells = cells.merge(pre, on=visit_key, how="left", validate="many_to_one")
    if cells.baseline_model_value.isna().any():
        raise ValueError("Missing a same-visit baseline.")
    follow = ~cells.period.eq(PRE)
    baseline = cells.loc[follow].groupby("measure").baseline_model_value.transform("mean")
    cells.loc[follow, "centered_baseline_covariate"] = cells.loc[follow, "baseline_model_value"] - baseline
    statistics = []
    for measure, rows in cells.groupby("measure", sort=False):
        fit = fit_model(rows)
        unit = "percentage points" if measure == PROBABILITY else UNITS[measure]
        statistics.append(dict(
            panel=panel, metric=CONTRAST_NAMES.get(measure, measure), phase=POST,
            n=rows.participant.nunique(), unit=unit, **contrast(fit, POST, measure),
        ))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cells.to_csv(output_dir / "model_cells.csv", index=False)
    pd.DataFrame(statistics).to_csv(output_dir / "contrasts.csv", index=False)

