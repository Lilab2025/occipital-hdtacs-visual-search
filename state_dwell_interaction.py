"""Figure 6 sensitivity analysis: does the baseline dwell-time slope differ by condition?

Fit post-stimulation fixation latency in milliseconds by OLS. Each condition
has its own intercept and slopes for dwell time, same-visit baseline latency,
and visit period. Each dwell contrast is in ms of fixation latency per 10 ms
of mean baseline State 2 dwell. Inference uses participant-clustered CR2
with an identity working covariance and contrast-specific Satterthwaite df.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


def read_workbook(path):
    from source_data import SourceData

    book = SourceData(path)
    active = book.block("Fig. 6c", "Active baseline mean State 2 dwell")
    sham = book.block("Fig. 6d", "Sham baseline mean State 2 dwell")
    return pd.concat([active.assign(condition="active"), sham.assign(condition="sham")],
                     ignore_index=True)


def fit_interaction(visits):
    """Fit the joint model to one row per participant and condition.

    Required columns: participant, condition (active/sham), second_visit (0/1),
    mean_pre_state2_dwell_ms, pre_fixation_latency_ms, post_fixation_latency_ms.
    Returns the sham slope, active slope, and active-minus-sham interaction.
    """
    numeric = ["second_visit", "mean_pre_state2_dwell_ms", "pre_fixation_latency_ms",
               "post_fixation_latency_ms"]
    data = visits.loc[:, ["participant", "condition", *numeric]].reset_index(drop=True).copy()
    if data["participant"].isna().any() or not data["condition"].isin(["active", "sham"]).all():
        raise ValueError("Expected a participant and active or sham condition for every visit.")
    data[numeric] = data[numeric].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(data[numeric].to_numpy(dtype=float)).all() or (data[numeric[1:]] <= 0).any().any():
        raise ValueError("Expected finite values and positive dwell times and fixation latencies.")
    by_person = data.groupby("participant", sort=False)
    if (data.empty or data.duplicated(["participant", "condition"]).any()
            or not by_person.size().eq(2).all() or not data["second_visit"].isin([0, 1]).all()
            or not by_person["second_visit"].sum().eq(1).all()):
        raise ValueError("Expected one active and one sham visit per participant, one in each period.")

    baseline = data["pre_fixation_latency_ms"]
    baseline_by_condition = baseline.groupby(data["condition"])
    pre = (baseline - baseline_by_condition.transform("mean")) / baseline_by_condition.transform("std")
    dwell = data["mean_pre_state2_dwell_ms"]
    dwell = (dwell - dwell.mean()) / 10
    active = data["condition"].eq("active").astype(float)
    visit = data["second_visit"]
    # The reference condition is sham. All three covariate slopes vary by condition.
    design = np.column_stack([np.ones(len(data)), pre, visit, active, dwell,
                              active * dwell, active * pre, active * visit])
    if not np.isfinite(design).all() or np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError("Both conditions require an estimable baseline, period and dwell effect.")
    outcome = data["post_fixation_latency_ms"].to_numpy(float)
    coefficients = np.linalg.lstsq(design, outcome, rcond=None)[0]
    bread = np.linalg.inv(design.T @ design)
    residual_projection = np.eye(len(data)) - design @ bread @ design.T

    # CR2 weights transform each participant's residual block to the working target.
    weights = []
    for rows in by_person.indices.values():
        block = residual_projection[np.ix_(rows, rows)]
        values, vectors = np.linalg.eigh(block)
        if values.min() <= 1e-10:
            raise ValueError("Singular cluster leverage block in the CR2 adjustment.")
        adjustment = (vectors / np.sqrt(values)) @ vectors.T
        weights.append(residual_projection[:, rows] @ adjustment @ design[rows] @ bread)

    rows = []
    for label, main, interaction in [("sham", 1, 0), ("active", 1, 1), ("active_minus_sham", 0, 1)]:
        contrast = np.array([0, 0, 0, 0, main, interaction, 0, 0])
        scores = np.column_stack([weight @ contrast for weight in weights])
        gram = scores.T @ scores
        df = np.trace(gram) ** 2 / np.sum(gram ** 2)
        se = np.linalg.norm(scores.T @ outcome)
        estimate = contrast @ coefficients
        margin = t.ppf(0.975, df) * se
        rows.append(dict(contrast=label, n_participants=by_person.ngroups, n_visits=len(data),
                         estimate_ms_per_10ms=estimate, se_cr2=se, df_satterthwaite=df,
                         ci95_low=estimate - margin, ci95_high=estimate + margin,
                         p_two_sided=2 * t.sf(abs(estimate / se), df)))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--source-data", type=Path, help="Indexed manuscript Source_Data.xlsx")
    inputs.add_argument("--visits", type=Path, help="Participant-visit CSV with the columns in fit_interaction")
    parser.add_argument("--output", type=Path, help="Optional CSV destination (default: standard output)")
    args = parser.parse_args()
    visits = read_workbook(args.source_data) if args.source_data else pd.read_csv(args.visits)
    results = fit_interaction(visits)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(args.output, index=False)
    else:
        print(results.to_csv(index=False, lineterminator="\n"), end="")


if __name__ == "__main__":
    main()
