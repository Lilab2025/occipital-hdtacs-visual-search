"""Refit the behavioral and ocular models in Figure 2 from participant-by-visit data."""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from patsy import build_design_matrices
from scipy.special import expit
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from source_data import SourceData


PRE = "Pre-stimulation"
DURING = "During stimulation"
POST = "Post-stimulation"
LATENCY = "First fixation on any target"
PROBABILITY = "Attainment within one second"
CELL_TITLE = "Participant-by-visit-by-period source values"
FORMULA = "model_value ~ C(condition) * C(period) * C(sequence) + centered_baseline_covariate"

# Names used in the workbook's model-input and reported-contrast sections.
CONTRAST_NAMES = {
    "Pre-target fixations": "Pre-target fixation count",
    "Pre-target saccades": "Pre-target saccade count",
    "First-landing distance": "First-landing distance to first clicked target",
    PROBABILITY: "Attainment of first clicked target within 1 s",
    "Search saccade duration": "Duration of search saccades",
    "Search saccade amplitude": "Amplitude of search saccades",
    "Search saccade peak velocity": "Peak velocity of search saccades",
}


def aggregate_latency_trials(path):
    """Reconstruct the primary model inputs from five columns of a trial export."""
    columns = ["subject_folder", "visit", "session", "condition", "first_target_fix_latency_ms"]
    raw = pd.read_csv(path, usecols=columns)
    raw = raw.rename(columns={"subject_folder": "participant", "first_target_fix_latency_ms": "value"})
    raw["period"] = raw["session"].str.upper().map(
        {"SES-PRE": PRE, "SES-DUAR": DURING, "SES-POST": POST}
    )
    raw["condition"] = raw["condition"].str.upper().map({"N": "Sham", "T": "Active"})
    raw["value"] = pd.to_numeric(raw["value"], errors="coerce")
    valid = np.isfinite(raw["value"]) & raw["value"].ge(0)
    keys = ["participant", "visit", "condition"]
    cells = raw.loc[valid].groupby(keys + ["period"], as_index=False)["value"].mean()
    if cells["value"].le(0).any():
        raise ValueError("The log-transformed model requires positive cell means.")
    cells["model_value"] = np.log(cells["value"])
    baseline = cells.loc[cells.period.eq(PRE), keys + ["model_value"]].rename(
        columns={"model_value": "baseline"}
    )
    rows = cells.loc[cells.period.isin([DURING, POST])].merge(baseline, on=keys, validate="many_to_one")
    rows["centered_baseline_covariate"] = rows.baseline - rows.baseline.mean()
    first_visits = raw.loc[raw.visit.eq("visit-01") & raw.period.eq(PRE), ["participant", "condition"]]
    first_visits = first_visits.drop_duplicates().rename(columns={"condition": "first_condition"})
    rows = rows.merge(first_visits, on="participant", validate="many_to_one")
    rows["sequence"] = rows.first_condition + " first"
    return rows.assign(measure=LATENCY)


def fit_model(rows):
    data = rows.loc[rows.period.isin([DURING, POST])].copy()
    for name, levels in {
        "condition": ["Sham", "Active"],
        "period": [DURING, POST],
        "sequence": ["Sham first", "Active first"],
    }.items():
        data[name] = pd.Categorical(data[name], categories=levels)
    required = ["participant", "model_value", "centered_baseline_covariate", "condition", "period", "sequence"]
    if data[required].isna().any().any() or data.duplicated(["participant", "period", "condition"]).any():
        raise ValueError("Incomplete or repeated participant-by-condition-by-period model inputs.")
    fit_errors = []
    for method in ("lbfgs", "powell", "cg"):
        try:
            with warnings.catch_warnings(record=True):
                model = smf.mixedlm(FORMULA, data=data, groups=data.participant, re_formula="1")
                result = model.fit(method=method, reml=False, maxiter=3000, disp=False)
        except (ValueError, np.linalg.LinAlgError) as error:
            fit_errors.append(f"{method}: {error}")
            continue
        if result.converged:
            return result
        fit_errors.append(f"{method}: convergence criterion not met")
    raise RuntimeError("Unable to fit mixed model. " + " | ".join(fit_errors))


def contrast(fit, period, measure):
    grid = pd.DataFrame(
        {
            "condition": ["Sham", "Active", "Sham", "Active"],
            "sequence": ["Sham first", "Sham first", "Active first", "Active first"],
            "period": period,
            "centered_baseline_covariate": 0.0,
        }
    )
    design = np.asarray(build_design_matrices([fit.model.data.design_info], grid)[0])
    beta = fit.fe_params
    covariance = fit.cov_params().loc[beta.index, beta.index].to_numpy()
    predicted = design @ beta.to_numpy()
    gradients = design
    if measure == PROBABILITY:
        predicted = expit(predicted)
        gradients = (predicted * (1 - predicted))[:, None] * design
    # Average the active-minus-sham contrast equally over both randomized sequences.
    weights = np.array([-0.5, 0.5, -0.5, 0.5])
    effect = float(weights @ predicted)
    gradient = weights @ gradients
    se = np.sqrt(gradient @ covariance @ gradient)
    p_value = 2 * norm.sf(abs(effect / se))
    low, high = effect - 1.96 * se, effect + 1.96 * se
    if measure == LATENCY:
        # Shortening is positive on the reported scale, so the interval endpoints reverse.
        effect, low, high = -100 * np.expm1([effect, high, low])
    elif measure == PROBABILITY:
        effect, low, high = 100 * np.array([effect, low, high])
    return {"estimate": effect, "ci95_low": low, "ci95_high": high, "two_sided_p": p_value}


def run(workbook, trial_file=None):
    source = SourceData(workbook)
    outputs = []
    for panel in ("Fig. 2a", "Fig. 2b", "Fig. 2c", "Fig. 2d"):
        if panel == "Fig. 2a" and trial_file is not None:
            cells = aggregate_latency_trials(trial_file)
        else:
            cells = source.block(panel, CELL_TITLE)
        reference = source.block(panel, "Adjusted contrast")
        for measure, rows in cells.groupby("measure", sort=False):
            fit = fit_model(rows)
            periods = [DURING, POST] if measure == LATENCY else [POST]
            for period in periods:
                name = CONTRAST_NAMES.get(measure, measure)
                ref = reference.loc[reference.metric.eq(name) & reference.phase.eq(period)]
                if len(ref) != 1:
                    raise ValueError(f"Expected one reference contrast for {name}, {period}.")
                ref = ref.iloc[0]
                stats = contrast(fit, period, measure)
                outputs.append(
                    dict(panel=panel, metric=name, phase=period, n=rows.participant.nunique(),
                         unit=ref.unit, **stats)
                )
                # The already-reported values serve only as a numerical regression check.
                np.testing.assert_allclose(
                    list(stats.values()), [ref[key] for key in stats],
                    atol=5e-5, rtol=1e-6, err_msg=f"{panel}, {name}, {period}",
                )
                if rows.participant.nunique() != int(ref.n):
                    raise ValueError(f"Participant count mismatch for {name}.")
    return pd.DataFrame(outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-data", type=Path, required=True, help="Manuscript Source_Data.xlsx")
    parser.add_argument("--output", type=Path, help="Optional destination CSV for the 13 fitted contrasts")
    parser.add_argument(
        "--latency-trials", type=Path, help="Optional trial-level CSV for the primary fixation-latency model"
    )
    args = parser.parse_args()
    table = run(args.source_data, args.latency_trials)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.output, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()

