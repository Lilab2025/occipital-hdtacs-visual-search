"""Fit the post-stimulation HMM or decode baseline trials with the frozen pre-stimulation model.

Input CSV: participant,condition,file (one regional EEG NPZ per condition and participant).
Paths in the file column are relative to the CSV. Conditions are Active and Sham.
Each NPZ must contain data[trial, region, time] and times in seconds. Region order:
occipital, frontal, central, parietal, temporal. Supply the already preprocessed
125-Hz regional EEG on the complete -1.204 to +1.204 s grid used in the study.
For pre-stimulation decoding, provide the original frozen participant-specific
scalers in a CSV with participant,feature,mean,sd. Feature order is band-major
(theta_4_7, alpha_8_12, beta_13_25) and feature labels use 'band|region'.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from gaussian_hmm import (
    HMMModel, align_state_means, fit_hmm, forward_backward,
    reorder_model, stable_seed, viterbi,
)

from regional_features import load_recordings, standardize


def reference_model(source, period):
    values = json.loads(source.read_text(encoding="utf-8"))[period]
    parameters = {key: np.asarray(value) for key, value in values.items()}
    return HMMModel(n_states=4, seed=0, n_iter=0, converged=True,
                    log_likelihood=np.nan, **parameters)


def post_profiles_from_workbook(path):
    """Read only the final state profiles for naming the four independently fitted states."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from source_data import SourceData
    from regional_features import BANDS, ROI_NAMES

    data = SourceData(path).block("Fig. 5", "Upper schematic: post-stimulation state emission")
    index = pd.MultiIndex.from_product([range(1, 5), [name.split("_")[0] for name in BANDS],
                                        ROI_NAMES], names=["state", "frequency_band", "region"])
    values = data.set_index(index.names, verify_integrity=True).reindex(index).post_emission_mean
    if not np.isfinite(values).all():
        raise ValueError("The workbook must supply all 15 emission means for each of the four states.")
    return values.to_numpy().reshape(4, 15)


def post_model(x, output, reference_means):
    models = []
    for run in range(10):
        model = fit_hmm(x, 4, stable_seed("hmm", 4, run), max_iter=60)
        models.append(model)
        print(f"Initialization {run + 1}/10, log likelihood {model.log_likelihood:.3f}", flush=True)
    table = [(m.seed, m.n_iter, m.converged, m.log_likelihood) for m in models]
    pd.DataFrame(table, columns=["seed", "iterations", "converged", "log_likelihood"]).to_csv(
        output / "initializations.csv", index=False)
    best = reorder_model(max(models, key=lambda m: m.log_likelihood))
    order, correlations = align_state_means(reference_means, best.means)
    pd.DataFrame({"state": np.arange(1, 5), "native_state": order + 1,
                  "profile_r": correlations}).to_csv(output / "alignment.csv", index=False)
    return replace(best, startprob=best.startprob[order], transmat=best.transmat[np.ix_(order, order)],
                   means=best.means[order], variances=best.variances[order])


def summarize(metadata, posterior, paths, period, time_ms):
    rows = []
    for (person, condition), indices in metadata.groupby(["participant", "condition"]).indices.items():
        if period == "post":
            occupancy = posterior[indices][:, time_ms > 0].mean(axis=(0, 1))
            rows.extend((person, condition, state, value) for state, value in enumerate(occupancy, 1))
        else:
            flags = paths[indices] == 1
            previous = np.pad(flags[:, :-1], ((0, 0), (1, 0)), constant_values=False)
            runs = np.count_nonzero(flags & ~previous)
            total_ms = np.count_nonzero(flags) * 16
            rows.append((person, condition, len(indices), runs, total_ms, total_ms / runs if runs else np.nan))
    extra = (["state", "mean_posterior_occupancy"] if period == "post"
             else ["trials", "state2_runs", "state2_total_ms", "mean_state2_dwell_ms"])
    return pd.DataFrame(rows, columns=["participant", "condition", *extra])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("period", choices=["post", "pre"])
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--scalers", type=Path, help="Frozen participant scaling table, required for pre.")
    reference_input = p.add_mutually_exclusive_group(required=True)
    reference_input.add_argument("--reference-models", type=Path, help="External study reference model JSON.")
    reference_input.add_argument("--source-data", type=Path,
                                 help="For post fitting: label states using the emission means in Figure 5.")
    p.add_argument("--save-features", action="store_true",
                   help="Also save the standardized feature tensor needed for the state–dispersion analysis.")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if (args.period == "pre") != (args.scalers is not None):
        p.error("Supply --scalers only for the frozen pre-stimulation model.")
    if args.period == "pre" and args.source_data:
        p.error("Baseline decoding requires --reference-models with all frozen model parameters.")
    time_ms = np.arange(-500, 501, 8) if args.period == "post" else np.arange(4, 501, 16)
    reference = reference_model(args.reference_models, args.period) if args.reference_models else None
    raw, meta = load_recordings(args.manifest, time_ms)
    x, scales = standardize(raw, meta, args.scalers)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.output.is_dir() and any(args.output.iterdir()):
        p.error("Use an empty output directory for this model run.")
    with threadpool_limits(limits=1):
        if args.period == "post":
            means = reference.means if reference is not None else post_profiles_from_workbook(args.source_data)
            model = post_model(x, args.output, means)
        else:
            model = reference
        _, posterior, _, _ = forward_backward(x, model)
        paths, _ = viterbi(x, model)
    scales.to_csv(args.output / "scalers.csv", index=False)
    meta.to_csv(args.output / "trials.csv", index=False)
    summarize(meta, posterior, paths, args.period, time_ms).to_csv(args.output / "participant_metrics.csv", index=False)
    np.savez_compressed(args.output / "model.npz", startprob=model.startprob, transmat=model.transmat,
                        means=model.means, variances=model.variances)
    np.savez_compressed(args.output / "decoding.npz", posterior=posterior, state=paths + 1, time_ms=time_ms)
    if args.save_features:
        np.save(args.output / "features.npy", x, allow_pickle=False)


if __name__ == "__main__":
    main()
