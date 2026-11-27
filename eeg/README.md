# Regional EEG state models

`state_model.py` starts from calibrated regional EEG after the study's artifact cleaning, current-source-density transform, broadband filtering and trial-averaged response subtraction. Supply these external inputs for each stimulation period. The numerical Source Data workbook contains participant summaries and plotted values.

## Recording inputs

Create a CSV with columns `participant,condition,file`. Each row names one recording, using a path relative to the CSV. For the original post-stimulation fit, keep the original participant order, then visit order, with trials in acquisition order. The random initializations sample rows from the concatenated trial sequences.

```csv
participant,condition,file
P001,Sham,recordings/visit1.npz
P001,Active,recordings/visit2.npz
```

Each NPZ contains `data` (trials × five regions × 302 time samples) and `times` (seconds, from −1.204 to +1.204 in 0.008-s steps). Region order is occipital, frontal, central, parietal, temporal. Optional `original_trial_index` preserves trial numbers after exclusion. The program extracts theta (4–7 Hz), alpha (8–12 Hz) and beta (13–25 Hz) log amplitudes at each region.

## Post-stimulation fit (Fig. 5)

From the repository root, run

```sh
python analysis/eeg/state_model.py post --manifest ../data/post/recordings.csv --source-data ../data/Source_Data.xlsx --save-features --output ../work/post
```

The program standardizes features within participant across both conditions, fits the shared four-state diagonal Gaussian HMM at −500 to +500 ms, and selects the highest likelihood across the original ten initializations (up to 60 EM iterations each). It labels the fitted states by matching their emission profiles to Figure 5 in the workbook and computes participant occupancy from posterior probabilities at 4–500 ms. Alternatively, pass the historical reference atlas using `--reference-models` to follow the original label-assignment procedure.

## Pre-stimulation decoding (Fig. 6)

```sh
python analysis/eeg/state_model.py pre --manifest ../data/pre/recordings.csv --scalers ../data/pre/frozen_scalers.csv --reference-models ../data/reference_models.json --output ../work/pre
```

Supply the frozen participant-specific scales from the original pre-stimulation atlas. The CSV columns are `participant,feature,mean,sd`. Feature names join a band (`theta_4_7`, `alpha_8_12`, `beta_13_25`) and region (`occipital`, `frontal`, `central`, `parietal`, `temporal`) with a vertical bar, for example `theta_4_7|occipital`. The program uses the original frozen pre-stimulation model and decodes the 4–500-ms interval in 16-ms bins. For each participant and condition, it divides total time in State 2 by the number of State 2 runs across trials. Runs end at trial boundaries.

Use a new or empty working folder. The external `reference_models.json` has top-level keys `pre` and `post`. Each contains `startprob` (4), `transmat` (4 × 4), `means` and `variances` (4 × 15). Post-stimulation fitting uses the reference emission profiles to align the state labels. Baseline decoding uses all four frozen parameter arrays.

## Post-stimulation state associations (Figs. 5d and 5e)

```sh
python analysis/eeg/post_state_associations.py dispersion --states-dir ../work/post --features ../work/post/features.npy --visits ../data/visits.csv
python analysis/eeg/post_state_associations.py matched-power --states-dir ../work/post --manifest ../data/occipital_recordings.csv
```

The dispersion analysis uses the first five principal components of the standardized post-stimulation features. The visit CSV has one row per participant and columns `participant,active_visit_second` (0 or 1). The matched-power analysis uses each trial's mean posterior probability at 4–500 ms to determine its dominant state. Within each recording, each eligible State 2-dominant trial is matched to one other trial by trial block and position. The paired analysis requires at least ten trials per group in both visits. Its manifest has columns `participant,condition,file`; files can be cleaned FIF/SET recordings or NPZs with `trial_index`, `wavelet_times` (seconds) and `analytic_5hz_lr` (complex coefficients, trial × left/right × time). The 0–500-ms power window is specific to this state comparison.
