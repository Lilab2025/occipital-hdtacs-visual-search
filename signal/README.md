# EEG signal inputs

Run these commands from the repository root with NumPy and pandas installed.

## Whole-head evoked fraction and occipital power (Figures 3 and 4a)

```sh
python -m pip install mne==1.11.0
python analysis/signal/sensor.py --recording ../data/post_cleaned.fif --output-dir ../work/sensors
```

Supply one cleaned post-stimulation FIF or EEGLAB SET recording with the original 101 GSN-HydroCel EEG channel names and 80 annotated search-array onsets containing `STON`. For a split EEGLAB recording, keep the associated FDT beside the SET. The script epochs the sensor signal, resamples to 250 Hz, centers the waveform using −800 to −200 ms and computes two-cycle, 5-Hz Morlet coefficients.

The CSV files contain sensor-level evoked fractions (0–1), baseline-subtracted whole-head values (percentage points), and each trial’s log mean occipital power over 0–800 ms. The recording summary includes the early whole-head mean (0–200 ms) and the across-trial sample SD of log power. The occipital waveform weights the left and right posterior sensor groups equally before calculating power. Continuous EEG cleaning precedes this entry point.

## Regional response dispersion (Figure 4b)

```sh
python analysis/eeg/regional_features.py --manifest ../data/regional_recordings.csv --output-dir ../work/regional
python analysis/signal/dispersion.py --features ../work/regional/features.npz --metadata ../work/regional/trials.csv --output-dir ../work/dispersion
```

The first command extracts the features from two regional EEG recordings per participant. The manifest has columns `participant,condition,visit,file`. Use `Active` and `Sham` for condition. Each relative file names an NPZ with `data` (trial × five regions × 302 samples) and `times` (seconds from −1.204 to +1.204, sampled at 125 Hz). Supply the five calibrated, ERP-subtracted regional signals in the order shown below. If the feature matrix is already available, begin with the second command.

- `features.npz` contains `X` (trials × 163 samples × 15 features) and `times_ms` (−500 to 796 ms in 8-ms steps). The features are ordered first by band (4–7, 8–12, 13–25 Hz), then by region (occipital, frontal, central, parietal, temporal) within each band.
- The original input features are unitless standardized log-amplitude envelopes. They were computed from current-source-density signals after condition-specific ERP subtraction, using fourth-order zero-phase bandpass filters, Hilbert magnitude, natural log with a floor of 1e−12, and Gaussian smoothing (SD 1.5 samples). Each feature was standardized within participant across the two conditions and all 163 time points, then clipped to ±8 SD.
- `trials.csv` contains one row per trial, in the same order as `X`, with columns `sequence_index` (starting at 0), `participant` (a deidentified code), `condition`, `visit`, and `trial_index` (1–80 per visit). Each participant contributes one visit in each condition.

The dispersion script fits the scaling on odd trials and evaluates dispersion on even trials, then reverses the split. It gives dispersion for each fold and the mean for each recording, in training-set root-mean-square units.

