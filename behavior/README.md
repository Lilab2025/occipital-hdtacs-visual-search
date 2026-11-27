# Visual search and eye movements

Run these scripts from the repository root to reconstruct the Figure 2b–d contrasts from trial and event exports. Each command writes the participant-by-visit model inputs (`model_cells.csv`) and the fitted active-minus-sham contrasts (`contrasts.csv`). The scripts reuse the mixed-model fit and contrast functions in `figure2.py`.

```sh
python analysis/behavior/target_approach.py --trials ../data/trials.csv --fixations ../data/fixations.csv --saccades ../data/saccades.csv --output-dir ../work/approach
python analysis/behavior/search_strategy.py --trials ../data/trials.csv --fixations ../data/fixations.csv --eye-trials ../data/eye_trials.csv --output-dir ../work/strategy
python analysis/behavior/ocular_controls.py --trials ../data/trials.csv --saccades ../data/saccades.csv --eye-trials ../data/eye_trials.csv --output-dir ../work/ocular
```

| Input | Required fields and units |
|---|---|
| Trials | One row per trial. `trial_row` identifies the source row across event files. Keep its original assignment when recoding participants or reordering files. The natural key shared with the eye-trial export is `participant`, `visit`, `condition`, `period`, `TrialIndex`. The approach analysis also reads `initial_hit` (0/1) and `n_search_fixations` (number of fixations starting at or after array onset). |
| Fixations | One row per fixation through first contact with the selected target, or through trial end if it was missed. Supply `trial_row`, `index` (within-trial order), `start_ms` (array-relative, clipped at zero), `distance_px` (to the selected target), `hit` (0/1) and `item` (zero-based nearest item within the AOI radius, or −1). |
| Saccades | One row per saccade overlapping the search window ending at selected-target fixation or trial end. Supply `trial_row`, `duration_ms`, `amplitude_deg`, and `peak_velocity_dps`. |
| Eye trials | Use the natural key above. Search strategy reads `ItemPositions` (list of x/y pairs in pixels relative to screen center, positive y upward), `display_x0`, `display_x1`, `display_y0`, `display_y1`, `AOI1_center_x_px`, `AOI1_center_y_px`, and `aoi_radius_px`. The control analysis reads `first_saccade_latency_ms`, `pupil_baseline_diam`, `pupil_post_diam` (diameter equivalents before array onset and 200–1000 ms afterward), and `blink_rate_hz`. |

The scripts accept the public period/condition labels used in Source Data and the original export labels (`subject_folder`, `session`, `SES-PRE`, `SES-DUAR`, `SES-POST`, `N` and `T`). Visit 1 is coded as `visit-01` or `1`.

**Target approach.** Pretarget fixation and saccade counts use trials in which gaze reached the selected target. First-landing distance uses the first new fixation after array onset and excludes trials already on the target. The one-second attainment denominator includes every trial; the model uses an empirical logit with a 0.5 correction. The estimated probability difference is reported in percentage points.

**Search strategy.** For each transition, random choice samples the other items on that trial’s array. The observed and expected transitions distinguish target, near (within three AOI radii), and far. Excess Jensen–Shannon distance subtracts the finite-sample expectation from 3,000 multinomial draws. The original distance rule retained transitions with unavailable selected-target coordinates in the far category. Stable source trial indices preserve the simulation draw order across participant recodings.

**Ocular controls.** Duration, amplitude, and peak velocity use the median across search-window saccades. First-saccade latency, trial-level percentage pupil change, and blink rate use participant-by-visit-by-period means. Event detection and extraction of the pupil windows and blinks precede these scripts.

