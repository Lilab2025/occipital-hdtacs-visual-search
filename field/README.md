# Simulated electric field in Figure 1c

The field shown in Figure 1c was obtained with a single T1-weighted anatomical model meshed with CHARM in SimNIBS 4.5.0. SimNIBS 3.2.6 solved the quasi-static finite-element problem. The study mesh is an external input. A different head gives a different spatial field.

## Inputs

Supply a volume mesh in SimNIBS Gmsh format and its matching CHARM `m2m` directory. The native-space cap file at `eeg_positions/EEG10-10_UI_Jurak_2007.csv` must contain the electrode sites Oz, POz, O1, O2 and Iz. The runner uses the coordinates from that head, rounds them to 0.01 mm as in the study session and defines the orientation by a 10 mm offset along the positive native x axis. The five centres and orientation points generated this way reproduce the recorded electrode positions on the study model.

## Run

Use the Python interpreter installed with **SimNIBS 3.2.6** (including its FEM solver). From the repository root:

```sh
python -X utf8 analysis/field/simulate_field.py --head-mesh ../data/head.msh --subject-dir ../data/m2m_head --output ../work/field --check-inputs
python -X utf8 analysis/field/simulate_field.py --head-mesh ../data/head.msh --subject-dir ../data/m2m_head --output ../work/field
```

The first command prepares the mesh and montage in memory. The second writes to a new output directory. The resulting SimNIBS mesh contains the electric field vector `E` and the magnitude `normE` in V/m. These fields describe the spatial distribution at one current amplitude. The 5-Hz waveform is not integrated in time.

The montage uses +2 mA at Oz and −0.5 mA at each return. Each circular contact is 10 mm in diameter with one 5 mm layer. `montage.json` records the individual currents, electrode geometry, scalar conductivities (S/m), channel numbers, solver flags and output fields. The Figure 1c colour scale is provided in the Figure 1 worksheet of the study Source Data. The anatomical mesh and its individual electric-field map are not included in this release.
