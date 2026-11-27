"""Simulate the Figure 1c field using a supplied head mesh and its native cap."""
import argparse
import csv
import json
from pathlib import Path


def cap_positions(path, sites):
    """Read native-space 10-10 electrode centres in mm at the recorded precision."""
    positions = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.reader(stream):
            if len(row) >= 5 and row[0].strip() == "Electrode":
                site = row[4].strip()
                if site in sites:
                    if site in positions:
                        raise ValueError("Duplicate electrode in cap: " + site)
                    positions[site] = [round(float(value), 2) for value in row[1:4]]
    missing = set(sites) - set(positions)
    if missing:
        raise ValueError("Electrodes missing from cap: " + ", ".join(sorted(missing)))
    return positions


def make_session(config, mesh, subject, output):
    import simnibs
    from simnibs import sim_struct

    if simnibs.__version__ != config["solver_version"]:
        raise RuntimeError("This montage uses SimNIBS " + config["solver_version"])
    if not mesh.is_file() or not subject.is_dir():
        raise FileNotFoundError("Provide the tetrahedral head mesh and matching m2m directory.")
    cap = subject / "eeg_positions" / config["eeg_cap_filename"]
    electrodes = config["electrodes"]
    sites = [e["name"] for e in electrodes]
    positions = cap_positions(cap, sites)
    session = sim_struct.SESSION()
    session.fnamehead = str(mesh.resolve())
    session.subpath = str(subject.resolve())
    session.eeg_cap = str(cap.resolve())
    session.pathfem = str(output.resolve())
    session.fields = config["fields"]
    session.open_in_gmsh = False
    session.map_to_surf = session.map_to_fsavg = False
    session.map_to_vol = session.map_to_MNI = False
    montage = session.add_tdcslist()
    channels = [item["channelnr"] for item in electrodes]
    if channels != list(range(1, len(electrodes) + 1)):
        raise ValueError("Electrodes must be in consecutive current-channel order.")
    montage.currents = [item["current_A"] for item in electrodes]
    if abs(sum(montage.currents)) > 1e-12:
        raise ValueError("The electrode currents must sum to zero.")
    montage.anisotropy_type = config["anisotropy_type"]
    montage.solver_options = config["solver_options"]
    for tissue in config["conductivities"]:
        cond = montage.cond[tissue["tag"] - 1]
        cond.value = tissue["value_S_per_m"]
        cond.name = tissue["name"]
    for spec in electrodes:
        electrode = montage.add_electrode()
        for key in ("name", "channelnr", "definition", "shape", "dimensions", "thickness"):
            setattr(electrode, key, spec[key])
        x, y, z = positions[spec["name"]]
        electrode.centre = [x, y, z]
        electrode.pos_ydir = [round(x + 10, 2), y, z]
    return session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head-mesh", required=True, type=Path, help="Gmsh tetrahedral head model")
    parser.add_argument("--subject-dir", required=True, type=Path, help="Matching CHARM m2m directory")
    parser.add_argument("--output", required=True, type=Path, help="New directory for simulation results")
    parser.add_argument("--check-inputs", action="store_true", help="Read the mesh and prepare the montage without running the solver")
    args = parser.parse_args()
    config = json.loads(Path(__file__).with_name("montage.json").read_text(encoding="utf-8"))
    session = make_session(config, args.head_mesh, args.subject_dir, args.output)
    if args.check_inputs:
        session._prepare()  # SimNIBS 3.2.6 mesh, electrode and conductivity setup
        print("Mesh and montage preparation passed.")
        return
    args.output.mkdir(parents=True, exist_ok=False)
    meshes = session.run(cpus=1, allow_multiple_runs=False, save_mat=True)
    for mesh in meshes:
        print(mesh)


if __name__ == "__main__":
    main()
