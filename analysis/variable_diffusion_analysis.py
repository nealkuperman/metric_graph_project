"""Analyze snapshots from experiments/gpu_vary_diffusion.cu.

Run from the project root:
    python analysis/variable_diffusion_analysis.py data/variable_diffusion_data

The CSV contents, rather than the filenames, determine each run's diffusion value.
"""

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REQUIRED = {
    "d0", "d1", "d2", "initial_edge", "N", "dt", "step", "time",
    "edge", "local_node", "x", "d", "alpha", "u",
}


def one_value(frame, column, path):
    values = frame[column].unique()
    if len(values) != 1:
        raise ValueError(f"{path}: expected one {column}, found {len(values)}")
    return values[0]


def read_run(path):
    data = pd.read_csv(path)
    missing = REQUIRED - set(data.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if data.empty or data.isna().any().any() or not np.isfinite(data[list(REQUIRED)].to_numpy()).all():
        raise ValueError(f"{path}: empty, missing, or nonfinite data")

    d = [float(one_value(data, f"d{e}", path)) for e in range(3)]
    alpha = [float(one_value(data[data.edge == e], "alpha", path)) for e in range(3)]
    initial_edge = int(one_value(data, "initial_edge", path))
    n = int(one_value(data, "N", path))
    if data.step.min() != 0 or set(data.edge.unique()) != {0, 1, 2}:
        raise ValueError(f"{path}: expected step 0 and edges 0, 1, 2")
    for edge in range(3):
        edge_rows = data[data.edge == edge]
        if not np.allclose(edge_rows.d, d[edge]):
            raise ValueError(f"{path}: edge {edge} diffusion disagrees with d{edge}")

    records = []
    for step, snapshot in data.groupby("step", sort=True):
        time = float(one_value(snapshot, "time", path))
        masses = []
        for edge in range(3):
            nodes = snapshot[snapshot.edge == edge].sort_values("local_node")
            if not np.array_equal(nodes.local_node.to_numpy(), np.arange(n + 1)):
                raise ValueError(f"{path}: incomplete edge {edge} at step {step}")
            masses.append(float(np.trapezoid(nodes.u.to_numpy(), nodes.x.to_numpy())))
        # Edge 0 and 1 should agree if they have equal coefficients and
        # the bump started on edge 2. Compare their full profiles, not just mass.
        u0 = snapshot[snapshot.edge == 0].sort_values("local_node").u.to_numpy()
        u1 = snapshot[snapshot.edge == 1].sort_values("local_node").u.to_numpy()
        records.append({
            "file": path.name, "d2": d[2], "step": int(step), "time": time,
            "mass_edge_0": masses[0], "mass_edge_1": masses[1],
            "mass_edge_2": masses[2], "total_mass": sum(masses),
            "edge_0_1_max_difference": float(np.max(np.abs(u0 - u1))),
        })

    series = pd.DataFrame(records)
    series["total_mass_change"] = series.total_mass - series.total_mass.iloc[0]
    final = series.iloc[-1]
    summary = {
        "file": path.name, "d0": d[0], "d1": d[1], "d2": d[2],
        "alpha0": alpha[0], "alpha1": alpha[1], "alpha2": alpha[2],
        "initial_edge": initial_edge, "N": n, "final_time": final.time,
        "snapshots": len(series), "initial_total_mass": series.total_mass.iloc[0],
        "final_total_mass": final.total_mass,
        "total_mass_change": final.total_mass_change,
        "final_mass_edge_0": final.mass_edge_0,
        "final_mass_edge_1": final.mass_edge_1,
        "final_mass_edge_2": final.mass_edge_2,
        "max_edge_0_1_difference": series.edge_0_1_max_difference.max(),
    }
    return data, series, summary


def make_plots(summary, series, runs, output_dir):
    symmetric_edges = (summary.initial_edge.iloc[0] == 2
                       and np.allclose(summary.d0, summary.d1)
                       and np.allclose(summary.alpha0, summary.alpha1))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    if symmetric_edges:
        ax.plot(summary.d2, summary.final_mass_edge_0, "o-", label="Edges 0 and 1 (equal)")
    else:
        for edge in (0, 1):
            ax.plot(summary.d2, summary[f"final_mass_edge_{edge}"], "o-", label=f"Edge {edge}")
    ax.plot(summary.d2, summary.final_mass_edge_2, "o-", label="Edge 2")
    ax.axhline(1 / 3, color="gray", linestyle=":", label="Continuum equilibrium: 1/3")
    ax.set(xlabel=r"Diffusion coefficient $d_2$", ylabel="Final edge mass (trapezoidal)",
           title=f"Edge masses at t = {summary.final_time.iloc[0]:g}")
    ax.set_xscale("log")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "final_edge_mass_vs_d2.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for d2, group in series.groupby("d2", sort=True):
        ax.plot(group.time, group.total_mass_change, marker=".", label=f"d2={d2:g}")
    ax.set(xlabel="Time", ylabel="Total mass minus initial mass (trapezoidal)",
           title="Mass change during each run")
    ax.grid(alpha=0.3)
    ax.legend(fontsize="small", ncol=2)
    fig.tight_layout()
    fig.savefig(output_dir / "total_mass_change.png", dpi=200)
    plt.close(fig)

    # Show representative final profiles: smallest d2, nearest to 1, largest d2.
    indices = sorted({0, int(np.argmin(abs(summary.d2.to_numpy() - 1))), len(summary) - 1})
    fig, axes = plt.subplots(len(indices), 1, figsize=(7, 3 * len(indices)), squeeze=False)
    for axis, index in zip(axes[:, 0], indices):
        row = summary.iloc[index]
        data = runs[row.file]
        final_step = data.step.max()
        for edge, nodes in data[data.step == final_step].groupby("edge"):
            if symmetric_edges and edge == 1:
                continue
            nodes = nodes.sort_values("local_node")
            label = "Edges 0 and 1 (equal)" if symmetric_edges and edge == 0 else f"Edge {edge}"
            axis.plot(nodes.x, nodes.u, label=label)
        axis.set(title=f"d2={row.d2:g}, t={row.final_time:g}", xlabel="Position x", ylabel="u(x, t)")
        axis.grid(alpha=0.3)
        axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "representative_final_profiles.png", dpi=200)
    plt.close(fig)


def project_root():
    # __file__ is absent when VS Code runs this file as notebook cells.
    source = globals().get("__file__")
    if source and Path(source).name == "variable_diffusion_analysis.py":
        return Path(source).resolve().parents[1]
    for candidate in (Path.cwd(), Path.cwd().parent):
        if (candidate / "data/variable_diffusion_data").is_dir():
            return candidate
    return Path.cwd()


def main(argv=None):
    root = project_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", nargs="?", type=Path,
                        default=root / "data/variable_diffusion_data",
                        help="Directory containing d_*.csv snapshots")
    parser.add_argument("--output-dir", type=Path,
                        default=root / "analysis/figures/variable_diffusion")
    # The notebook kernel's own arguments are not arguments for this analysis.
    if argv is None and "ipykernel" in sys.modules:
        argv = []
    args = parser.parse_args(argv)
    paths = sorted(args.data_dir.glob("d_*.csv"))
    if not paths:
        parser.error(f"No d_*.csv files found in {args.data_dir}")

    runs, series_list, summaries = {}, [], []
    for path in paths:
        data, series, summary = read_run(path)
        runs[path.name] = data
        series_list.append(series)
        summaries.append(summary)
        if not np.isclose(float(path.stem.removeprefix("d_")), summary["d2"]):
            print(f"Filename warning: {path.name} says {path.stem.removeprefix('d_')}, "
                  f"CSV contains d2={summary['d2']:g}")

    summary = pd.DataFrame(summaries).sort_values("d2").reset_index(drop=True)
    series = pd.concat(series_list, ignore_index=True)
    if summary.d2.duplicated().any():
        raise ValueError("Multiple CSV files have the same d2; compare files before plotting")
    for column in ["d0", "d1", "alpha0", "alpha1", "alpha2", "N", "initial_edge", "final_time"]:
        if not np.allclose(summary[column], summary[column].iloc[0]):
            raise ValueError(f"Runs have different {column}; compare like-for-like runs")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_dir / "run_summary.csv", index=False)
    series.to_csv(args.output_dir / "edge_mass_timeseries.csv", index=False)
    make_plots(summary, series, runs, args.output_dir)
    print(summary[["file", "d2", "final_time", "final_mass_edge_0", "final_mass_edge_1",
                   "final_mass_edge_2", "total_mass_change", "max_edge_0_1_difference"]].to_string(index=False))
    print(f"\nSaved tables and figures in {args.output_dir}")


if __name__ == "__main__":
    main()
