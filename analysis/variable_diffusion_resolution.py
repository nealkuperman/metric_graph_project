"""Plot final profiles and differences from the finest grid.

Run from the project root, or run the cells in VS Code.
"""

# %% Load each CSV into a DataFrame, keyed by (d2, N).
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA_DIR = PROJECT_ROOT / "data/variable_diffusion_data"

runs = {}
for path in DATA_DIR.glob("d_*_N_*.csv"):
    frame = pd.read_csv(path)
    d = float(frame["d2"].iloc[0])
    N = int(frame["N"].iloc[0])
    runs[(d, N)] = frame

print(f"Loaded {len(runs)} runs from {DATA_DIR}")


# %% For each d2, overlay the N profiles on three edge panels.
for d in sorted({d for d, N in runs}):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for N in sorted(N for run_d, N in runs if run_d == d):
        frame = runs[(d, N)]
        final = frame[frame["step"] == frame["step"].max()]

        for edge, ax in enumerate(axes):
            values = final[final["edge"] == edge].sort_values("local_node")
            ax.plot(values["x"], values["u"], label=f"N={N}")

    for edge, ax in enumerate(axes):
        ax.set(title=f"Edge {edge}", xlabel="Position x", ylabel="u(x, T)")
        ax.grid(alpha=0.3)
        ax.legend()

    fig.suptitle(f"d2={d:g}, final time T={final['time'].iloc[0]:g}")
    fig.tight_layout()
    plt.show()
    plt.close(fig)


# %% Maximum difference from the finest N, over all three edges and all nodes.
max_errors = {}
edge_max_errors = {}
for d in sorted({d for d, N in runs}):
    N_values = sorted(N for run_d, N in runs if run_d == d)
    finest_N = N_values[-1]
    finest = runs[(d, finest_N)]
    finest_final = finest[finest["step"] == finest["step"].max()]
    reference = {
        edge: finest_final[finest_final["edge"] == edge]
              .sort_values("local_node")["u"].to_numpy()
        for edge in range(3)
    }

    for N in N_values:
        frame = runs[(d, N)]
        final = frame[frame["step"] == frame["step"].max()]
        stride = finest_N // N  # These grids are nested: 4, 8, ..., 128.
        for edge in range(3):
            edge_max_errors[(d, N, edge)] = np.max(np.abs(
                final[final["edge"] == edge].sort_values("local_node")["u"].to_numpy()
                - reference[edge][::stride]
            ))
        max_errors[(d, N)] = max(edge_max_errors[(d, N, edge)] for edge in range(3))

errors = pd.DataFrame(
    [(d, N, value) for (d, N), value in max_errors.items()],
    columns=["d2", "N", "max_difference"],
).sort_values(["d2", "N"])
edge_errors = pd.DataFrame(
    [(d, N, edge, value) for (d, N, edge), value in edge_max_errors.items()],
    columns=["d2", "N", "edge", "max_difference"],
).sort_values(["edge", "N", "d2"])


# %% One plot per d2: maximum difference versus N.
for d, group in errors.groupby("d2"):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(group["N"], group["max_difference"], "o-")
    ax.set_xscale("log", base=2)
    ax.set_xticks(group["N"], labels=group["N"])
    ax.set(xlabel="N (intervals per edge)",
           ylabel="Maximum difference from finest N",
           title=f"d2={d:g}")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plt.show()
    plt.close(fig)


# %% One plot per N: maximum difference versus d2.
for N, group in errors.groupby("N"):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(group["d2"], group["max_difference"], "o-")
    ax.set_xscale("log")
    ax.set(xlabel="Diffusion coefficient d2",
           ylabel="Maximum difference from finest N",
           title=f"N={N}")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plt.show()
    plt.close(fig)


# %% All diffusion values on one error-versus-N plot.
fig, ax = plt.subplots(figsize=(9, 5))
for i, (d, group) in enumerate(errors.groupby("d2")):
    group = group[group["max_difference"] > 0]  # The finest N has zero difference.
    ax.plot(group["N"], group["max_difference"], "o-",
            color=plt.cm.tab20(i), label=f"d2={d:g}")

ax.set_xscale("log", base=2)
ax.set_yscale("log")
plotted_N = sorted(errors.loc[errors["max_difference"] > 0, "N"].unique())
ax.set_xticks(plotted_N, labels=plotted_N)
ax.set(xlabel="N (intervals per edge)",
       ylabel="Maximum difference from finest N",
       title="Final solution difference (N=128 reference)")
ax.grid(which="both", alpha=0.3)
ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize="small")
fig.tight_layout()
plt.show()
plt.close(fig)


# %% Maximum difference versus d2, separately for each edge.
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True, sharey=True)
for edge, ax in enumerate(axes):
    for N, group in edge_errors[edge_errors["edge"] == edge].groupby("N"):
        group = group[group["max_difference"] > 0]  # N=128 is the reference.
        if not group.empty:
            ax.plot(group["d2"], group["max_difference"], "o-", label=f"N={N}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(title=f"Edge {edge}", xlabel="Diffusion coefficient d2")
    ax.grid(which="both", alpha=0.3)

axes[0].set_ylabel("Maximum difference from finest N")
axes[0].legend()
fig.suptitle("Final solution difference by edge (N=128 reference)")
fig.tight_layout()
plt.show()
plt.close(fig)


# %% All grid sizes on one error-versus-d2 plot.
fig, ax = plt.subplots(figsize=(8, 5))
for N, group in errors.groupby("N"):
    group = group[group["max_difference"] > 0]  # N=128 is the reference.
    if not group.empty:
        ax.plot(group["d2"], group["max_difference"], "o-", label=f"N={N}")

ax.set_xscale("log")
ax.set_yscale("log")
ax.set(xlabel="Diffusion coefficient d2",
       ylabel="Maximum difference from finest N",
       title="Final solution difference across grid sizes (N=128 reference)")
ax.grid(which="both", alpha=0.3)
ax.legend()
fig.tight_layout()
plt.show()
plt.close(fig)
