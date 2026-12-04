#%%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import load_data as ld

SAVE_DIR = ld.Path(__file__).resolve().parent / "figures"

def plot_total_runtime_vs_N(gpu_summary, cpu_summary, save = False):
    """
    Plot the total runtime vs N

    The expected runtime should scale as N^4
    runtime = (cost per step) x (number of steps)
            = (     N^2     ) x (      N^2      )
            = N^4
    Calc for theoretical line
    assume t(N) = C N^4
    get t_max for N_max
    C = t_max / N_max^4
    then t(N) = (t_max / N_max^4) * N^4
            = t_max * (N / N_max)^4
    """

    fig, ax = plt.subplots(figsize=(6, 4.5))

    # plot GPU and CPU results
    for f, g in gpu_summary.groupby("dt_factor"):
        ax.errorbar(g["N"], g["gpu_wall_ms_mean"], yerr=g["gpu_wall_ms_std"],
                    marker=markers[f], capsize=3, label=rf"GPU, dt = {f} $h^2$")
    for f, c in cpu_summary.groupby("dt_factor"):
        ax.errorbar(c["N"], c["cpu_ms_mean"], yerr=c["cpu_ms_std"],
                    marker=markers[f], linestyle="--", capsize=3, label=rf"CPU, dt = {f} $h^2$")

    gpu_max_wall_ms = gpu_summary["gpu_wall_ms_mean"].max()
    N_ref = np.array([gpu_summary["N"].min(), gpu_summary["N"].max()])
    ax.plot(N_ref, gpu_max_wall_ms * (N_ref / N_ref[-1])**4,
            color="k", linestyle=":", label=r"$\propto N^4$")
    ax.set(xscale="log", yscale="log", xlabel="N (intervals per edge)", ylabel="Runtime (ms)",
        title="Total runtime (ms) vs intervals per edge (N)")
    ax.set_xticks(gpu_summary["N"].unique(), labels=gpu_summary["N"].unique(), minor=False)
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()

    if save:
        fig.savefig(SAVE_DIR / "total_runtime_vs_N.png", dpi = 300)
    return fig, ax

def plot_total_runtime_vs_h(gpu_summary, cpu_summary, save = False):
    """
    Plot the total runtime vs h

    The expected runtime should scale as h^-4
    runtime = (cost per step) x (number of steps)
            = (     h^-2    ) x (      h^-2     )
            = h^-4
    
    
    Calc for theoretical line
    assume t(h) = C h^-4
    get t_min for h_min
    C = t_min / h_min^-4
    then t(h) = (t_min / h_min^-4) * h^-4
              = t_min * (h / h_min)^-4

    """

    fig, ax = plt.subplots(figsize=(6, 4.5))

    # Plot GPU and CPU results
    for f, g in gpu_summary.groupby("dt_factor"):
        ax.errorbar(g["h"], g["gpu_wall_ms_mean"], yerr=g["gpu_wall_ms_std"],
                    marker=markers[f], capsize=3, label=rf"GPU, dt = {f} $h^2$")
    for f, c in cpu_summary.groupby("dt_factor"):
        ax.errorbar(c["h"], c["cpu_ms_mean"], yerr=c["cpu_ms_std"],
                    marker=markers[f], linestyle="--", capsize=3, label=rf"CPU, dt = {f} $h^2$")

    # Plot the reference line ∝ h^-4
    gpu_min_h = gpu_summary.loc[gpu_summary["h"].idxmin()]["h"]
    gpu_min_wall_ms = gpu_summary.loc[gpu_summary["h"].idxmin()]["gpu_wall_ms_mean"]
    gpu_h_ref = np.array([gpu_summary["h"].min(), gpu_summary["h"].max()])

    ax.plot(gpu_h_ref, gpu_min_wall_ms * (gpu_h_ref / gpu_min_h)**-4,
            color="k", linestyle=":", label=r"$\propto h^{-4}$")

    ax.set(xscale="log", yscale="log", xlabel="h (grid spacing)", ylabel="Runtime (ms)",
        title="Total runtime (ms) vs grid spacing (h)")
        
    ax.set_xticks(gpu_summary["h"].unique(),
                labels=[f"1/{round(1 / h)}" for h in gpu_summary["h"].unique()], minor=False)
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    
    if save:
        fig.savefig(SAVE_DIR / "total_runtime_vs_h.png", dpi = 300)

    return fig, ax

def plot_throughput_vs_N(gpu_summary, cpu_summary, save = False):
    # Throughput (GFLOP/s) vs intervals per edge (N)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for f, g in gpu_summary.groupby("dt_factor"):
        ax.plot(g["N"], g["gflops"], marker=markers[f], label=rf"GPU, dt = {f} $h^2$")
    for f, c in cpu_summary.groupby("dt_factor"):
        ax.plot(c["N"], c["cpu_gflops"], marker=markers[f], linestyle="--", label=rf"CPU, dt = {f} $h^2$")
    ax.set(xscale="log", xlabel="N (intervals per edge)", ylabel="GFLOP/s",
        title="GFLOP/s vs intervals per edge (N)")
    ax.set_xticks(gpu_summary["N"].unique(), labels=gpu_summary["N"].unique(), minor=False)
    ax.xaxis.set_minor_formatter(plt.NullFormatter())

    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()

    if save:
        fig.savefig(SAVE_DIR / "throughput_vs_N.png", dpi = 300)

    return fig, ax

def plot_time_per_step_vs_N(gpu_summary, cpu_summary, save = False):
    """
        The time per RK4 step should scale as N^2 (number of intervals per edge)
        each step does 4 matrix-vector products A*u (one per RK4 stage)
        Each product touches every entry:
            y_i = sum_j A_ij * u_j  ->  n multiplies and n adds, n rows
            cost per matrix-vector product = 2n^2 FLOPs
        FLOPS per step = 4 x 2n^2 = 8n^2  ->  n^2
        n = 3(N - 1) unknowns, so n^2 ~ N^2

        dividing runtime by steps removes the steps ~ N^2 factor,
        leaving only the per-step time cost

        Calc for theoretical line
        assume t(N) = C N^2
        get t_max for N_max
        C = t_max / N_max^2
        then t(N) = (t_max / N_max^2) * N^2
                = t_max * (N / N_max)^2
    """

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for f, g in gpu_summary.groupby("dt_factor"):
        ax.plot(g["N"], g["ms_per_step"], marker=markers[f], label=rf"GPU, dt = {f} $h^2$")
    for f, c in cpu_summary.groupby("dt_factor"):
        ax.plot(c["N"], c["cpu_ms_per_step"], marker=markers[f], linestyle="--", label=rf"CPU, dt = {f} $h^2$")
    largest = gpu_summary.loc[gpu_summary["N"].idxmax()]
    N_ref = np.array([gpu_summary["N"].min(), gpu_summary["N"].max()])
    ax.plot(N_ref, largest["ms_per_step"] * (N_ref / largest["N"])**2,
            color="k", linestyle=":", label=r"$\propto N^2$")
    ax.set(xscale="log", yscale="log", xlabel="N (intervals per edge)", ylabel="ms per RK4 step",
        title="Time per RK4 step (ms) vs intervals per edge (N)")
    ax.set_xticks(gpu_summary["N"].unique(), labels=gpu_summary["N"].unique(), minor=False)
    ax.xaxis.set_minor_formatter(plt.NullFormatter())

    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()

    if save:
        fig.savefig(SAVE_DIR / "time_per_step_vs_N.png", dpi = 300)

    return fig, ax

def plot_speedup_vs_N(cpu_gpu_summary, save = False):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for f, c in cpu_gpu_summary.groupby("dt_factor"):
        ax.plot(c["N"], c["speedup"], marker=markers[f], label=rf"dt = {f} $h^2$")
    ax.axhline(1, color="k", linestyle=":", label="break-even")
    ax.set(xscale="log", xlabel="N (intervals per edge)", ylabel="Speedup (CPU time / GPU time)",
        title="Speedup (CPU time / GPU time) vs intervals per edge (N)")
    ax.set_xticks(cpu_gpu_summary["N"].unique(), labels=cpu_gpu_summary["N"].unique())
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()

    if save:
        fig.savefig(SAVE_DIR / "speedup_vs_N.png", dpi = 300)

    return fig, ax

def plot_pde_error_vs_h(gpu_summary, save = False):
    """
    Plot the PDE error vs h

    The error should scale as h^2
    error = (space error) + (time error)
          = O(h^2)        + O(dt^4)
    with dt = c h^2, the time error is O(h^8), so the space error dominates
    error ~ h^2, the same for both dt factors

    Calc for theoretical line
    assume e(h) = C h^2
    get e_min for h_min
    C = e_min / h_min^2
    then e(h) = (e_min / h_min^2) * h^2
              = e_min * (h / h_min)^2
    """

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for f, g in gpu_summary.groupby("dt_factor"):
        ax.plot(g["h"], g["gpu_pde_error"], marker=markers[f], label=rf"GPU, dt = {f} $h^2$")

    # Plot the reference line ∝ h^2
    finest = gpu_summary.loc[gpu_summary["h"].idxmin()]
    h_ref = np.array([gpu_summary["h"].min(), gpu_summary["h"].max()])
    ax.plot(h_ref, finest["gpu_pde_error"] * (h_ref / finest["h"])**2,
            color="k", linestyle=":", label=r"$\propto h^2$")

    ax.set(xscale="log", yscale="log", xlabel="h (grid spacing)", ylabel="PDE error (max abs)",
        title="PDE error vs grid spacing (h)")
    ax.set_xticks(gpu_summary["h"].unique(),
                labels=[f"1/{round(1 / h)}" for h in gpu_summary["h"].unique()], minor=False)
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()

    if save:
        fig.savefig(SAVE_DIR / "pde_error_vs_h.png", dpi = 300)

    return fig, ax

def plot_pde_error_vs_N(gpu_summary, save = False):
    """
    Plot the PDE error vs N

    The error should scale as h^2 = N^-2
    error = (space error) + (time error)
          = O(h^2)        + O(dt^4)
    with dt = c h^2, the time error is O(h^8), so the space error dominates
    error ~ N^-2, the same for both dt factors

    Calc for theoretical line
    assume e(N) = C N^-2
    get e_min for N_max
    C = e_min / N_max^-2
    then e(N) = (e_min / N_max^-2) * N^-2
              = e_min * (N / N_max)^-2
    """

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for f, g in gpu_summary.groupby("dt_factor"):
        ax.plot(g["N"], g["gpu_pde_error"], marker=markers[f], label=rf"GPU, dt = {f} $h^2$")

    # Plot the reference line ∝ N^-2
    largest = gpu_summary.loc[gpu_summary["N"].idxmax()]
    N_ref = np.array([gpu_summary["N"].min(), gpu_summary["N"].max()])
    ax.plot(N_ref, largest["gpu_pde_error"] * (N_ref / largest["N"])**-2,
            color="k", linestyle=":", label=r"$\propto N^{-2}$")

    ax.set(xscale="log", yscale="log", xlabel="N (intervals per edge)", ylabel="PDE error (max abs)",
        title="PDE error vs intervals per edge (N)")
    ax.set_xticks(gpu_summary["N"].unique(), labels=gpu_summary["N"].unique(), minor=False)
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()

    if save:
        fig.savefig(SAVE_DIR / "pde_error_vs_N.png", dpi = 300)

    return fig, ax

def plot_error_vs_runtime(gpu_summary, save = False):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for f, g in gpu_summary.groupby("dt_factor"):
        ax.plot(g["gpu_wall_ms_mean"], g["gpu_pde_error"], marker=markers[f], label=rf"GPU, dt = {f} $h^2$")
    coarse = gpu_summary[gpu_summary["dt_factor"] == 0.4]
    for N, t, err in zip(coarse["N"], coarse["gpu_wall_ms_mean"], coarse["gpu_pde_error"]):
        ax.annotate(f"N={N}", (t, err), textcoords="offset points", xytext=(-12, -14), fontsize=8)
    ax.set(xscale="log", yscale="log", xlabel="Runtime (ms)", ylabel="PDE error",
        title="PDE error vs runtime (ms)")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()

    if save:
        fig.savefig(SAVE_DIR / "error_vs_runtime.png", dpi = 300)

    return fig, ax


def build_report_table(gpu_summary, cpu_summary, dt_factor=0.4):
    """
    One row per grid size N at a single time step factor (dt = dt_factor h^2).
    CPU columns are NaN where the CPU was not run.
    """
    gpu = gpu_summary[gpu_summary["dt_factor"] == dt_factor]
    cpu = cpu_summary[cpu_summary["dt_factor"] == dt_factor][["N", "cpu_ms_mean", "speedup"]]
    table = gpu.merge(cpu, on="N", how="left")
    table["us_per_step"] = table["ms_per_step"] * 1e3
    table = table[["N", "n", "steps", "gpu_wall_ms_mean", "gpu_wall_ms_std", "us_per_step",
                   "gflops", "cpu_ms_mean", "speedup", "gpu_pde_error"]]
    return table.rename(columns={
        "gpu_wall_ms_mean": "GPU time (ms)",
        "gpu_wall_ms_std": "GPU time std (ms)",
        "us_per_step": "GPU time/step (us)",
        "gflops": "GPU GFLOP/s",
        "cpu_ms_mean": "CPU time (ms)",
        "speedup": "Speedup (CPU/GPU)",
        "gpu_pde_error": "Max error",
    })

cpu_gpu_rk4_results = ld.load_benchmark_results()
gpu_timing_results = ld.load_gpu_results()
gpu_history_results = ld.load_all_gpu_histories()

# gpu_history_results.head()
# %%

gpu_timing_results["wall_ms_per_step"] = (
    gpu_timing_results["gpu_wall_ms"] / gpu_timing_results["steps"]
    )
gpu_timing_results["event_ms_per_step"] = (
    gpu_timing_results["gpu_event_ms"] / gpu_timing_results["steps"]
    )
gpu_timing_results["flops"] = (
    2 * gpu_timing_results["n"]**2 * 4 * gpu_timing_results["steps"]
    )
gpu_timing_results["gflops"] = (
    gpu_timing_results["flops"] / (gpu_timing_results["gpu_event_ms"] / 1e3) / 1e9
    )
gpu_timing_results["bandwidth_GBps"] = (
    8 * gpu_timing_results["n"]**2 * 4 * gpu_timing_results["steps"]
    / (gpu_timing_results["gpu_event_ms"] / 1e3) / 1e9
    )
gpu_timing_results["launch_overhead_ms"] = (
    gpu_timing_results["gpu_wall_ms"] - gpu_timing_results["gpu_event_ms"]
    )


# ========================================================
# Data processing
# ========================================================
gpu_summary = ld.summarize_gpu_results()
cpu_gpu_summary = ld.summarize_benchmark_results()

for df in (gpu_summary, cpu_gpu_summary):
    df["dt_factor"] = (df["dt"] / df["h"]**2).round(2)
    df["flops"] = 2 * df["n"]**2 * 4 * df["steps"]

gpu_summary["gflops"] = gpu_summary["flops"] / (gpu_summary["gpu_wall_ms_mean"] / 1e3) / 1e9
gpu_summary["ms_per_step"] = gpu_summary["gpu_wall_ms_mean"] / gpu_summary["steps"]
cpu_gpu_summary["cpu_gflops"] = cpu_gpu_summary["flops"] / (cpu_gpu_summary["cpu_ms_mean"] / 1e3) / 1e9
cpu_gpu_summary["cpu_ms_per_step"] = cpu_gpu_summary["cpu_ms_mean"] / cpu_gpu_summary["steps"]

markers = {0.2: "o", 0.4: "s"}

# ========================================================
# Plotting
# ========================================================

SAVE = True

#  Total runtime vs N
fig_runtime_vs_N, ax_runtime_vs_N = plot_total_runtime_vs_N(gpu_summary, cpu_gpu_summary, save = SAVE)

# Total runtime vs h
fig_runtime_vs_h, ax_runtime_vs_h = plot_total_runtime_vs_h(gpu_summary, cpu_gpu_summary, save = SAVE)

# Throughput (GFLOP/s) vs intervals per edge (N)
fig_throughput_vs_N, ax_throughput_vs_N = plot_throughput_vs_N(gpu_summary, cpu_gpu_summary, save = SAVE)

# Time per step (ms) vs intervals per edge (N)
fig_time_per_step_vs_N, ax_time_per_step_vs_N = plot_time_per_step_vs_N(gpu_summary, cpu_gpu_summary, save = SAVE)

# CPU / GPU speedup
fig_speedup_vs_N, ax_speedup_vs_N = plot_speedup_vs_N(cpu_gpu_summary, save = SAVE)

# PDE error vs h
fig_error_vs_h, ax_error_vs_h = plot_pde_error_vs_h(gpu_summary, save = SAVE)

# PDE error vs N
fig_error_vs_N, ax_error_vs_N = plot_pde_error_vs_N(gpu_summary, save = SAVE)

# PDE error vs runtime
fig_error_vs_runtime, ax_error_vs_runtime = plot_error_vs_runtime(gpu_summary, save = SAVE)

#%% Report table
report_table = build_report_table(gpu_summary, cpu_gpu_summary, dt_factor=0.4)
report_table


# %%
