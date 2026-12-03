#%%
"""

Loaders for the CSV outputs in the experiments/ folder.

"""

import re
from pathlib import Path

import pandas as pd

EXPERIMENTS_DIR = Path(__file__).resolve().parent.parent / "data"

GPU_HISTORY_PATTERN = re.compile(r"gpu_history_N(\d+)_steps(\d+)\.csv")


def load_rk4_vs_backward_euler(path=None):
    """
    Load solution history from compare_rk4_backward_euler.csv.

    Columns: method, step, time, global_index, edge, local_node, x, u
    """
    path = Path(path) if path else EXPERIMENTS_DIR / "rk4_vs_backward_euler.csv"
    return pd.read_csv(path)


def load_benchmark_results(path=None):
    """
    Load raw CPU vs GPU RK4 benchmark timings, one row per run.

    Columns: run_id, N, n, h, T, steps, dt, cpu_ms, gpu_wall_ms, gpu_event_ms, cpu_pde_error, gpu_pde_error, cpu_gpu_difference
    """
    path = Path(path) if path else EXPERIMENTS_DIR / "cpu_gpu_rk4_results.csv"
    return pd.read_csv(path)


def summarize_benchmark_results(df=None):
    """
    Mean/std of the timings over repeated runs, grouped by (N, steps).
    """
    if df is None:
        df = load_benchmark_results()
    timing_cols = ["cpu_ms", "gpu_wall_ms", "gpu_event_ms"]
    summary = (
        df.groupby(["N", "n", "h", "T", "steps", "dt"])
        .agg(
            **{f"{c}_mean": (c, "mean") for c in timing_cols},
            **{f"{c}_std": (c, "std") for c in timing_cols},
            cpu_pde_error=("cpu_pde_error", "first"),
            gpu_pde_error=("gpu_pde_error", "first"),
            cpu_gpu_difference=("cpu_gpu_difference", "max"),
            runs=("run_id", "count"),
        )
        .reset_index()
    )
    summary["speedup"] = summary["cpu_ms_mean"] / summary["gpu_wall_ms_mean"]
    return summary


def load_gpu_results(directory=None):
    """
    Load GPU-only RK4 benchmark timings from every gpu_results_*.csv file, one row per run.

    Columns: run_id, N, n, h, T, steps, dt, gpu_wall_ms, gpu_event_ms, gpu_pde_error, source_file
    """
    directory = Path(directory) if directory else EXPERIMENTS_DIR
    frames = []
    for path in sorted(directory.glob("gpu_results_*.csv")):
        df = pd.read_csv(path)
        df["source_file"] = path.name
        frames.append(df)
    return pd.concat(frames, ignore_index=True).sort_values(["N", "steps", "run_id"], ignore_index=True)


def summarize_gpu_results(df=None):
    """
    Mean/std of the GPU-only timings over repeated runs, grouped by (N, steps).
    """
    if df is None:
        df = load_gpu_results()
    timing_cols = ["gpu_wall_ms", "gpu_event_ms"]
    return (
        df.groupby(["N", "n", "h", "T", "steps", "dt"])
        .agg(
            **{f"{c}_mean": (c, "mean") for c in timing_cols},
            **{f"{c}_std": (c, "std") for c in timing_cols},
            gpu_pde_error=("gpu_pde_error", "first"),
            runs=("run_id", "count"),
        )
        .reset_index()
    )

        # df.groupby(["N", "n", "h", "T", "steps", "dt"])
        # .agg(
        #     gpu_wall_ms_mean=("gpu_wall_ms", "mean"),
        #     gpu_event_ms_mean=("gpu_event_ms", "mean"),
        #     gpu_wall_ms_std=("gpu_wall_ms", "std"),
        #     gpu_event_ms_std=("gpu_event_ms", "std"),
        #     gpu_pde_error=("gpu_pde_error", "first"),
        #     runs=("run_id", "count"),
        # )
        # .reset_index()
    


def list_gpu_histories(directory=None):
    """
    Return {(N, steps): path} for every gpu_history_N*_steps*.csv file.
    """
    directory = Path(directory) if directory else EXPERIMENTS_DIR
    files = {}
    for path in directory.glob("gpu_history_N*_steps*.csv"):
        match = GPU_HISTORY_PATTERN.fullmatch(path.name)
        if match:
            files[(int(match.group(1)), int(match.group(2)))] = path
    return dict(sorted(files.items()))


def load_gpu_history(N, steps, directory=None):
    """
    Solution history from one GPU run.

    Columns: method, N, h, dt, step, time, global_index, edge, local_node, x, u
    """
    directory = Path(directory) if directory else EXPERIMENTS_DIR
    return pd.read_csv(directory / f"gpu_history_N{N}_steps{steps}.csv")


def load_all_gpu_histories(directory=None):
    """
    All GPU histories concatenated into one DataFrame, with a `steps` column added.
    """
    frames = []
    for (N, steps), path in list_gpu_histories(directory).items():
        df = pd.read_csv(path)
        df["steps"] = steps
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def final_step(df):
    """
    Rows belonging to the last time step of a history DataFrame.
    """
    return df[df["step"] == df["step"].max()]


if __name__ == "__main__":
    print(load_rk4_vs_backward_euler().head(), "\n")
    print(summarize_benchmark_results(), "\n")
    print(summarize_gpu_results(), "\n")
    for (N, steps), path in list_gpu_histories().items():
        print(f"N={N:>3} steps={steps:>4}  {path.name}")

# %%
