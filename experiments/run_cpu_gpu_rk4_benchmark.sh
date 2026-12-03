#!/bin/sh
set -eu

# N is the number of intervals on each edge; h = 1/N.
# dt_factor sets the target dt = dt_factor * h^2. The step count is
# rounded up so every run ends at the same final time.
N_VALUES=${N_VALUES:-"20 40 80"}
DT_FACTORS=${DT_FACTORS:-"0.2 0.4"}
FINAL_TIME=${FINAL_TIME:-0.02}
RUNS=${RUNS:-3}
BENCHMARK_OUTPUT=${BENCHMARK_OUTPUT:-cpu_gpu_rk4_results.csv}

temporary="${BENCHMARK_OUTPUT}.tmp.$$"
trap 'rm -f "$temporary"' EXIT HUP INT TERM
./cpu_gpu_rk4_benchmark --header > "$temporary"

for N in $N_VALUES; do
    for factor in $DT_FACTORS; do
        steps=$(awk -v T="$FINAL_TIME" -v N="$N" -v c="$factor" \
            'BEGIN {x = T * N * N / c; n = int(x); print n + (x > n)}')
        run_id=1
        while [ "$run_id" -le "$RUNS" ]; do
            ./cpu_gpu_rk4_benchmark "$N" "$steps" "$FINAL_TIME" "$run_id" >> "$temporary"
            run_id=$((run_id + 1))
        done
    done
done

mv "$temporary" "$BENCHMARK_OUTPUT"
trap - EXIT HUP INT TERM
printf 'Saved %s\n' "$BENCHMARK_OUTPUT"
