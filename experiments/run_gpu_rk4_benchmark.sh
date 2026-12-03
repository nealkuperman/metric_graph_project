#!/bin/sh
set -eu

N_VALUES=${N_VALUES:-"20 40 80 160 320 640"}
DT_FACTORS=${DT_FACTORS:-"0.2 0.4"}
FINAL_TIME=${FINAL_TIME:-0.02}
RUNS=${RUNS:-3}
SAVE_EVERY=${SAVE_EVERY:-5}
BENCHMARK_OUTPUT=${BENCHMARK_OUTPUT:-gpu_rk4_results.csv}

temporary="${BENCHMARK_OUTPUT}.tmp.$$"
trap 'rm -f "$temporary"' EXIT HUP INT TERM

./gpu_rk4_benchmark --header > "$temporary"

for N in $N_VALUES; do
    for factor in $DT_FACTORS; do

        steps=$(awk -v T="$FINAL_TIME" -v N="$N" -v c="$factor" \
            'BEGIN {x = T * N * N / c; n = int(x); print n + (x > n)}')

        run_id=1

        while [ "$run_id" -le "$RUNS" ]; do

            printf 'Running GPU RK4: N=%s, dt factor=%s, steps=%s, run %s of %s\n' \
                "$N" "$factor" "$steps" "$run_id" "$RUNS"

            if [ "$run_id" -eq 1 ]; then
                ./gpu_rk4_benchmark "$N" "$steps" "$FINAL_TIME" "$run_id" \
                    "gpu_history_N${N}_steps${steps}.csv" "$SAVE_EVERY" \
                    >> "$temporary"
            else
                ./gpu_rk4_benchmark "$N" "$steps" "$FINAL_TIME" "$run_id" \
                    >> "$temporary"
            fi

            run_id=$((run_id + 1))

        done
    done
done

mv "$temporary" "$BENCHMARK_OUTPUT"
trap - EXIT HUP INT TERM

printf 'Saved %s\n' "$BENCHMARK_OUTPUT"
