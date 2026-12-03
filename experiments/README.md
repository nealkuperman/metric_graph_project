# RK4 and backward Euler comparison

This experiment solves the same **unforced reaction–diffusion problem** on three parallel edges with RK4 and backward Euler. Both methods use the same assembled spatial matrix \(A\), initial vector, and time step.

- Each edge has length 1, six intervals, diffusion \(d=1\), and reaction coefficient \(\alpha=2\).
- Initial values come from \(u_e(x,0)=\cos(\pi x)+c_e\sin(2\pi x)\), with \((c_0,c_1,c_2)=(1,-1,0)\). The edge profiles differ while satisfying continuity and Kirchhoff flux at the vertices.
- Both methods take 100 steps of size 0.005, ending at time 0.5.
- The CSV includes step 0 and every fifth step thereafter. Each snapshot has the complete 15-entry interior solution vector for each method.

Run from this directory:

The output is rk4_vs_backward_euler.csv. Its columns are:

| Column | Meaning |
| --- | --- |
| method | RK4 or BackwardEuler |
| step, time | Step number and physical time |
| global_index | Zero-based index in the solution vector |
| edge, local_node, x | Edge number, interior node number, and position along that edge |
| u | Solution value |

For any chosen method and step, sorting rows by global_index reconstructs the saved solution vector. The file uses one row per node so Python can also plot each edge against x.

For example, with pandas and matplotlib:

Only interior nodes are stored. The shared vertex values are eliminated by the Kirchhoff discretization and do not appear as CSV rows.

## CPU and GPU RK4 timing and accuracy

`cpu_gpu_rk4_benchmark.cu` compares CPU and GPU implementations of RK4 for an unforced reaction–diffusion problem. Both implementations use the same spatial matrix, initial condition, and time step. The graph has three length-one parallel edges, with diffusion `d=1` and reaction `alpha=2` on each edge:

$$
u_{e,t}=u_{e,xx}+2u_e,\qquad
u_e(x,0)=c_e\sin(2\pi x),\qquad(c_0,c_1,c_2)=(1,-2,1).
$$

The sine vanishes at both vertices, giving continuity, and the coefficients sum to zero, giving zero total outward flux at each vertex. The continuous exact solution is

$$
u_e(x,T)=c_e e^{(2-4\pi^2)T}\sin(2\pi x).
$$


For N intervals per edge, h=1/N, and there are n=3(N-1) interior unknowns. The maximum absolute errors relative to the exact continuous PDE solution are reported for both the CPU and GPU implementations. The maximum absolute difference between the CPU and GPU solutions is also reported.

On the CUDA machine, from this directory:

The single run above uses `N=40`, `T=0.02`, 160 steps, and repetition 1. The runner writes `cpu_gpu_rk4_results.csv`. By default it tests `N=20,40,80`, target time step factors `0.2,0.4` in `dt ≈ factor*h^2`, and three repetitions. At each `N`, changing the factor varies the time step without changing `h`; changing `N` varies `h`. It rounds the step count up and then sets `dt=T/steps`, so all runs finish at the same `T`.

You can change the sweep without editing the source:

The CSV contains `N`, `h`, `T`, `steps`, and the actual `dt`, along with the error columns. `cpu_ms` is CPU integration wall time. `gpu_wall_ms` includes GPU kernel launches and the final synchronization; `gpu_event_ms` is elapsed CUDA event time for the same integration. Allocation, matrix assembly, and host–device transfers are outside both timings. Both methods receive one warmup step before timing. Each run is a separate process and starts from the same initial condition. Compare medians across repetitions for timings.

Set `BENCHMARK_OUTPUT=filename.csv` to choose a different output file.

The benchmark enforces the conservative time-step restriction \(\Delta t\leq 0.5h^2\). The runner's default time-step factors of 0.2 and 0.4 satisfy this restriction.