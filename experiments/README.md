# RK4 and backward Euler comparison

This experiment solves the same **unforced reaction–diffusion problem** on three parallel edges with RK4 and backward Euler. Both methods use the same assembled spatial matrix \(A\), initial vector, and time step.

- Each edge has length 1, six intervals, diffusion \(d=1\), and reaction coefficient \(\alpha=2\).
- Initial values come from \(u_e(x,0)=\cos(\pi x)+c_e\sin(2\pi x)\), with \((c_0,c_1,c_2)=(1,-1,0)\). The edge profiles differ while satisfying continuity and Kirchhoff flux at the vertices.
- Both methods take 100 steps of size 0.005, ending at time 0.5.
- The CSV includes step 0 and every fifth step thereafter. Each snapshot has the complete 15-entry interior solution vector for each method.

Run from this directory:

~~~sh
make run
~~~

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

~~~python
import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("rk4_vs_backward_euler.csv")
for method in ("RK4", "BackwardEuler"):
    rows = data[(data.method == method) & (data.step == 100) & (data.edge == 0)]
    plt.plot(rows.x, rows.u, marker="o", label=method)
plt.xlabel("position on edge 0")
plt.ylabel("u(x, 0.5)")
plt.legend()
plt.show()
~~~

Only interior nodes are stored. The shared vertex values are eliminated by the Kirchhoff discretization and do not appear as CSV rows.
