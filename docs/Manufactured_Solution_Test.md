# Manufactured-solution test for the three-edge reaction–diffusion graph

This doc goes through the method of manufactured solutions (MMS), performed with backward Euler in `tests/test_manufactured_solution.c` and with RK4 in `tests/test_manufactured_solution_rk4.c`. Both tests use the same exact solution, forcing, graph, and spatial matrix. It follows the method of manufactured solutions (MMS) from **Math 561 Numerical PDEs Lecture 07**, see slides 12–17. The outlined steps are:
1. choose a smooth function, 
2. derive the forcing needed to make it an exact solution, 
3. use its initial and vertex data, 
4. solve numerically, 
5. check how the error changes under refinement.

## 1. The problem

Metric graph with three parallel edges, each with coordinate $0\le x\le1$, directed from the left vertex to the right vertex. Every edge has the same diffusion coefficient and reaction coefficient
- $d = 1$
- $\alpha = 2$

The manufactured problem is

$$
u_{e,t}=u_{e,xx}+2u_e+g_e(x,t),\qquad e=0,1,2.
$$
where $g_e(x,t)$ is a manufactured forcing term that ensures the solution is valid. 

At each shared vertex, the solution must be continuous across all three edges. The sum of outward diffusive fluxes must also be zero (the Kirchhoff condition):

$$
\sum_{e=0}^{2}u_{e,x}(0,t)=0,
\qquad
\sum_{e=0}^{2}u_{e,x}(1,t)=0.
$$

The sign of an individual outward derivative changes between the left and right vertices. 

The spatial matrix $A_h$ includes the reaction term and eliminates the two vertex values using Kirchhoff conditions. The test adds $g_e$ to the time-step right-hand side.

## 2. Construct a manufactured solution

In MMS, we choose the solution first then set up the PDE that is solved by the desired solution. For this problem, we want a function that changes with both $x$ and $t$, has nonzero spatial curvature, and satisfies the vertex conditions.

Start with $e^{-t}\cos(\pi x)$:

- $e^{-t}$ makes the time derivative nonzero and decreasing.
- $\cos(\pi x)$ changes along each edge, has a nonzero second derivative, and is bounded between $-1$ and $1$.
- Its endpoint values are the same on every edge, and its first derivative is zero at both endpoints.

To vary the profiles along the three edges, we can add $c_e e^{-t}\sin(2\pi x)$ to each edge. This term is zero at both vertices, so it preserves continuity. Its endpoint derivatives can cancel across edges if the coefficients sum to zero. Choose

$$
(c_0,c_1,c_2)=(1,-1,0),\qquad c_0+c_1+c_2=0.
$$

Our manufactured solution is therefore

$$
\boxed{\tilde u_e(x,t)=e^{-t}\left[\cos(\pi x)+c_e\sin(2\pi x)\right].}
$$

This is the `exact_solution` function in the test. It is an exact solution of the **forced** problem we construct below, even though the numerical approximation will have discretization error.

## 3. Check the vertex conditions

At the left vertex, $x=0$:

$$
\tilde u_e(0,t)=e^{-t}[1+c_e\cdot0]=e^{-t}.
$$

At the right vertex, $x=1$:

$$
\tilde u_e(1,t)=e^{-t}[-1+c_e\cdot0]=-e^{-t}.
$$

Both values are independent of edge $e$, so the three edge solutions are continuous at each vertex. For the flux condition, differentiate once in space:

$$
\tilde u_{e,x}(x,t)
=e^{-t}\left[-\pi\sin(\pi x)+2\pi c_e\cos(2\pi x)\right].
$$

At either endpoint, the sine term is zero and $\cos(2\pi x)=1$, giving

$$
\tilde u_{e,x}(0,t)=\tilde u_{e,x}(1,t)=2\pi c_e e^{-t}.
$$

Hence the derivative sum at either vertex is $2\pi e^{-t}(c_0+c_1+c_2)=0$. The corresponding sum of outward fluxes is zero, ensuring Kirchhoff continuity.

## 4. Derive the manufactured forcing term

The chosen function will solve the PDE exactly if we define the source by rearranging the PDE:

$$
g_e=\tilde u_{e,t}-\tilde u_{e,xx}-2\tilde u_e.
$$

First, differentiate in time:

$$
\tilde u_{e,t}
=-e^{-t}\left[\cos(\pi x)+c_e\sin(2\pi x)\right].
$$

Differentiating twice in space gives

$$
\tilde u_{e,xx}
=e^{-t}\left[-\pi^2\cos(\pi x)-4\pi^2 c_e\sin(2\pi x)\right].
$$

Substitute both derivatives and $\tilde u_e$ into the formula for $g_e$:

$$
\begin{aligned}
g_e(x,t)
&=e^{-t}\left[-\cos(\pi x)-c_e\sin(2\pi x)
+\pi^2\cos(\pi x)+4\pi^2c_e\sin(2\pi x)
-2\cos(\pi x)-2c_e\sin(2\pi x)\right]\\
&=\boxed{e^{-t}\left[(\pi^2-3)\cos(\pi x)
+(4\pi^2-3)c_e\sin(2\pi x)\right].}
\end{aligned}
$$

This is the `source` function in the test. Inserting this $g_e$ into $u_{e,t}=u_{e,xx}+2u_e+g_e$ recovers $\tilde u_{e,t}$.

## 5. Set the manufactured initial condition

At $t=0$, $e^{-t}=1$. Every interior grid value starts at

$$
u_e(x,0)=\tilde u_e(x,0)=\cos(\pi x)+c_e\sin(2\pi x).
$$

The test computes this at every interior node $x_j=jh$, $j=1,\ldots,N-1$, on every edge. 

## 6. Solve the manufactured problem with backward Euler

Let $U^r$ be the solution vector contain all interior grid values at time $t_r$. The matrix $A_h$ approximates the reaction-diffusion PDE, including the vertex coupling. $G(t)$ is the vector of the manufactured source. The semi-discrete system (discretized in space) is

$$
U'(t)=A_hU(t)+G(t).
$$

Applying Backward Euler for time stepping gives:

$$
\frac{U^{r+1}-U^r}{\Delta t}
=A_hU^{r+1}+G(t_{r+1}).
$$

Rearranging, we get the linear system to solve at every time step:

$$
\boxed{(I-\Delta t A_h)U^{r+1}=U^r+\Delta t\,G(t_{r+1}).}
$$

The test builds $B=I-\Delta t A_h$ and factors $B$ once with PLU, because $A_h$ and $\Delta t$ stay fixed during one run. At each step the rhs is evaluated, `rhs[i] = u_old[i] + dt * source(...)`, and then solves $BU^{r+1}=\mathrm{rhs}$. The solution $U^{r+1}$ is used as $U^r$ for the next time step.

## 7. Measure the error and refine

At the final time ($T=0.1$), the test compares the numerical value for every interior node with the manufactured solution. Its error is the maximum absolute difference:

$$
E_N=\max_{e,\,1\le j<N}
\left|U_{e,j}(T)-\tilde u_e(jh,T)\right|,
\qquad h=\frac1N.
$$

The system is run with $N=6,12,24$ spatial intervals per edge, giving $N-1$ interior nodes per edge. Each run takes $N^2$ time steps, so

$$
\Delta t=\frac{0.1}{N^2}=0.1h^2.
$$

For our spatial discretization, we expect second-order error in $h$. Backward Euler adds $O(\Delta t)$ time error, while RK4 adds $O(\Delta t^4)$ time error. Since $\Delta t=0.1h^2$, the spatial error should dominate in both cases, giving $E_N=O(h^2)$.

If $E_N\approx Ch^2$ for some constant $C$, doubling the number of intervals per edge from $N$ to $2N$ halves $h$. The error should then fall by a factor near four:

$$
E_{2N}\approx C\left(\frac{h}{2}\right)^2=\frac{E_N}{4},
\qquad
\frac{E_N}{E_{2N}}\approx 4.
$$

The error reduction will not be exactly 4 because higher order error terms will contribute. 

We can express the measured error reduction as an observed order, 
$$p_N=\log_2(E_N/E_{2N}).$$

| Intervals per edge $N$ | Unknowns $3(N-1)$ | Steps $N^2$ | Maximum error $E_N$ | Error reduction: $\frac{E_N}{E_{2N}}$ |
| ---: | ---: | ---: | ---: | ---: |
| 6 | 15 | 36 | 0.090065245 | 3.994 |
| 12 | 33 | 144 | 0.022547886 | 3.851 |
| 24 | 69 | 576 | 0.0058556726 | — |

The error decreases with increasing N, falling by around a factor of 4 for each refinement. 

Using the error reduction given in the table, $p_{N=6}=\log_2(3.994)\approx2.00$ and $p_{{N=12}}=\log_2(3.851)\approx1.95$, near the predicted order of two.

## 8. RK4 Time Stepping 

The new test, `tests/test_manufactured_solution_rk4.c`, uses the exact solution, source function, initial condition, and spatial matrix discussed in Sections 1–5 of this document. The time-stepping method is changed from Backward Euler to $4^{th}$ order 

See `docs/RK4_Reaction_Diffusion.md` for a more general discussion of the $4^{th}$ order Runge-Kutta scheme applied to the reaction-diffusion pde. This doc will only provide a short overview. 

### RK4 
For our MMS problem, we want to solve:

$$
U'(t)=F(t,U(t)),\qquad F(t,U)=A_hU+G(t).
$$
where $A_h$ is the same discretization approximation used previously, $U(t)$ is the solution vector for all interior nodes, and $G(t)$ is our forcing source. If global entry $i$ represents node $j$ on edge $e$, the corresponding source entry is $G_i(t)=g_e(jh_e,t)$. The function `pop_source_vector(g, edges, t)` evaluates the `source(e, x, t)` equation from Section 4 at every interior node and stores those values in the vector `g`.

### 8.1 The four slopes
Let $U^r$ be the solution vector at time $t_r$ and let $\tau=\Delta t$. The first slope uses the current numerical solution and current time:

$$
K_1=F(t_r,U^r)=A_hU^r+G(t_r).
$$

Use $K_1$ to estimate the vector halfway through the step, then evaluate the right-hand side there:

$$
\begin{aligned}
S_2&=U^r+\frac{\tau}{2}K_1,\\
K_2&=F(t_r+\tau/2,S_2)
    =A_hS_2+G(t_r+\tau/2).
\end{aligned}
$$

Make a second midpoint estimate with $K_2$:

$$
\begin{aligned}
S_3&=U^r+\frac{\tau}{2}K_2,\\
K_3&=F(t_r+\tau/2,S_3)
    =A_hS_3+G(t_r+\tau/2).
\end{aligned}
$$

$K_2$ and $K_3$ use the same midpoint time but generally differ because $S_2$ and $S_3$ differ. They will be the same (i.e. $K_3 - K_2 = 0$) if the vector $K_2 - K_1$ lies in the null space of $A_h$. They also share the same forcing vector here because $g_e(x,t)$ depends on position and time, not on the numerical stage vector.

Estimate the vector at the end of the step and evaluate the last slope:

$$
\begin{aligned}
S_4&=U^r+\tau K_3,\\
K_4&=F(t_r+\tau,S_4)
    =A_hS_4+G(t_r+\tau).
\end{aligned}
$$

Finally, combine the four slopes to advance the solution in time:

$$
\boxed{
U^{r+1}=U^r+\frac{\tau}{6}
\left(K_1+2K_2+2K_3+K_4\right).
}
$$

Each $K_i$ estimates the time rate of change of the solution vector $U$. Multiplying rate $K_i$ by the time step $\tau$ gives us an estimated change in $U$. RK4 combines the four estimates to update the solution. In `src/rk4.c`, `apply_A_with_forcing` calculates $A_h$ times the appropriate stage vector and adds the forcing vector. The same $A_h$ is used in all four stages. Unlike backward Euler, RK4 does not build $B=I-\tau A_h$ or solve a linear system.

## 9. Follow one RK4 step in the test

The RK4 test initializes `u_old` with $\tilde u_e(x_j,0)$, using the initial condition from Section 5. Its loop starts at `step = 1`, so `u_old` belongs to time

$$
t_r=(\texttt{step}-1)\tau.
$$

The first iteration therefore begins at $t_0=0$ and advances to $t_1=\tau$. Before taking that step, the test fills three source vectors:

```c
double t = (step - 1) * dt;
pop_source_vector(g_start, edges, t);
pop_source_vector(g_mid, edges, t + 0.5 * dt);
pop_source_vector(g_end, edges, t + dt);
```

At node $i$ on edge $e$ with $x_j=jh_e$, these vectors contain

$$
\begin{aligned}
g_{\text{start}}[i]&=g_e(x_j,t_r),\\
g_{\text{mid}}[i]&=g_e(x_j,t_r+\tau/2),\\
g_{\text{end}}[i]&=g_e(x_j,t_r+\tau).
\end{aligned}
$$

At each time step, the test passes $A_h$, u_old, u_new, the three source vectors, and the RK4 work vectors $K_1,K_2,K_3,K_4$ and u_stage to the `rk4_step` function. The function writes $U^{r+1}$ into u_new. The test then swaps the u_old and u_new pointers, making the new solution the input to the next step without copying all (n) values. It allocates these vectors once per grid and reuses them at every time step.

## 10. Measure the RK4 error under refinement

The RK4 test uses the same final time $T=0.1$, grid sizes $N=6,12,24$, and maximum-error definition $E_N$ from Section 7. It also takes $N^2$ steps for each grid, so $\tau=0.1h^2$. This is small enough for the explicit RK4 diffusion step in these test cases.

For a fixed spatial grid, classical RK4 has fourth-order time accuracy. The spatial discretization still has second-order spatial error. Because $\tau$ decreases like $h^2$, the time error is much smaller than the spatial error and We expect the measured error to fall by a factor near four when $h$ is halved.

| Intervals per edge $N$ | Unknowns $3(N-1)$ | Steps $N^2$ | Maximum RK4 error $E_N$ | Ratio to next grid |
| ---: | ---: | ---: | ---: | ---: |
| 6 | 15 | 36 | 0.09069241 | 4.021 |
| 12 | 33 | 144 | 0.022553519 | 3.854 |
| 24 | 69 | 576 | 0.0058515147 | — |

The observed orders $\log_2(E_N/E_{2N})$ are about $2.01$ and $1.95$, consistent with second-order spatial convergence. 

*Note: This test exercises the assembled graph matrix, the manufactured forcing at RK4's stage times, and the full RK4 step. The separate `tests/test_rk4.c` checks fourth-order *time* convergence for a fixed spatial matrix.*

## 
The RK4 and backward Euler error values are close because both tests use the same spatial discretization. RK4's slightly larger error on the coarsest grid does not mean it is a less accurate time method: the total error also contains spatial error, and error contributions can partly cancel.

## Runing both tests

From the project root:

```sh
cd tests
make test_manufactured_solution test_manufactured_solution_rk4
./test_manufactured_solution
./test_manufactured_solution_rk4
```

`make test` runs both along with the other tests.
