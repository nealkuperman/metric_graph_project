# Manufactured-solution test for the three-edge reaction–diffusion graph

This doc goes through the method of manufactured solutions (MMS), performed in `tests/test_manufactured_solution.c`. It follows the method of manufactured solutions (MMS) from **Math 561 Numerical PDEs Lecture 07**, see slides 12–17. The outlined steps are:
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
- $\cos(\pi x)$ changes along each edge, has a nonzero second derivative, and is bounded between [0,1].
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

Let $U^k$ be the solution vector contain all interior grid values at time $t_k$. The matrix $A_h$ approximates the reaction-diffusion PDE, including the vertex coupling. $G(t)$ is the vector of the manufactured source. The semi-discrete system (discretized in space) is

$$
U'(t)=A_hU(t)+G(t).
$$

Applying Backward Euler for time stepping gives:

$$
\frac{U^{k+1}-U^k}{\Delta t}
=A_hU^{k+1}+G(t_{k+1}).
$$

Rearranging, we get the linear system to solve at every time step:

$$
\boxed{(I-\Delta t A_h)U^{k+1}=U^k+\Delta t\,G(t_{k+1}).}
$$

The test builds $B=I-\Delta t A_h$ and factors $B$ once with PLU, because $A_h$ and $\Delta t$ stay fixed during one run. At each step the rhs is evaluated, `rhs[i] = u_old[i] + dt * source(...)`, and then solves $BU^{k+1}=\mathrm{rhs}$. The solution $U^{k+1}$ is used as $U^k$ for the next time step.

## 7. Measure the error and refine

At the final time ($T=0.1$), the test compares the numerical value for every interior node with the manufactured solution. Its error is the maximum absolute difference:

$$
E_N=\max_{e,\,1\le j<N}
\left|U_{e,j}(T)-\tilde u_e(jh,T)\right|,
\qquad h=\frac1N.
$$

The system is ran for different number of interior nodes per edge, $N=6,12,24$. For each run it takes $N^2$ steps, so

$$
\Delta t=\frac{0.1}{N^2}=0.1h^2.
$$

For a smooth solution, we expect approximately second-order spatial error and first-order backward Euler time error: $E_N=O(h^2+\Delta t)$. Because $\Delta t$ is proportional to $h^2$, the **combined** error should be $O(h^2)$. Halving $h$ should therefore reduce the error by a factor near $2^2=4$.

| Intervals per edge $N$ | Unknowns $3(N-1)$ | Steps $N^2$ | Maximum error $E_N$ | Ratio to next grid |
| ---: | ---: | ---: | ---: | ---: |
| 6 | 15 | 36 | 0.090065245 | 3.994 |
| 12 | 33 | 144 | 0.022547886 | 3.851 |
| 24 | 69 | 576 | 0.0058556726 | — |

The error decreases with increasing N, falling by around a factor of 4 for each refinement. The error reduction will not be exactly 4 because higher order error terms will contribute.

The observed order can also be estimated as $p_N=\log_2(E_N/E_{2N})$. These runs give approximately $p_6=2.00$ and $p_{12}=1.95$, near the predicted order of two.

## Run the test

From the project root:

```sh
cd tests
make test_manufactured_solution
./test_manufactured_solution
```

`make test` runs it along with the other tests.
