# RK4 for reaction–diffusion on our metric graph

This doc explains the fourth-order explicit Runge–Kutta method (RK4) and how it can be used for the three-parallel-edge reaction–diffusion metric graph problem. The RK4 time step is given in [rk4.c](../src/rk4.c), and validated in [test_rk4.c](../tests/test_rk4.c). The backward Euler matrix builder is in [backward_euler.c](../src/backward_euler.c).

## 1. Separate space and time

On edge $e$, the model is

$$
u_{e,t}(x,t)=d_e u_{e,xx}(x,t)+\alpha_e u_e(x,t)+g_e(x,t).
$$

where $d_e > 0$ is diffusion coefficient and $\alpha_e$ is reaction coefficient along edge $e$. $g_e$ is an optional source. Our problem will have $g_e=0$. For a nonzero forcing term, see the manufactured-solution test.

At a shared vertex, all edges have the same value (continuity), and the net flux at the vertex must be zero (Kirchhoff continuity):

$$
u_{e_i}(v,t)=u_{e_j}(v,t), \quad i \neq j,
$$
$$
\sum_{e\sim v}d_e\,\partial_{\mathrm{out}}u_e(v,t)=0.
$$

These are conditions at a specific time $t$.

### spatial discretization
Let $U(t)$ be the vector of all interior nodes and $A_h$ be the finite-difference matrix for our reaction-diffusion problem. The resulting system of ordinary differential equations is

$$
\boxed{U'(t)=F(t,U(t)),\qquad F(t,U)=A_hU,}
$$

For an interior node $j$ not adjacent to a vertex on edge $e$, the spatial discretization is given by:

$$
(A_hU)_{e,j}
=\frac{d_e}{h_e^2}
 \left(U_{e,j-1}-2U_{e,j}+U_{e,j+1}\right)
+\alpha_e U_{e,j}.
$$

Nodes adjacent to a vertex, endpoint value come from continuity and Kirchhoff's condition. The assembled $A_h$ accounts for this.

## 2. Approximation in time

If we know $U^n\approx U(t_n)$, then the exact next value satisfies

$$
U(t_n+\tau)
=U(t_n)+\int_{t_n}^{t_n+\tau}F(s,U(s))\,ds.
$$

That is, the next time step is equal to the current time step plus the change from $t_n \rightarrow t_n+ \tau$. RK4 estimates the change during a time step using four slopes taken at the start, twice around the midpoint, and at the end. Each intermediate state is computed from known values, making RK4 an **explicit** method. No linear solve is required.

## 3. The four RK4 stages

For one step of size $\tau$, define

$$
\begin{aligned}
k_1 &= F(t_n,U^n),\\
k_2 &= F\!\left(t_n+\frac{\tau}{2},
                  U^n+\frac{\tau}{2}k_1\right),\\
k_3 &= F\!\left(t_n+\frac{\tau}{2},
                  U^n+\frac{\tau}{2}k_2\right),\\
k_4 &= F\!\left(t_n+\tau,
                  U^n+\tau k_3\right).
\end{aligned}
$$

Then combine the slopes:

$$
\boxed{U^{n+1}
=U^n+\frac{\tau}{6}(k_1+2k_2+2k_3+k_4).}
$$

Each $k_i$ is a vector of **rates of change**, with one entry per interior node. It is not a solution at a new time. The weights $1,2,2,1$ give more weight to the midpoint slopes. For a smooth ODE solution, classical RK4 has fourth-order *global time error* when the spatial discretization is held fixed.

The stages must be evaluated in order: $k_2$ uses $k_1$, $k_3$ uses $k_2$, and $k_4$ uses $k_3$.

### A one-variable example

For $y'=-y$, $y(0)=1$, and $\tau=0.1$, the four slopes are

$$
k_1=-1,\qquad k_2=-0.95,\qquad
k_3=-0.9525,\qquad k_4=-0.90475.
$$

The update is $y^1=1+(0.1/6)(k_1+2k_2+2k_3+k_4)=0.9048375$. The exact value is $e^{-0.1}\approx0.9048374$. 

## 4. Reaction–diffusion example

For our problem, every evaluation of $F$ means “apply the spatial operator to a stage vector, then add the source at that stage's time”:

$$
\begin{aligned}
k_1 &= A_hU^n,\\
S_2 &= U^n+\frac{\tau}{2}k_1,&
k_2 &= A_hS_2,\\
S_3 &= U^n+\frac{\tau}{2}k_2,&
k_3 &= A_hS_3,\\
S_4 &= U^n+\tau k_3,&
k_4 &= A_hS_4.
\end{aligned}
$$

The final weighted sum equals $U^{n+1}$. 

RK4 does not require solving a linear system at every time step (PLU not needed). It applies $A_h$ four times per step, which is known at the time of calculation.

The current CPU implementation uses the existing dense $A_h$ matrix and standard matrix-vector multiplication. There is the potential to compute $A_hS$ directly with graph stencils, without storing a dense matrix.

## 5. Handling kirchhoff conditions at every stage

Care must be given when accounting for vertex coupling (Kirchhoff continuity). For the current CPU implementation, vertex coupling for all intermediate stage vectors $S_2,S_3,S_4$ is accounted for in $A_h$. We cannot use a simple vertex value from $U^n$ for all four stages.

A direct stencil implementation will need to a different approach to reproduce them for each stage vector $S$.

## 6. How the four stages map to a GPU

RK4 on a GPU can keep $U$, the temporary stage vectors, and $k_1,\ldots,k_4$ in device memory. Every thread can calculate the spatial rate for one interior node, allowing calculations within a stage to happen in parallel.

For one time step, the steps are:

1. Evaluate $A_h U^n$ for $k_1$.
2. Form $S_2 = U^n+\frac{\tau}{2}k_1$, then evaluate $k_2 = A_h S_2$.
3. Form $S_3 = U^n+\frac{\tau}{2}k_2$, then evaluate $k_3 = A_h S_3$.
4. Form $S_4 = U^n+\tau k_3$, then evaluate $k_4 = A_h S_4$.
5. Calculate the weighted sum for $U^{n+1}$.

Each stage uses the result of the preceding stage, so the stages and time steps stay ordered. The spatial calculations, matrix-vector multiplication, *within* each stage can happen in parallel. 

Vertex-adjacent points need the Kirchhoff coupling for every calculation. Chapter 8 of *Programming Massively Parallel Processors* is useful for implementing these spatial stencil sweeps and RK4 gives the time-stepping rules.

## 7. Accuracy and stability

RK4 improves **time** accuracy, but it does not change the accuracy of the spatial finite difference. For a smooth solution, the expected total error has the form

$$
E(h,\tau)=O(h^2+\tau^4)
$$

Explicit RK4 is not stable for arbitrarily large $\tau$ on a diffusion problem. As the edge spacing $h$ decreases, a suitable time step generally scales like

$$
\tau=O\!\left(\frac{h^2}{d}\right).
$$

## 8. A complete RK4 step after assembling the graph matrix

This small example uses a metric graph with three identical edges, three intervals per edge, $d=1$, and $\alpha=2$. Each edge has two interior unknowns, so $U$ has six entries. The spatial assembly gives

$$
A_h=
\begin{bmatrix}
-12& 8& 4&-1& 4&-1\\
  8&-12&-1& 4&-1& 4\\
  4&-1&-12& 8& 4&-1\\
 -1& 4& 8&-12&-1& 4\\
  4&-1& 4&-1&-12& 8\\
 -1& 4&-1& 4& 8&-12
\end{bmatrix}.
$$

### Where the starting vector comes from

The differential equation needs an **initial condition** in addition to $A_h$. The matrix tells us how a state changes, not where to start. In general, if the initial condition on edge $e$ is given by a continuous function $u_e(x,0)$, we can sample it at the interior nodes:

$$
U^0_{e,j}=u_{e,0}(j h_e),\qquad j=1,\ldots,N_e-1.
$$

In this example, we choose $u_e(x,0)=2\cos(\pi x)$ as the initial condition, which gives the following initial state vector

$
U^0=
\bigl(U_{0,1},U_{0,2},U_{1,1},U_{1,2},U_{2,1},U_{2,2}\bigr)^{\mathsf T}
=(1,-1,1,-1,1,-1)^{\mathsf T}.
$ 

at $x=1/3$ the function equals $1$, and at $x=2/3$ it equals $-1$. 

We can assemble $A_h$ once and use it throughout the time stepping. RK4 multiplies the same matrix by a different temporary vector at each stage. Let the starting vector and step size be

$$
U^0=v=
\begin{bmatrix}1\\-1\\1\\-1\\1\\-1\end{bmatrix},
\qquad \tau=0.1.
$$

First, multiplying by $A_h$ gives

$$
(A_hv)_1
=(-12)(1)+8(-1)+4(1)+(-1)(-1)+4(1)+(-1)(-1)
=-10.
$$

The other entries work out to $10,-10,10,-10,10$. Therefore

$$
A_h v=-10v.
$$

Working with an eigen vector makes the arithmetic especially simple: whenever a temporary vector is a multiple $c v$, applying $A_h$ gives $-10c v$.

### Calculate the four slopes

1. **First slope, at the starting vector:**

   $$
   k_1=A_hU^0=A_hv=-10v.
   $$

2. **Predict halfway using $k_1$, then take a second slope:**

   $$
   S_2=v+\frac{0.1}{2}k_1
      =v+0.05(-10v)=0.5v,
   \qquad
   k_2=A_hS_2=-5v.
   $$

3. **Make a new halfway prediction using $k_2$:**

   $$
   S_3=v+0.05k_2=v+0.05(-5v)=0.75v,
   \qquad
   k_3=A_hS_3=-7.5v.
   $$

4. **Predict the end of the step using $k_3$:**

   $$
   S_4=v+0.1k_3=v+0.1(-7.5v)=0.25v,
   \qquad
   k_4=A_hS_4=-2.5v.
   $$

Now combine the four slopes:

$$
\begin{aligned}
U^1
&=v+\frac{0.1}{6}(k_1+2k_2+2k_3+k_4)\\
&=v+\frac{0.1}{6}
   \left[-10v+2(-5v)+2(-7.5v)-2.5v\right]\\
&=v-\frac{0.1}{6}(37.5v)
 =0.375v.
\end{aligned}
$$

So after one RK4 step,

$$
U^1=
\begin{bmatrix}
0.375\\-0.375\\0.375\\-0.375\\0.375\\-0.375
\end{bmatrix}.
$$

The CPU RK4 test checks this $0.375=3/8$ factor and repeats the step 20 times.

The exact semidiscrete state at $t=0.1$ is $e^{-1}v\approx0.367879v$. RK4's weighted result $0.375v$ is close. Smaller steps bring the numerical result closer to the exact time evolution.

The [comparison experiment](../experiments/README.md) runs RK4 and backward Euler from the same initial vector and saves their solutions every five steps for plotting.
