Took the day to learn how FEniCS 2019.1.0 handles mixed finite elements. Some  documentation and [forum posts](https://fenicsproject.discourse.group/t/compute-derivatives-with-ufl-when-using-mixed-elements/8988) later, I learned a few things:
1. There are multiple ways to define a `ufl.MixedElement` and the related mixed function space the various ways have cropped up and been deprecated (like `dl.MixedFunctionSpace` itself) across versions of FEniCS which makes these implementations version sensitive.
2. `ufl.split()` the function and the `split()` method of `dl.Function` on a `ufl.MixedElement` have very different behaviors. I would recommend using the former as the method does not keep a link to the original object in the mixed space. This leads to point 2...
3. When using `ufl.split()` the resulting component functions are "non-terminal" i.e. they are not terminal nodes in the DAG (directed acyclic graph) that a `ufl.Form` is represented by. This is because they keep that link to the original mixed function. So you cannot do many `ufl` form operations directly on the components and need to do them on the mixed or product function. In my case this was `ufl.replace()` and the restriction to only being able to operate on the form at the product level was the behavior I was aiming for. 

Putting this all together, I'm able to define a weak form with what I will turn into the trial function as a regular function (which allows me to both use `ufl.replace()` and `dl.derivative()` to respectively solve and generate incremental forms). The snippet is based on a [FEniCS 1.5.0 demo of a mixed-dual formulation of the Poisson problem](https://fenicsproject.org/olddocs/dolfin/1.5.0/python/demo/documented/mixed-poisson-dual/python/documentation.html):

```python
# Create mesh
mesh = dl.UnitSquareMesh(32, 32)

# Define function spaces and mixed (product) space
DRT = dl.FunctionSpace(mesh, "DRT", 2)
CG  = dl.FunctionSpace(mesh, "CG" , 3)

ME = ufl.MixedElement([DRT.ufl_element(), CG.ufl_element()])
MS = dl.FunctionSpace(mesh, ME)

# Define trial and test functions
w = dl.Function(MS)
(sigma, u) = ufl.split(w)               # ufl.split(), NOT w.split()!

(tau, v) = dl.TestFunctions(MS)

# Define source functions
f = dl.Expression("10*exp(-(pow(x[0] - 0.5, 2) + pow(x[1] - 0.5, 2)) / 0.02)", 
                  degree=3, domain=mesh)
g = dl.Expression("sin(5.0*x[0])", degree=3, domain=mesh)

# Define residual variational form
R = (dl.inner(sigma, tau) + dl.inner(dl.grad(u), tau) + dl.inner(sigma, dl.grad(v)))*dl.dx \
    + f*v*dl.dx + g*v*dl.ds

# Define Dirichlet BC
def boundary(x):
    return x[0] < dl.DOLFIN_EPS or x[0] > 1.0 - dl.DOLFIN_EPS
bc = dl.DirichletBC(MS.sub(1), 0.0, boundary)

# Substitute trial function
w_trial= dl.TrialFunction(MS)
R_trial = ufl.replace(R, {w: w_trial})  # This breaks with w.split()

# Create LU Solver
B, F = ufl.system(R_trial)
A, b = dl.assemble_system(B, F, bcs=bc)

solver = dl.LUSolver(A)

# Solve problem
solver.solve(w.vector(), b)
(sigma, u) = w.split()                  # Perfectly fine for postprocessing

# Plot sigma and u
fig, ax = plt.subplots(1,2, figsize=(8,10))

plt.sca(ax[0])
dl.plot(sigma)

plt.sca(ax[1])
dl.plot(u);

# Can take derivatives of original bilinear form to make incrementals
w_inc = dl.Function(MS)
R_inc = dl.derivative(R, w, w_inc) 

# I also find this super convenient
w in R.coefficients()
```

Some Resources: