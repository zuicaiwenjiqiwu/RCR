# E29 / E32 • independent coordinate-time optics

Research only; neither the E24 reference nor the V1 production path is modified.
From the repository root with the BBH dependencies available:

```sh
python -m unittest tests.engines.binary_black_hole.test_round4_optics
python -m experiments.binary_black_hole.round4_optics.run output/r4opt --workers 3
python -m experiments.binary_black_hole.round4_optics.extend output/r4opt
```

The first CLI also accepts `--part maps`, then `--part beams`, then `--part report`.
Only the small summary, sparse beam measurements, figure and diagnostic arrays
are versioned; regenerate intermediate maps before running individual later steps.

## E29 conventions

The past line of sight is integrated with a **future** photon and **decreasing**
coordinate time. At the camera the normal observer sees unit energy. Set
`P=|p_i|_Euclidean`, `q=p_i/P`, `L=ln P`, `s²=qᵀγ⁻¹q`. The null root is
`p_t/P = β·q − αs`, so `K=k/P=(s/α, γ⁻¹q − βs/α)` and
`ln E_n=L+ln s`. The fixed-t spatial stencil gives
`F_i=Kᵀ(∂_i g)K/(2K^t)` from the covariant Hamilton equations. Thus
`dx/dt=K^i/K^t`, `dL/dt=q·F`, `dq/dt=F−q dL/dt`. No exp(L) in the RHS.
RK4 uses unprojected trial stages, Euclidean normalization after the step,
and a normalized chord interpolant at the first finite sphere crossing.
This event interpolation limits convergence; preprojection norm drift is
not a null-residual estimate. The normalized null equation is algebraic:
the independent controls below are needed to test actual trajectories.

* Analytic checks: outgoing radial Schwarzschild travel and Killing energy,
  Minkowski sphere, Kerr equatorial circular photon orbits. For M=1, solve
  the equatorial radial-potential double root
  `R=(r²+a²−ab)²−(r²−2r+a²)(b−a)²=R'=0` for critical b=L_z/E.
  Launch at Cartesian (9,0,0) on both sides (±0.2% in |b|), both signs,
  for spins 0 and 0.6. At 120M, h=.25 and .125: outer rays reach r=13M;
  inner rays approach the analytic outer horizon to <1e-6M in BL radius,
  not an assertion of finite-time horizon crossing.
* E24 comparison: the legacy guard is **max over all four covector components**,
  evaluated at accepted nodes. Recompute the 32² E24 grid at 898M, h=.25,
  cap 10⁴. All 291 previously guarded rays reached the full 160M lookback
  in E29, **none** reached the sphere. Their endpoint ln E_n ranged from
  39.81 to 52.89. Halving h changed none of the classes; on those 291
  the largest positional change was 1.47e−7 M and max |Δln E_n| was 1.86e−4.
  On the 733 sphere hits the maximum step-halving difference was 0.00619M
  (RMS per coordinate 1.44e−4 M). Neither a large coordinate momentum nor
  a growing measured energy identifies a capture boundary.

## E32 | common directions and finite backgrounds

![Multi-view diagnostics](results/views.png)

The same spherical scene is inspected from three rotated camera positions
R_z(θ)(9,0,.35) with basis built in each rotated coordinate system. Endpoint
coordinates in the JSON are local to these rotated axes. At 898M, budget
160M, h=.25M, radius 13M, screen field .78, 1024 pixels/view:

| θ | V1 hits | wide hits | common hits | label changes | endpoint RMS/component (M) | mean J_R V1 → wide |
|--:|--:|--:|--:|--:|--:|--:|
|0°|733|737|730|10|0.678|1.856e−5 → 1.225e−5|
|45°|769|774|765|13|1.300|8.659e−5 → 7.153e−5|
|90°|790|795|789|7|1.339|6.412e−5 → 5.454e−5|

`results/diagnostic.npz` stores per-model, per-angle status, log energy,
frequency and sparse J_R. Status: 0 budget/unresolved, 1 finite sphere
(not null infinity), 4 invalid metric, 5 time domain, 6 integration failure.
Missing frequency, common displacement and unmeasured J_R are NaN.
Only 0 and 1 occurred. No status here validates a capture.

For each left/right half-screen, select 20% and 85% V1 travel-time ranks
from the common hits. Independently integrate 12 paired full paths with E28
DOP853, Jacobi, Ricci/Weyl affine integrals and stencil .006M. All 24 paths
reached the sphere within 1.38e−4M of E29 (acceptance gate .005M);
maximum sampled absolute null defect including trial stages was 1.24e−4.
See `results/beams.json` for each path, including screen defects and
denominator flags. J_R is the affine integral of the squared Frobenius
norm of the Ricci tidal part. Its **unweighted paired sample mean** fell
for every view, but only 11/12 individual directions improved. These are
four deliberately selected beams per view, not an image integral, error
bound against numerical relativity, or evidence for replacing V1.

**Additional duration stress check:** running just the 291 E24 guarded
directions from camera to 320M (h=.25M) still gave 291 budget stops and
no numerical guard. Median endpoint ln E_n grew to 101.37. This extension
is a one-step-size stress check, not a demonstrated 320M error bound.
