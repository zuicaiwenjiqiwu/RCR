# E45 / E46 / E48: film-frame diagnostics

From the repository root with the BBH dependencies and an FP64 OpenCL device:

```sh
python -m experiments.binary_black_hole.production_aa.run output/e48 --match 5060
python -m experiments.binary_black_hole.production_aa.compare --match 5060
bash deploy/slurm/binary_black_hole/e46.sh --dry-run
```

The default E48 job uses the 15M candidate, six times in M, 1920×1080,
h=.125M, and 80M of backward tracing. Use a fresh directory. The camera
follows E47; each ray uses E40/E42 and a finite-sphere background only for a
verified crossing. A separate E44 visualization is not burned into these frames.

Mark both sides of a 4-neighbor boundary when status differs, RGB changes
by at least 26 display codes, or both endpoints hit the sphere at least
1.25M apart. Each marked pixel gets four additional GPU rays at
(±sqrt(5/48), ±sqrt(5/48)) in pixel units. Together with the center these
five equal weights reproduce the unit square's second moments. Average
linear sky and gas first, then expose once. The center status PNG uses
raw values 0 (unresolved) and 1 (finite crossing), not 0 and 255. The
uncertainty PNG encodes sampled unresolved fraction ×255. Its gray pixels
contain mixed classifications; dark optical regions are not established
capture. Any failed metric or ray aborts the frame.

RTX 5060 test at 96×54 against a 384×216 regular reference integrated down
to 96×54, described by compare.py (same .125M, 80M and FP64). Mean error
is over all RGB codes; P99 and max use each pixel's largest channel error.

| M | Mean center → adaptive | P99 | Max |
|---|---:|---:|---:|
|450|4.193 → 2.939|50.17 → 33|155 → 75|
|898|3.467 → 2.223|67.51 → 36.17|132 → 98|

Neither this finite 4×4 grid nor the center-to-adaptive change in E48
establishes convergence. A center-only detector can miss a thin ring or
a subpixel star entirely. This is not temporal antialiasing. RTX timings
include periods of GPU sharing and must not be used to infer A100 performance.

E46 needs an authenticated Slurm login and the active RCR Python environment.
Run `bash deploy/slurm/binary_black_hole/e46.sh --submit` once to request
a 15-minute debug allocation. It first executes the E39 parity gate, then
requires NVIDIA A100 MIG 1g.5gb with 4–6 GiB exposed. The 256×144 test
at 450M and 898M runs each frame three times and checks display and mask
repeatability. Trial 0 is not a warm measurement. Use trials 1–2 in
`output/e46/JOBID/wide/results.json`, together with E39 records under
`output/e39/JOBID`. A dry run is not a hardware result.
