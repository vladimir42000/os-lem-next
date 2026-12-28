# Plan

The task list and everything a new session needs that the code does not say.
Take the first task that is not done and not blocked. Finished tasks are deleted
here and recorded in `STATUS.md`.

## Tasks

Each task is one session, one branch and one pull request. If a task turns out
bigger, deliver a working part and split the rest here. The brackets name the suggested
model. Reviews: Opus, high effort.

Tasks merged since the last review: 1

**1. Correct the pipe-end radiators.** [Opus, high effort] `_z_pade` in `elements/radiator.py` has a sign error:
the numerator needs `- d2*x*x` (from Z = (1+R)/(1-R), Silva et al. 2009, arXiv 0811.3625).
`flanged_piston` and `unflanged_piston` have 2.3 and 2.8 times too much low-frequency
radiation resistance, and a negative one at high ka. POC2 and POC3 do not use them.
Also: a radiator on the driver's front node takes its SPL from cone velocity times its own
area, which is wrong when a chamber shares that node or the area is not Sd.
Done when: resistance tends to (ka)^2/2 and (ka)^2/4, stays positive up to ka = 30, and a
radiator behind a front chamber gives the SPL of a zero-length round horn at low ka.

**2. Horn profiles.** [Sonnet, medium effort] Le Cleac'h, hyperbolic (Salmon family), OS-SE and R-OSSE, as one
geometry module used by both the 1D and the round solver.
Done when: each formula is checked against its published definition, and the R-OSSE
sample in its author's paper comes out 260 mm wide and just under 80 mm long.

**3. First comparison with a real measurement.** [Opus, high effort] ATH ST260, free-standing, 1 inch throat.
Compare polar curves normalized to on-axis; driver parameters are then not needed.
Sources: geometry at-horns.eu/ST260.html (CC BY-NC-SA, so link it, do not copy it into
the repository); measurement mtg-designs.com, waveguide shootout, 1 m, 4.5 ms gate,
pictures only. Ignore the band above 14 kHz, where the driver's phase plug dominates.
Done when: the differences per angle are reported honestly in `STATUS.md`.

**4. Import and export.** [Sonnet, medium effort] Read and write FRD and ZMA, read REW text exports, write a
result bundle. Read a round horn outline from a CSV or from the section of an STL.

**5. Studio, smallest useful version.** [Sonnet, medium effort] Move only what works from os-lem-studio
(`backend/`, `frontend/`): choose or draw a round horn, enter a driver, see SPL,
impedance and polar map. *Needs Vladimir: ten minutes of trying it.*

**6. Optimiser for round horns.** [Sonnet, medium effort] Move `adaptive.py` and `workshop.py` from os-lem-opt.
Goal function: smooth directivity and impedance. *Needs Vladimir: what "good" means.*

**7. Choose the 3D engine.** [Opus, high effort] Same three cases (cap on a sphere, baffled piston, round
horn against our own solver) on bempp-cl, NGSolve BEM and BEAT Engine. Compare error,
memory, time and installation. *Needs Vladimir: run one script on the GPU workstation,
then decide.*

**8. 3D horns with symmetry.** [Opus, high effort] Quarter and half models with the chosen engine.
Done when: matches the round solver on a round horn, and ausolveris
`rectangular_horn.py` on a rectangular one.

**9. Couple 3D to the driver network.** [Opus, high effort] Same interface as `RoundHornElement` in `model.py`:
one `unit_solution(frequency)` that gives the source impedance and the field.

**10. 3D geometry from FreeCAD, STEP and STL.** [Sonnet, medium effort] Reuse ausolveris `cad_mesh.py`.

**11. Asymmetric shapes to 30 kHz.** [Opus, high effort] Compressed or fast BEM; see the memory figures below.

**12. Our own measured horn.** [Sonnet, medium effort] Printed horn with a B&C DE250 or JBL 2426H.
*Blocked until Vladimir is home.* Protocol below.

**13. Version 1.0.** [Sonnet, medium effort] Tutorial, worked examples, installation on a clean Ubuntu.

## Interfaces between modules

- Geometry gives an outline: (z, r) points in metres, or a surface mesh in 3D.
- A field solver gives, per frequency, the source impedance (Pa s/m3) and the pressure
  field for a unit source velocity.
- The LEM network gives the actual source velocity. Nothing else crosses over.

## Facts worth keeping

**Reference data**
- Trusted: POC2, POC3 (original AKABAK and Hornresp exports).
- Not usable: old os-lem "AKABAK" flare cases are surrogates. AKABAK Case A resonates near
  34 Hz, but its driver in 5 L closed should be near 150 Hz, so it describes another system.
- Hornresp SPL is not an on-axis pressure: compare it below 200 Hz only.
- AKABAK Free cannot save results. The amateur licence is free, by email, bound to one PC.

**3D size at 30 kHz** (300 mm horn, 6 elements per wavelength, single precision)
- Full model: about 190,000 triangles, 73 GB as a dense matrix. Quarter model: about 5 GB.
- Workstation: 8 cores, 64 GB RAM, NVIDIA GPU with 8 GB. Dense on the GPU this allows
  30 kHz with quarter symmetry (tight) and about 16 kHz without symmetry.

**Existing tools** (surveyed December 2026)
- Boundary Lab / BEAT Engine: coupled BEM-FEM-LEM desktop tool, GPL, solver in Julia.
- NGSolve has built-in BEM since August 2025; bempp-cl is the older Python BEM library.

**Compression drivers**
- Thiele-Small values do not describe phase plug and rear chamber. Fit those to an
  impedance curve. Users report a DE250 internal exit cone of 6.84 degrees half angle;
  it is acoustically part of the horn.

**Measuring a horn**
- Microphone at 1 m, everything at least 1.2 m from any surface, 4.5 ms gate, trust above
  about 500 Hz. Every 10 degrees from 0 to 90, turning around the mouth. Export text from
  REW, plus one impedance sweep.
