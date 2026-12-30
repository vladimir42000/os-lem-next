# Plan

The task list and everything a new session needs that the code does not say.
Take the first task that is not done and not blocked. Finished tasks are deleted
here and recorded in `STATUS.md`.

## Tasks

Each task is one session, one branch and one pull request. If a task turns out
bigger, deliver a working part and split the rest here. The brackets name the suggested
model. Reviews: Opus, high effort.

Tasks merged since the last review: 4 (half-wave waveguides, with the stuffing refusal; one phase
for every pressure; the driver's moving mass; the tractrix name). A review is due after 4e.
Version tag `v0.1.0`: when 4e to 4g are merged and reviewed. They come from the outside audit of PR 13.

**4e. Driver input that cannot be misread.** [Opus, medium effort] `em_explicit`: refuse the bare key `Mms`, whose
meaning changed on 2026-12-30, and name `Mmd` and a new unambiguous key (say `Mms_with_air`) in the error; keep an
old file as a test. Check each unit against its quantity, driver and elements, and add g, kg, mm/N, N/A and the like.
Finite and range checks alike in both driver models (voltage 0, NaN, negative), also for `loss`. Allow `Rms` beside
`Mmd` in `ts_classic`, for Q measured in a baffle; test on a driver of known `Rms` whose Fs and Q are computed with
the exact baffled-piston load. `summary.json`: bare mass used, package version and commit.

**4f. Group delay that is right or says it is not.** [Opus, medium effort] A zero-pressure source must change
nothing. Better: differentiate the phase locally (solve beside each frequency) instead of unwrapping. No value at a null.
Tests: silent source at 0.5 m beside one at 3 m with 1 kHz steps; two paths of known delay, coarse against dense.

**4g. Say when a 1D line is too coarse or a duct too long.** [Opus, medium effort] Pick the number of segments from
the area change and the highest frequency, or warn; test an open cone against the exact spherical-wave solution (the
present test has 400 segments and a rigid end). Warn when a `duct` reaches k*L about 0.5; test a vented box against a
distributed port. Check stuffing at every frequency solved, for every line. `conical_line.yaml` (16 segments)
is up to 3 dB off at its mouth near 1.9 kHz.

**5. Studio, smallest useful version.** [Sonnet, medium effort] Move only what works from os-lem-studio
(`backend/`, `frontend/`): choose or draw a round horn, enter a driver (ask for data sheet `Mms` or bare `Mmd`), see SPL,
impedance and polar map. Use `write_bundle`, `read_response` and `read_outline_stl/csv`. First let
`ResponseData` know whether it holds dB SPL or ohms and which distance was taken off its phase (unknown for foreign
files), refuse a phase column that is announced but empty, and let `write_bundle` leave nothing behind on a disk error. Show `result.warnings` where they are seen. *Needs Vladimir: ten minutes of trying it.*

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
Compare absolute level, phase and impedance, not only the shape of the polar curves.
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
- Hornresp SPL is not an on-axis pressure: compare it below 200 Hz only. Its combined phase (CPhase)
  has the opposite polarity to ours and AKABAK's, and no time of flight.
- AKABAK's exported phase holds no time of flight. Where it jumps from -180 to +180 degrees the printed
  value may be interpolated across the jump: single points up to 175 degrees off, level right.
- Hornresp's Mmd is the bare moving mass. AKABAK's `Def_Driver` takes fs instead, air included. Hornresp
  converts with 8/3 rho a^3: its convention, no evidence of how a manufacturer measured.
- AKABAK Free cannot save results. The amateur licence is free, by email, bound to one PC.

**3D size at 30 kHz** (300 mm horn, 6 elements per wavelength, single precision)
- Full model: about 190,000 triangles, 73 GB as a dense matrix. Quarter model: about 5 GB.
- Workstation: 8 cores, 64 GB RAM, NVIDIA GPU with 8 GB. Dense on the GPU this allows
  30 kHz with quarter symmetry (tight) and about 16 kHz without symmetry.

**Existing tools** (surveyed December 2026)
- Boundary Lab / BEAT Engine: coupled BEM-FEM-LEM desktop tool, GPL, solver in Julia.
- NGSolve has built-in BEM since August 2025; bempp-cl is the older Python BEM library.

**Horn shapes**
- A Hornresp Le Cleac'h profile export (1 inch throat, 320 Hz, T 0.8, 180 degrees) would
  close the last open check. *From Vladimir, when convenient; blocks nothing.*
- The ST260 (at-horns.eu) is an OS-SE with a roll-back, 260 x 83 mm, STEP and STL only, CC BY-NC-SA:
  link it, do not copy it here. Its designer calls the R-OSSE sample an approximation of it.
  The ST260W (260 x 52 mm) is a different, wider horn with published R-OSSE values.
- `read_outline_stl` has only seen Netgen's files. Any STL saved from FreeCAD or another CAD program
  would test it. *From Vladimir, when convenient; blocks nothing.* The same for a REW text export.
- NGSolve reads STEP: `netgen.occ.OCCGeometry(path).shape` times a half-plane face gives the wall
  outline in a few lines (useful for task 10).
- The ABEC project ST260-ABEC_project.zip would show how the designer defines throat impedance,
  the one place where we differ from him. *From Vladimir, when convenient; blocks nothing.*

**Pipe ends**
- The paper behind our pipe-end radiators (arXiv 0811.3625, eqs. 21-22) also has a fit within
  2 % up to ka = 3. It is not causal, which a frequency-domain solver does not need. Its
  behaviour above ka = 3.83 has to be checked first.

**Compression drivers**
- Thiele-Small values do not describe phase plug and rear chamber. Fit those to an
  impedance curve. Users report a DE250 internal exit cone of 6.84 degrees half angle;
  it is acoustically part of the horn.

**Measuring a horn**
- Microphone at 1 m, everything at least 1.2 m from any surface, 4.5 ms gate, trust above
  about 500 Hz. Every 10 degrees from 0 to 90, turning around the mouth. Export text from
  REW, plus one impedance sweep.
- Write down the centre of rotation and photograph the mount: moving the centre from mouth
  to throat (52 mm) alone changes 60 to 90 degrees by about 1 dB, and the ST260W page states neither.
