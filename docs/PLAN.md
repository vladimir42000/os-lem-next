# Plan

The task list and everything a new session needs that the code does not say.
Take the first task that is not done and not blocked. Finished tasks are deleted
here and recorded in `STATUS.md`.

## Tasks

Each task is one session, one branch and one pull request. If a task turns out
bigger, deliver a working part and split the rest here. The brackets name the suggested
model. Reviews: Opus, high effort.

Tasks merged since the last review: 4 (4g, 4f, 5 first version, 4h first half). Last review: 2026-12-30, of PR 11 to 15.
Version tag `v0.1.0`: due now that 4f is merged; the next review starts with 4g, 4f, the studio and 4h.

**4h. Validation collection, second half.** [Sonnet, medium effort] `pytest -rs` names the Hornresp files that are missing;
once they are there, the tests compare. Explain what misses a limit; the limits and `tests/predictions` stay.
*Blocked until Vladimir has run Hornresp on the six cases and read two numbers in AKABAK:*
- AKABAK, `File > Preferences > Physical system constants`: sound velocity and medium density as they stand now.
- Hornresp, freshly started (its air can be changed for a session; it must be 344 m/s and 1.205 kg/m3).
  `Tools > Options`: throat chamber and rear chamber resonances masked. No filter, filling, lossy or semi-inductance.
- One new record per column of `tests/reference/hornresp/inputs.csv`, values from top to bottom. Double-click the label
  L12 or L23 for Con or Exp, the label Nd for TH (tapped horn only). Chamber type `Rear Lined` for `closed_box` and
  `exponential_horn`. Hornresp then shows F12 = 91.1 for `exponential_horn` and F23 = 39.4 for `back_loaded_horn`.
- Calculate. For `bass_reflex`, `transmission_line` and `back_loaded_horn`: `Tools > Output > Combined` (older versions:
  `Tools > Combined Response`), path length 0. In the Acoustical Power window `File > Export > All Chart Data`: `export.txt`.
- In the Input Parameters window `File > Export > Hornresp Record`: `record.txt`. Both go into the folder of the case.

**5. Studio, second step.** [Sonnet, medium effort] What Vladimir misses after trying the first version
(`python -m os_lem.studio`). Likely: open a saved `model.yaml`, keep an earlier result for comparison, the 1D networks.
*Blocked until Vladimir has tried it for ten minutes.*

**6. Optimiser for round horns.** [Sonnet, medium effort] Move `adaptive.py` and `workshop.py` from os-lem-opt.
Goal function: smooth directivity and impedance. A button in the studio can come later.
*Needs Vladimir: what "good" means; until then build it with weights that can be changed.*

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
- Hornresp SPL is not an on-axis pressure: compare `hornresp_spl_db` in `tests/test_hornresp.py` with it, our own SPL
  below 200 Hz only. Its combined phase (CPhase) has the opposite polarity to ours and AKABAK's, and no time of flight.
- Hornresp's vented box adds leakage (QL = 7) and end corrections to the port. Entered as a back-loaded horn with the box
  as throat chamber it has neither. Chambers are lumped with resonances masked, else tubes of length Lrc or Vtc / Atc.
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
