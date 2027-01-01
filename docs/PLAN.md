# Plan

The task list and everything a new session needs that the code does not say.
Take the first task that is not done and not blocked. Finished tasks are deleted
here and recorded in `STATUS.md`.

## Tasks

Each task is one session, one branch and one pull request. If a task turns out
bigger, deliver a working part and split the rest here. The brackets name the suggested
model. Reviews: Opus, high effort.

Tasks merged since the last review: 3 (7a, 10, 13 first part). Last review: 2026-12-30, of PR 17 to 21. It proposes the version tag `v0.1.0` on
its own merge commit; the next review starts from that tag.

**5. Studio, second step.** [Sonnet, medium effort] What Vladimir misses after trying the first version
(`python -m os_lem.studio`). Likely: open a saved `model.yaml`, keep an earlier result for comparison, the 1D networks.
*Blocked until Vladimir has tried it for ten minutes.* A button for the optimiser (`os_lem.optimize`; its `progress`
can stop it) once he has said what "good" means: band, coverage, and which of the four terms counts most.

**7b. Choose the 3D engine.** [Opus, high effort] *Needs Vladimir: run this on the GPU workstation, send the output, then decide.*

    pip install bempp-cl numba pyopencl "git+https://github.com/JWSound/BEAT_Engine@d140ef6"
    python -m beat_engine instantiate --backend cuda          # after installing Julia 1.12 from julialang.org
    python tools/compare_3d_engines.py --gpu --up-to 30000 --limit-minutes 60

Found without a GPU, two processor threads, 300 mm horn, error of the pressure at 1 m and of the throat impedance:

| engine | elements | 4 kHz | time | 8 kHz | time | 30 kHz, forecast |
|---|---|---|---|---|---|---|
| bempp-cl | 6 flat per wavelength | 2.4 %, 0.6 % | 61 s | - | - | 53 GB matrix, 38 h |
| BEAT Engine, whole | the same | 2.4 %, 0.6 % | 1.2 s | 1.9 %, 0.2 % | 13 s | 53 GB matrix, 2.7 h |
| BEAT Engine, quarter | the same | 2.4 %, 0.6 % | 0.3 s | 1.9 %, 0.2 % | 2.4 s | 3.4 GB matrix, 9 min |
| NGSolve BEM, whole | 2 curved, cubic | 0.2 %, 0.1 % | 2 min | 0.3 %, 0.1 % | 4 min | 7.5 GB in all, 1 h |

- bempp-cl and BEAT are the same method and agree to three digits. BEAT is 50 times faster and has symmetry: bempp-cl can go.
- BEAT at 16 kHz (quarter): 3.9 %, 0.5 dB, 35 s. That is the mesh, not single precision: 8 per wavelength gives 2.3 %.
- BEAT needs 5.5 times its matrix in memory on the processor. On the card that would be 19 GB at 30 kHz: *the* open question.
- NGSolve needs no new dependency and no symmetry, but its solver takes 145 steps; a better preconditioner was not tried.
- None has an infinite baffle that a horn opens into: a baffled horn needs our own coupling at the mouth.
- BEAT is young (0.15), GPL-3, needs Julia (1.1 GB, 6 minutes to set up), and is not `beat-engine` on PyPI, a music program.
- Tendency: BEAT for symmetric horns, NGSolve as the independent check and for whole bodies, if the card has room.

**8. 3D horns with symmetry.** *After 7b.* [Opus, high effort] Quarter and half models with the chosen engine.
Done when: matches the round solver on a round horn, and ausolveris
`rectangular_horn.py` on a rectangular one. `read_surface` gives whole bodies: halves and quarters still need cutting.

**9. Couple 3D to the driver network.** [Opus, high effort] Same interface as `RoundHornElement` in `model.py`:
one `unit_solution(frequency)` that gives the source impedance and the field.

**11. Asymmetric shapes to 30 kHz.** [Opus, high effort] Compressed or fast BEM; see the memory figures below.

**12. Our own measured horn.** [Sonnet, medium effort] Printed horn with a B&C DE250 or JBL 2426H.
Compare absolute level, phase and impedance, not only the shape of the polar curves.
*Blocked until Vladimir is home.* Protocol below.

**13. Version 1.0.** [Sonnet, medium effort] *After 9; Vladimir says what 1.0 must hold.* Add a 3D example to
`examples/tutorial.py`, repeat the README's install steps on a clean Ubuntu, set the version number.

## Interfaces between modules

- Geometry gives an outline: (z, r) points in metres, or a surface mesh in 3D (`SurfaceMesh`).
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
- One more Hornresp case: a column in `tests/reference/hornresp/inputs.csv`, our `model.yaml`, then in Hornresp chamber
  resonances masked, output combined with path length 0, and `File > Export > All Chart Data` in the Acoustical Power window.
- Air: Hornresp 344 m/s and 1.205 kg/m3. AKABAK 2.1 its own setting (343.3 and 1.1871 on Vladimir's computer), whatever a
  script says: `File > Preferences > Physical system constants`. Give a model the air of the program it is compared with.
- AKABAK's exported phase holds no time of flight. An export interpolates: straight lines over log frequency between the
  steps the diagram was solved at (POC2: 300, impedance 200; POC3: 600), across phase jumps too. Do the same to our curve
  before comparing (`tests/test_akabak.py`), or set far more steps before exporting. *From Vladimir, when convenient:
  do these diagrams in AKABAK say 200, 300 and 600? Blocks nothing.*
- Hornresp's Mmd is the bare moving mass. AKABAK's `Def_Driver` takes fs instead, air included. Hornresp
  converts with 8/3 rho a^3: its convention, no evidence of how a manufacturer measured.
- AKABAK Free cannot save results. The amateur licence is free, by email, bound to one PC.

**3D size at 30 kHz** (300 mm horn, 6 elements per wavelength, single precision)
- Counted on the horn of task 7b: 164,000 triangles, 53 GB as a dense matrix. Quarter model: 3.4 GB.
- Workstation: 8 cores, 64 GB RAM, NVIDIA GPU with 8 GB. By the matrix alone this allows 30 kHz with quarter
  symmetry and about 16 kHz without; the working space may take more than half of it (7b).

**Existing tools** (surveyed December 2026)
- Boundary Lab: coupled BEM-FEM-LEM desktop tool, GPL. Its solver BEAT Engine is a package of its own, called from Python.
- NGSolve has built-in BEM since August 2025; bempp-cl is the older Python BEM library.

**Horn shapes**
- A Hornresp Le Cleac'h profile export (1 inch throat, 320 Hz, T 0.8, 180 degrees) would
  close the last open check. *From Vladimir, when convenient; blocks nothing.*
- The ST260 (at-horns.eu) is an OS-SE with a roll-back, 260 x 83 mm, STEP and STL only, CC BY-NC-SA:
  link it, do not copy it here. Its designer calls the R-OSSE sample an approximation of it.
  The ST260W (260 x 52 mm) is a different, wider horn with published R-OSSE values.
- *From Vladimir, when convenient; blocks nothing:* a STEP file saved by FreeCAD (a horn with its throat
  plugged) to try `read_surface` on, and a REW text export for the file reader.
- NGSolve reads STEP: `netgen.occ.OCCGeometry(path).shape` times a half-plane face would give a round
  horn's outline in a few lines.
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
