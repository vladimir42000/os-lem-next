# Plan
The task list and everything a new session needs that the code does not say. Take the first task that is not done and not blocked. Finished tasks are deleted
here and recorded in `STATUS.md`.

## Tasks
Each task is one session, one branch and one pull request. If a task turns out bigger, deliver a working part and split the rest here. The brackets name the
suggested model. Reviews: Opus, high effort.

Tasks merged since the last review: 4 (7a, 10, 13 first part, silent errors). Last review: 2026-12-30, of PR 17 to 21. It proposes the version tag `v0.1.0` on
its own merge commit; the next review starts from that tag.

Order: V1, V2, then V3 whenever exports arrive. Then 2, 3, 4, 7b, 8, 9, 15, 16 (no waiting for measurements), U before any production optimiser. 5, 12 and 13
when unblocked.

**V1. Label the evidence.** [Sonnet, medium effort] No physics change. Mark the POC3 limits in `test_reference_programs.py` as historical compatibility evidence
(stored segments, same numbers). Add a convergence report and test apart from it: POC3 impedance 200-1000 Hz, largest difference from AKABAK 0.0645 ohm as
stored, 0.1013 with 32 times the segments (closed form the same), so the 0.071 limit holds only as stored. Put the goal into `CLAUDE.md`: "The objective of
OS-LEM is physical predictive accuracy, numerical reliability and generalisation across unseen designs. Agreement with external simulation programs is valuable
compatibility evidence. No physical or numerical formulation shall be selected solely because it reduces discrepancies against a particular reference case."
Write the validation matrix (network against kind) and change "Trusted: POC2, POC3" below to compatibility only.

**V2. Blind cases B1-B6.** [Opus, high effort] *After V1.* New drivers and sizes: closed box, bass reflex, offset line, front horn with both chambers,
two-segment back-loaded horn, band-pass. Commit inputs, predictions, solver commit, air, frequency ranges and limits before Vladimir runs Hornresp. Also ask for
AKABAK A1-A3 (existing closed box, reflex, exponential horn).

**V3. Add the exports.** [Sonnet, medium effort] *Needs Vladimir's exports.* Original files, never edited.

**2. Finite-distance mode.** [Opus, high effort] Exact on-axis pressure of a baffled piston against numerical integration, a far-field warning, the convention
stated in exports and studio. Default behaviour and old curves unchanged.

**3. Strict engine comparison.** [Sonnet, medium effort] A failed row exits non-zero, finite checks, machine-readable results, true peak memory, one NGSolve
minimum version.

**4. 3D round body from CAD with a driver.** [Opus, high effort] NGSolve BEM, free-standing; throat tagging, mesh and source preview; load in Pa s/m3; impedance
matrix interface. Done when: agrees with the round solver on three meshes.

**15. Two ports.** [Opus, high effort] *After 8.* Coupled pistons on one body: reciprocity, passive power, balance.

**16. Vented cabinet.** [Opus, high effort] *After 15.* Interior, port, finite baffle; measurement needed to call it validated.

**U. Uncertainty and sensitivity.** [Opus, high effort] How driver, geometry and air tolerances move the results.

**5. Studio, second step.** [Sonnet, medium effort] What Vladimir misses after trying the first version (`python -m os_lem.studio`). Likely: open a saved
`model.yaml`, keep an earlier result for comparison, the 1D networks. *Blocked until Vladimir has tried it for ten minutes.* A button for the optimiser
(`os_lem.optimize`; its `progress` can stop it) once he has said what "good" means: band, coverage, and which of the four terms counts most.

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

- bempp-cl and BEAT agree to three digits; BEAT is 50 times faster and has symmetry, so bempp-cl can go.
- BEAT at 16 kHz (quarter): 3.9 %, 0.5 dB, 35 s. That is the mesh: 8 per wavelength gives 2.3 %. On the processor it needs 5.5 times its matrix in memory; on
  the card that would be 19 GB at 30 kHz: *the* open question.
- NGSolve needs no new dependency or symmetry, but takes 145 solver steps. Neither has a baffle a horn opens into.
- BEAT is young (0.15), GPL-3, needs Julia (1.1 GB), and is not `beat-engine` on PyPI. Tendency: BEAT for symmetric horns, NGSolve as the independent check and
  for whole bodies.
- 30 kHz size (300 mm horn): 164,000 triangles, 53 GB dense matrix, 3.4 GB as a quarter. Workstation: 8 cores, 64 GB RAM, NVIDIA 8 GB;
  by the matrix alone 30 kHz with quarter symmetry, 16 kHz without. Also known: Boundary Lab (BEM-FEM-LEM desktop tool, GPL, uses BEAT).

**8. 3D horns with symmetry.** *After 7b.* [Opus, high effort] Quarter and half models with the chosen engine. Done when: matches the round solver on a round
horn, and ausolveris `rectangular_horn.py` on a rectangular one. `read_surface` gives whole bodies: halves and quarters still need cutting.

**9. Couple 3D to the driver network.** [Opus, high effort] Same interface as `RoundHornElement` in `model.py`: one `unit_solution(frequency)` that gives the
source impedance and the field.

**11. Asymmetric shapes to 30 kHz.** [Opus, high effort] Compressed or fast BEM; see the memory figures below.

**12. Our own measured horn.** [Sonnet, medium effort] Printed horn with a B&C DE250 or JBL 2426H. Compare absolute level, phase and impedance, not only the
shape of the polar curves. *Blocked until Vladimir is home.* Protocol below.

**13. Version 1.0.** [Sonnet, medium effort] *After 9; Vladimir says what 1.0 must hold.* Add a 3D example to `examples/tutorial.py`, repeat the README's
install steps on a clean Ubuntu, set the version number.

## Validation (approved by Vladimir, 2027-01-02)
- Kinds: M mathematics (exact solution), C convergence, X other software, E measurement, U input uncertainty. A pass in one never counts for another. U may be
  documented first. Predictive accuracy is claimed only with E.
- Keep the default air (343.2, 1.2041); a comparison states the other program's air. Export interpolation lives only in comparison code. Fitted step counts are
  a hypothesis until Vladimir confirms them in AKABAK.
- Established theory: published source, exact test, convergence, independent numerics. An empirical correction also needs a validity range and blind success on
  measured enclosures of at least two types.
- Maths and convergence go before old external curves; a worse comparison is measured, explained and reviewed by someone else. No existing limit is loosened
  without Vladimir. Keep calibration and reserved measurements apart.
- No more work on POC2 or POC3 just to make differences smaller.
- Provisional limits for new, equivalent cases (set before the reference is seen; add a relative part where the level calls for it): C, doubling a 16x
  refinement changes under 0.005 ohm, 0.005 dB, 0.001 mm. Hornresp 0.005 ohm, 0.001 mm, mean SPL 0.01 dB. AKABAK as exported: SPL mean 0.1 / max 0.5 dB, ohm
  0.015 / 0.07, 0.0015 mm, phase 1 / 5 degrees. E, until repeatability is known: peak frequencies 2 %, |Z| 5 %, SPL 1 dB RMS.
- Measurements authorised: E1 one woofer free, sealed, vented; E2 printed horn with compression driver; E3 back-loaded horn; E4 stuffed line.

## Interfaces between modules
- Geometry gives an outline: (z, r) points in metres, or a surface mesh in 3D (`SurfaceMesh`).
- A field solver gives, per frequency, the source impedance (Pa s/m3) and the pressure field for a unit source velocity.
- The LEM network gives the actual source velocity. Nothing else crosses over.

## Facts worth keeping
**Reference data**
- Trusted: POC2, POC3 (original AKABAK and Hornresp exports).
- Not usable: old os-lem "AKABAK" flare cases are surrogates. AKABAK Case A resonates near 34 Hz, but its driver in 5 L closed should be near 150 Hz, so it
  describes another system.
- Hornresp SPL is not an on-axis pressure: compare `hornresp_spl_db` in `tests/test_hornresp.py` with it, our own SPL below 200 Hz only. Its combined phase
  (CPhase) has the opposite polarity to ours and AKABAK's, and no time of flight.
- Hornresp's vented box adds leakage (QL = 7) and end corrections to the port. Entered as a back-loaded horn with the box as throat chamber it has neither.
  Chambers are lumped with resonances masked, else tubes of length Lrc or Vtc / Atc.
- One more Hornresp case: a column in `tests/reference/hornresp/inputs.csv`, our `model.yaml`, then in Hornresp chamber resonances masked, output combined with
  path length 0, and `File > Export > All Chart Data` in the Acoustical Power window.
- Air: Hornresp 344 m/s and 1.205 kg/m3. AKABAK 2.1 its own setting (343.3 and 1.1871 on Vladimir's computer), whatever a script says: `File > Preferences >
  Physical system constants`. Give a model the air of the program it is compared with.
- AKABAK's exported phase holds no time of flight. An export interpolates: straight lines over log frequency between the steps the diagram was solved at (POC2:
  300, impedance 200; POC3: 600), across phase jumps too. Do the same to our curve before comparing (`tests/test_akabak.py`), or set far more steps before
  exporting. *From Vladimir, when convenient: do these diagrams in AKABAK say 200, 300 and 600? Blocks nothing.*
- Hornresp's Mmd is the bare moving mass. AKABAK's `Def_Driver` takes fs instead, air included. Hornresp converts with 8/3 rho a^3: its convention, no evidence
  of how a manufacturer measured.
- AKABAK Free cannot save results. The amateur licence is free, by email, bound to one PC.

**Horn shapes**
- A Hornresp Le Cleac'h profile export (1 inch throat, 320 Hz, T 0.8, 180 degrees) would close the last open check. *From Vladimir, when convenient; blocks
  nothing.*
- The ST260 (at-horns.eu) is an OS-SE with a roll-back, 260 x 83 mm, STEP and STL only, CC BY-NC-SA: link it, do not copy it here. Its designer calls the R-OSSE
  sample an approximation of it. The ST260W (260 x 52 mm) is a different, wider horn with published R-OSSE values.
- *From Vladimir, when convenient; blocks nothing:* a STEP file saved by FreeCAD (a horn with its throat plugged) to try `read_surface` on, and a REW text
  export for the file reader.
- NGSolve reads STEP: `netgen.occ.OCCGeometry(path).shape` times a half-plane face would give a round horn's outline in a few lines.
- The ABEC project ST260-ABEC_project.zip would show how the designer defines throat impedance, the one place where we differ from him. *From Vladimir, when
  convenient; blocks nothing.*

**Pipe ends**
- The paper behind our pipe-end radiators (arXiv 0811.3625, eqs. 21-22) also has a fit within 2 % up to ka = 3. It is not causal, which a frequency-domain
  solver does not need. Its behaviour above ka = 3.83 has to be checked first.

**Compression drivers**
- Thiele-Small values do not describe phase plug and rear chamber. Fit those to an impedance curve. Users report a DE250 internal exit cone of 6.84 degrees half
  angle; it is acoustically part of the horn.

**Measuring a horn**
- Microphone at 1 m, everything at least 1.2 m from any surface, 4.5 ms gate, trust above about 500 Hz. Every 10 degrees from 0 to 90, turning around the mouth.
  Export text from REW, plus one impedance sweep.
- Write down the centre of rotation and photograph the mount: moving the centre from mouth to throat (52 mm) alone changes 60 to 90 degrees by about 1 dB, and
  the ST260W page states neither.
