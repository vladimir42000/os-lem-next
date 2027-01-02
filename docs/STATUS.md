# Status
## Works
- General LEM and 1D waveguide networks: volumes, ducts, waveguides, radiators, one driver.
- Profiles: conical, exponential, stretched_tractrix (stretched to the given length; the closed form within 1e-9).
- Driver mass: the solver uses the bare mass (Mmd). `ts_classic` and a data sheet's mass (`Mms_with_air`) have the free-air load 8/3 rho a^3 taken off once; `Mmd` is used as given. Input impedance includes
  `series_resistance_ohm`. Hornresp's Mmd and fs agree within 0.05 %.
- Driver measured in a baffle: add `Mmd` and `Rms`. Made-up 15 inch: Bl within 0.2 %; without them mass 24 %, Rms 41 % high.
- Each value takes only units of its own quantity (g, mm/N, N/A, N s/m, kHz, ...), must be finite and in range, in both driver models, elements and observations. Unknown fields are refused, except in `meta` and `output`.
  `summary.json` states the driver values and segments used, version and commit.
- Closed box in absolute values, 5 Hz to 5 kHz: impedance, excursion and complex SPL equal the exact circuit within 1e-9. Resonance (68.5 Hz) and total Q (0.765) follow Small's formulas within 0.02 % and 0.4 %.
- 1D lines at, and 1e-15 to 0.3 beside, 1 to 65 half waves, with 1 to 64 segments and five loads, and with 1000 Np of loss: impedance, end values and profiles within 1e-9 of the closed form. No worse conditioned at a half
  wave than beside it.
- The number of segments of a 1D line is chosen for the frequencies solved; one given too coarse gets a warning. Open horns and a stuffed cone against exact solutions, to 20 kHz: throat reflection within 0.002, mouth flow 0.1
  dB (300 random horns, by hand: 0.0032, 0.6 dB in a resonance). A `duct` above k*L = 0.5 gets a warning; a port as `waveguide_1d` is exact.
- Experimental stuffing (Miki model): a uniform stuffed line agrees with the closed form. Refused where the material would give out power, checked on its own equations at every frequency solved.
- Horn shapes (`os_lem.profiles`): hyperbolic (Salmon), Le Cleac'h, OS-SE, R-OSSE, in YAML `profile: {shape: ...}` for `round_horn` and `waveguide_1d` (`examples/r_osse_horn.yaml`). `outside: {thickness: 5 mm}` closes the
  back.
  - R-OSSE: the author's sample is 260.0 mm wide and 77.7 mm long (paper: 260, just under 80).
  - Hyperbolic: 1D throat impedance within 0.2 % of the exact solution, T = 0 to 3.
  - Le Cleac'h: rebuilt wavefronts carry the Salmon area within 0.2 %. Length of six published horns within 2 % (the two smallest, in whole mm: 4 %). Mouth size against Le Cleac'h's own figures and radius rule: within 4 %.
  - OS-SE: reduces to the oblate spheroid; throat angle and termination follow the formula.
- Air as an optional input, `air: {sound_speed: 344 m/s, density: 1.205 kg/m3}`; what is left out stays 343.2 and 1.2041. Every element and result follows it (similarity, within 1e-9), also the size of a horn shape given by
  its `cutoff`.
- Equal to Hornresp on POC2 and POC3, 10 Hz to 20 kHz, in its air, with its lumped chamber and 16 times the segments. Largest differences: 0.00003 and 0.0002 ohm, 0.00002 mm, 0.0005 dB. Its SPL spreads each source's power
  evenly over the half space and sums with the phase of the flow; our SPL on the axis is 0.01 and 0.06 dB from it on average below 200 Hz.
- Equal to Hornresp 60.90 on six more cases (closed box, bass reflex, transmission line, front horn; predicted beforehand: back-loaded and tapped horn): 0.0002 ohm, 0.000002 mm, SPL mean 0.0002 dB at most. It has our plane
  waves and lumped chambers.
- Equal to AKABAK 2.1 on POC2 and POC3, 20 Hz to 20 kHz, in its air (343.3 m/s, 1.1871 kg/m3) and at its own frequencies. Its export draws straight lines between 200, 300 or 600 steps, which cuts off the tips of peaks and
  dips. The files do not say so: we found the numbers by trying, one more or less does not fit. Worst average of any band: SPL 0.004 dB below 200 Hz, 0.09 above, 0.011 ohm, 0.0004 mm, phase 0.8 degrees (POC3). Largest: 0.45
  dB, 0.06 ohm, 0.0013 mm, 4.1 degrees.
- Any network: electrical power equals losses plus radiated power, and turned lines change nothing: 1e-9, 20 random networks.
- Studio, `python -m os_lem.studio`: a page in the browser, on this computer only, no new dependency. Choose, draw or load (STL, CSV) a round horn, enter driver and chambers; shows SPL, impedance, excursion, group delay,
  polar map and warnings; overlays a measured curve; saves a bundle with polar map and model file. 100 frequencies to 20 kHz: 15 s on 2 cores, a new driver 4 s. Through its web interface a baffled piston equals the closed
  form, 50 Hz to 20 kHz: SPL 0.05 dB, impedance 0.1 %, excursion 0.3 %. The page itself was tried in Chrome by hand, no test.
- Round horns and radiators (`os_lem.round_horn`, NGSolve): free-standing or in an infinite baffle, 20 Hz to 30 kHz, impedance and polar response. 200 frequencies take 23 s, then 2 s from memory. Checked against a vibrating
  cap on a sphere, a baffled piston and power balance.
- Optimiser for round horns (`os_lem.optimize`): between bounds and size limits, for the lowest weighted sum of directivity ripple and spread, coverage error and impedance ripple, in dB. `examples/optimize_horn.py` (260 mm
  R-OSSE, 45 degrees, 1 to 16 kHz): 2.75 to 2.15 dB in 10 minutes, checked on twice the frequencies. Baffled piston: terms equal the closed form within 0.02 dB, best size within 1 %. Simulated against measured ST260W: ripple
  within 0.15 dB, spread 0.3.
- Driver on a round horn: the element `round_horn` loads any node, chambers are ordinary elements. Gives real SPL at any angle, electrical impedance and excursion (`examples/driven_round_horn.yaml`). Checked against:
  - closed-form circuit and baffled piston, 20 Hz to 30 kHz: within 0.05 dB;
  - ausolveris `c0b1fad`, baffled cone, with and without chamber, 50 Hz to 8 kHz, 0 to 75 degrees: 0.04 dB (impedance 0.002);
  - our 1D cone up to ka = 1 at the mouth: SPL within 0.12 dB on average;
  - electrical power equals losses plus far-field power within 0.5 % of the radiated power.
- Files (`os_lem.files`): reads FRD, ZMA and REW or AKABAK text exports (tab, space, comma or semicolon; decimal point or comma). Refuses what does not fit one format throughout; of 60,000 random files none was misread.
  `pressure_rms_pa` converts dB SPL, `impedance_ohm` ohms. Written FRD and ZMA read back exactly. `ResponseData` states `quantity` (dB SPL or ohms, from the column header, else the file ending) and the distance taken off its
  phase (our own files only), or None; the wrong conversion is refused, and so is a phase column that is empty. `write_bundle(result, folder)`: SPL as FRD, input impedance as ZMA, the rest as CSV (RMS), and `summary.json`
  with the model; on any error the folder stays as it was. `result.pressure_rms_pa(id)`: complex.
- `load_model` refuses a key given twice in a YAML file, with both lines. Plain `yaml.safe_load` still keeps the last.
- A driver face with no element is an error; a duct with nothing at one end warns (a misspelled port node moved `vented_box.yaml` from 34.3 to 6.7 ohm at 20 Hz without a word). A baffled horn's solution refuses points behind
  the baffle. A misspelled node of a line, radiator or volume still passes, unless it leaves a duct or driver face alone.
- One phase for every pressure: radiators and round horns hold the whole time of flight, so exported curves add up to `spl_sum` within 1e-9, and a silent source changes nothing. Baffled piston against the exact formula, 50 Hz
  to 6 kHz, radiator (100 m) and round horn (1 m): 0.02 degrees, 0.003 dB. `write_bundle(..., phase_reference_distance_m=1)` takes the flight over one distance off all SPL phases and their group delays; `summary.json` states
  it, RMS, and each source's distance, angle and space. Hornresp below 200 Hz, polarity reversed: 0.4 degrees on average (POC2), 0.8 (POC3).
- Group delay is the derivative at each frequency by itself, whatever the spacing: closed box, reflex box and line within 1e-6 ms of the closed form, a cap on a sphere 0.0005 ms (to 30 kHz). At an exact zero: `nan` and a
  warning.
- Round horn outlines from CSV (z, r) or from the section of a round STL (`os_lem.outlines`), in Python. STL files written by Netgen: throat impedance within 1 % and directivity within 0.1 dB of the true cone at 1 and 8 kHz;
  the ST260W within 0.25 % and 0.04 dB, 500 Hz to 16 kHz.
- 3D surface meshes for tasks 8 and 9 (`read_surface`, Netgen): one solid from STEP or STL, the diaphragm a flat plane, normals into the air; refused if volume or source area is over 2 % off the file's. FreeCAD STL cone and
  flanged wall with holes at 3 mm elements: volume within 1 % of the drawn shape, source area 2 %.
- Pipe-end radiators `flanged_piston` and `unflanged_piston` (Silva et al. 2009). Resistance tends to (ka)^2/2 and (ka)^2/4 and is positive up to ka = 30. Checked up to ka = 2 against Levine-Schwinger (unflanged, exact) and
  our field solver (flanged): |R| and end correction within 8 %, as the paper states. SPL on the axis of an `unflanged_piston` in 4pi (its default): within 0.25 dB of the exact gain up to ka = 2, 0.5 dB and 1.1 degrees of the
  field solver.
- A radiator's SPL comes from the flow through it, so chambers and ducts on the driver's front node count; its area need not be Sd. Piston behind 0.5 l, up to ka = 1: within 0.005 dB of the closed form, 0.05 dB of a
  zero-length round horn.
- A measured horn: the ST260W, free-standing, 260 mm, on a Celestion CDX1-1731 (mtg-designs.com, 1 m, 4.5 ms gate, read from pictures to about 0.1 dB). Level relative to on-axis, nothing fitted, 500 Hz to 14 kHz,
  `examples/measured_horn.py`:

  | angle | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | all |
  |---|---|---|---|---|---|---|---|---|---|---|
  | RMS difference, dB | 0.12 | 0.16 | 0.22 | 0.30 | 0.38 | 0.47 | 0.57 | 0.70 | 0.85 | 0.48 |
  | mean, dB | -0.04 | -0.06 | -0.07 | -0.08 | -0.05 | -0.01 | +0.01 | +0.03 | +0.08 | -0.02 |
  | largest, dB | -0.4 | -0.6 | -0.7 | -0.7 | +1.0 | +1.4 | +1.9 | +2.5 | +3.1 | |

  - From 60 degrees on, the largest differences are at 1.2 to 1.3 kHz, where the measurement has a dip that we do not get. Unexplained: its 3 inch pipe stand only brings 3.1 dB down to 2.7. Above 2 kHz: 0.6 dB RMS or less per
    angle.
  - Above 14 kHz (not counted; the driver's phase plug acts there) we are up to 4.4 dB too wide.
  - The centre of rotation is not stated; we took the mouth (fitted: within 1 mm). Around the throat: 0.86 dB RMS.
- Against the designer's own ABEC result for the ST260 (at-horns.eu, picture; our outline from his STEP file): far-field directivity within 0.5 dB RMS on each contour from -3 to -24 dB, 0 to 100 degrees, 420 Hz to 18 kHz;
  worst 1.6 dB at 18 kHz. By hand, no test: his geometry is not ours to copy.
- 3D engines compared (`python tools/compare_3d_engines.py`, no GPU run yet): figures under task 7b in `PLAN.md`.
- `python examples/tutorial.py` (tested): box resonance 68.4 Hz (Small 68.5), vented 35.9 (Helmholtz 36.0), 33.9 (34.1). README's install works on stock Ubuntu 24.04 x86-64 (684 tests then); needs `libopenblas0`,
  `libquadmath0`.
- Convergence (`python tools/convergence_report.py`, no other program in it; 20,000 frequencies, 10 Hz to 20 kHz): doubling a 16x refinement changes POC2 by 0.00006
  ohm, 0.0007 dB, under 0.00001 mm and POC3 by 0.00014 ohm, 0.0053 dB, 0.00001 mm. POC3's SPL is over the provisional 0.005 dB, at 19.9 kHz (an expected failure
  in `test_convergence.py`). POC3 at 32x equals the exact solution of its circuit within 0.0005 ohm and 0.0001 mm.
## Validation matrix
Kinds as in `PLAN.md`: M exact solution, C convergence, X other software (H Hornresp, A AKABAK), E measurement, U input uncertainty. "-" is no evidence.
A pass in one never counts for another, and only E is evidence of predictive accuracy.

| network (test cases) | M | C | X | E | U |
|---|---|---|---|---|---|
| closed box | yes | - | H | - | - |
| bass reflex | yes | - | H | - | - |
| transmission line | yes | - | H | - | - |
| front horn, both chambers (exponential) | yes | - | H | - | - |
| back-loaded horn, two segments (predicted blind) | yes | - | H | - | - |
| tapped horn (predicted blind) | yes | - | H | - | - |
| offset line (POC2) | - | yes | H, A | - | - |
| back-loaded horn with throat chamber (POC3) | Z, excursion | SPL 0.0053 dB | H, A | - | - |
| single lines, open horns | yes | conical line | - | - | - |
| stuffed line (Miki) | same model | - | - | - | - |
| round horn, field solver | cap, piston | - | ausolveris, ABEC picture | ST260W, relative directivity | - |
| driver and chambers on a round horn | circuit, piston | - | ausolveris | - | - |
| band-pass | - | - | - | - | - |

## Known limits
- Fs, Q and Mms are taken as measured in free air without a baffle. Measured in a large baffle, the air is twice that, and Qms holds radiation loss too (peak 22 % low in a made-up case): give `Mmd` and `Rms` then. A bare
  number is SI: `Mmd: 15` is 15 kg, unwarned in `em_explicit`.
- `radiation_space` scales the pressure only, not the load. Radiators have no mutual impedance (port near a cone).
- SPL is on each radiator's own axis. An `unflanged_piston` in 2pi (`conical_line`, `vented_box`) counts as a point source.
- `duct` is a lumped mass without end corrections: the port of `vented_box.yaml` is 0.7 dB low at 200 Hz, 22 at 950 (total SPL within 0.1 dB, but 0.5 at 860). Volumes are lumped too, without a warning.
- 0.1 to 0.45 dB against AKABAK is left at single frequencies from 0.5 kHz (POC3) and 0.9 kHz (POC2) up. In POC3 it starts abruptly at 547 Hz, in the mouth's part only. We suspect how AKABAK divides its lines; not confirmed.
- 1D lines have no loss unless `loss` is given; AKABAK's and Hornresp's curves have none either. Textbook friction on smooth walls would take up to 1.1 ohm of 35 off POC2's impedance peaks and move its SPL by 0.1 dB on
  average, 2 dB in a dip.
- Stuffing outside 0.01 <= f/resistivity <= 1 is extrapolated, with a warning. Absorbing power does not make it right. Refused below about 0.0008 (4 Hz at 5000 Pa s/m2, 40 Hz at 50,000); other printed constants move that by 5
  to 30 %.
- The studio knows one topology: driver, closed rear volume, front chamber, round horn. It cannot open a model file, and a horn with a rolled-back lip cannot sit in its baffle. Of a measured curve it shows the level only.
- The optimiser finds a better horn, not the best: another seed gave 2.16 dB with q 3.7 instead of 4.8. Scores move by 0.1 dB with the frequency grid. It sees the horn alone: no driver, no on-axis response. `shape_builder`
  closes the back straight.
- OS-SE with n <= 1 and s > 0, or k = 0, does not keep the throat angle. STL roundness: 1 % of the widest radius is allowed.
- Excursion and cone velocity: opposite sign to AKABAK's (POC3, whole band), same magnitudes.
- The REW reader follows REW's description; no file saved by REW has been tried. STL outlines need one closed, round body with a wall and a flat rear face around the throat, its axis through the origin. Flange holes are
  refused on the cut, else dropped silently. We close it behind the driver (5 mm deep). Of CAD exports, one FreeCAD STL tried.
- `read_surface`: flat triangles, typical edge `element_m`, longest twice that; a 12.7 mm throat radius needs 4 mm everywhere. No curved diaphragms. STEP tried only as written by Netgen (FreeCAD's kernel).
- 1D waveguides assume plane waves: use the round-horn solver for a horn wide against the wavelength.
- The round-horn solver has a flat piston at the throat, rigid walls and lossless air; the reactance of a sharp-edged pipe end is 1 % low at low ka. Chambers are lumped: no cavity modes or phase plug, so real compression
  drivers differ high up.
- Pipe-end radiators are extrapolated above ka = 3.83. Impedance error flanged/unflanged: 1/3 % at ka = 1, 4/8 % at 2, 9/15 % at 3.5.
- OS-SE and R-OSSE come from the text of the author's PDFs, roots restored by hand; OS-SE has no published size to check.
- Le Cleac'h (exact wavefront construction) is not compared with Hornresp point by point. No other wall that turns back has a 1D model.
- Compared with a measurement: only one horn's directivity, relative to on-axis. No absolute SPL, impedance, excursion or bass system.
- Our throat impedance of the ST260 differs from the designer's plot: at low frequency our reactance is about 15 % higher, and resistance reaches rho*c/S at 3.0 instead of 3.9 kHz. A hand calculation with curved wavefronts
  gives 25.1 mm of acoustic mass length, we get 24.8, his plot 21.5. His definition is not stated; open.
- The stored segments of the POC models are coarse: against 16x they are up to 0.019 ohm (POC2) and 0.046 ohm (POC3) off, and in SPL up to 6 and 10 dB at single
  frequencies above 5 kHz. The POC3 limits against AKABAK in `test_reference_programs.py` hold only as stored (200 to 1000 Hz: 0.0645 ohm stored, 0.1013
  exact, limit 0.071): historical compatibility evidence, not accuracy. Where a model leaves `segments` out they are chosen.
## Decisions
- 2027-01-02 Vladimir: the goal is predicting unseen designs; AKABAK and Hornresp show compatibility only. Rules: `PLAN.md`.
- 2026-12-30 Vladimir: validation cases before the next feature. The default air, the older tests and their limits stay.
- 2026-12-30 The optimiser keeps the search of os-lem-opt `feat/studio-bounded-geometry` (differential evolution, then Powell), no threads. Its score, box SPL and excursion, was not moved. Equal weights until Vladimir says
  what "good" means.
- 2026-12-30 Group delay is no longer from neighbouring frequencies, and `segments` left out means chosen, not 8: coarse sweeps and such models move (`conical_line.yaml`: 3.2 dB at its mouth, 1.9 kHz; 0.1 in total SPL).
- 2026-12-30 The key `Mms` is refused in both driver models: it was bare, then with air. Old files: `Mmd`. Air is taken off since then; `ts_classic` examples moved by up to 1.1 dB, 0.5 on average, the others not.
- 2026-12-28 Restart from os-lem `322dae6`; the old repositories stay as archive. `conical` means linear radius (os-lem: linear area since April 2026, 1.46 dB off in POC3's bass).
- 2026-12-29 Round horns: high-order FEM, absorbing layer (NGSolve, LGPL). Ausolveris' FEM: still 0.2 dB off at 25 kHz.
- 2026-12-29 mtg-designs.com's "ATH ST260" is the ST260W, we find (not confirmed): 0.5 dB RMS off, the ST260 2.3.
