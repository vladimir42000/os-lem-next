# Status

## Works
- General LEM and 1D waveguide networks: volumes, ducts, waveguides, radiators, one driver.
- Profiles: conical, exponential, tractrix. Experimental stuffing (Miki model).
- Horn shapes (`os_lem.profiles`): hyperbolic (Salmon), Le Cleac'h, OS-SE, R-OSSE, written
  in YAML as `profile: {shape: ...}` for `round_horn` and `waveguide_1d`
  (`examples/r_osse_horn.yaml`). `outside: {thickness: 5 mm}` closes a free-standing horn.
  - R-OSSE: the author's sample is 260.0 mm wide and 77.7 mm long (paper: 260, just under 80).
  - Hyperbolic: 1D throat impedance within 0.2 % of the exact solution, T = 0 to 3.
  - Le Cleac'h: rebuilt wavefronts carry the Salmon area within 0.2 %. Axial length against
    six published horns: within 2 % (the two smallest, given in whole mm: 4 %). Mouth size
    against Le Cleac'h's own figures and radius rule: within 4 %.
  - OS-SE: reduces to the oblate spheroid; throat angle and termination follow the formula.
  - R-OSSE sample, free-standing, 100 Hz to 30 kHz: no visible change at higher solver order.
- Checked against AKABAK and Hornresp on two cabinets (POC2, POC3) and an exact cone.
- Round horns and radiators (`os_lem.round_horn`): free-standing or in an infinite
  baffle, 20 Hz to 30 kHz, throat impedance and polar response. Checked against a
  vibrating cap on a sphere, a baffled piston, and power balance. NGSolve based.
- Driver on a round horn: the network element `round_horn` loads any node, so rear volume,
  front chamber and throat are ordinary elements. Gives real SPL at any angle, electrical
  impedance and excursion (`examples/driven_round_horn.yaml`). Checked against:
  - closed-form circuit and baffled piston, 20 Hz to 30 kHz: within 0.05 dB;
  - ausolveris `c0b1fad` on a baffled cone, 50 Hz to 8 kHz, 0 to 75 degrees, with and
    without chamber: SPL within 0.04 dB, impedance and velocity within 0.002 dB;
  - our 1D cone up to ka = 1 at the mouth: SPL within 0.12 dB on average;
  - electrical power equals losses plus far-field power within 0.5 % of the radiated power.
- Source resistance (`series_resistance_ohm`). Input impedance includes it.
- Pipe-end radiators `flanged_piston` and `unflanged_piston` (Silva et al. 2009). Resistance
  tends to (ka)^2/2 and (ka)^2/4 and is positive up to ka = 30. Checked up to ka = 2 against
  Levine-Schwinger (unflanged, exact) and our field solver (flanged): |R| and end correction
  within 8 %, which is the accuracy the paper states.
- A radiator's SPL comes from the flow through it, so chambers and ducts on the driver's front
  node count, and its area need not be Sd. Piston behind a 0.5 l chamber, up to ka = 1:
  within 0.005 dB of the closed form and 0.05 dB of a zero-length round horn.

## Known limits
- On-axis SPL differs from AKABAK by 2-3 dB on average above 5 kHz.
- 1D waveguides assume plane waves, so they are not valid when the horn is wide
  compared with the wavelength. Use the round-horn solver there.
- The round-horn solver has a flat piston at the throat, rigid walls and lossless air.
  Chambers are lumped: no cavity modes, no phase plug, so a real compression driver
  will depart from the model at high frequency.
- Pipe-end radiators are a fit up to ka = 3.83 and extrapolated above. Their impedance is off
  by 1 % (flanged) and 3 % (unflanged) at ka = 1, 4 % and 8 % at ka = 2, 9 % and 15 % at 3.5.
- The round-horn solver puts the reactance of a sharp-edged pipe end 1 % low at low ka.
  Raising `order` reduces this slowly.
- Le Cleac'h has no published closed formula. Ours is the exact equidistant-wavefront
  construction; it has not been compared point by point with Hornresp or his spreadsheet.
- The OS-SE and R-OSSE formulas were read from a text extraction of the author's PDFs;
  square-root extents were restored by hand. The R-OSSE sample size agrees; OS-SE has no
  published size to check.
- A horn whose wall turns back in z has no 1D model (the R-OSSE sample). Le Cleac'h does,
  because its area is defined on the wavefronts.
- The `tractrix` 1D profile is a tractrix stretched to fit given ends, against the naming
  rule in CLAUDE.md. For the next review.
- Nothing has been compared with a measured loudspeaker yet.

## Decisions
- 2026-12-28 Partial restart from os-lem `322dae6`; the four old repositories stay as archive.
- 2026-12-28 `conical` means linear radius. In os-lem since April 2026 it was linear
  area, which put POC3 bass SPL 1.46 dB from AKABAK on average instead of 0.23 dB.
- 2026-12-28 `lecleach`, `hyperbolic` and `parabolic` removed: the formulas did not
  describe those horns, and their "AKABAK" references were surrogates.
- 2026-12-28 Excursion is exposed as RMS and as peak. AKABAK and Hornresp plot peak.
- 2026-12-29 Round horns use high-order FEM with an absorbing layer (NGSolve, LGPL).
  The baffled horn FEM of ausolveris converges to the same values but needs a much
  finer mesh: at 25 kHz it was still 0.2 dB off with 1600 x 192 cells.
- 2026-12-29 Field solutions are kept in memory per outline and frequency, so changing the
  driver costs no new field solution: 200 frequencies take 23 s first, then 2 s (2 cores).
- 2026-12-29 One session per task; the plan, status and rules in this repository replace
  any long-running manager chat.
- 2026-12-29 Pipe-end radiators corrected. Results of older models that use them change: in
  `offset_line_minimal.yaml` total SPL by up to 8 dB at line resonances below 1 kHz (0.5 dB
  on average; they were damped too much), in `vented_box.yaml` by 0.015 dB. POC2 and POC3
  are unchanged.
