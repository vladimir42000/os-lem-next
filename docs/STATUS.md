# Status

## Works
- General LEM and 1D waveguide networks: volumes, ducts, waveguides, radiators, one driver.
- Profiles: conical, exponential, tractrix. Experimental stuffing (Miki model).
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

## Known limits
- On-axis SPL differs from AKABAK by 2-3 dB on average above 5 kHz.
- 1D waveguides assume plane waves, so they are not valid when the horn is wide
  compared with the wavelength. Use the round-horn solver there.
- The round-horn solver has a flat piston at the throat, rigid walls and lossless air.
  Chambers are lumped: no cavity modes, no phase plug, so a real compression driver
  will depart from the model at high frequency.
- `flanged_piston` and `unflanged_piston` are wrong (sign error, see plan task 1). Use
  `infinite_baffle_piston` or `round_horn` until then.
- A radiator on the driver's front node ignores a chamber on that node in its SPL.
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
