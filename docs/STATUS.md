# Status

## Works
- General LEM and 1D waveguide networks: volumes, ducts, waveguides, radiators, one driver.
- Profiles: conical, exponential, tractrix. Experimental stuffing (Miki model).
- Checked against AKABAK and Hornresp on two cabinets (POC2, POC3) and an exact cone.
- Round horns and radiators (`os_lem.round_horn`): free-standing or in an infinite
  baffle, 20 Hz to 30 kHz, throat impedance and polar response. Checked against a
  vibrating cap on a sphere, a baffled piston, and power balance. NGSolve based.

## Known limits
- On-axis SPL differs from AKABAK by 2-3 dB on average above 5 kHz.
- 1D waveguides assume plane waves, so they are not valid when the horn is wide
  compared with the wavelength. Use the round-horn solver there.
- The round-horn solver has a flat piston at the throat, rigid walls and lossless air.
  It is not connected to a driver yet, so its absolute SPL means nothing.
- Nothing has been compared with a measured loudspeaker yet.

## Next
1. Couple the round-horn solver to the LEM network, so a real driver feeds the horn.
2. Compare polar curves, normalized to on-axis, with a published round waveguide.
3. Correct Le Cleac'h, hyperbolic and parabolic profiles, in the geometry work.
4. Measure a printed horn with a B&C DE250 or JBL 2426H.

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
