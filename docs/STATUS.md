# Status

## Works
- General LEM and 1D waveguide networks: volumes, ducts, waveguides, radiators, one driver.
- Profiles: conical, exponential, tractrix. Experimental stuffing (Miki model).
- Checked against AKABAK and Hornresp on two cabinets (POC2, POC3) and an exact cone.

## Known limits
- On-axis SPL differs from AKABAK by 2-3 dB on average above 5 kHz.
- 1D waveguides assume plane waves, so they are not valid when the horn is wide
  compared with the wavelength. That is the job of the round-horn solver.
- Nothing has been compared with a measured loudspeaker yet.

## Next
1. Round-horn solver (axisymmetric, free-standing, to 30 kHz).
2. Couple it to the LEM network.
3. Correct Le Cleac'h, hyperbolic and parabolic profiles, in the geometry work.

## Decisions
- 2026-12-28 Partial restart from os-lem `322dae6`; the four old repositories stay as archive.
- 2026-12-28 `conical` means linear radius. In os-lem since April 2026 it was linear
  area, which put POC3 bass SPL 1.46 dB from AKABAK on average instead of 0.23 dB.
- 2026-12-28 `lecleach`, `hyperbolic` and `parabolic` removed: the formulas did not
  describe those horns, and their "AKABAK" references were surrogates.
- 2026-12-28 Excursion is exposed as RMS and as peak. AKABAK and Hornresp plot peak.
