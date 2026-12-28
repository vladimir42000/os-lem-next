# Project rules

Goal: open-source loudspeaker and horn simulation in Python, from LEM networks
to 3D, 20 Hz to 30 kHz, including non-standard shapes.

## Working
- One task, one short branch, one pull request. Vladimir merges; nobody pushes to `main`.
- `main` always passes its tests. Accepted milestones get a version tag.
- Read `docs/STATUS.md` first. Record decisions there, in one or two lines.
- No other process documents.

## Physics
- A new element or solver needs a test against an exact solution, or against an
  original export from AKABAK, Hornresp or a measurement.
- Reference data must come from the program it names. Never generate it with our own code.
- Only Vladimir loosens a tolerance.
- A topology is data, never code: no functions for named enclosure types.
- A profile or element is named after a shape only if it is that shape.
- State the unit and RMS or peak in every public name where it could be misread.

## Commands
    pip install -e ".[dev]"
    python -m pytest -q
