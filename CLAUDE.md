# Project rules

Goal: open-source loudspeaker and horn simulation in Python, from LEM networks
to 3D, 20 Hz to 30 kHz, including non-standard shapes.

The objective of OS-LEM is physical predictive accuracy, numerical reliability and generalisation
across unseen designs. Agreement with external simulation programs is valuable compatibility
evidence. No physical or numerical formulation shall be selected solely because it reduces
discrepancies against a particular reference case.

This repository is the project's memory. Whatever is not written here is lost.

## Every session
1. Read `docs/STATUS.md` and `docs/PLAN.md`. Do not read the old repositories beyond the
   files the task names.
2. Check that the last pull request is merged. If not, say so and stop: work does not pile up.
3. Do one task from the plan, on a branch from the latest `main`. Touch only what it needs.
4. Run the full tests. Check the result against something independent, not only our own code.
5. In the same branch, update `STATUS.md` (what works, limits, decisions) and `PLAN.md`
   (remove the finished task, correct the ones it changed, count it for the next review).
6. Push the branch and report to Vladimir in ten lines at most: the pull request link, what
   works now with numbers, what is wrong or uncertain, what is needed from him. Last line:
   "Next chat: <task or review>, <model>, <effort>".

"Review" instead of a task: read the plan, the status and the changes since the last version
tag; look for wrong physics, weak tests and drift from the goal; reorder the plan; no features.
Due after every five merged tasks. The reviewer proposes a version tag.

## Who decides
- Claude: code structure, methods, libraries of minor weight, test design, order of small steps.
- Vladimir, asked with two or three options and a recommendation: goals and priorities, loosening
  a tolerance, removing a feature, licence, a new major dependency, anything that costs money.
- Only Vladimir merges. Nobody pushes to `main`.
- Blocked by a decision, a measurement or an AKABAK run: say exactly what is needed, then
  take the next task that is not blocked.

## Physics
- A new element or solver needs a test against an exact solution, or against an
  original export from AKABAK, Hornresp or a measurement.
- Reference data must come from the program it names. Never generate it with our own code.
- A failing test is information. Never loosen it, skip it or edit its reference to get past it.
- An empirical correction needs a physical reason, a stated validity range and improvement on
  independent cases.
- A topology is data, never code: no functions for named enclosure types.
- A profile or element is named after a shape only if it is that shape.
- State the unit and RMS or peak in every public name where it could be misread.

## Documents
`STATUS.md` is the present, `PLAN.md` the future, git the past. No others, and each stays
under 150 lines.

## Commands
    pip install -e ".[dev]"
    python -m pytest -q
