# Contributing

Include the Python and backend versions, OS, commit, a complete command, expected behavior and observed output when filing an issue. An authored fixture and its redacted receipt are useful for reproducing a failure. Confirm dataset and imagery redistribution rights before attaching assets.

Before opening a pull request:

1. Run `python -m pip install .` in a disposable environment.
2. Run `python -m unittest discover -s tests -v`.
3. For a backend or geometry change, use its pinned environment and include output from the applicable replay, parity or drive gate.

Preserve units, coordinate frames, sensor clocks and fixture hashes when changing an interface. Include a small authored case or expected numerical tolerance for a behavior change.
