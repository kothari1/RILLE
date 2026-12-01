# Contributing to RILLE

A small, redistributable example with a complete receipt is the easiest way to review a change. Start from the [setup guide](docs/setup.md), choose your backend, and run its current example once before editing it.

## Find the right layer

| Change | Start here | What reviewers check |
| --- | --- | --- |
| Camera cases, authored terrain or replay | `src/rille/companion.py`, [terrain guide](docs/terrain-and-rovers.md) | Fixture digests, units, camera and Sun conventions, stable outputs, refusals |
| Rover profiles and exports | `src/rille/data/`, `src/rille/scene_cli.py`, [rover migration guide](docs/terrain-and-rovers.md#bring-your-rover) | Profile schema, rigid contact, mounting, scene manifest, drive receipt |
| Physics, render or USD adapters | `src/rille/portable_mujoco.py`, `src/rille/render.py`, `src/rille/portable_usd.py` | Backend lock and identity, delivery boundary, parity, failure behavior |
| Python integrations | [Python API](docs/python-api.md), `src/rille/` | Fresh install and imports, stable entry points, correct receipts |
| Scaling or new reference results | `src/rille/scaling/`, `benchmarks/`, [benchmark runbook](benchmarks/REPRODUCE.md) | Raw units, identical workloads, quality gates, repeat timings, and the first failed point |
| Examples or guides | `examples/`, `docs/`, [rover gallery](docs/gallery.md) | Runnable commands, source and license for generated media, accessible captions |

## Run the checks

1. In a Python environment from the repository root, run `python -m pip install .` followed by `python -m unittest discover -s tests -v`.
2. For a backend or geometry change, also run the relevant [replay, drive or renderer check](docs/benchmarks.md) using its pinned lock. Preserve both the passing and refused receipts when they describe the change.
3. For a new profile or experiment, include an authored input and the expected output, numerical tolerance, or failure boundary. Include the command and operating system.

## Open an issue or pull request

Record the commit, OS, Python and backend versions, exact command, expected behavior, observed output, and relevant fixture or receipt digest. Use a small example with documented redistribution rights. Scene data, outputs, images, and third-party code each carry their own license.

When changing an interface, preserve physical units, coordinate frames, sensor clocks, output fields, and applicable fixture hashes. For changed benchmark numbers, state which workload, precision, power profile, renderer, and delivery point produced them. See the [reproducibility issue template](.github/ISSUE_TEMPLATE/reproducibility.md) for the input format.
