# AGENTS.md

FuelLib predicts fuel properties from group contribution methods (GCMs) and measured reference data. A `Fuel` is a mixture of compounds read from a GCxGC composition file.

Read `docs/contributing.rst` before changing code: it holds the setup, unit, naming, and changelog rules, which are not repeated here.

## Map

- `gcm/`: GCM parameter tables (CSV) and the functions that predict compound properties from them. `@<method>_gcm.register_property` registers a function under its lowercased name for `<method>_gcm.predict(name, fuel)`.
- `correlate/`: the correlations and mixture rules, as functions that take a `Fuel` first. `components` returns one value per compound, `mixture` one value per fuel.
- `fuel/`: loads the data. `Fuel.comps` and `Fuel.mix` are thin wrappers around `correlate`, so put the math in `correlate` and expose it here.
- `simulate/`, `exporters/`, `cli/`: distillation and specifications, Pele and Converge files, and the `fl` command. They build on `fuel`.
- `data/`: fuel compositions (`gc_data/`), measurements (`properties_data/`), and reference compounds.

## Commands

- Set up: `uv venv && uv pip install -e '.[dev]'`, then prefix commands with `uv run`.
- One test: `pytest tests/test_fuel.py -k metadata --no-cov`. Without `--no-cov`, a partial run fails the coverage threshold.
- CI checks: `ruff format --check`, `ruff check`, `ty check`, `codespell`, and `pytest`. Locally, run `git ls-files | xargs codespell`, since plain `codespell` also reads the built docs. The full suite takes over a minute, most of it in `tests/test_exporters.py::test_converge_individual_component`, so run single tests while iterating and the full suite before you finish.
- `lint-imports` is a pre-commit step that already fails on `main` ([#155](https://github.com/NatLabRockies/FuelLib/issues/155)). Commit with `LEFTHOOK_EXCLUDE=4-imports git commit`, which keeps the other steps, and leave the fix to its own PR.

## Not obvious from the code

- `Fuel(name)` uses measured reference values where they exist. `Fuel(name, use_ref_props=False)` uses only GCM predictions, and the accuracy tests run this way.
- Strings such as `"Tv"` or `"rd_A"` are row and column labels of the published parameter tables. Keep them as they are, even where they break the naming rules.
- `simulate/distillation/greenfield.py` keeps the symbols of the published equations and is exempt from the naming rules.
- Equations go in `docs/`, and docstrings cite the source instead, e.g. `Greenfield et al. (1998) eq. (5)`.

## Accuracy baselines

`tests/test_accuracy.py` fails if a prediction moves further from the measured value than the baseline in `tests/baseline_predictions/mixture_baseline.csv`.

Never regenerate or edit the baselines on your own initiative. If your change makes this test fail, leave it failing and report which fuels and properties got worse, and why, in the PR. That PR records the failure; the new baselines come in a second PR, when a maintainer asks for them.

## Branches and pull requests

- Work on a side branch cut from an up-to-date NatLabRockies `main`, with a short kebab-case name for the change, e.g. `freeze-point`. You may commit, push the branch to the contributor's fork, and open a draft PR. Never push to `main`.
- One logical change per PR. If you notice an unrelated problem, report it rather than fixing it in the same PR.
- Split larger work into stacked PRs, as described in `docs/contributing.rst`.
