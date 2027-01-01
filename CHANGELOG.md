# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
The [`keepachangelog`](https://pypi.org/project/keepachangelog/) package is used by the
release workflow to parse release entries in this file.

## [Unreleased]

### Added
- Instructions for coding agents in `AGENTS.md`, which `CLAUDE.md` and `.github/copilot-instructions.md` point to.
- The contributing guide asks for one logical change per pull request and describes stacked pull requests.

### Changed
- The plotting functions moved from `fuellib.utils.plotting` to `fuellib.plotting`, above the `fuel` and `simulate` layers they use. `fl.plotting` is unchanged ([#155](https://github.com/NatLabRockies/FuelLib/issues/155)).

### Fixed
- `lint-imports` passes, and its "Module layering" contract includes `fuellib.plotting` and `fuellib.simulate` ([#155](https://github.com/NatLabRockies/FuelLib/issues/155)).
- `correlate.mixture.freeze_point_boehm` uses the orientation of Boehm et al. (2022), equation 21, for the heat-capacity terms, `(Tm - T)` and `ln(Tm / T)`, consistent with the solid-minus-liquid heat-capacity difference `dCp = -0.35 * Cp_liq`. The previous orientation reversed the sign of the heat-capacity correction, which raised mixture freeze points by up to about 0.3 K for the tested fuels ([#143](https://github.com/NatLabRockies/FuelLib/issues/143)).
- The contributing guide states the current coverage threshold (45).

## [4.0.2] - 2026-11-23

### Changed
- **Breaking:** the long options of `fl simulate distillation` are renamed from `--fuel_names` and `--fuel_data_dir` to `--fuel-names` and `--fuel-data-dir`, consistent with the other `fl` commands. The short options `-f` and `-dir` are unchanged.
- **Breaking:** `-r/--use-ref-props` of `fl simulate distillation` takes a `true` or `false` value (default: `true`) instead of the `--use-ref-props`/`--no-use-ref-props` flags.
- The fuel selection arguments (`-f/--fuel-name`, `-f/--fuel-names`, `-dir/--fuel-data-dir`, and `-r/--use-ref-props`) are defined once in `fuellib.cli._arguments` and shared by the `fl` subcommands as parent parsers.
- `fuellib.cli.simulate` is a package with one module per subcommand: `distillation` (`fl simulate distillation`) and `specs` (`fl simulate specs`).

### Added
- `fuellib.simulate.specifications` estimates fuel specification properties, such as ASTM D7566, for one or more fuels with the default correlations of the `Fuel` class:
  - `evaluate_specification(fuels, specification="astm_d7566", options=None)` returns a table with the limits of each requirement, the estimate of each fuel, and its PASS/FAIL status. An estimate that is unavailable for a fuel (missing component reference data, or a simulated distillation that stops before the recovered volume) has the status N/A instead of aborting the table, as does a non-finite estimate (e.g. a freezing point without a physical solution) or a final boiling point from a simulation that recovered no fuel. `options` overrides the correlation keyword arguments by property (e.g. `{"Viscosity": {...}}`) or the D86 simulation (`{"Distillation": {...}}`), and unknown keys or options raise a `ValueError`.
  - `load_specification` loads a built-in specification by name or a custom specification CSV file, and `available_specifications` lists the built-in specifications. Malformed files (missing properties, a row with only one of Group and Option, inconsistent units within a requirement, a requirement in more than one group, or a density or viscosity entry without a temperature) raise a `ValueError`. Group and Option are read as strings. `evaluate_specification` also rejects either-or groups with an empty option or an unknown requirement name.
  - Either-or requirements are resolved per fuel: the options are checked in order and the first option whose requirements all pass applies, or the first option if none pass. Later options are only estimated when needed. For ASTM D7566, a fuel meets the smoke point requirement with Smoke Point (1) of at least 25 mm, or with Smoke Point (2) of at least 18 mm and naphthalenes of at most 3.0 vol%.
- A subset of the ASTM D7566 specification, the properties FuelLib can estimate plus reference-only rows such as DCN, is included as package data in `fuellib/data/specifications/astm_d7566.csv`. The PASS/FAIL status is reported per property and does not determine whether a fuel meets the full standard.
- `fl simulate specs` prints the specification estimates of one or more fuels, one table per fuel. `-s/--specification` selects a built-in specification or a CSV file (default: `astm_d7566`), `-d/--distillation false` skips the simulated D86 distillation, its requirements, and the either-or options that refer to them, `-l/--limits false` and `-p/--pass-fail false` hide the limit and status columns, and `-o/--output` exports the estimates of all fuels to a CSV file.
- `Fuel.comps.ysi` and `Fuel.comps.dcn` raise `fuellib.fuel.components.MissingReferenceError`, a subclass of `ValueError`, when reference values are missing.
- `greenfield.distill` raises a `ValueError` if `max_time_step` is not finite and positive.

## [4.0.1] - 2026-11-24

### Changed
- FuelLib is now described as a fuel property prediction package based on group contribution methods and, when available, measurement data (README, documentation, package description, and `fuellib` module docstring).
- The documentation is reorganized into Getting Started, Fuel Property Prediction Framework, Group Contribution Methods, Reference Compounds, Correlations and Mixture Rules, Simulation, Tutorials, Validation, Source Code, and Contributing. Several pages are renamed, so their old URLs no longer work: `fuelprops.html` -> `correlations.html`, `gcm.html` -> `group_contribution_methods.html`, `refcompounds.html` -> `reference_compounds.html`, `distillation.html` -> `simulation_distillation.html`, `sourcecode.html` and `units.html` -> `source_code.html`, and `development.html` -> `contributing.html`.
- `correlations.html` documents the `fuellib.correlate.components` and `fuellib.correlate.mixture` functions directly, and each section notes the `Fuel.comps` or `Fuel.mix` method that wraps it.
- The Public API section of `source_code.html` is organized by package -> module -> class, function, or constant, covering `fuellib.correlate`, `exporters`, `fuel`, `gcm`, `rdk`, `simulate`, and `utils`. The constants in `fuellib.utils.constants` are each documented. The sidebar stops at the module level.
- Pint quantities in the documentation, tutorials, and `fl convert` output are formatted consistently with `~P.#f` (e.g. `{T:~P.0f}`); the output of `fl convert` is unchanged.

### Added
- The API documentation links each documented class, function, method, constant, and type alias to its source code on GitHub (`sphinx.ext.linkcode`).

## [4.0.0] - 2026-11-24

### Changed
- **Breaking:** the separate `fl-*` commands are replaced by a single `fl` command with subcommands (`fl <group> <command>`), implemented with `argparse` subparsers in `fuellib.cli` (`fuellib.cli.main`):
  - `fl-decomp-smiles` -> `fl decompose`
  - `fl-export-pele`, `fl-export-converge` -> `fl export pele`, `fl export converge`
  - `fl-fuels` -> `fl list fuels`
  - `fl-plt-comp`, `fl-plt-props` -> `fl plot comp`, `fl plot props`
  - `fl-simulate d86_greenfield` -> `fl simulate distillation` (`--model greenfield` is the default)
  - `fl-C2K`, `fl-K2C`, `fl-C2F`, `fl-F2C`, `fl-F2K`, `fl-K2F`, `fl-eps2K` -> `fl convert c2k`, `k2c`, `c2f`, `f2c`, `f2k`, `k2f`, `eps2k`
  - `fl-format`, `fl-build-docs`, `fl-clean-docs` -> `fl dev format`, `fl dev build-docs`, `fl dev clean-docs`
- **Breaking:** the `main` functions of `fuellib.exporters.converge` and `fuellib.exporters.pele` are removed; their command-line arguments are now defined in `fuellib.cli.export`. `fuellib.cli` sits above `fuellib.exporters` in the import-linter layers.
- Errors raised by the subcommands (`OSError`, `ValueError`, `RuntimeError`) are reported as `fl <command>: error: <message>` with exit code 2.
- **Breaking:** the per-component functions in `gcm.gani` are renamed to snake_case: `Tc` -> `tc`, `Pc` -> `pc`, `Vc` -> `vc`, `Tb` -> `tb`, `Tm` -> `tm`, `Hf` -> `hf`, `Gf` -> `gf`, `Hv_stp` -> `hv_stp`, `Vm_stp` -> `vm_stp`, `Cp_stp` -> `cp_stp`, `Cp_B` -> `cp_b`, `Cp_C` -> `cp_c`, `rd_A` -> `rd_a`, `rd_B` -> `rd_b`, and `rd_D` -> `rd_d`. `gcm.boehm.dS_fus` is renamed to `ds_fus`, `gcm.nannoolal.dBv` and `gcm.nannoolal.Tv` are renamed to `dbv` and `tv`, and `gcm.unifac.R` and `gcm.unifac.Q` are renamed to `r` and `q`. The group decomposition matrix argument of the GCM helpers is renamed from `Aij` to `nij`. Lookups through `predict()` are case-insensitive, so `gani_gcm.predict("Tc", fuel)` is unchanged.
- **Breaking:** the arguments of the `correlate.components`, `correlate.mixture`, and `correlate.helpers` functions are renamed to snake_case: `T` -> `temp`, `Yi` -> `yi`, `Xi` -> `xi`, `X` -> `x`, `T_ref` -> `temp_ref`, `Tvals` -> `temp_vals`, `epsilonByKB_gas` -> `lj_eps_by_kb_gas`, and `MW_gas` -> `mw_gas`.
- **Breaking:** the constants in `utils.constants` are renamed to UPPER_SNAKE: `k_B` -> `K_B`, `T_stp` -> `T_STP`, `Sigma_gas` -> `SIGMA_GAS`, `EpsilonByKB_gas` -> `LJ_EPS_BY_KB_GAS`, and `MW_gas` -> `MW_GAS`.
- **Breaking:** the `epsilonByKB_gas` and `MW_gas` arguments of `Fuel.comps.d` are renamed to `lj_eps_by_kb_gas` and `mw_gas`.
- **Breaking:** the arguments of the `Fuel.comps` and `Fuel.mix` methods are renamed to snake_case: `T` -> `temp`, `Yi` -> `yi`, `Xi` -> `xi`, `T_vals` -> `temp_vals`, and `T_ref` -> `temp_ref` (e.g. `fuel.mix.rho(yi=..., temp=...)`). Positional calls are unchanged.
- **Breaking:** in `utils.utility`, the arguments of `mixing_rule` (`X` -> `x`, `var_n` -> `var_i`), `droplet_mass` (`Yi` -> `yi`, `T` -> `temp`), and `epsilon_to_characteristic_temperature` (`epsilon_j_per_mol` -> `epsilon`) are renamed.
- **Breaking:** the component property argument `var_n` of `correlate.mixture.arithmetic`, `geometric`, `arrhenius`, and `kendall_monroe` is renamed to `var_i`, and the subgroup arguments `r_k` and `q_k` of `gcm.unifac.ln_gamma_x` are renamed to `r_j` and `q_j`.
- **Breaking:** the arguments of `exporters.converge.UnitConverter.create_data_dict` are renamed to snake_case (`temp_vals`, `tc`, `mu`, `surface_tension`, `hv`, `pv`, `rho`, `cp`, `thermal_conductivity`). The exported file contents are unchanged.
- Internal variable names use a consistent snake_case vocabulary (see the Code Style and Naming section of the development guide). Units are no longer part of variable names.
- The reference-table labels used in "compounds not found" error messages are now `ref_gani`, `ref_nannoolal`, and `ref_unifac`.

### Added
- `fl dev test` (runs `pytest`, passing extra arguments through) and `fl dev view-docs` (opens the built documentation).
- `tests/test_style.py` runs `ruff check` (including the PEP 8 naming rules) over the whole repository, and the `N` rules are enabled in `ruff.toml` for all Python files except `fuellib/simulate/distillation/greenfield.py`.

### Removed
- **Breaking:** all of the members of `Fuel` that were deprecated in 3.2.0, and the `DeprecationWarning`s that went with them. The `fuelDataDir` and `useRefProperties` arguments of `Fuel` are removed (use `data_dir` and `use_ref_props`). Use the snake_case attributes `Fuel.data_dir`, `Fuel.gc_data`, `Fuel.y0`, `Fuel.components_data`, and `Fuel.prop_data`, the per-component properties and methods on `Fuel.comps`, and the mixture methods on `Fuel.mix` instead. See the 3.2.0 entry below for the full old-to-new mapping.

## [3.2.0] - 2026-11-16

### Added
- `fuel.components.Components`, available as `Fuel.comps`, with the per-component properties of `Fuel` as cached, snake_case attributes: `tc`, `pc`, `vc`, `tm`, `tb`, `hf_stp`, `hv_stp`, `vm_stp`, `omega`, `ysi`, `dcn`, `gf_stp`, `lj_eps_by_kb`, `lj_sigma`, `names`, `smiles`, `pelephysics_keys`, `rdkit_mols`, `num_c`, `num_h`, `mw`, `formulas`, `hc_type`, and `fam`. It also provides the temperature-dependent component methods `rho`, `nu`, `mu`, `cp`, `pvap`, `pvap_antoine_coeffs`, `vm`, `hv`, `d`, `sigma`, `k`, and `t_flash`. `Components.cp` and `Components.hv` take a `basis` of `"mass"` (default, J/kg/K and J/kg) or `"molar"` (J/mol/K and J/mol).
- `fuel.mixture.Mixture`, available as `Fuel.mix`, with the mixture methods of `Fuel` under the same symbolic names as `Components` (no cached attributes): `rho`, `nu`, `mu`, `pvap`, `pvap_antoine_coeffs`, `sigma`, `k`, `t_freeze`, `t_flash`, `lhv`, `ysi`, `smoke_point`, `dcn`, `aromatics`, and `naphthalenes`. It also provides the composition conversions `mw` (mean molecular weight), `mass2y`, `mass2x`, `x2y`, `y2x`, and `y2v`.
- `Fuel(data_dir=..., use_ref_props=...)` and the snake_case attributes `Fuel.data_dir`, `Fuel.gc_data`, `Fuel.y0`, `Fuel.components_data`, and `Fuel.prop_data`.
- `DEFAULT_DATA_DIR` is re-exported from `fuellib.fuel`.
- API documentation pages for `fuellib.fuel.core`, `fuellib.fuel.components`, and `fuellib.fuel.mixture`.

### Fixed
- `correlate.mixture.density` is annotated as returning a `Quantity0D` (the mixture density is a scalar).

### Deprecated
- All deprecated members below emit a `DeprecationWarning` and return the same values as in 3.1.3.
- `Fuel(fuelDataDir=...)` and `Fuel(useRefProperties=...)`, which are aliases of `data_dir` and `use_ref_props`.
- `Fuel.fuelDataDir`, `Fuel.gcData`, `Fuel.Y_0`, `Fuel.compoundsData`, and `Fuel.propData`, which forward to `Fuel.data_dir`, `Fuel.gc_data`, `Fuel.y0`, `Fuel.components_data`, and `Fuel.prop_data`.
- `Fuel.useRefProperties`, `Fuel.compounds`, `Fuel.smiles`, `Fuel.pelephysics_keys`, `Fuel.refCompounds`, `Fuel.ganiDecomp`, `Fuel.nannoolalDecomp`, and `Fuel.unifacDecomp`, which forward to `Fuel._use_ref_props`, `Fuel.comps.names`, `Fuel.comps.smiles`, `Fuel.comps.pelephysics_keys`, `Fuel._ref_comps`, `Fuel._gani_decomp`, `Fuel._nannoolal_decomp`, and `Fuel._unifac_decomp`. `Fuel.refGani`, `Fuel.refNannoolal`, and `Fuel.refUnifac` forward to the full reference tables `Fuel._ref_gani`, `Fuel._ref_nannoolal`, and `Fuel._ref_unifac`.
- The component properties of `Fuel`, which forward to `Fuel.comps`: `Tc` -> `tc`, `Pc` -> `pc`, `Vc` -> `vc`, `Tm` -> `tm`, `Tb` -> `tb`, `Hf_stp` -> `hf_stp`, `Hv_stp` -> `hv_stp`, `Vm_stp` -> `vm_stp`, `omega` -> `omega`, `YSI` -> `ysi`, `DCN` -> `dcn`, `Gf_stp` -> `gf_stp`, `epsilonByKB` -> `lj_eps_by_kb`, `sigma` -> `lj_sigma`, `rdkit_mols` -> `rdkit_mols`, `nC` -> `num_c`, `nH` -> `num_h`, `MW` -> `mw`, `formulas` -> `formulas`, `hc_type` -> `hc_type`, and `fam` -> `fam`.
- `Fuel.Cp_stp` and `Fuel.Lv_stp`. Use `gani_gcm.predict("Cp_stp", fuel)` and `fuel.comps.hv_stp / fuel.comps.mw`, or `Fuel.comps.cp(T, basis="molar")` and `Fuel.comps.hv(T)` for temperature-dependent values.
- The temperature-dependent component methods of `Fuel`, which forward to `Fuel.comps`: `density` -> `rho`, `viscosity_kinematic` -> `nu`, `viscosity_dynamic` -> `mu`, `Cp` -> `cp(basis="molar")`, `Cl` -> `cp(basis="mass")`, `psat` -> `pvap`, `psat_antoine_coeffs` -> `pvap_antoine_coeffs`, `molar_liquid_vol` -> `vm`, `latent_heat_vaporization` -> `hv`, `diffusion_coeff` -> `d`, `surface_tension` -> `sigma`, `thermal_conductivity` -> `k`, and `flash_point` -> `t_flash`.
- `Fuel.mean_molecular_weight`, `Fuel.mass2Y`, `Fuel.mass2X`, `Fuel.X2Y`, `Fuel.Y2X`, and `Fuel.Y2V`, which forward to `Fuel.mix.mw` and `Fuel.comps.mass2y`, `mass2x`, `x2y`, `y2x`, and `y2v`.
- `Fuel.mixture_*` methods, which forward to `Fuel.mix`: `mixture_density` -> `rho`, `mixture_kinematic_viscosity` -> `nu`, `mixture_dynamic_viscosity` -> `mu`, `mixture_vapor_pressure` -> `pvap`, `mixture_vapor_pressure_antoine_coeffs` -> `pvap_antoine_coeffs`, `mixture_surface_tension` -> `sigma`, `mixture_thermal_conductivity` -> `k`, `mixture_freeze_point` -> `t_freeze`, `mixture_flash_point` -> `t_flash`, `mixture_heat_of_combustion` -> `lhv`, `mixture_yield_sooting_index` -> `ysi`, `mixture_smoke_point` -> `smoke_point`, `mixture_derived_cetane_number` -> `dcn`, `mixture_aromatics_content` -> `aromatics`, and `mixture_naphthalenes_content` -> `naphthalenes`.

### Changed
- **Breaking:** the viscosity functions in `correlate.components` and `correlate.mixture` are renamed to `viscosity_<kinematic|dynamic>_<method>`: `kinematic_viscosity_{dutt,nannoolal}` -> `viscosity_kinematic_{dutt,nannoolal}` and `dynamic_viscosity_{dutt,nannoolal}` -> `viscosity_dynamic_{dutt,nannoolal}`.
- **Breaking:** `saturated_vapor_pressure` and `saturated_vapor_pressure_antoine_coeffs` in `correlate.components` and `correlate.mixture` are renamed to `vapor_pressure` and `vapor_pressure_antoine_coeffs`.
- `fuellib/fuel.py` split into the `fuellib.fuel` package: `fuel.core` (`Fuel`), `fuel.components` (`Components`), and `fuel.mixture` (`Mixture`). `from fuellib import Fuel` and `from fuellib.fuel import Fuel` are unchanged.
- **Technically Breaking**: The deprecated `Fuel` attributes are read-only properties, so assigning to them (e.g. `fuel.Y_0 = ...`) raises `AttributeError`. Assign to the new attributes (e.g. `fuel.y0`) instead.
- `correlate`, `gcm`, `exporters`, `simulate`, and `utils` use `Fuel.comps` and `Fuel.mix` instead of the deprecated `Fuel` attributes, so library calls no longer emit deprecation warnings.
- Documentation and tutorials use `Fuel.comps` and `Fuel.mix`; `fuelprops` documents the `Components` and `Mixture` methods instead of the deprecated `Fuel` methods.
- **Breaking:** file and directory names now use snake_case. In `fuellib/data` (and in custom fuel data directories passed as `fuelDataDir`), `gcData/` is now `gc_data/`, `propertiesData/` is now `properties_data/`, and `refCompounds.csv`, `refGani.csv`, `refNannoolal.csv`, and `refUNIFAC.csv` are now `ref_compounds.csv`, `ref_gani.csv`, `ref_nannoolal.csv`, and `ref_unifac.csv`. The old names are no longer read, so custom fuel data must be renamed. The `Fuel` API names are unchanged.
- `tests/baselinePredictions/` renamed to `tests/baseline_predictions/`.
- **Breaking:** the bundled fuels `hefa-came`, `hefa-mfat`, `hefa-tall`, `jet-a`, and `heptane-decane` were renamed to `hefa_came`, `hefa_mfat`, `hefa_tall`, `jet_a`, and `heptane_decane` (`gc_data/{name}.csv` and their `fuel_metadata.yaml` entries), and `properties_data/hefa-jet-a-blends.csv` to `hefa_jet_a_blends.csv`. Fuel names passed to `Fuel` and the CLI must use the new names.
- `tutorials/hefaBlends.py` renamed to `tutorials/hefa_blends.py` and `tutorials/customFuel.py` renamed to `tutorials/custom_fuel.py`; `tutorials/decompose_cg.py` removed.
- The tutorial pages `docs/tutorials-*.rst` renamed to `docs/tutorials_*.rst`, so the page URLs change from `tutorials-basic.html` to `tutorials_basic.html`, etc.

### Removed
- **BREAKING**: `Fuel.RD_coeffs`, `Fuel.Cp_B`, `Fuel.Cp_C`, `Fuel.dS_fus`, and `Fuel.phi`. Call `gani_gcm.predict(...)` (`"rd_A"`, `"rd_B"`, `"rd_D"`, `"Cp_B"`, `"Cp_C"`, `"alibakhshi_phi"`) or `boehm_gcm.predict("dS_fus", fuel)` directly; `correlate.components`, `correlate.mixture`, and `exporters.pele` now do so.

## [3.1.3] - 2026-11-12

### Added
- `helpers.mass_fractions_to_volume_fractions` and `Fuel.Y2V`, converting mass fractions to volume fractions using the component liquid densities at a given temperature.
- `mixture.aromatics_content` and `Fuel.mixture_aromatics_content`, returning the aromatics content of the mixture in volume percent evaluated at standard temperature.
- `mixture.naphthalenes_content` and `Fuel.mixture_naphthalenes_content`, returning the naphthalene and alkylated naphthalene content of the mixture in volume percent evaluated at standard temperature.
- `rdk.mol.has_naphthalene` to identify naphthalene and alkylated naphthalenes (two fused aromatic six-membered rings).
- Tests for `Fuel.Y2V`, `Fuel.mixture_aromatics_content`, and `Fuel.mixture_naphthalenes_content`.
- `fuelprops.rst` documents the mixture aromatics and naphthalenes content.
- `fuellib.utils.plotting` (re-exported as `fuellib.plotting`) with `plot_composition`, `plot_mixture_properties`, `plot_d86`, and `plot_distillation`, the plotting functions behind `fl-plt-comp`, `fl-plt-props`, and `fl-simulate`, plus the helpers `get_line_spec`, `format_legend_label`, and `d86_data` (measured D86 curve of a fuel). `plot_distillation` returns the figure without saving or showing it. `plot_distillation` and `fl-simulate` take `air_cstr` / `--no-air-cstr` to exclude the air-filled CSTR (which also drops the default lower temperature limit of the plot), and `D86Result.plot` and `plot_d86` take a `linestyle` and `default_ymin`.
- `fuellib.utils.color_maps` (re-exported as `fuellib.color_maps`) with the `fl_blue_4` and `fl_pastel_18` colormaps, registered with Matplotlib on import, the fixed `FUEL_COLORS` of specific fuels, and `cycle_color`.
- Simulating Distillation tutorial (`docs/tutorials-distillation.rst` and `tutorials/distillation.py`), moved from the usage example of `distillation.rst`.

### Changed
- The plotting functions moved from `fuellib.cli.plotting` to `fuellib.utils.plotting`. The `fl-plt-comp`, `fl-plt-props`, and `fl-simulate` commands are unchanged, and `D86Result.plot` delegates to `plot_d86`.
- The default plot colors are the `fl_blue_4` colormap, and posf11498 is purple.
- Minimum `ty` development dependency raised to `>=0.0.100`, and `# ty: ignore[unresolved-attribute]` comments in `rdk/mol.py` renamed to `missing-attribute` following the rule rename in ty 0.0.100.

## [3.1.2] - 2026-11-09

### Added
- `mixture.smoke_point` and `Fuel.mixture_smoke_point`, estimating the smoke point from the mixture yield sooting index and the stoichiometric air requirement. The `correlation` option selects fitted NJFCP coefficients (default) or the McEnally correlation.
- `Fuel.metadata` attribute containing additional fuel information parsed from `fuel_metadata.yaml`, if available.
- Three new single-component fuels for testing purposes. Bundled properties primarily include dynamic viscosity.
- `docs` task to `lefthook.yaml` to verify build success before committing changes.
- `gcm.unifac` with accompanying `unifac.csv` and `unifac_amn.csv`, implementing the UNIFAC 2.0 (Hayer et al., 2025) activity coefficient model. Registers a `"unifac"` GCM with the compound volume and surface parameters `R` and `Q`, and provides `ln_gamma` (from a fuel, temperature, and mass fractions) and the NumPy kernel `ln_gamma_x` with `parameters` for repeated evaluations.
- `gcm.unifac.decompose` for automatically decomposing a hydrocarbon SMILES string into UNIFAC subgroups; also available as `fl-decomp-smiles --method unifac`.
- `data/refUNIFAC.csv` with UNIFAC subgroup decompositions of the reference compounds, loaded into `Fuel.refUnifac` and `Fuel.unifacDecomp`.
- `tests/test_gcm_unifac.py` covering the UNIFAC tables, decompositions, and activity coefficients.
- Hayer et al. (2025) reference in `refs.bib`.
- `fl-simulate` CLI (`cli/simulate.py`) that runs a fuel test simulation (currently `d86_greenfield`) for one or more fuels and exports or shows a plot of the results, overlaying multiple fuels with a legend and plotting measured data from `propertiesData` as symbols, if available.
- `gcm.rst`, `refcompounds.rst`, `fuelprops.rst`, `sourcecode.rst`, `tutorials-basic.rst`, `tutorials-cli.rst`, and `tutorials-custom-fuels.rst` document the `unifac` GCM and `refUNIFAC.csv`.

### Changed
- **Technically Breaking**: The default viscosity `correlation` of `Fuel.viscosity_kinematic`, `Fuel.viscosity_dynamic`, `Fuel.mixture_kinematic_viscosity`, and `Fuel.mixture_dynamic_viscosity` is now `"Nannoolal"` instead of `"Dutt"`. Pass `correlation="Dutt"` to recover the previous behavior.
- Removed the warning emitted by the Nannoolal GCM (`dBv` and `Tv`) when a compound uses a group whose published contribution is a `0.0` placeholder. Those contributions are still treated as zero.
- CLI long options now use hyphens instead of underscores (for example, `--fuel-data-dir` and `--output-dir`).
- `fuellib/{_data_locator,_reference_data}` -> `fuellib/data/{_data_locator,_reference_data}`.
- `fuellib/{constants,utility}` -> `fuellib/utils/{constants,utility}`. `utility` is re-exported at the top-level `__init__` to maintain original API.
- **Technically Breaking**: All `cli` conversion utilities moved to `cli/convert.py`. `fl-{convert}` continues to work the same.
- **Technically Breaking**: `convert.epsilon_to_characteristic_temperature` moved to `utils/utility.epsilon_to_characteristic_temperature` (similar utility methods exist here). `fl-eps2K` continues to work the same.
  - `epsilon_to_characteristic_temperature` now returns an instance of `Quantity0D`.
- `_reference_data._resolve_ref_path` repurposed to `_find_custom_ref_path` to handle new approach to locating custom data.
  - Loading functions in `_reference_data` updated accordingly.
- `Fuel.MW` to a cached_property to avoid repetitive RDKit calls.
- **Technically Breaking**: `Fuel.nC` and `Fuel.nH` now return integer `np.ndarray`s instead of lists and are cached properties.
- `baselinePredictions/generate_baseline.py` can now regenerate specific baselines (fuels/properties) and allows `useRefProperties` to be toggled from the CLI.
- `constants.gas_constant` -> `constants.R` to be more consistent with other variable names.
- Every compound in a fuel must now also be present in `refUNIFAC.csv`. Custom fuels with compounds that are not in the bundled table must provide a custom `refUNIFAC.csv`.

### Fixed
- `mixture.derived_cetane_number` and `mixture.yield_sooting_index` return types corrected to `Quantity0D`. `Fuel` wrappers updated accordingly.
- `Fuel.mixture_flash_point` raises `ValueError` with unknown correlation.
- Baseline prediction values and errors now use round-trip-safe CSV serialization and parsing, preventing loss of floating-point precision when `mixture_baseline.csv` is regenerated.

### Removed
- **Breaking**: Removed `ref{File}Path` arguments from `Fuel.__init__`. Fuel initialization assumes that custom fuel directories follow the format outlined in documentation.
- `fuellib/convert.py`. All temperature conversions transitioned to using the `pint` library (including `cli`).
- Placeholders for `unxt`/`jax` support in `utils/types.py`. 
- Tests for the `fuellib.convert` module. `epsilon_to_characteristic_temperature` tests updated.

## [3.1.0] - 2026-10-21

### Added
- `gcm.gani.decompose` for automatically decomposing a SMILES string into Gani first- and second-order groups with RDKit SMARTS patterns, returning a single-row `DataFrame` of group counts.
- `fl-decomp-smiles` command-line tool that decomposes SMILES strings (given directly with `--smiles`/`--name` or from a CSV with `--input`) using the selected `--method` (`gani` or `nannoolal`) and prints the counts or writes them to CSV with `--out`.
- `gcm.nannoolal` with accompanying `nannoolal.csv`, registering a `"nannoolal"` GCM with the Nannoolal et al. (2009) saturated liquid viscosity group-contribution sums `dBv` and `Tv`. A `UserWarning` lists the compounds that use groups without a published contribution (stored as `0.0`).
- `gcm.nannoolal.decompose` for automatically decomposing a SMILES string into Nannoolal first- and second-order groups with RDKit SMARTS patterns (first-order groups are matched by priority), returning a single-row `DataFrame` of group counts.
- `data/refNannoolal.csv` with Nannoolal group decompositions of the reference compounds.
- `Fuel.refNannoolal` and `Fuel.nannoolalDecomp` (matched `refNannoolal.csv` rows), and a `refNannoolalPath` argument to `Fuel.__init__` for supplying a custom Nannoolal reference table.
- `correlate.components.dynamic_viscosity_nannoolal` and `correlate.components.kinematic_viscosity_nannoolal` for component viscosities from the Nannoolal GCM.
- `correlate.mixture.kinematic_viscosity_nannoolal` and `correlate.mixture.dynamic_viscosity_nannoolal` for mixture viscosities from the Nannoolal component viscosities, using the Kendall-Monroe (default) or Arrhenius mixing rule.
- `fuellib.DEFAULT_DATA_DIR` exposing the path of the bundled `fuellib/data` directory.
- Tests comparing RDKit decompositions of the reference compounds with `refGani.csv` and `refNannoolal.csv`, covering the Nannoolal viscosities, and covering `fl-decomp-smiles`.
- Nannoolal et al. (2009) reference in `refs.bib`.

### Known Issues
- Automated Gani decompositions must be verified. For indene, the non-aromatic C=C bond is categorized as a `CH` group.
- Several Nannoolal groups (`>C=C=C<`, `-C#C-C#C-`, `C2C-CC2`, `Ortho-pair(s)`) have no published viscosity contributions and are treated as `0.0`; `C3C-CC2` and `C3C-CC3` have no values, so compounds containing them yield `NaN` viscosities.

### Changed
- Updated naming consistencies in `data/`.
- Every compound in a fuel must now also be present in `refNannoolal.csv`. Custom fuels with compounds that are not in the bundled table must provide a custom `refNannoolal.csv`.
- `fl-decomp-smiles --method` is case-insensitive and restricted to the supported methods.
- The private `_reference_data.load_ref_gani` loader was generalized to `load_ref_decomp`, which loads either the Gani or Nannoolal decomposition table.
- `tutorials-basic.rst`, `tutorials-cli.rst`, `tutorials-custom-fuels.rst`, `gcm.rst`, `fuelprops.rst`, `refcompounds.rst`, and `sourcecode.rst` document automatic SMILES decomposition, `fl-decomp-smiles`, the `nannoolal` GCM, and the Nannoolal viscosity correlations.

## [3.0.8a3] - 2026-10-15

### Added
- `Fuel.flash_point` for component flash points, selecting the Alqaheem or Alibakhshi correlation via `correlation` (default `"Alibakhshi"`).
- `Fuel.mixture_freeze_point`, `Fuel.mixture_flash_point`, `Fuel.mixture_heat_of_combustion`, `Fuel.mixture_yield_sooting_index`, and `Fuel.mixture_derived_cetane_number` wrappers around the corresponding `correlate.mixture` functions. `Fuel.mixture_flash_point` selects the correlation via `correlation` (default `"Alibakhshi"`) and the mixing rule via `mixing_rule` (default `"Liaw"`).

### Changed
- **Breaking:** `correlate.components.flash_point_alibashki` and `correlate.mixture.flash_point_alibashki` were renamed to `flash_point_alibakhshi` to correct the spelling of Alibakhshi.
- `fuelprops.rst` documents the new `Fuel` flash point, freeze point, heat of combustion, yield sooting index, and derived cetane number methods.

### Fixed 
- Documentation builds now use Python 3.12 and retry package downloads, preventing failures caused by transient package-index connection resets.
- `correlate.mixture.heat_of_combustion` now converts component lower heating values to J/kg so the mixture result is returned in J/kg as documented; its return type is now annotated as a scalar quantity.

## [3.0.8a2] - 2026-10-14

### Fixed
- `release.yml` now validates that the release version exists in `CHANGELOG.md` before proceeding with the release workflow.

### Changed
- Actions updated to new versions to avoid deprecation warnings
- GitHub Releases created by `release.yml` now use the `v{version}` title format, matching their generated tags.

## [3.0.8a1] - 2026-10-14

### Added
- A maintainer-dispatched GitHub Actions release workflow (`release.yml`) that validates the version and changelog, reruns tests, builds and verifies package artifacts, publishes to PyPI using trusted publishing, and creates the corresponding Git tag and GitHub release.

### Changed
- Documented the maintainer-gated release process, including manual release PR preparation and the required GitHub and PyPI security configuration.

### Fixed
- Package distributions now automatically include every `fuellib` subpackage and the bundled fuel-data and GCM CSV resources required at runtime.

## [3.0.7] - 2026-10-14

### Added
- `gcm.boehm` with accompanying `boehm.csv` for Boehm (2022) fusion entropy (`dS_fus`) parameters by hydrocarbon family (`n-alkane`, `isoalkane`, `alkene`, `monocycloalkane`, `dicycloalkane`, `tricycloalkane`, `alkylbenzene`, `cycloaromatic`, `diaromatic`).
- `rdk.mol.has_fused_rings` and `rdk.mol.count_aromatic_rings` for structural analysis of molecules.
- `flash_point_alqaheem`, `flash_point_alibashki`, and `lower_heating_value` to `correlate.components`.
- `freeze_point_boehm`, `flash_point_alqaheem`, `flash_point_alibashki`, and `heat_of_combustion` to `correlate.mixture`.
- Baseline values for FreezePoint, FlashPoint, and HeatOfCombustion.
- `constants.gas_constant` (ideal gas constant, R = 8.31446 J/(mol*K)).
- `Fuel.YSI` and `Fuel.DCN` cached properties returning reference Yield Sooting Index and derived cetane number values; a `ValueError` listing the compounds is raised if any value is missing.
- `yield_sooting_index` and `derived_cetane_number` mixture correlations.
- `Fuel.propData` (a `DataFrame` of `propertiesData/{name}.csv`, or `None` if no file exists), `Fuel.gcData`, `Fuel.compoundsData` (matched `refCompounds.csv` rows), and `Fuel.ganiDecomp` (matched `refGani.csv` rows).
- `refCompoundsPath` and `refGaniPath` arguments to `Fuel.__init__` for supplying custom reference tables. If a file is not found in `fuelDataDir`, a message is printed and the default file in `fuellib/data` is used.
- Private `fuellib._reference_data` loaders that resolve reference-table paths and merge bundled and custom compound/Gani reference data.
- Cached properties `Fuel.Gf_stp`, `Fuel.dS_fus`, `Fuel.RD_coeffs` (tuple of `rd_A`, `rd_B`, `rd_D`), and `Fuel.phi`, replacing `Fuel.get_property` lookups.
- `.scratch/` added to `.gitignore`.
- `ruff` rules `F401` and `F841` to prevent unused imports and variables; existing violations were fixed automatically.
- Documentation and references (`fuelprops.rst`, `gcm.rst`, `refs.bib`) for the new freeze point, flash point, heat of combustion, yield sooting index, and derived cetane number correlations and for the reference data.

### Changed
- Custom ``refCompounds.csv`` and ``refGani.csv`` files now augment the bundled
  reference tables rather than replace them. Custom compound rows override bundled
  rows with the same InChI; custom Gani rows override bundled rows with the same
  ``Reference Compound``. The ``Common_Name`` column in ``refGani.csv`` was renamed
  to ``Reference Compound``.
- `propertiesData` .csv files store Temperature vs. Value entries in individual rows rather than in a matrix format to enable non-Temperature dependent properties to be stored (e.g., "FreezePoint", "FlashPoint", ...) by setting Temp to "NaN".
  * `test_accuracy.py` and `generate_baseline.py` updated to respect this change; `test_accuracy.py` imports `method_map` from `baselinePredictions.generate_baseline` so that the same methods are used to generate and test predictions, and reads known values as `Baseline_Value - Baseline_Error` (`Baseline_Error` is prediction minus known).
  * Baseline predictions stored in `tests/baselinePredictions/mixture_baseline.csv` rather than individual per-fuel files.
- **Breaking:** the fuel data layout was flattened. `fuellib/data` now directly contains `gcData/`, `propertiesData/`, `refCompounds.csv`, `refGani.csv`, and `fuel_metadata.yaml` (previously nested in `data/fuelData/` and `data/fuelData/groupDecompositionData/`).
  * `gcData/{name}_init.csv` renamed to `gcData/{name}.csv`; GCxGC files require a `Weight %` column and a `Reference Compound` and/or `SMILES` column (`GC-Bin` and `PelePhysics Key` are optional).
  * `refCompounds.csv` is now a single wide table (`Family`, `Carbon Number`, `Reference Compound`, `SMILES`, then `{Property}_Value`, `_Error`, `_Units`, `_Source`, `_Notes` for `Tc`, `Pc`, `Vc`, `Tm`, `Tb`, `Hf_STP`, `Hv_STP`, `Vm_STP`, `Omega`, `YSI`, and `DCN`) replacing `fuelData/refCompounds.csv` (compound names, SMILES, and PelePhysics keys).
  * `groupDecompositionData/refCompounds.csv` renamed to `refGani.csv`; per-fuel decomposition files were removed. Each GCxGC row is matched to `refCompounds.csv` and `refGani.csv` by `Reference Compound` name (case-insensitive), then by the InChI of its `SMILES`. A `ValueError` listing unmatched rows is raised otherwise.
- **Breaking:** `Fuel.__init__(name, fuelDataDir=None, refCompoundsPath=None, refGaniPath=None, *, useRefProperties=True)`; `decompName` was removed, the keyword-only `useRefProperties` argument (default `True`) toggles the use of reference data, and `fuelDataDir` accepts `str | Path` and defaults to `fuellib/data`; `Fuel.fuelDataDir` is now a `Path`. `fuel_metadata.yaml` is no longer read by `Fuel`.
- **Breaking:** `Fuel.Tc`, `Pc`, `Vc`, `Tm`, `Tb`, `Hf_stp` (was `Hf`), `Hv_stp`, `Vm_stp`, and `omega` use reference values from `refCompounds.csv` (converted to the property's units) where available and fall back to the Gani prediction otherwise or when `useRefProperties=False`. These properties, along with `Gf_stp` (was `Gf`), `Cp_stp`, `Cp_B`, `Cp_C`, `Lv_stp`, `epsilonByKB`, and `sigma`, are now lazily evaluated cached properties instead of being computed in `__init__`.
- `Fuel.Y_0`, `Fuel.compounds`, `Fuel.smiles`, and `Fuel.pelephysics_keys` are attributes set at initialization; `Fuel.compounds` now contains the matched reference compound names (e.g., `n-heptane`) instead of the GCxGC labels.
- `gcm.boehm.dS_fus` reads the hydrocarbon family from `fuel.compoundsData["Family"]` instead of classifying molecules with RDKit.
- `correlate.components` and `correlate.mixture` use `Fuel` attributes (`Tb`, `phi`, `Hf_stp`, `Hv_stp`, `RD_coeffs`, `dS_fus`) rather than `Fuel.get_property`.
- `fl-plt-comp` and `fl-plt-props` read measured data from `Fuel.propData`; the exporters use the `GC-Bin` column for compound names when it is present.
- `fl-fuels` lists fuels from `gcData/{name}.csv` (previously `*_init.csv`); `fuel_metadata.yaml` is optional and only used for source information (`decomp_name` and `props_data` entries were removed).
- `tests/test_hc_identification.py` and `tutorials/hefaBlends.py` updated for the new data layout and `Fuel` signature.
- `fuellib.get_fueldata_dir()` and the exporters' default data directory now point to `fuellib/data`.
- `fuellib.data` is no longer a Python package; it is a plain data directory, and its layer was removed from the `[tool.importlinter]` contract.
- Documentation (`tutorials-basic`, `tutorials-custom-fuels`, `fuelprops`, `gcm`, `sourcecode`, exporter and CLI tutorials) and the `customFuel.py` and `decompose_cg.py` tutorials updated for the new data layout and `Fuel` API.
- Suppress non-critical `RDKit` warnings.

### Removed
- `Fuel.get_property`, `Fuel.gcm_properties`, `Fuel.gani_decomp`, `Fuel.gcxgc_data`, `Fuel.inchi`, and the `Fuel.fuelDataGcDir`, `fuelDataDecompDir`, `fuelDataPropsDir`, `groupDecompFile`, `gcxgcFile`, and `gcmTableFile` attributes.
- `fuellib.get_gcmtable_dir` and the `gcmTableData` directory (Gani coefficients are read from `fuellib/gcm/gani.csv`).
- `fuellib.get_fueldata_decomp_dir`, `fuellib.get_metadata_decomp_name`, `fuellib.get_metadata_props_data`, and the `-decomp/--fuel_decomp_name` (`fl-export-pele`) and `-decomp/--decomp_name` (`fl-plt-comp`, `fl-plt-props`) options, along with the `decomp_name` argument of `plot_composition` and `plot_mixture_properties`.
- `tests/get_pred_and_data.py`; the accuracy tests and baseline generator read `Fuel.propData` directly.

### Fixed
- `fl-plt-comp` passes numeric weight-fraction magnitudes to Pandas, avoiding a
  `UnitStrippedWarning` when building composition plots.
- `import-linter` contract allows `fuellib.rdk` to import `fuellib.utils`.
- Updated `mixture_baseline.csv` to include `derived cetane number`.

## [3.0.6] - 2026-09-30

### Added
- `fuellib.correlate` module for performing component- or mixture-wise correlations.
  * Algorithms from legacy definitions (e.g. `Fuel.density(...)`) moved to appropriate `correlation` submodules; original API maintained by wrapping new definitions.
  * `comp_idx` removed from function parameters; retained in `Fuel.{function}` for maintaining API.
  * Function names renamed to be more descriptive (no abbreviations, include equation author if available):
    * `correlate.module.fully_typed_out_equation_name{_author}`
    * `mixture_function_name` -> `mixture.function_name` (module name implicitly adds `mixture` to function call).
- Recent module additions to `importlinter` contract.
  * `lint-imports` task added to `pyproject.toml` and `lefthook.yaml`.
- Rules to `ruff.toml` enforcing code format quality:
  * *INP001*: `__init__.py` required in submodules.
  * *I001*: require organized import block.
  * *RUF022*: "dunder" (`__all__`) must be sorted.
  * *F403*: prohibit wildcard imports (`from module import *`).
  * *F405*: prohibit names possibly fetched from wildcard imports.

### Changed
- `Yi` is an optional parameter in `fuellib.correlate.mixture` functions; defaults to `fuel.Y_0`.
  * `correlate.mixture` function strings with `function(fuel, Yi, T, ...)` -> `function(fuel, T, Yi, ...)` to be consistent with function strings in `correlate.components` (`function(fuel, T, ...)`) and ensure that optional parameters are listed after non-optional.

### Fixed
- `[tool.importlinter]` now ignores imports under `if TYPE_CHECKING: ...`.

## [3.0.5] - 2026-09-29

### Added
- `fuellib.rdk` module wrapping RDKit for molecule-level structural analysis and
  property calculations: `rdk.mol` provides `from_smiles()`/`smiles()`,
  `from_inchi()`/`inchi()`, `hill_formula()`, `atom_counts()`, `has_aromatic()`,
  `has_ring()`, `has_double_bond()`, `has_branch()`, and `molecular_weight()`.
- `Fuel.smiles`, `Fuel.rdkit_mols` (cached RDKit `Mol` objects built from
  `Fuel.smiles`) for working with RDKit
- `tests/test_fuel.py` covering RDKit-backed `Fuel.nC`, `Fuel.nH`, `Fuel.MW`, and
  `Fuel.formulas` for single- and multi-compound fuels.
- `tests/test_accuracy.py::TestFuelMWAccuracy` verifying `Fuel.mean_molecular_weight`
  against expected values for `heptane` and `posf10325`.
- Excluded `.venv/` from `lefthook` pre-commit checks.


### Changed
- **BREAKING**:`Fuel.MW`, `Fuel.nC`, `Fuel.nH`, `Fuel.hc_type`, `Fuel.fam`, and
  `Fuel.formulas` are now derived from RDKit
  molecule parsing of each compound's `SMILES` string (via `fuellib.rdk.mol`)
  instead of from the Gani group-decomposition matrix (`Nij`) or the
  `gani.MW` GCM property, removing the need for hand-tuned alkyl/olefinic/aromatic group index ranges in `Fuel.__init__`.
- Added SMILES in `gcData` CSVs:
  (`decane_init.csv`, `dodecane_init.csv`, `hefa-came_init.csv`,
  `hefa-mfat_init.csv`, `hefa-tall_init.csv`, `heptane-decane_init.csv`,
  `heptane_init.csv`, `jet-a_init.csv`, `posf10264_init.csv`, `posf10289_init.csv`,
  `posf10325_init.csv`, `posf11498_init.csv`, `posf4658_init.csv`).
- Fixed `tests/baselinePredictions/generate_baseline.py` to understand recent package changes.
  - Regenerated `baselinePredictions` with new values.
- Increased minimum test coverage to 45% to prevent regression (PR coverage is at 47.28%).
  - Individual test suites in the `ci.yml` use `--no-cov` to prevent failing from module-level undercoverage.

### Removed
- `Fuel.Nij` attribute and the `gani.MW` GCM property (`fuellib.gcm.gani.MW`),
  superseded by RDKit-derived `Fuel.MW`.
- `MW` row from `fuellib/gcm/gani.csv`.

## [3.0.4] - 2026-09-28

### Added
- `gcm` module providing an extensible framework for Group Contribution Method (GCM)
  property predictions, decoupling property formulas from `Fuel`.
  - `core.PropertyProtocol`: runtime-checkable protocol defining the
    `(fuel: Fuel) -> types.Quantity1D` signature required of any GCM property function.
  - `core.GCM`: a named collection of property functions with `register_property()`,
    `list_property_fns()`, `get_property()` (case-insensitive, raises `ValueError`
    listing available properties on a miss), `predict()`, and `predict_all()`.
  - `core.GCMRegistry`: class-level registry of `GCM` instances, with `register()`,
    `list_methods()`, and case-insensitive `get_gcm()`.
  - `gcm.gani` implementing the Constantinou-Gani (and extended) method: loads
    group-contribution coefficients from `gcm.gani.csv` and registers 18 property
    functions (`Tc`, `Pc`, `Vc`, `Tb`, `Tm`, `Hf`, `Gf`, `Hv_stp`, `omega`, `Vm_stp`,
    `Cp_stp`, `Cp_B`, `Cp_C`, `rd_A`, `rd_B`, `rd_D`, `alibakhshi_phi`, `MW`) against
    a `gani` `GCMRegistry` entry, replacing formulas previously duplicated inline in
    `fuel.__init__`.
- `fuel.gani_decomp()` builds a fuel's group-decomposition matrix for the Gani method
  by reading the group decomposition file and validating that all of `fuel.compounds`
  are present (raising `ValueError` listing any missing compounds).
- Cached `fuel.gcm_properties` property that pre-computes predictions from every
  registered GCM method (via `GCMRegistry`) for a `Fuel` instance.
- `fuel.get_property(method, property_name)` for case-insensitive lookup of a GCM
  prediction from `fuel.gcm_properties`, raising `KeyError` if either the method or
  property is unregistered.
- `tests/test_gcm.py` covering the `gcm` module (`core.GCM`, `core.GCMRegistry`, and
  all `gcm.gani` property functions), including registration, error handling, and
  decomposition-matrix column resorting/partial-group-coverage behavior in
  `gani._get_decomp` (columns are reindexed to the canonical group order and any
  group missing from a fuel's decomposition is zero-filled instead of erroring).
- `docs/gcm.rst` documenting the `gcm` abstraction: `core.PropertyProtocol`,
  `core.GCM`, and `core.GCMRegistry`; how the `gani` method is registered on top
  of them; how to register new properties/methods; and the new
  `fuel.gani_decomp()`, `fuel.gcm_properties`, and `fuel.get_property()` members.
  Duplicates the GCM property table/equations from `fuelprops.rst` for
  convenience. Linked into the docs toctree (`index.rst`) and API listing
  (`sourcecode.rst`).
- `taskipy` for shortcuts to common `dev` tasks.
- Documentation for `development.rst` pointing to developer-specific tools.

### Fixed
- `ruff` now selects `E501` so the existing `line-length = 88` setting is actually
  enforced (previously configured but not checked).
- Reduced line lengths to 88 in pre-existing violations, including reflowed
  docstrings in `fuel.py`.

### Changed
- Renamed compound identifiers (not the `Compound` column header) in `decane.csv`,
  `dodecane.csv`, `hefa.csv`, `heptane.csv`, and `heptane-decane.csv` to match the
  respective gcxgc names (e.g. `NC10H22` -> `n-C10`) and dropped redundant
  annotations (e.g. `C07-Isoparaffin (lower put as same)` -> `C07-Isoparaffin`).
- `fuel.num_compounds` evaluates the length of `fuel.compounds`.
- `fuel.compounds`/`fuel.num_compounds` are now derived from `df_gcxgc["Compound"]`
  before `Nij` is read, rather than from the decomposition file's shape.

### Removed
- Unnecessary assignment of integers in `fuel.__init__` for indexing NumPy arrays when
  determining families and hydrocarbon types (e.g. `aromatics`, `branching`, `cyclos`,
  `olefins` and their `num_*` counterparts), in favor of inline slice bounds.
- Check for number of columns (`num_groups`/minimum first-order group count) in gani
  decomposition in `fuel.__init__` made unnecessary by new methods.
- Redundant computation of gani properties in `fuel.__init__` (previously computed
  twice — once for validation, once for storage — now computed once via the `gcm`
  abstraction).

## [3.0.3] - 2026-09-23

### Added
- Pint-backed unit support through the public `fuellib.Units` registry.
- `PintScalar` and `PintArray` type aliases for unit-aware property values.
- Pixi task automation (`fmt`, `lint`, `types`, `imports`, `test`, `pre-commit`, `docs-build`, `docs-clean`) so common dev workflows run via `pixi run <task>`.
- New dev dependencies: `ruff`, `ty`, `pytest-cov`, `lefthook`, `import-linter`, and `uv` for a faster local pip/venv workflow.
- `keepachangelog` dependency for maintaining this `CHANGELOG.md` in the Keep a Changelog format.
- Lefthook pre-commit suite (`lefthook.yaml`) running `fmt` → `lint` → `types` → `test` → `check-clean` on commit. The `import-linter` check is not yet wired into pre-commit since the layering contract (`fuellib.fuel` / `fuellib.gcm` / `fuellib.comp`) will fail broadly until the codebase is reorganized to match it; run it manually via `pixi run imports` in the meantime.
- Coverage reporting via `pytest-cov`, with a temporary `fail_under = 1` threshold, to be raised as test coverage improves.
- Function string type hints to definitions in the `fuel` and `convert` modules.
  - `@overload` decorators on `convert` functions to ensure the proper types are tracked.
- `utils/` module exporting `types` and `Units` to organize FuelLib utilities.
- `ruff.toml` to thoroughly define `ruff` behavior.
- `Units` class wrapping quantity-providing dependencies, such as `pint` or `unxt`, based on their availability.
- `sphinx-autodoc-typehints` to eliminate redundancy between function signatures and docstrings (not yet implemented).
- `TypeAlias` to type aliases in `types` module.
- `@overload` decorators to `utility.mixing_rule` to address `ty` errors.
- Sphinx-parsable type annotations and docstrings to `Fuel` attributes.
- Templates defining `class` and `module` documentation behavior.
  - `class` template separates attributes from methods and provides tables with links to each definition.
  - `module` template provides a table of all methods in the module & links to each definition.
- Docstrings to all public modules.

### Changed
- **BREAKING**: Fuel properties and temperature-dependent calculations now use Pint `Quantity` values. Supply dimensional inputs with units and use `.to(unit).magnitude` only when serializing or plotting.
- Updated property plotting, exporters, tutorials, tests, and baseline data for the unit-aware API.
- Converge exports now always use MKS units; the `-u`/`--units` option was removed.
- The Converge `-m`/`--export-mix` and Pele `-m`, `-pp`, and `-psat` options are action flags that are enabled by their presence.
- Replaced Black with Ruff + ty: `ruff format`/`ruff check` now handle formatting and linting, and `ty check` handles static type checking; `fl-format` now shells out to `ruff format`.
- Bumped `requires-python` to `>=3.12,<3.14` (from `>=3.8`); CI now runs on Python 3.12.
- CI's `Formatting` job (previously `psf/black`) now runs `ruff format --check`, `ruff check`, and `ty check`.
- **BREAKING**: `fuellib.fuel.fuel` -> `fuellib.fuel.Fuel` to conform with [PEP 8 naming conventions](https://peps.python.org/pep-0008/#class-names) and prevent the `fuel` (module) vs. `fuel` (class) namespace clash.
- Moved `Units` to the `types` module to facilitate future optional dependencies.
- `Array` aliases no longer specify dtype to lax type checking and reduce size of type annotations in documents.
- `ruff.toml` ignores `docs`, `cli`, `exporters`, `_data_locator`, and `tutorials`.
- `fuel.get_row()` -> `fuel._get_row()` to avoid documenting inner utility functions.

### Removed
- Removed Black as a dev dependency.
- Redundant type hints in docstrings.
- Redundant attribute definitions on the `Fuel` class.
- `test_source_docstrings` in favor of `ruff` enforcing docstring rules.

### Fixed
- Pele exports now default `particles.dep_fuel_species` to the emitted fuel-species names, including when `-pp` selects PelePhysics keys; `-dep` continues to override those names.
- Addressed 40+ Ruff linting errors across the codebase:
  - B023: Fixed lambda variable binding in test loops by capturing loop variables with default parameters (15 fixes in `tests/test_api.py`).
  - SIM102: Combined nested `if` statements using `and` operator (7 fixes across `tests/test_hc_identification.py` and `tests/test_source_docstrings.py`).
  - BLE001: Replaced overly broad `except Exception` clauses with specific exception types (4 fixes in `fuellib/__init__.py`, `fuellib/exporters/pele.py`, `tests/test_exporters.py`).
  - PLW1510: Added explicit `check=False` argument to `subprocess.run()` calls (2 fixes in `tests/test_exporters.py`, `tests/test_utilities.py`).
  - RUF059: Prefixed unused unpacked variables with underscore (2 fixes in `tests/test_utilities.py`).
  - DTZ005: Added timezone argument to `datetime.now()` call in `fuellib/exporters/pele.py`.
  - UP036: Updated outdated Python version check in `fuellib/_data_locator.py`.
  - PLC0206: Fixed dictionary iteration to use `.items()` in `tests/baselinePredictions/generate_baseline.py`.
- Addressed 10+ ty typing errors across the codebase.
- `test_api.py` now takes a flexible approach to ensuring the user interface remains consistent across versions without enforcing overly strict rules.
- Converted docstrings in `fuel`, `convert`, and `utility` modules to `Google` style (from `sphinx`) to enable `ruff` formatting and checking.
  - `docs/conf.py` updated to parse `Google` style docstrings.
- Ran `ruff check . --fix` to auto-format simple violations (e.g., dictionary formatting, docstring empty lines, ...).

## [3.0.1] - 2026-06-25

### Added
- New CLI commands: `fl-C2K`, `fl-K2C`, `fl-C2F`, `fl-F2C`, `fl-F2K`, `fl-K2F` (temperature conversions), `fl-eps2K` (Lennard-Jones epsilon to characteristic temperature), `fl-export-converge`, `fl-export-pele` (CFD export), `fl-plt-comp`, `fl-plt-props` (plotting), and `fl-fuels` (list available fuels).
- `fuellib/cli/` subpackage containing all command-line tools.
- `test_exporters.py`: integration tests for export commands.
- `test_utilities.py` and `test_hc_identification.py`: unit tests for utility functions and hydrocarbon classification logic.

### Changed
- Split monolithic `FuelLib.py` into `constants.py`, `convert.py`, `utility.py`, and `fuel.py`.
- Renamed `source` package to `fuellib` and added `pyproject.toml` for distribution via pip and conda, with proper entry point configuration.
- Switched to editable/development installs (`pip install -e .` and `pip install -e '.[dev]'`).
- Simplified CI exporter job from 8 individual steps to a single `test_exporters.py` call.
- Updated `sourcecode.rst` to reflect the new file organization.
- **Breaking:** functions moved from the `fuellib` namespace to submodules: `fl.C2K()` → `fl.convert.C2K()`, `fl.mixing_rule()` → `fl.utility.mixing_rule()`. `fl.k_B` still works, but `fl.constants.k_B` is recommended.

### Fixed
- Fixed CSV file path in `fuelprops.rst`: `../../fuelData/` → `../fuellib/data/fuelData/`.
- Fixed GitHub Actions failures related to decomposition metadata.
- Fixed error handling for Jet A and cycloaromatic compounds.

## [0.0.0] - YYYY-MM-DD

### Added
- Feature 1
- Feature 2...

### Fixed
- Fix 1
- Fix 2...

### Changed
- Change 1
- Change 2...
