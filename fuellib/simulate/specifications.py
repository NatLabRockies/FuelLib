"""Estimate fuel properties against fuel specifications, such as ASTM D7566."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np
import pandas as pd

from ..data import DEFAULT_DATA_DIR
from ..fuel.components import MissingReferenceError
from ..fuel.mixture import Mixture
from ..utils import Units, types
from .distillation import greenfield

if TYPE_CHECKING:
    from ..fuel import Fuel

Predictor: TypeAlias = Callable[[types.Quantity0D | None], types.Quantity0D]

REQUIRED_COLUMNS = (
    "Property",
    "Min",
    "Max",
    "Value",
    "Units",
    "Temp",
    "Temp_Units",
    "Group",
    "Option",
)

_TABLE_COLUMNS = ("Property", "Units", "Temperature (C)", "Min", "Max", "Value")

# Property name: (Mixture method, whether the method takes a temperature)
MIXTURE_PROPERTIES: dict[str, tuple[str, bool]] = {
    "Density": ("rho", True),
    "Flash Point": ("t_flash", False),
    "Freezing Point": ("t_freeze", False),
    "Viscosity": ("nu", True),
    "YSI": ("ysi", False),
    "Heat of Combustion": ("lhv", False),
    "DCN": ("dcn", False),
    "Smoke Point": ("smoke_point", False),
    "Naphthalenes": ("naphthalenes", False),
}


class _UnavailableEstimateError(Exception):
    """An estimate is not available for a fuel."""


def _recovered_temperature(
    d86: greenfield.D86Result, fraction: float
) -> types.Quantity0D:
    """Get the D86 temperature at a recovered volume fraction.

    Args:
        d86: Distillation result of the fuel.
        fraction: Recovered volume fraction.

    Returns:
        D86 temperature at the recovered volume fraction.

    Raises:
        _UnavailableEstimateError: If the simulation stopped before recovering
            the fraction.
    """
    recovered = float(np.max(d86.volume_recovered.to("dimensionless").magnitude))
    if recovered < fraction:
        raise _UnavailableEstimateError(
            f"The simulated distillation recovered {recovered:.1%}, "
            f"less than {fraction:.0%}."
        )
    return d86.temperature_at(fraction)


def _final_boiling_point(d86: greenfield.D86Result) -> types.Quantity0D:
    """Get the D86 final boiling point.

    Args:
        d86: Distillation result of the fuel.

    Returns:
        Highest vapor temperature of the simulation.

    Raises:
        _UnavailableEstimateError: If the simulation recovered no fuel.
    """
    if not np.nanmax(d86.volume_recovered.to("dimensionless").magnitude) > 0:
        raise _UnavailableEstimateError("The simulated distillation recovered no fuel.")
    return d86.T_vapor.to("K").max()


DISTILLATION_PROPERTIES: dict[
    str, Callable[[greenfield.D86Result], types.Quantity0D]
] = {
    "Dist. T10": lambda d86: _recovered_temperature(d86, 0.10),
    "Dist. T50": lambda d86: _recovered_temperature(d86, 0.50),
    "Dist. T90": lambda d86: _recovered_temperature(d86, 0.90),
    "Dist. FBP": _final_boiling_point,
    "Dist. T50 - T10": lambda d86: (
        _recovered_temperature(d86, 0.50) - _recovered_temperature(d86, 0.10)
    ),
    "Dist. T90 - T10": lambda d86: (
        _recovered_temperature(d86, 0.90) - _recovered_temperature(d86, 0.10)
    ),
}

# Lower-case option key: canonical key accepted by `evaluate_specification`
_OPTION_KEYS = {prop.casefold(): prop for prop in MIXTURE_PROPERTIES} | {
    "distillation": "Distillation"
}
_KNOWN_PROPERTIES = MIXTURE_PROPERTIES.keys() | DISTILLATION_PROPERTIES.keys()


@dataclass(frozen=True)
class Requirement:
    """One requirement of a fuel specification, with one entry per temperature or row.

    The limits and temperatures are arrays with one value per entry.
    """

    name: str
    """Name of the requirement, such as "Smoke Point (1)"."""
    property_name: str
    """Property evaluated for the requirement, such as "Smoke Point"."""
    units: str
    """Units of the limits and of the estimated value."""
    min_value: types.Quantity1D | None = None
    """Lower limits, one per entry."""
    max_value: types.Quantity1D | None = None
    """Upper limits, one per entry."""
    value: types.Quantity1D | None = None
    """Reference values, one per entry."""
    at_temperature: types.Quantity1D | None = None
    """Temperatures of the entries."""


@dataclass(frozen=True)
class Specification:
    """Requirements of a fuel specification."""

    name: str
    """Name of the specification."""
    requirements: dict[str, Requirement]
    """Requirements by name, in the order of the specification."""
    either_or: dict[str, tuple[tuple[str, ...], ...]]
    """Alternative options of each group.

    Each option is a tuple of requirement names; the first name is the requirement
    itself and the remaining names are qualifiers. A fuel meets the group if all
    requirements of any option pass. The first option that passes applies, or the
    first option if none pass.
    """


@dataclass(frozen=True)
class _Limits:
    """Limits of one entry of a requirement, in the units of the requirement."""

    minimum: float | None
    maximum: float | None
    value: float | None
    temperature: types.Quantity0D | None

    @property
    def bounded(self) -> bool:
        """Whether the entry has a lower or upper limit."""
        return self.minimum is not None or self.maximum is not None


@dataclass(frozen=True)
class _Row:
    """Evaluated entry of a requirement for one fuel."""

    predicted: float
    status: str | None


def available_specifications() -> list[str]:
    """List the built-in fuel specifications.

    Returns:
        Names of the built-in specifications, which can be passed to
        `load_specification`.
    """
    spec_dir = DEFAULT_DATA_DIR / "specifications"
    return sorted(path.stem for path in spec_dir.glob("*.csv"))


def load_specification(
    specification: str | Path | Specification = "astm_d7566",
) -> Specification:
    """Load a fuel specification.

    A malformed specification file, for example one with missing columns or
    unknown properties, raises a `ValueError`.

    Args:
        specification: Name of a built-in specification, path to a specification
            CSV file, or a `Specification` that is returned unchanged.

    Returns:
        The loaded specification.

    Raises:
        FileNotFoundError: If the built-in specification name is unknown.
    """
    if isinstance(specification, Specification):
        return specification
    if Path(specification).suffix.casefold() == ".csv":
        return _read_specification(Path(specification))

    name = str(specification).casefold().replace(" ", "_").replace("-", "_")
    available = available_specifications()
    if name not in available:
        raise FileNotFoundError(
            f"Unknown specification {specification!r}. "
            f"Available: {', '.join(available)}."
        )
    return _read_specification(DEFAULT_DATA_DIR / "specifications" / f"{name}.csv")


def evaluate_specification(
    fuels: Fuel | Sequence[Fuel],
    specification: str | Path | Specification = "astm_d7566",
    options: Mapping[str, Mapping[str, Any]] | None = None,
) -> pd.DataFrame:
    """Estimate the specification properties of one or more fuels.

    Each property uses the default correlation of the `Fuel` class unless
    `options` overrides it. The options of each group are evaluated in order
    until one passes, so a fuel's later options are only estimated when needed.
    Requirements that do not apply to a fuel, because another option of their
    group applies instead, are left blank for that fuel.

    Args:
        fuels: Fuel or fuels to evaluate. Fuel names must be unique and must not
            collide with the output columns.
        specification: Name of a built-in specification, path to a specification
            CSV file, or a `Specification`.
        options: Correlation options by property name, for example
            `{"Viscosity": {"correlation": "Dutt"},
            "Distillation": {"max_time_step": Units.Quantity(0.5, "s")}}`.
            Keys are case-insensitive. Use "Distillation" for the D86 distillation
            simulation options. Options are the keyword arguments of the
            corresponding `Mixture` method or `greenfield.distill`.

    Returns:
        Table with one row per requirement entry. The "Property", "Units",
        "Temperature (C)", "Min", "Max", and "Value" columns hold the limits, and
        each fuel has a column with its estimate and a "<fuel> Status" column with
        "PASS" or "FAIL". An estimate that is unavailable for a fuel, because
        reference data are missing, the simulated distillation stopped before
        the recovered volume, or the correlation has no finite solution, is NaN
        with the status "N/A".

    Raises:
        ValueError: If no fuels are given, fuel names repeat or collide with the
            output columns, a requirement or either-or group is malformed, or
            `options` contains an unknown key or option.
    """
    fuel_list = [fuels] if not isinstance(fuels, Sequence) else list(fuels)
    if not fuel_list:
        raise ValueError("At least one fuel is required.")
    names = [fuel.name for fuel in fuel_list]
    if len(set(names)) != len(names):
        raise ValueError(f"Fuel names must be unique, got {names}.")
    columns = [*_TABLE_COLUMNS, *names, *(f"{name} Status" for name in names)]
    collisions = sorted({column for column in columns if columns.count(column) > 1})
    if collisions:
        raise ValueError(f"Fuel names collide with the output columns {collisions}.")

    spec = load_specification(specification)
    for requirement in spec.requirements.values():
        _validate_requirement(requirement)
    _validate_either_or(spec)
    normalized = _normalize_options(options)
    limits = {name: _limits(req) for name, req in spec.requirements.items()}

    evaluated = {
        fuel.name: _evaluate_fuel(spec, limits, _predictors(fuel, normalized))
        for fuel in fuel_list
    }
    return _table(spec, limits, evaluated)


def _read_specification(path: Path) -> Specification:
    """Read a specification from a CSV file.

    Args:
        path: Path to the specification CSV file.

    Returns:
        The specification read from the file.

    Raises:
        ValueError: If the file is missing columns, a row is missing its property,
            a row has only one of Group and Option, or a requirement is malformed.
    """

    def optional_label(value: str) -> str | None:
        """Keep literal labels and treat empty fields as missing.

        Args:
            value: Raw text of the field.

        Returns:
            The label, or None if the field is empty.
        """
        return value or None

    df = pd.read_csv(
        path, converters={"Group": optional_label, "Option": optional_label}
    )
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Specification {path} is missing columns: {missing}.")
    # Line numbers of the file: the header is line 1
    blank = [index + 2 for index in df.index[df["Property"].isna()]]
    if blank:
        raise ValueError(f"Specification {path} lines {blank} are missing Property.")
    half = df["Group"].isna() != df["Option"].isna()
    if half.any():
        lines = [index + 2 for index in df.index[half]]
        raise ValueError(
            f"Specification {path} lines {lines} need both Group and Option, "
            "or neither."
        )

    df["Requirement"] = [
        prop if pd.isna(option) else f"{prop} ({option})"
        for prop, option in zip(df["Property"], df["Option"], strict=True)
    ]
    requirements: dict[str, Requirement] = {}
    for name, rows in df.groupby("Requirement", sort=False):
        property_name = str(rows["Property"].iloc[0])
        for column in ("Units", "Temp_Units"):
            values = rows[column].dropna().unique().tolist()
            if len(values) > 1:
                raise ValueError(
                    f"Requirement {name!r} in {path} has inconsistent {column} "
                    f"{values}."
                )
        if rows["Group"].nunique(dropna=False) > 1:
            raise ValueError(
                f"Requirement {name!r} in {path} belongs to more than one group; "
                "use a unique Option for each group."
            )
        units = str(rows["Units"].iloc[0])
        limits: dict[str, types.Quantity1D] = {}
        for column, key in (
            ("Min", "min_value"),
            ("Max", "max_value"),
            ("Value", "value"),
        ):
            if rows[column].notna().any():
                limits[key] = Units.Quantity(rows[column].tolist(), units)
        if rows["Temp"].notna().any():
            limits["at_temperature"] = Units.Quantity(
                rows["Temp"].tolist(), str(rows["Temp_Units"].iloc[0])
            )
        requirement = Requirement(str(name), property_name, units, **limits)
        _validate_requirement(requirement, f" in {path}")
        requirements[str(name)] = requirement

    return Specification(path.stem, requirements, _either_or(df))


def _either_or(df: pd.DataFrame) -> dict[str, tuple[tuple[str, ...], ...]]:
    """Group the alternative options of a specification.

    Args:
        df: Specification rows with "Group", "Option", and "Requirement" columns.

    Returns:
        Options of each group, in the order of the specification. Each option is
        a tuple of requirement names, starting with the requirement itself.
    """
    groups: dict[str, dict[str, list[str]]] = {}
    grouped = df.dropna(subset=["Group"])
    for group, option, requirement in zip(
        grouped["Group"], grouped["Option"], grouped["Requirement"], strict=True
    ):
        names = groups.setdefault(group, {}).setdefault(option, [])
        if requirement not in names:
            names.append(requirement)
    return {
        group: tuple(tuple(names) for names in options.values())
        for group, options in groups.items()
    }


def _entry_count(requirement: Requirement) -> int:
    """Count the entries of a requirement.

    Args:
        requirement: Requirement to count.

    Returns:
        Number of entries; scalar limits apply to every entry.

    Raises:
        ValueError: If the limits have different numbers of entries.
    """
    sizes = {
        np.atleast_1d(quantity.magnitude).size
        for quantity in (
            requirement.min_value,
            requirement.max_value,
            requirement.value,
            requirement.at_temperature,
        )
        if quantity is not None
    }
    counts = sizes - {1}
    if len(counts) > 1:
        raise ValueError(f"Requirement {requirement.name!r} has mismatched entries.")
    return counts.pop() if counts else 1


def _validate_requirement(requirement: Requirement, where: str = "") -> None:
    """Check that a requirement can be evaluated.

    Args:
        requirement: Requirement to check.
        where: Location of the requirement for the error messages, such as
            " in spec.csv".

    Raises:
        ValueError: If the property is unknown, the limits have different numbers
            of entries, or a temperature-dependent entry has no finite temperature.
    """
    if requirement.property_name not in _KNOWN_PROPERTIES:
        raise ValueError(
            f"Unknown property {requirement.property_name!r} of requirement "
            f"{requirement.name!r}{where}."
        )
    _entry_count(requirement)
    if not MIXTURE_PROPERTIES.get(requirement.property_name, ("", False))[1]:
        return
    for limits in _limits(requirement):
        temp = limits.temperature
        if temp is None or not np.isfinite(temp.magnitude):
            raise ValueError(
                f"Requirement {requirement.name!r}{where} needs a finite "
                "temperature for every entry."
            )


def _validate_either_or(spec: Specification) -> None:
    """Check that the either-or groups of a specification can be evaluated.

    Args:
        spec: Specification to check.

    Raises:
        ValueError: If an option is empty or refers to an unknown requirement.
    """
    for group, options in spec.either_or.items():
        for option in options:
            if not option:
                raise ValueError(f"Group {group!r} has an empty option.")
            unknown = [name for name in option if name not in spec.requirements]
            if unknown:
                raise ValueError(
                    f"Group {group!r} refers to unknown requirements {unknown}."
                )


def _entry(quantity: types.Quantity1D | None, index: int) -> types.Quantity0D | None:
    """Select one entry of a limit.

    Args:
        quantity: Limit with one or more entries.
        index: Entry to select; scalar limits return their only value.

    Returns:
        The selected entry, or None if the limit is not given or the entry is
        blank (NaN).
    """
    if quantity is None:
        return None
    values = np.atleast_1d(quantity.magnitude)
    value = float(values[index if values.size > 1 else 0])
    return None if np.isnan(value) else Units.Quantity(value, quantity.units)


def _magnitude(quantity: types.Quantity0D | None, units: str) -> float | None:
    """Convert a quantity to a float in the given units.

    Args:
        quantity: Quantity to convert, or None.
        units: Units to convert to.

    Returns:
        The magnitude in the given units, or None.
    """
    return None if quantity is None else float(quantity.to(units).magnitude)


def _limits(requirement: Requirement) -> list[_Limits]:
    """Get the limits of each entry of a requirement.

    Args:
        requirement: Requirement to get the limits of.

    Returns:
        Limits of each entry, in the units of the requirement.
    """
    units = requirement.units
    return [
        _Limits(
            _magnitude(_entry(requirement.min_value, index), units),
            _magnitude(_entry(requirement.max_value, index), units),
            _magnitude(_entry(requirement.value, index), units),
            _entry(requirement.at_temperature, index),
        )
        for index in range(_entry_count(requirement))
    ]


def _evaluate(
    requirement: Requirement, limits: Sequence[_Limits], predict: Predictor
) -> list[_Row]:
    """Estimate each entry of a requirement and check the limits.

    Args:
        requirement: Requirement to evaluate.
        limits: Limits of each entry of the requirement.
        predict: Predictor of the requirement's property at a temperature.

    Returns:
        One evaluated row per entry of the requirement. Unavailable or non-finite
        estimates are NaN with the status "N/A".
    """
    rows = []
    for entry in limits:
        temp = entry.temperature
        try:
            estimate = predict(None if temp is None else temp.to("K"))
        except (MissingReferenceError, _UnavailableEstimateError):
            rows.append(_Row(np.nan, "N/A"))
            continue
        predicted = float(np.squeeze(estimate.to(requirement.units).magnitude))
        if not np.isfinite(predicted):
            rows.append(_Row(np.nan, "N/A"))
            continue
        status = None
        if entry.bounded:
            passed = (entry.minimum is None or predicted >= entry.minimum) and (
                entry.maximum is None or predicted <= entry.maximum
            )
            status = "PASS" if passed else "FAIL"
        rows.append(_Row(predicted, status))
    return rows


def _evaluate_fuel(
    spec: Specification,
    limits: Mapping[str, Sequence[_Limits]],
    predictors: Mapping[str, Predictor],
) -> dict[str, list[_Row]]:
    """Evaluate the requirements that apply to a fuel.

    Each requirement is estimated at most once, and only when needed: the
    options of each group are checked in order until one passes.

    Args:
        spec: Specification to evaluate.
        limits: Limits of each entry, by requirement name.
        predictors: Predictors of the fuel, by property name.

    Returns:
        Evaluated rows of each requirement that applies to the fuel, in the order
        of the specification.
    """
    cache: dict[str, list[_Row]] = {}

    def rows(name: str) -> list[_Row]:
        """Evaluate a requirement once.

        Args:
            name: Name of the requirement.

        Returns:
            Evaluated rows of the requirement.
        """
        if name not in cache:
            requirement = spec.requirements[name]
            cache[name] = _evaluate(
                requirement, limits[name], predictors[requirement.property_name]
            )
        return cache[name]

    def passes(name: str) -> bool:
        """Check whether every bounded entry of a requirement passes.

        Args:
            name: Name of the requirement.

        Returns:
            Whether the requirement passes; unavailable estimates do not pass.
        """
        return all(
            row.status == "PASS" or not entry.bounded
            for row, entry in zip(rows(name), limits[name], strict=True)
        )

    inapplicable = _inapplicable(passes, spec.either_or)
    return {name: rows(name) for name in spec.requirements if name not in inapplicable}


def _inapplicable(
    passes: Callable[[str], bool],
    either_or: Mapping[str, tuple[tuple[str, ...], ...]],
) -> set[str]:
    """Find the requirements that do not apply to a fuel.

    Args:
        passes: Function that checks whether a requirement passes for the fuel.
        either_or: Alternative options of each group.

    Returns:
        Names of the requirements of rejected options that are not part of a
        selected option.
    """
    selected: set[str] = set()
    rejected: set[str] = set()
    for options in either_or.values():
        if not options:
            continue
        chosen = next(
            (
                i
                for i, option in enumerate(options)
                if all(passes(name) for name in option)
            ),
            0,
        )
        selected.update(options[chosen])
        rejected.update(
            name for i, names in enumerate(options) if i != chosen for name in names
        )
    return rejected - selected


def _normalize_options(
    options: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    """Validate and normalize the correlation options.

    Args:
        options: Correlation options by property name.

    Returns:
        Options by canonical property name.

    Raises:
        ValueError: If a key or an option is unknown.
    """
    normalized: dict[str, dict[str, Any]] = {}
    for key, kwargs in (options or {}).items():
        canonical = _OPTION_KEYS.get(key.casefold())
        if canonical is None:
            raise ValueError(
                f"Unknown options key {key!r}. "
                f"Valid keys: {', '.join(_OPTION_KEYS.values())}."
            )
        allowed = _keyword_names(_option_function(canonical))
        unknown = sorted(set(kwargs) - allowed)
        if unknown:
            raise ValueError(
                f"Unknown option(s) {unknown} for {canonical!r}. "
                f"Valid options: {sorted(allowed)}."
            )
        normalized.setdefault(canonical, {}).update(kwargs)
    return normalized


def _option_function(canonical: str) -> Callable[..., Any]:
    """Get the function whose keyword arguments are the options of a property.

    Args:
        canonical: Canonical property name, or "Distillation".

    Returns:
        The `Mixture` method or `greenfield.distill` function.
    """
    if canonical == "Distillation":
        return greenfield.distill
    return getattr(Mixture, MIXTURE_PROPERTIES[canonical][0])


def _keyword_names(function: Callable[..., Any]) -> set[str]:
    """List the keyword arguments of a function, excluding the fuel inputs.

    Args:
        function: Function to inspect.

    Returns:
        Names of the keyword arguments that are options.
    """
    parameters = inspect.signature(function).parameters.values()
    names = {
        parameter.name
        for parameter in parameters
        if parameter.kind
        in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    return names - {"self", "fuel", "Yi", "yi", "temp"}


def _predictors(
    fuel: Fuel, options: Mapping[str, Mapping[str, Any]]
) -> dict[str, Predictor]:
    """Create the predictor of each property for a fuel.

    Args:
        fuel: Fuel to predict properties for.
        options: Normalized correlation options by property name.

    Returns:
        Predictors by property name. The distillation is simulated once, on first use.
    """
    d86_cache: dict[str, greenfield.D86Result] = {}

    def d86() -> greenfield.D86Result:
        """Simulate the D86 distillation curve of the fuel once.

        Returns:
            Distillation result of the fuel.
        """
        if "result" not in d86_cache:
            d86_cache["result"] = greenfield.distill(
                fuel, fuel.y0, **options.get("Distillation", {})
            )
        return d86_cache["result"]

    predictors: dict[str, Predictor] = {
        name: _mixture_predictor(fuel, name, options.get(name, {}))
        for name in MIXTURE_PROPERTIES
    }
    predictors.update({
        name: _distillation_predictor(d86, get)
        for name, get in DISTILLATION_PROPERTIES.items()
    })
    return predictors


def _mixture_predictor(
    fuel: Fuel, property_name: str, kwargs: Mapping[str, Any]
) -> Predictor:
    """Create the predictor of a mixture property.

    Args:
        fuel: Fuel to predict the property for.
        property_name: Name of the property.
        kwargs: Keyword arguments of the correlation.

    Returns:
        Predictor of the property at a temperature.
    """
    method_name, takes_temp = MIXTURE_PROPERTIES[property_name]
    method = getattr(fuel.mix, method_name)
    if takes_temp:
        return lambda temp: method(fuel.y0, temp, **kwargs)
    return lambda _temp: method(fuel.y0, **kwargs)


def _distillation_predictor(
    d86: Callable[[], greenfield.D86Result],
    get: Callable[[greenfield.D86Result], types.Quantity0D],
) -> Predictor:
    """Create the predictor of a distillation property.

    Args:
        d86: Function that returns the distillation result of the fuel.
        get: Function that extracts the property from the distillation result.

    Returns:
        Predictor of the property; the temperature is ignored.
    """
    return lambda _temp: get(d86())


def _table(
    spec: Specification,
    limits: Mapping[str, Sequence[_Limits]],
    evaluated: Mapping[str, Mapping[str, list[_Row]]],
) -> pd.DataFrame:
    """Assemble the evaluated requirements into a table.

    Args:
        spec: Specification that was evaluated.
        limits: Limits of each entry, by requirement name.
        evaluated: Evaluated rows of the applicable requirements, by fuel name.

    Returns:
        Table of the requirements, one row per entry.
    """
    columns: dict[str, list[Any]] = {column: [] for column in _TABLE_COLUMNS}
    for fuel_name in evaluated:
        columns[fuel_name] = []
        columns[f"{fuel_name} Status"] = []

    for name, requirement in spec.requirements.items():
        if all(name not in results for results in evaluated.values()):
            continue
        units = f"{Units.Unit(requirement.units):~P}"
        for index, entry in enumerate(limits[name]):
            temp = entry.temperature
            columns["Property"].append(name)
            columns["Units"].append(units)
            columns["Temperature (C)"].append(
                np.nan if temp is None else float(temp.to("celsius").magnitude)
            )
            columns["Min"].append(_nan(entry.minimum))
            columns["Max"].append(_nan(entry.maximum))
            columns["Value"].append(_nan(entry.value))
            for fuel_name, results in evaluated.items():
                if name in results:
                    row = results[name][index]
                    columns[fuel_name].append(row.predicted)
                    columns[f"{fuel_name} Status"].append(row.status)
                else:
                    columns[fuel_name].append(np.nan)
                    columns[f"{fuel_name} Status"].append(None)
    return pd.DataFrame(columns)


def _nan(value: float | None) -> float:
    """Replace a missing value with NaN.

    Args:
        value: Value that may be missing.

    Returns:
        The value, or NaN if it is missing.
    """
    return np.nan if value is None else value
