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

DISTILLATION_PROPERTIES: dict[
    str, Callable[[greenfield.D86Result], types.Quantity0D]
] = {
    "Dist. T10": lambda d86: d86.temperature_at(0.10),
    "Dist. T50": lambda d86: d86.temperature_at(0.50),
    "Dist. T90": lambda d86: d86.temperature_at(0.90),
    "Dist. FBP": lambda d86: d86.T_vapor.to("K").max(),
    "Dist. T50 - T10": lambda d86: d86.temperature_at(0.50) - d86.temperature_at(0.10),
    "Dist. T90 - T10": lambda d86: d86.temperature_at(0.90) - d86.temperature_at(0.10),
}

# Lower-case option key: canonical key accepted by `evaluate_specification`
_OPTION_KEYS = {prop.casefold(): prop for prop in MIXTURE_PROPERTIES} | {
    "distillation": "Distillation"
}
_KNOWN_PROPERTIES = MIXTURE_PROPERTIES.keys() | DISTILLATION_PROPERTIES.keys()


@dataclass(frozen=True)
class Requirement:
    """One requirement of a fuel specification, with one entry per temperature or row.

    Attributes:
        name: Name of the requirement, such as "Smoke Point (1)".
        property_name: Property evaluated for the requirement, such as "Smoke Point".
        units: Units of the limits and of the estimated value.
        min_value: Lower limits, one per entry.
        max_value: Upper limits, one per entry.
        value: Reference values, one per entry.
        at_temperature: Temperatures of the entries.
    """

    name: str
    property_name: str
    units: str
    min_value: types.Quantity1D | None = None
    max_value: types.Quantity1D | None = None
    value: types.Quantity1D | None = None
    at_temperature: types.Quantity1D | None = None


@dataclass(frozen=True)
class Specification:
    """Requirements of a fuel specification.

    Attributes:
        name: Name of the specification.
        requirements: Requirements by name, in the order of the specification.
        either_or: Alternative options of each group. Each option is a tuple of
            requirement names; the first name is the requirement itself and the
            remaining names are qualifiers. An option with qualifiers applies when
            all of its qualifiers fail their limits; otherwise the option without
            qualifiers applies.
    """

    name: str
    requirements: dict[str, Requirement]
    either_or: dict[str, tuple[tuple[str, ...], ...]]


@dataclass(frozen=True)
class _Row:
    """Evaluated entry of a requirement for one fuel."""

    predicted: float
    minimum: float | None
    maximum: float | None
    value: float | None
    temperature: float | None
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

    A specification file that is missing columns or has unknown properties raises
    a `ValueError`.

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
    `options` overrides it. Requirements that do not apply to a fuel, because
    an alternative option applies instead, are left blank for that fuel.

    Args:
        fuels: Fuel or fuels to evaluate. Fuel names must be unique.
        specification: Name of a built-in specification, path to a specification
            CSV file, or a `Specification`.
        options: Correlation options by property name, for example
            `{"Viscosity": {"method": "Gani"}, "Distillation": {"max_time_step": 0.5}}`.
            Keys are case-insensitive. Use "Distillation" for the D86 distillation
            simulation options. Options are the keyword arguments of the
            corresponding `Mixture` method or `greenfield.distill`.

    Returns:
        Table with one row per requirement entry. The "Property", "Units",
        "Temperature (C)", "Min", "Max", and "Value" columns hold the limits, and
        each fuel has a column with its estimate and a "<fuel> Status" column with
        "PASS" or "FAIL".

    Raises:
        ValueError: If no fuels are given, fuel names repeat, or `options` contains
            an unknown key or option.
    """
    fuel_list = [fuels] if not isinstance(fuels, Sequence) else list(fuels)
    if not fuel_list:
        raise ValueError("At least one fuel is required.")
    names = [fuel.name for fuel in fuel_list]
    if len(set(names)) != len(names):
        raise ValueError(f"Fuel names must be unique, got {names}.")

    spec = load_specification(specification)
    normalized = _normalize_options(options)

    evaluated: dict[str, tuple[dict[str, list[_Row]], set[str]]] = {}
    for fuel in fuel_list:
        predictors = _predictors(fuel, normalized)
        results = {
            requirement.name: _evaluate(
                requirement, predictors[requirement.property_name]
            )
            for requirement in spec.requirements.values()
        }
        evaluated[fuel.name] = (results, _inapplicable(results, spec.either_or))

    return _table(spec, evaluated)


def _read_specification(path: Path) -> Specification:
    """Read a specification from a CSV file.

    Args:
        path: Path to the specification CSV file.

    Returns:
        The specification read from the file.

    Raises:
        ValueError: If the file is missing columns or has unknown properties.
    """
    df = pd.read_csv(path, dtype={"Option": str})
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Specification {path} is missing columns: {missing}.")

    df["Requirement"] = [
        prop if pd.isna(option) else f"{prop} ({option})"
        for prop, option in zip(df["Property"], df["Option"], strict=True)
    ]
    requirements: dict[str, Requirement] = {}
    for name, rows in df.groupby("Requirement", sort=False):
        property_name = str(rows["Property"].iloc[0])
        if property_name not in _KNOWN_PROPERTIES:
            raise ValueError(f"Unknown property {property_name!r} in {path}.")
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
        _entry_count(requirement)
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


def _entry(quantity: types.Quantity1D | None, index: int) -> types.Quantity0D | None:
    """Select one entry of a limit.

    Args:
        quantity: Limit with one or more entries.
        index: Entry to select; scalar limits return their only value.

    Returns:
        The selected entry, or None if the limit is not given.
    """
    if quantity is None:
        return None
    values = np.atleast_1d(quantity.magnitude)
    return Units.Quantity(
        float(values[index if values.size > 1 else 0]), quantity.units
    )


def _magnitude(quantity: types.Quantity0D | None, units: str) -> float | None:
    """Convert a quantity to a float in the given units.

    Args:
        quantity: Quantity to convert, or None.
        units: Units to convert to.

    Returns:
        The magnitude in the given units, or None.
    """
    return None if quantity is None else float(quantity.to(units).magnitude)


def _evaluate(requirement: Requirement, predict: Predictor) -> list[_Row]:
    """Estimate each entry of a requirement and check the limits.

    Args:
        requirement: Requirement to evaluate.
        predict: Predictor of the requirement's property at a temperature.

    Returns:
        One evaluated row per entry of the requirement.
    """
    rows = []
    for index in range(_entry_count(requirement)):
        minimum = _magnitude(_entry(requirement.min_value, index), requirement.units)
        maximum = _magnitude(_entry(requirement.max_value, index), requirement.units)
        value = _magnitude(_entry(requirement.value, index), requirement.units)
        temp = _entry(requirement.at_temperature, index)
        predicted = float(
            np.squeeze(
                predict(None if temp is None else temp.to("K"))
                .to(requirement.units)
                .magnitude
            )
        )
        status = None
        if minimum is not None or maximum is not None:
            passed = (minimum is None or predicted >= minimum) and (
                maximum is None or predicted <= maximum
            )
            status = "PASS" if passed else "FAIL"
        temperature = None if temp is None else float(temp.to("celsius").magnitude)
        rows.append(_Row(predicted, minimum, maximum, value, temperature, status))
    return rows


def _inapplicable(
    results: Mapping[str, list[_Row]],
    either_or: Mapping[str, tuple[tuple[str, ...], ...]],
) -> set[str]:
    """Find the requirements that do not apply to a fuel.

    Args:
        results: Evaluated rows of each requirement for the fuel.
        either_or: Alternative options of each group.

    Returns:
        Names of the requirements replaced by another option of their group.
    """
    inapplicable: set[str] = set()
    for options in either_or.values():
        triggered = [
            i
            for i, option in enumerate(options)
            if option[1:]
            and all(
                row.status == "FAIL" for name in option[1:] for row in results[name]
            )
        ]
        fallback = [i for i, option in enumerate(options) if len(option) == 1]
        chosen = next(iter(triggered + fallback), None)
        if chosen is not None:
            inapplicable.update(
                name for i, names in enumerate(options) if i != chosen for name in names
            )
    return inapplicable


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
    return names - {"self", "fuel", "Yi", "yi", "temp", "apparatus"}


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
    evaluated: Mapping[str, tuple[dict[str, list[_Row]], set[str]]],
) -> pd.DataFrame:
    """Assemble the evaluated requirements into a table.

    Args:
        spec: Specification that was evaluated.
        evaluated: Evaluated rows and inapplicable requirements by fuel name.

    Returns:
        Table of the requirements, one row per entry.
    """
    columns: dict[str, list[Any]] = {
        "Property": [],
        "Units": [],
        "Temperature (C)": [],
        "Min": [],
        "Max": [],
        "Value": [],
    }
    for fuel_name in evaluated:
        columns[fuel_name] = []
        columns[f"{fuel_name} Status"] = []

    first_results = next(iter(evaluated.values()))[0]
    for requirement in spec.requirements.values():
        if all(
            requirement.name in inapplicable for _, inapplicable in evaluated.values()
        ):
            continue
        units = f"{Units.Unit(requirement.units):~P}"
        for index in range(_entry_count(requirement)):
            reference = first_results[requirement.name][index]
            columns["Property"].append(requirement.name)
            columns["Units"].append(units)
            columns["Temperature (C)"].append(_nan(reference.temperature))
            columns["Min"].append(_nan(reference.minimum))
            columns["Max"].append(_nan(reference.maximum))
            columns["Value"].append(_nan(reference.value))
            for fuel_name, (results, inapplicable) in evaluated.items():
                if requirement.name in inapplicable:
                    columns[fuel_name].append(np.nan)
                    columns[f"{fuel_name} Status"].append(None)
                else:
                    row = results[requirement.name][index]
                    columns[fuel_name].append(row.predicted)
                    columns[f"{fuel_name} Status"].append(row.status)
    return pd.DataFrame(columns)


def _nan(value: float | None) -> float:
    """Replace a missing value with NaN.

    Args:
        value: Value that may be missing.

    Returns:
        The value, or NaN if it is missing.
    """
    return np.nan if value is None else value
