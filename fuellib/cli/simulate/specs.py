"""The ``fl simulate specs`` command: estimate fuel specification properties."""

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd

from fuellib.simulate.specifications import (
    DISTILLATION_PROPERTIES,
    Specification,
    evaluate_specification,
    load_specification,
)

from .. import _arguments
from . import _fuels


def add_parser(simulations: "argparse._SubParsersAction") -> None:
    """Add the ``simulate specs`` command.

    Args:
        simulations: Subparsers action of the ``simulate`` command.
    """
    description = "Estimate the fuel specification properties of fuels."
    parser = simulations.add_parser(
        "specs",
        help=description,
        description=description,
        parents=_fuels.parents(),
    )
    parser.add_argument(
        "-s",
        "--specification",
        default="astm_d7566",
        metavar="NAME|PATH",
        help="Built-in specification name or path to a specification CSV file "
        "(default: astm_d7566).",
    )
    parser.add_argument(
        "-d",
        "--distillation",
        type=_arguments.boolean,
        default=True,
        metavar="{true,false}",
        help="Simulate the D86 distillation for the distillation requirements "
        "(default: true).",
    )
    parser.add_argument(
        "-l",
        "--limits",
        type=_arguments.boolean,
        default=True,
        metavar="{true,false}",
        help="Show the specification limits in the tables (default: true).",
    )
    parser.add_argument(
        "-p",
        "--pass-fail",
        type=_arguments.boolean,
        default=True,
        metavar="{true,false}",
        help="Show whether each estimate passes its limits (default: true).",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        type=Path,
        metavar="FILE",
        help="CSV file to export the estimates of all fuels to (default: none).",
    )
    parser.set_defaults(func=_run)


def _run(args: argparse.Namespace) -> None:
    """Estimate the specification properties of fuels, print them, and export them."""
    fuels = _fuels.load(args)
    specification = load_specification(args.specification)
    if args.distillation:
        print(
            "Hold tight: the simulated distillation takes about 30-60 seconds per "
            "fuel, depending on your computer."
        )
    else:
        specification = _without_distillation(specification)
    df = evaluate_specification(fuels, specification)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.output, index=False)
        print(f"Estimates saved to {args.output}")

    qualifiers = _qualifier_names(specification)
    for fuel in fuels:
        table = _fuel_table(df, fuel.name, qualifiers, args.limits, args.pass_fail)
        print(f"\n{specification.name} properties for fuel: {fuel.name}\n")
        print(
            table.to_string(
                index=False, na_rep="-", float_format=lambda value: f"{value:.2f}"
            )
        )


def _without_distillation(specification: Specification) -> Specification:
    """Remove the requirements that need the simulated distillation.

    Args:
        specification: Specification to filter.

    Returns:
        The specification without its distillation requirements. Options that
        refer to a distillation requirement are removed with all of their
        requirements, and the complete options stay grouped.
    """
    requirements = {
        name: requirement
        for name, requirement in specification.requirements.items()
        if requirement.property_name not in DISTILLATION_PROPERTIES
    }
    either_or = {}
    incomplete = set()
    for group, options in specification.either_or.items():
        complete = []
        for option in options:
            if all(name in requirements for name in option):
                complete.append(option)
            else:
                incomplete.update(option)
        if complete:
            either_or[group] = tuple(complete)
    kept = {name for options in either_or.values() for o in options for name in o}
    requirements = {
        name: requirement
        for name, requirement in requirements.items()
        if name not in incomplete or name in kept
    }
    return replace(specification, requirements=requirements, either_or=either_or)


def _qualifier_names(specification: Specification) -> set[str]:
    """List the requirements that qualify an alternative option.

    Args:
        specification: Specification with its alternative options.

    Returns:
        Names of the qualifying requirements, which are indented in the tables.
    """
    return {
        name
        for options in specification.either_or.values()
        for option in options
        for name in option[1:]
    }


def _fuel_table(
    df: pd.DataFrame,
    fuel_name: str,
    qualifiers: set[str],
    limits: bool,
    pass_fail: bool,
) -> pd.DataFrame:
    """Select the estimates of one fuel that apply and arrange them for printing.

    Args:
        df: Table returned by `evaluate_specification`.
        fuel_name: Name of the fuel to select.
        qualifiers: Names of the qualifying requirements, which are indented.
        limits: Whether to include the minimum and maximum limits.
        pass_fail: Whether to include the pass or fail status.

    Returns:
        Table of the applicable requirements of the fuel.
    """
    rows = df[df[fuel_name].notna() | df[f"{fuel_name} Status"].notna()]
    table = pd.DataFrame({
        "Property": [
            f"  {name}" if name in qualifiers else name for name in rows["Property"]
        ],
        "Estimate": rows[fuel_name].to_numpy(),
    })
    if limits:
        table["Min"] = rows["Min"].to_numpy()
        table["Max"] = rows["Max"].to_numpy()
    table["Value"] = rows["Value"].to_numpy()
    table["Temperature (C)"] = rows["Temperature (C)"].to_numpy()
    table["Units"] = rows["Units"].to_numpy()
    if pass_fail:
        table["Status"] = rows[f"{fuel_name} Status"].to_numpy()
    return table
