"""Fuel selection shared by the ``simulate`` subcommands."""

import argparse

from fuellib.fuel import Fuel

from .. import _arguments


def parents() -> list[argparse.ArgumentParser]:
    """Create the parent parsers of the arguments that select the fuels.

    Returns:
        Parsers to pass as the parents of a subcommand parser.
    """
    return [
        _arguments.fuel_names(),
        _arguments.fuel_data_dir(),
        _arguments.use_ref_props(),
    ]


def load(args: argparse.Namespace) -> list[Fuel]:
    """Load the fuels selected on the command line.

    Args:
        args: Parsed arguments with the fuel names and options.

    Returns:
        Fuel objects, in the order given.
    """
    return [
        Fuel(
            name,
            data_dir=args.fuel_data_dir,
            use_ref_props=args.use_ref_props,
        )
        for name in args.fuel_names
    ]
