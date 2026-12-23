"""Command-line simulations of fuel tests."""

import argparse

from . import distillation, specs

_SIMULATIONS = (distillation, specs)
"""Modules that register a ``simulate`` subcommand with ``add_parser(simulations)``."""


def add_parser(commands: "argparse._SubParsersAction") -> None:
    """Add the ``simulate`` command and its subcommands.

    Args:
        commands: Subparsers action of the ``fl`` command.
    """
    description = "Simulate fuel tests and estimate fuel specification properties."
    simulate = commands.add_parser(
        "simulate", help=description, description=description
    )
    simulations = simulate.add_subparsers(
        dest="simulation", metavar="SIMULATION", required=True
    )
    for module in _SIMULATIONS:
        module.add_parser(simulations)
