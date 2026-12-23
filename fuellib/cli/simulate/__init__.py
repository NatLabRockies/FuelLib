"""Command-line simulations of fuel tests."""

import argparse

from . import distillation, specs

_TESTS = (distillation, specs)
"""Modules that register a ``simulate`` subcommand with ``add_parser(tests)``."""


def add_parser(commands: "argparse._SubParsersAction") -> None:
    """Add the ``simulate`` command and its subcommands.

    Args:
        commands: Subparsers action of the ``fl`` command.
    """
    description = "Simulate a fuel test and plot the results."
    simulate = commands.add_parser(
        "simulate", help=description, description=description
    )
    tests = simulate.add_subparsers(dest="test", metavar="TEST", required=True)
    for module in _TESTS:
        module.add_parser(tests)
