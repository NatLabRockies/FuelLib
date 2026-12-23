"""The ``fl simulate distillation`` command: simulate D86 distillation curves."""

import argparse
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from fuellib.fuel import Fuel
from fuellib.utils import plotting

from . import _fuels


def _d86_greenfield(fuels: list[Fuel], air_cstr: bool) -> Figure:
    """Simulate the ASTM D86 distillation curve with the Greenfield et al. model.

    Args:
        fuels: Fuel objects, overlaid on the same axes with the colors, symbols
            and legend labels of ``fl plot props``, with their measured D86 curves
            if available.
        air_cstr: Whether to include the air-filled CSTR in the simulation.

    Returns:
        Figure with the D86 curves.
    """
    return plotting.plot_distillation(fuels, air_cstr=air_cstr)


DISTILLATION_MODELS: dict[str, Callable[[list[Fuel], bool], Figure]] = {
    "greenfield": _d86_greenfield,
}
"""Distillation curve models available from the command line, by name."""


def add_parser(simulations: "argparse._SubParsersAction") -> None:
    """Add the ``simulate distillation`` command.

    Args:
        simulations: Subparsers action of the ``simulate`` command.
    """
    description = "Simulate the ASTM D86 distillation curve of fuels."
    parser = simulations.add_parser(
        "distillation",
        help=description,
        description=description,
        parents=_fuels.parents(),
    )
    parser.add_argument(
        "--model",
        default="greenfield",
        type=str.casefold,
        choices=DISTILLATION_MODELS,
        help="Distillation curve model (default: greenfield).",
    )
    parser.add_argument(
        "--air-cstr",
        dest="air_cstr",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include the air-filled CSTR in the distillation model (default: True).",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        type=Path,
        metavar="FILE",
        help="File to export the plot to (default: show the plot).",
    )
    parser.set_defaults(func=_run)


def _run(args: argparse.Namespace) -> None:
    """Simulate the distillation curves of fuels and export or show the plot."""
    fuels = _fuels.load(args)
    fig = DISTILLATION_MODELS[args.model](fuels, args.air_cstr)

    if args.output is None:
        plt.show()
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output, dpi=300, bbox_inches="tight")
        print(f"Plot saved to {args.output}")
    plt.close(fig)
