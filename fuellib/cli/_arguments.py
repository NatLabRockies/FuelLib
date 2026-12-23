"""Arguments shared by the ``fl`` commands, as parent parsers.

Pass the parsers to ``add_parser(..., parents=[...])`` of a subcommand. Each call
returns a new parser, so subcommands do not share argument actions.
"""

import argparse
from pathlib import Path


def boolean(value: str) -> bool:
    """Convert a ``true`` or ``false`` command-line value to a bool.

    Args:
        value: Value given on the command line, case-insensitive. ``true``, ``1``,
            ``yes``, ``false``, ``0``, and ``no`` are accepted.

    Returns:
        The boolean value.

    Raises:
        argparse.ArgumentTypeError: If the value is not a boolean.
    """
    normalized = value.casefold()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise argparse.ArgumentTypeError(f"expected true or false, got {value!r}")


def fuel_name() -> argparse.ArgumentParser:
    """Create the parent parser of the ``-f/--fuel-name`` argument for one fuel."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "-f",
        "--fuel-name",
        required=True,
        metavar="NAME",
        help="Name of the fuel (required).",
    )
    return parser


def fuel_names() -> argparse.ArgumentParser:
    """Create the parent parser of the ``-f/--fuel-names`` argument for many fuels."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "-f",
        "--fuel-names",
        required=True,
        nargs="+",
        metavar="NAME",
        help="Name(s) of the fuel(s) (required, space-separated for multiple).",
    )
    return parser


def fuel_data_dir(
    help_text: str = "Directory where fuel data files are located "
    "(default: fuellib/data).",
) -> argparse.ArgumentParser:
    """Create the parent parser of the ``-dir/--fuel-data-dir`` argument.

    Args:
        help_text: Help text of the argument.
    """
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "-dir",
        "--fuel-data-dir",
        default=None,
        type=Path,
        metavar="PATH",
        help=help_text,
    )
    return parser


def use_ref_props() -> argparse.ArgumentParser:
    """Create the parent parser of the ``-r/--use-ref-props`` argument."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "-r",
        "--use-ref-props",
        type=boolean,
        default=True,
        metavar="{true,false}",
        help="Use reference compound properties (default: true).",
    )
    return parser
