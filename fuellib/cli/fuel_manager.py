"""Utilities for managing and querying the fuel library.

This module provides tools for listing and discovering available fuels
in the FuelLib database, including source information and metadata.
"""

import argparse
import os
import sys
import warnings

import fuellib as fl

from . import _arguments

try:
    import yaml

    HAS_YAML = True
except ImportError:
    HAS_YAML = False


def load_fuel_metadata(fuel_data_dir=None):
    """Load fuel metadata from YAML file if available.

    :param fuel_data_dir: Optional directory containing fuel data (parent of gc_data/
                         and fuel_metadata.yaml).
                         If None, loads from embedded FuelLib data.
    :type fuel_data_dir: str, optional
    :return: Dictionary of fuel metadata or empty dict if not available
    :rtype: dict
    """
    if not HAS_YAML:
        return {}

    # Determine which metadata file to load
    if fuel_data_dir is None:
        # Load from embedded data
        metadata_file = os.path.join(fl.get_fueldata_dir(), "fuel_metadata.yaml")
    else:
        # Load from custom directory
        metadata_file = os.path.join(fuel_data_dir, "fuel_metadata.yaml")

    try:
        if os.path.exists(metadata_file):
            with open(metadata_file, "r") as f:
                data = yaml.safe_load(f)
                return data.get("fuels", {}) if data else {}
    except yaml.YAMLError as e:
        warnings.warn(
            f"Failed to parse fuel metadata from {metadata_file}: {e}", stacklevel=2
        )
    except OSError as e:
        warnings.warn(
            f"Failed to read fuel metadata from {metadata_file}: {e}", stacklevel=2
        )

    return {}


def run(args: argparse.Namespace) -> None:
    """List all available fuels in the library.

    Args:
        args: Parsed command-line arguments (``fuel_data_dir`` and ``verbose``).
    """
    if args.fuel_data_dir is None:
        fuel_data_dir = fl.get_fueldata_gc_dir()
        metadata_dir = None  # Use embedded metadata
    else:
        fuel_data_dir = os.path.join(args.fuel_data_dir, "gc_data")
        metadata_dir = args.fuel_data_dir  # Load metadata from same custom directory

    try:
        # List all fuel files in the gc_data directory
        if not os.path.exists(fuel_data_dir):
            print(f"Error: Fuel data directory not found: {fuel_data_dir}")
            sys.exit(1)

        # Extract fuel names from the *.csv files
        fuel_files = [f for f in os.listdir(fuel_data_dir) if f.endswith(".csv")]
        fuel_names = sorted([f[: -len(".csv")] for f in fuel_files])

        if not fuel_names:
            print("No fuels found in the specified directory.")
            sys.exit(0)

        # Load metadata from the appropriate location
        metadata = load_fuel_metadata(metadata_dir)

        print("\n" + "=" * 80)
        if args.fuel_data_dir:
            print(f"Available Fuels in {args.fuel_data_dir}")
        else:
            print("Available Fuels in FuelLib")
        print("=" * 80)

        if args.verbose and metadata:
            # Verbose output with metadata
            for i, fuel_name in enumerate(fuel_names, 1):
                meta = metadata.get(fuel_name, {})
                category = meta.get("category", "Unknown")
                source = meta.get("source")
                description = meta.get("description", "")

                print(f"{i:2d}. {fuel_name}")
                print(f"    Category:      {category}")
                if source:
                    print(f"    Source:        {source}")
                if description:
                    print(f"    Note:          {description}")
                print()
        else:
            # Simple list output
            for i, fuel_name in enumerate(fuel_names, 1):
                if metadata and fuel_name in metadata:
                    source = metadata[fuel_name].get("source", "")
                    if source:
                        print(f"{i:2d}. {fuel_name:<20} [{source}]")
                    else:
                        print(f"{i:2d}. {fuel_name}")
                else:
                    print(f"{i:2d}. {fuel_name}")

        print("=" * 80)
        print(f"Total: {len(fuel_names)} fuel(s)")
        if not args.verbose and metadata:
            print(
                "Use -v/--verbose for detailed information including source and category"
            )
        print("=" * 80 + "\n")

    except Exception as e:  # noqa: BLE001
        print(f"Error listing fuels: {e}")
        sys.exit(1)


def add_parser(commands: "argparse._SubParsersAction") -> None:
    """Add the ``list`` command and its subcommands.

    Args:
        commands: Subparsers action of the ``fl`` command.
    """
    description = "List the fuels or other resources available in FuelLib."
    list_parser = commands.add_parser("list", help=description, description=description)
    resources = list_parser.add_subparsers(
        dest="resource", metavar="RESOURCE", required=True
    )

    description = "List all available fuels in the FuelLib library."
    parser = resources.add_parser(
        "fuels",
        help=description,
        description=description,
        parents=[
            _arguments.fuel_data_dir(
                "Directory containing fuel data (with gc_data/ and, optionally, "
                "fuel_metadata.yaml). If not specified, uses embedded FuelLib data."
            )
        ],
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show detailed information including source and category for each fuel.",
    )
    parser.set_defaults(func=run)
