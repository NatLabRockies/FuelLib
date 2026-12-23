import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd

from fuellib.cli.simulate.specs import _without_distillation
from fuellib.fuel.components import MissingReferenceError
from fuellib.simulate.distillation.greenfield import D86Result
from fuellib.simulate.specifications import (
    Requirement,
    Specification,
    _final_boiling_point,
    _UnavailableEstimateError,
    evaluate_specification,
    load_specification,
)
from fuellib.utils import Units

SMOKE_POINT = ("Smoke Point (1)", "Smoke Point (2)", "Naphthalenes (2)")


def _fuel(name, **predictions):
    """Fake fuel whose mixture methods return the given quantities."""
    mix = Mock()
    for method, value in predictions.items():
        if isinstance(value, Exception):
            getattr(mix, method).side_effect = value
        else:
            getattr(mix, method).return_value = value
    return SimpleNamespace(name=name, y0=None, mix=mix)


def _smoke_point_spec():
    spec = load_specification("astm_d7566")
    requirements = {name: spec.requirements[name] for name in SMOKE_POINT}
    return replace(spec, requirements=requirements)


def _write_csv(test, text):
    tmp = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False)
    with tmp:
        tmp.write(text)
    path = Path(tmp.name)
    test.addCleanup(path.unlink)
    return path


HEADER = "Property,Min,Max,Value,Units,Temp,Temp_Units,Group,Option\n"


class EitherOrTestCase(unittest.TestCase):
    def test_each_fuel_keeps_its_own_option(self):
        fuels = [
            _fuel(
                "opt1",
                smoke_point=Units.Quantity(26.0, "mm"),
                naphthalenes=Units.Quantity(4.0, "percent"),
            ),
            _fuel(
                "opt2",
                smoke_point=Units.Quantity(22.0, "mm"),
                naphthalenes=Units.Quantity(2.0, "percent"),
            ),
            _fuel(
                "neither",
                smoke_point=Units.Quantity(15.0, "mm"),
                naphthalenes=Units.Quantity(4.0, "percent"),
            ),
        ]
        df = evaluate_specification(fuels, _smoke_point_spec()).set_index("Property")
        self.assertEqual(list(df.index), list(SMOKE_POINT))

        expected = {
            "opt1": {"Smoke Point (1)": (26.0, "PASS")},
            "opt2": {
                "Smoke Point (2)": (22.0, "PASS"),
                "Naphthalenes (2)": (2.0, "PASS"),
            },
            "neither": {"Smoke Point (1)": (15.0, "FAIL")},
        }
        for fuel_name, rows in expected.items():
            for name in SMOKE_POINT:
                with self.subTest(fuel=fuel_name, requirement=name):
                    estimate = df.loc[name, fuel_name]
                    status = df.loc[name, f"{fuel_name} Status"]
                    if name in rows:
                        self.assertAlmostEqual(estimate, rows[name][0])
                        self.assertEqual(status, rows[name][1])
                    else:
                        self.assertTrue(np.isnan(estimate))
                        self.assertTrue(pd.isna(status))

        # Option 2 is not estimated when option 1 passes
        fuels[0].mix.naphthalenes.assert_not_called()

    def test_shared_requirement_stays_with_selected_option(self):
        mm = lambda value: Units.Quantity([value], "mm")  # noqa: E731
        spec = Specification(
            "shared",
            {
                "A": Requirement("A", "Smoke Point", "mm", min_value=mm(30.0)),
                "B": Requirement("B", "Smoke Point", "mm", min_value=mm(20.0)),
                "C": Requirement("C", "Smoke Point", "mm", max_value=mm(50.0)),
            },
            {"g": (("A", "C"), ("B", "C"))},
        )
        df = evaluate_specification(
            [_fuel("f", smoke_point=Units.Quantity(25.0, "mm"))], spec
        ).set_index("Property")
        self.assertEqual(list(df.index), ["B", "C"])
        self.assertEqual(df.loc["C", "f Status"], "PASS")


class LimitsTestCase(unittest.TestCase):
    def test_blank_limits_are_not_bounds(self):
        path = _write_csv(
            self,
            HEADER
            + "Viscosity,1.0,,,mm^2/s,-20,celsius,,\n"
            + "Viscosity,,12.0,,mm^2/s,-40,celsius,,\n",
        )
        fuel = _fuel("f", nu=Units.Quantity(5.0, "mm^2/s"))
        df = evaluate_specification([fuel], path)
        self.assertEqual(df["f Status"].tolist(), ["PASS", "PASS"])
        self.assertTrue(np.isnan(df["Max"].iloc[0]))
        self.assertTrue(np.isnan(df["Min"].iloc[1]))
        self.assertEqual(df["Temperature (C)"].tolist(), [-20.0, -40.0])

    def test_unavailable_estimate_is_na(self):
        path = _write_csv(
            self,
            HEADER + "DCN,,,48.8,dimensionless,,,,\nYSI,,100,,dimensionless,,,,\n",
        )
        fuel = _fuel(
            "f",
            dcn=MissingReferenceError("missing"),
            ysi=Units.Quantity(50.0, "dimensionless"),
        )
        df = evaluate_specification([fuel], path)
        self.assertTrue(np.isnan(df["f"].iloc[0]))
        self.assertEqual(df["f Status"].tolist(), ["N/A", "PASS"])

    def test_non_finite_estimate_is_na(self):
        path = _write_csv(self, HEADER + "Freezing Point,,-40,,celsius,,,,\n")
        fuel = _fuel("f", t_freeze=Units.Quantity(-np.inf, "K"))
        df = evaluate_specification([fuel], path)
        self.assertTrue(np.isnan(df["f"].iloc[0]))
        self.assertEqual(df["f Status"].tolist(), ["N/A"])

    def test_final_boiling_point_without_recovery_is_unavailable(self):
        warm_up = Units.Quantity([293.15, 293.15], "K")
        d86 = D86Result(
            time=Units.Quantity([0.0, 1.0], "s"),
            volume_recovered=Units.Quantity([0.0, 0.0], "dimensionless"),
            T_vapor=warm_up,
            T_liquid=warm_up,
            T_condenser=warm_up,
            heat_input=Units.Quantity([100.0, 100.0], "W"),
            liquid_mole_fractions=Units.Quantity(np.ones((2, 1)), "dimensionless"),
        )
        with self.assertRaises(_UnavailableEstimateError):
            _final_boiling_point(d86)


class ValidationTestCase(unittest.TestCase):
    def _assert_rejected(self, text, message):
        with self.assertRaisesRegex(ValueError, message):
            load_specification(_write_csv(self, HEADER + text))

    def test_missing_property(self):
        self._assert_rejected(",1,,,mm,,,,\n", r"lines \[2\] are missing Property")

    def test_inconsistent_units(self):
        self._assert_rejected(
            "Density,775,,,kg/m^3,15,celsius,,\nDensity,775,,,kg/m^3,59,degF,,\n",
            "inconsistent Temp_Units",
        )

    def test_missing_temperature(self):
        self._assert_rejected(
            "Density,775,,,kg/m^3,15,celsius,,\nDensity,775,,,kg/m^3,,celsius,,\n",
            "needs a finite temperature",
        )

    def test_requirement_in_two_groups(self):
        self._assert_rejected(
            "Smoke Point,25,,,mm,,,G1,1\nSmoke Point,18,,,mm,,,G2,1\n",
            "more than one group",
        )

    def test_group_without_option(self):
        for row in ("Smoke Point,25,,,mm,,,G,\n", "Smoke Point,25,,,mm,,,,1\n"):
            with self.subTest(row=row):
                self._assert_rejected(row, "need both Group and Option")

    def test_groups_are_strings(self):
        spec = load_specification(
            _write_csv(
                self,
                HEADER + "Smoke Point,25,,,mm,,,01,1\nSmoke Point,18,,,mm,,,1,2\n",
            )
        )
        self.assertEqual(
            spec.either_or,
            {"01": (("Smoke Point (1)",),), "1": (("Smoke Point (2)",),)},
        )

    def test_malformed_either_or(self):
        spec = _smoke_point_spec()
        for options, message in (
            (((), ("Smoke Point (1)",)), "empty option"),
            ((("Smoke Point (3)",),), "unknown requirements"),
        ):
            with self.subTest(options=options):
                malformed = replace(spec, either_or={"g": options})
                with self.assertRaisesRegex(ValueError, message):
                    evaluate_specification([_fuel("f")], malformed)

    def test_fuel_names_collide_with_columns(self):
        spec = _smoke_point_spec()
        for names in (["Value"], ["Jet", "Jet Status"]):
            with self.subTest(names=names):
                fuels = [_fuel(name) for name in names]
                with self.assertRaisesRegex(ValueError, "collide"):
                    evaluate_specification(fuels, spec)


class WithoutDistillationTestCase(unittest.TestCase):
    def test_incomplete_option_is_removed_with_its_qualifiers(self):
        celsius = Units.Quantity([200.0], "celsius")
        spec = Specification(
            "custom",
            {
                "Smoke Point (1)": Requirement(
                    "Smoke Point (1)", "Smoke Point", "mm", Units.Quantity([25], "mm")
                ),
                "Dist. T10 (2)": Requirement(
                    "Dist. T10 (2)", "Dist. T10", "celsius", max_value=celsius
                ),
                "Naphthalenes (2)": Requirement(
                    "Naphthalenes (2)", "Naphthalenes", "percent"
                ),
            },
            {"g": (("Smoke Point (1)",), ("Dist. T10 (2)", "Naphthalenes (2)"))},
        )
        filtered = _without_distillation(spec)
        self.assertEqual(list(filtered.requirements), ["Smoke Point (1)"])
        self.assertEqual(filtered.either_or, {"g": (("Smoke Point (1)",),)})


if __name__ == "__main__":
    unittest.main()
