ASTM D7566 Specifications
=========================

``fl simulate specs`` estimates the ASTM D7566 properties of one or more fuels with
the default correlations of :class:`~fuellib.fuel.core.Fuel` and checks them against
the specification limits. The bundled ``astm_d7566`` profile covers only the
properties FuelLib can estimate, so PASS/FAIL is reported per property and does
not determine whether a fuel meets the full standard:

.. code-block:: bash

   fl simulate specs -f posf10325

.. code-block:: none

             Property  Estimate    Min    Max  Value  Temperature (C) Units Status
              Density    798.64 775.00 840.00      -            15.00 kg/m³   PASS
          Flash Point     52.66  38.00      -      -                -    °C   PASS
       Freezing Point    -64.56      - -40.00      -                -    °C   PASS
            Viscosity      4.50      -   8.00      -           -20.00 mm²/s   PASS
            Viscosity      7.62      -  12.00      -           -40.00 mm²/s   PASS
                  YSI    129.49      -      - 129.49                -            -
   Heat of Combustion     43.30  42.80      -      -                - MJ/kg   PASS
                  DCN     51.38      -      -  48.80                -            -
      Smoke Point (2)     22.36  18.00      -      -                -    mm   PASS
     Naphthalenes (2)      1.86      -   3.00      -                -     %   PASS
            Dist. T10    163.23      - 205.00      -                -    °C   PASS
            Dist. T50    201.07      -      -      -                -    °C      -
            Dist. T90    242.83      -      -      -                -    °C      -
            Dist. FBP    262.12      - 300.00      -                -    °C   PASS
      Dist. T50 - T10     37.84  15.00      -      -                -   Δ°C   PASS
      Dist. T90 - T10     79.60  40.00      -      -                -   Δ°C   PASS

Smoke Point (1) applies when the smoke point is at least 25 mm. Otherwise,
Smoke Point (2) and its Naphthalenes limit apply when the smoke point is at least
18 mm and the naphthalenes are at most 3.0 vol%. If neither option passes, the
table shows Smoke Point (1) as FAIL. An estimate that is not available for a fuel,
for example without the reference data of its components, is shown as ``-`` with
the status N/A. The distillation rows come from the
simulated D86 test (see :doc:`simulation_distillation`), which takes 30-60 seconds
per fuel.

Common variations:

.. code-block:: bash

   fl simulate specs -f posf10264 posf10325 -o specs.csv   # Several fuels, export CSV
   fl simulate specs -f posf10325 -d false                 # Skip the distillation
   fl simulate specs -f posf10325 -l false -p false        # Estimates only
   fl simulate specs -f my-fuel -s my_spec.csv             # Custom specification

To choose other correlations, use
:func:`~fuellib.simulate.specifications.evaluate_specification` from Python:

.. code-block:: python

   import fuellib as fl
   from fuellib.simulate.specifications import evaluate_specification

   fuels = [fl.Fuel("posf10264"), fl.Fuel("posf10325")]
   df = evaluate_specification(fuels, options={"Distillation": {"air_cstr": False}})
