# Jupiter v3.0.0 field guide

Jupiter runs locally after installation. Start it from PowerShell in the
repository folder and open http://127.0.0.1:8765/trace.

```powershell
.\.venv\Scripts\python.exe -m Dashboard.Server --workspace "$env:LOCALAPPDATA\Jupiter" --import-training-run Examples/spectral/qsen-v3-development
```

1. Use **Preview CSV batch** and **Import CSV batch** to open multiple
   AquaMap files. Choose the timezone used when the observations were
   recorded. For a receiver, allow its COM port at launch with
   `--allow-port COM3` (replace COM3 with its actual port), then connect
   and record a location in AI Trace.
2. Select crop, growth stage, and soil. For the bundled QSEN forecast,
   use **cotton**, **Unknown / original cotton settings**, and **unknown**
   soil. Jupiter uses the recorded GPS or the location you entered.
3. Under **Sensor calibration**, enter the dry and wet leaf voltages
   determined independently for the sensor and their source. Enter
   documented VWC conversion or two independent soil calibration pairs.
   A soil moisture number printed as a percentage does not establish
   that it measures volumetric water content. Obtain calibration from
   your sensor documentation or a qualified technician. Check saved
   calibration before reusing it with another sensor.
4. Choose the saved QSEN model and **Check Forecast Readiness**.
   Record more adjacent hourly temperatures and calibrated measurements
   if requested. A short visit alone generally cannot supply the
   24-hour temperature history plus the three consecutive feature states.
   Advanced Settings accepts the earlier JSON configuration and explicit
   compatible historical context.
5. Choose 1–72 hours and **Forecast Eligible Locations**. Select a
   forecast origin, variable and hour. The map uses predictions from the
   same issuance and valid time. If there are too few distinct locations,
   Jupiter displays individual predictions.
6. Read the units and tick values alongside the map. Hover or tap a
   cell for its estimate. White markers identify sample locations.
   Forecast colors use the selected variable's range across hours for
   that origin. Use **Map CSV session composite** for observational
   mapping even if forecasting is unavailable. A composite summarizes
   visits made at different times.

## Reference crop and soil settings

Water parameters are based on FAO Irrigation and Drainage Paper 56,
Tables 12 and 22. The software uses representative tabulated endpoints
for Kc, the lower end of root depth ranges in metres, and reference
depletion fraction p. Kc is dimensionless and multiplies reference ET.
The development stage uses the midpoint of initial and mid-season Kc
because the stage selection does not encode the day within the stage.
Unknown stage uses mid-season values for other crops and explicitly
preserves the legacy assumptions for bundled cotton forecasting. End
values vary with harvest practice, climate and—for alfalfa—cutting cycle.
The values are reference assumptions for physical estimates.
[FAO-56 crop coefficients and soil-water stress](https://www.fao.org/4/x0490e/x0490e00.htm)

Soil profiles use illustrative field capacity and wilting point fractions.
Use the measured overrides in Advanced Settings when local measurements
are available. Soil texture selection is independent of crop stage.
Longitude gives the fixed mean solar-time offset from UTC at four
minutes per degree east. This is distinct from the civil timezone used
to interpret the recorded observations.

Reference ET remains crop-independent. The selected crop and soil affect
actual ET. The cotton heat model and trained checkpoints use the legacy
feature contract. Other crops can display observational maps and
crop-specific physical water estimates when the required sensor inputs
are present. QSEN issues cotton heat stress forecasts only when
the existing feature-compatibility checks pass. This development model
still awaits formal historical and independently calibrated field validation.
