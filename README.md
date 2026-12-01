# Jupiter — AI Precision Agriculture Platform

**Offline environmental forecasting, distributed agricultural sensing, and spatial field reconstruction.**

Jupiter is an experimental research platform integrating AquaMap agricultural sensor hardware, physically informed environmental modeling, QSEN v3 forecasting, and spatial diffusion interpolation.

## Architecture

| Component | Function |
|---|---|
| AquaMap | Agricultural sensing and wireless data acquisition |
| Jupiter | Environmental data processing and physical modeling |
| QSEN v3 | Quantum Spectral Evolutionary Network |
| AI Trace | Multi-location recording, forecasting, and visualization |
| Spatial diffusion | Reconstruction of environmental fields from discrete sites |

QSEN is quantum-inspired and runs on classical computing hardware.

```text
AquaMap sensors
    ↓
Wireless receiver / CSV import
    ↓
Data preprocessing and physical feature estimation
    ↓
Experimental short-session initialization
    ↓
QSEN v3 temporal forecasting
    ↓
Common-valid-time alignment
    ↓
Spatial diffusion interpolation
    ↓
Interactive Jupiter dashboard
```

## Capabilities

- Local serial acquisition, location visits, revisits, and survey exports.
- Multi-location AquaMap CSV import with timestamp and quality checks.
- Offline inference using a saved checkpoint, without live AZMET input.
- Experimental checkpoint-compatible physical configuration and short-session initialization for imported AquaMap recordings.
- Integer forecast horizons of 1–72 hours, subject to model readiness and alignment limits.
- Common-valid-time forecasts for independently recorded locations.
- Interactive spatial maps with numerical legends and hourly controls.
- Historical training, model diagnostics, and research comparisons.

## Environmental forecast variables

| Variable | Interpretation |
|---|---|
| Air temperature | Degrees Celsius |
| Relative humidity | Percent |
| Leaf wetness index (LWI) | Dimensionless index |
| Reference evapotranspiration (ET₀) | Millimeters per hourly interval |
| Actual evapotranspiration (ETₐ) | Millimeters per hourly interval |
| Cotton heat stress | Modeled stress index |

## Field demonstration

An experimental workflow was demonstrated using five independently recorded AquaMap field locations.

| Computational result | Value |
|---|---:|
| Locations | 5 |
| Original sensor records | 3,178 |
| Shared forecast duration | 24 hours |
| Internal forecast horizon | 48 hours |
| Internal scalar predictions | 1,440 |
| Time-aligned point predictions | 720 |
| Spatial forecast API cases passed | 144/144 |
| Spatial grid resolution | 50 × 50 |

The internal horizon accommodates differences between recording times. Predictions are selected at common valid timestamps before interpolation. A shared forecast window must fit within the model's supported horizon, including offsets between visit origins.

These results demonstrate computational functionality, not independently validated field forecasting accuracy. The 144-map demonstration preceded the final stabilization patches.

## Installation (Windows PowerShell)

Use Python 3.10 or later. The latest local regression run used Python 3.12.

```powershell
git clone https://github.com/jaychandrawrites-ai/precision-agriculture-sensor-system.git
cd precision-agriculture-sensor-system
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

See the [QSEN local guide](QSEN_LOCAL_GUIDE.md) for additional setup and research workflows.

## Launch Jupiter

```powershell
.\.venv\Scripts\python.exe -m Dashboard.Server --workspace "$env:LOCALAPPDATA\Jupiter" --import-training-run Examples/spectral/qsen-v3-development
```

Open the printed local URL. To enable an AquaMap receiver, add `--allow-port COM13`, replacing COM13 with the assigned port. Consult the hardware guide and receiver firmware for the correct serial settings.

## Reproduction guide: choose your workflow

This guide describes the published software at the November 2026 experimental release. Hardware is currently disassembled for documentation photography; the final as-built wiring, receiver settings and live hardware acceptance are pending reassembly. Do not infer physical wiring from an old sketch or a connector name.

| Goal | Recommended workflow |
|---|---|
| Record from a connected AquaMap | Method A: live acquisition |
| Analyze existing native AquaMap CSV files | Method B: batch upload |
| Import another CSV format or use explicit settings | Method C: manual mapping and configuration |
| Reopen an archived survey | Method D: archive import or replay |
| Map measured readings | Historical map or session composite |
| Forecast a shared future timestamp | QSEN aligned forecast |
| Compare models at one issue time | Advanced forecast/ensemble map |

### Hardware and installation checklist

The development hardware includes an Arduino MKR WAN 1310, SHT45 air temperature/humidity sensor, SEN0604 RS485 soil sensor, RS485 interface, GPS, leaf wetness sensing and a wireless receiver. The final receiver model, actual RS485 adapter, pin assignments, leaf sensor model, power configuration, and transmitter/receiver firmware revision must be checked against the assembled hardware. The older [hardware notes](HARDWARE.md) and [legacy README](README_LEGACY.md) describe earlier configurations, not a confirmed as-built wiring diagram.

Before energizing or reconnecting hardware, have the actual component datasheets and wiring reviewed with a qualified adult or technician. The MKR logic is 3.3 V; do not connect a higher-voltage supply to its GPIO. Do not use provisional calibration values as electrical specifications. The historical PlatformIO source is under `src/`, `lib/`, `include/` and `platformio.ini`; do not flash it assuming it is the deployed AquaMap firmware. Obtain the verified matching transmitter and receiver firmware before reproducing the physical system.

For software-only use, no Arduino or receiver is required. Install Python and dependencies as above, then run:

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pip check
& $py -m pytest Tests -q --tb=short
& $py -m Dashboard.Server --workspace "$env:LOCALAPPDATA\Jupiter" --import-training-run Examples/spectral/qsen-v3-development
```

Open http://127.0.0.1:8765/trace for AI Trace or http://127.0.0.1:8765/diagnostics for AI Diagnostics. Use the printed address if a different port is configured. Stop the server with Ctrl+C. Restart with the same workspace to retain surveys and registered models. Keep the workspace outside the repository.

### Method A — Live receiver recording

1. Identify the receiver COM port in Windows Device Manager. Close other serial applications. Restart the server with the port explicitly enabled (replace COM13 with your actual port):

   ```powershell
   & $py -m Dashboard.Server --workspace "$env:LOCALAPPDATA\Jupiter" --import-training-run Examples/spectral/qsen-v3-development --allow-port COM13
   ```
2. Open AI Trace. Enter a **New survey name** and click **Create Survey**.
3. Select **Serial receiver** and **Receiver protocol**. For the native parser choose **AquaMap base station**; the UI sets baud to 115200. Confirm against the actual receiver firmware or a verified capture before use; the generic serial form initially shows 9600. For another protocol select **Legacy or mapped JSON**, and supply its verified packet mapping when needed.
4. Click **Connect Receiver**. Inspect reception counts, decoded readings, GPS quality and readiness. A connected port alone does not establish valid data.
5. Enter **Location name**, optional manual latitude and longitude together (decimal degrees, independently established), and optional measured calibration metadata. Click **Start Recording** when the receiver is ready.
6. Click **Stop Location** to end that visit while leaving the receiver connected. Use **Record New Location** at a different site, or select an earlier location and click **Revisit Location** to create a new segment at the same site.
7. After recording, click **Finish Survey**. Use **Export Survey** for the complete JSON archive, **Export Survey CSV** for readings, and **Export Raw Packets** for original capture data. Individual **Location CSV** and **Segment CSV** links are also available.
8. If disconnected during a visit, review the interrupted segment, reconnect and start a new visit. Restarting with the same workspace allows saved surveys to be reopened.

For multiple receivers, enable each distinct port by repeating `--allow-port`. Create separate surveys, connect their respective receivers, and use **Start all connected surveys** / **Stop all receivers** as appropriate. Set **Alignment interval (seconds)** and use **Download aligned receiver CSV** for grouped recording output. This aligns receipt/observation records for analysis; it does not guarantee simultaneous sensor sampling.

Live recording and mapping do not require a trained model. Regular field forecasting requires the measured calibration and adjacent history described below. Final live acceptance of this release is pending.

### Method B — Native AquaMap CSV batch upload (no hardware needed)

Prepare one CSV per independent visit/location. The batch importer expects these exact header names (including columns with unavailable values):

```csv
point,timestamp,latitude,longitude,gps_sats,soil_moisture,soil_temp,ec,ph,air_temp,air_humidity,leaf_wetness,radio_rssi,radio_snr
```

| CSV column | Meaning and expected unit |
|---|---|
| point | Original sample identifier |
| timestamp | ISO-format observation time, with offset or declared source timezone |
| latitude, longitude | Decimal degrees; blank if unavailable, never invent coordinates |
| gps_sats | Satellite count; blank if unavailable |
| soil_moisture | Sensor-reported percentage, not automatically verified VWC |
| soil_temp, air_temp | Degrees Celsius |
| ec | Microsiemens per centimeter |
| ph | pH |
| air_humidity | Relative humidity in percent |
| leaf_wetness | Native ADC ratio 0–1, **not** volts, millivolts or LWI |
| radio_rssi, radio_snr | dBm and dB respectively |

The native parser converts the ADC ratio to nominal millivolts using 3320 mV per unit ratio. This is the software's assumed conversion, not a measured voltage calibration. Use the manual mapping method for other units. Leave unavailable fields blank and retain their quality flags; do not fill missing observations with zeros.

1. In AI Trace, find the batch CSV import section and enter a **Survey label**.
2. Select 1–32 **Cleaned AquaMap CSV files** in a single selection. Give optional distinct location labels, comma-separated in file order, or use filenames.
3. Enter the actual **Timezone (IANA)** used to record the files, e.g. `America/Phoenix` for Arizona local standard time. Do not use that zone for data collected elsewhere unless appropriate.
4. Click **Preview CSV batch**. Review row counts, missing fields, timestamp duplicates, gaps, overlaps and GPS cluster quality. Keep the original files unchanged.
5. Click **Import CSV batch**. One combined survey contains independent visits; select it under **Open a saved survey** when needed.
6. For measurement-only mapping follow the historical/composite sections below. For experimental forecasting follow the QSEN section.

The importer preserves observation timestamps separately from import receipt time. Hourly preparation uses observation time for imported sessions; duplicate timestamps are aggregated by median in the experimental path. A non-simultaneous composite is not a synchronized field snapshot.

### Method C — Manual CSV mapping and measured configuration

Use **Import Measurements CSV** when the source is not the native batch schema. Enter an **Imported survey name**, select **Measurements CSV**, select a **Column and unit mapping JSON**, and click **Import Measurements CSV**.

For example, for a CSV with columns `site,time,lat,lon,temp,rh` the following mapping illustrates measured temperature and humidity only:

```json
{
  "location": "site",
  "observed_at": "time",
  "timezone": "America/Phoenix",
  "fields": {
    "latitude_deg": {"column": "lat", "unit": "deg"},
    "longitude_deg": {"column": "lon", "unit": "deg"},
    "air_temperature_c": {"column": "temp", "unit": "C"},
    "relative_humidity_pct": {"column": "rh", "unit": "%"}
  }
}
```

Adapt column names and timezone to the real data. For complete forecasting also map the measured soil moisture and leaf readings with their correct units. `Acquisition/MappedPackets.py` defines accepted canonical fields and units (including leaf `mV`, `V`, and `aquamap_adc_ratio`). Map both coordinates together. A temperature/humidity-only file can support those observational maps but does not provide all forecast inputs.

For regular field configuration:

- Select **Crop**, **Growth stage**, and **Soil type**. The bundled cotton checkpoint expects cotton, Unknown / original cotton settings, and unknown soil unless compatible overrides have been established. Other profiles are not automatically compatible with that model.
- Enter independently measured dry and wet leaf readings in mV and their source.
- Enter soil calibration source and either independently verified VWC (%) or two documented sensor-reading/reference-volumetric-fraction pairs. Reference fractions are 0–1; sensor readings are percent. Do not claim a generic moisture percentage is VWC.
- Optionally enter measured field capacity and wilting point fractions.
- Use **Advanced Settings → Field configuration** to upload an explicit compatible JSON instead of the form values. An uploaded JSON takes precedence over form settings. **Export setup JSON** downloads the current configuration; keep it for reproducibility.
- Use **Check Forecast Readiness** to identify insufficient history, missing calibration, GPS and incompatible model settings.

Regular live forecasting needs three consecutive hourly feature states plus the causal temperature history for ET estimation (typically at least 26 consecutive hourly temperatures). Do not assume a short live visit is sufficient. Current automatic imported-CSV preparation also enables synthetic cold-start history when needed; inspect provenance even when using measured calibration. For an explicitly measured-history-only study use a compatible explicit configuration with cold start disabled and sufficient observations.

### Method D — Archive and replay

Use **Import Survey** with an exported survey JSON archive. To replay raw JSONL/NDJSON packet capture, open/create a survey with no active recording and receiver disconnected; select **Raw packet archive**, supply a replay location or select an earlier location, and click **Replay and Save Segment**. Use the matching parser/mapping. Archives retain provenance and checksums; never overwrite the original capture. Replay is not a new physical experiment.

## Generate spatial maps: exact dashboard controls

### 1. Historical measurement interpolation

Open a survey with at least two distinct eligible sites. Choose the measured variable in **Measurement** (air temperature, humidity, soil moisture, soil temperature, EC, pH or leaf voltage), enter **Window end (local time)** and **Window length in minutes**, then click **Generate Spatial Map**. Use a window covering the intended observations. The browser interprets this local-time control in its own timezone; check the resulting UTC time against recording timestamps.

### 2. All-location session composite

For visits recorded at different times, select **Measurement** and click **Map CSV session composite**. This does not require a forecast model or a shared observation timestamp. It summarizes eligible readings across visits and interpolates their site values. It is labeled non-simultaneous and must not be interpreted as a measured snapshot at one instant.

### 3. QSEN common-valid-time forecast

1. Open the imported or recorded survey and select **Saved dashboard model → QSEN v3**.
2. For measured-history forecasting use the calibrated configuration above. For the experimental short-session native CSV demonstration, the published frontend reads an experimental flag but does not expose a corresponding checkbox. Create a text file named `experimental-aquamap.json` with the following contents and upload it under **Advanced Settings → Field configuration**:

   ```json
   {
     "automatic": {
       "crop": "cotton",
       "stage": "unknown",
       "soil": "unknown",
       "experimental_aquamap": true
     }
   }
   ```

   This explicitly selects the bundled-checkpoint experimental path for imported observations. It uses Arizona-specific settings, provisional leaf endpoints (432 and 800 mV), a provisional soil conversion (0–100% to 0–0.5 volumetric fraction), and assumed preceding history for short recordings. These are research assumptions, not measured calibration. Do not use this configuration for live recordings, arbitrary regions, other checkpoints or operational decisions.
3. Click **Check Forecast Readiness** and read the report. Confirm the count of eligible locations and reasons for excluded visits. Two distinct sites with eligible coordinates are needed for a map; a single site may still have point predictions.
4. Set **Forecast steps** to an integer from 1 to 72, e.g. 24. The shared horizon plus the spread between visit origins must not exceed the model limit. For a 24-hour spread, a 24-hour shared horizon requires 48 internal steps.
5. Set **Map grid resolution**, e.g. 50, and optionally all three map-domain fields (center latitude, center longitude, radius in meters), or leave all three blank for automatic bounds.
6. Click **Forecast Eligible Locations** (the current published button; earlier development screenshots used Generate AI Spatial Forecast). The report aligns independent visits to common valid timestamps.
7. Use **Forecast origin**, **Forecast variable** and the **Forecast hour** slider. The visible map updates at each selected timestamp. Read the numerical color legend, site prediction text and cell estimates. The scale spans the selected sites' internal forecast series, allowing comparison across hours. Regenerate after switching surveys or restarting the server, because the interactive forecast report is cached.

**Interpolation implementation note:** in this release, historical maps and session composites send the diffusion iteration setting. The standard aligned forecast slider requests the cached map without a diffusion parameter, so the backend defaults to IDW for that workflow. Do not describe every slider map as diffusion unless the returned interpolation metadata confirms it. A separate diffusion/ensemble workflow is below.

### 4. Advanced single-origin diffusion and ensemble maps

In the advanced ensemble section select **Primary ensemble model**, **Forecast origin (local time)**, **Forecast map lead (hours)**, and **Forecast measurement**. Leave **Additional models** empty for the single-model diffusion route; choose one to five distinct compatible additional models for an ensemble. Configure **Diffusion iterations** for the single-model diffusion route; use optional predictive/adaptive configuration only with a validated research setup. Click **Generate Forecast Map**. This route requires a common eligible issue time and is not a substitute for the mixed-origin aligned slider. A model spread or scenario width is not automatically a calibrated uncertainty interval.

### Map controls and interpretation

| Control | Interpretation |
|---|---|
| Map grid resolution | Integer 2–100; higher values sample the estimated surface more densely, not more sensors |
| Map center latitude/longitude, radius | Optional complete explicit domain; radius in meters |
| Diffusion iterations | 1–5000 computational iterations on applicable diffusion routes, not forecast hours |
| Forecast hour | Lead relative to shared origin; individual visits may have longer leads |
| Markers | Eligible site coordinates; not independent validation points |
| Numerical legend | Units of the selected variable; compare maps with consistent scales |

If a map is unavailable, inspect the report for missing coordinates, fewer than two distinct sites, missing measurements, a wrong observation window, incompatible checkpoint, insufficient history or an excessive shared horizon. Never interpret a smooth surface as proof of accuracy.

## Researcher workflow and code reference

The bundled development checkpoint and diagnostic files are in `Examples/spectral/qsen-v3-development/`. Check its SHA-256 against [QSEN_LOCAL_GUIDE.md](QSEN_LOCAL_GUIDE.md). The dashboard's **AI Diagnostics** page exposes available training reports; use the original numerical JSON/CSV artifacts and reproducible plotting scripts for research figures. Existing diagnostic plots under `Examples/spectral/` and `Examples/forecast-stability/` document earlier experiments, not all the same model or dataset.

For training on a compatible AZMET archive, verify the source mapping before preparing it:

```powershell
& $py azmet.py inspect local-data/az43.csv
& $py azmet.py prepare local-data/az43.csv Examples/azmet/yuma-valley-az43.json az43-prepared
& $py spectral_study.py --help
```

The archive is not bundled. Follow the exact smoke, moderate and formal training recipes in [QSEN_LOCAL_GUIDE.md](QSEN_LOCAL_GUIDE.md), including chronological train/validation/test boundaries, training-only normalization and fixed seeds. Keep field data out of candidate selection and normalization. The prior AZMET export lacked precipitation and used a dry precipitation/irrigation scenario; derived ETa and other modeled targets are not independently measured ground truth.

| Source area | Responsibility |
|---|---|
| Acquisition/AquaMap.py, MappedPackets.py | Native receiver parsing and verified unit conversions |
| Acquisition/TraceImport.py, AITrace.py, TraceReceiver.py, ReceiverPool.py | CSV import, local survey storage, recording and independent receivers |
| Acquisition/FieldSetup.py, AquaMapForecast.py, ColdStart.py | Field profiles, experimental configuration and assumed history |
| Acquisition/AlignedForecast.py, AlignedSpatial.py | Shared valid-time selection and map generation |
| Acquisition/Hourly.py, FieldFeatures.py, Pipeline.py | Hourly aggregation, feature derivation and forecast preparation |
| Data/ | AZMET parsing, time series, quality flags, datasets and normalization |
| Physics/ | Leaf, soil, crop and evapotranspiration physical models |
| Temporal/ | Recursive, direct, spectral, sequence and uncertainty forecasting |
| Evolution/, QuantumInspired/ | Classical execution of genetic and quantum-inspired search |
| Spatial/ | IDW, diffusion, kriging, variational and uncertainty methods |
| Framework/, Numerical/ | Neural network execution and numerical solvers |
| Dashboard/Server.py, TraceAPI.py, Jobs.py, static/ | Local HTTP API, jobs, browser UI and map controls |
| Tests/, Examples/ | Automated verification, synthetic demonstrations and model artifacts |

See [PHYSICS.md](PHYSICS.md) and [MATHEMATICS.md](MATHEMATICS.md) for equations. Reference ET in this prepared workflow uses a causal Hargreaves proxy; FAO-56 comparisons are separate. Actual ET and cotton heat stress depend on physical assumptions and calibration. QSEN is a classical spectral/neural forecasting implementation with quantum-inspired search, not quantum hardware.

For reproducible evaluation report per-variable, per-horizon RMSE, MAE, bias and baseline comparisons on held-out observations, with units and source provenance. ROC-AUC is only appropriate for a separately defined and independently labeled binary event, not generic regression accuracy. Preserve model hash, seeds, split dates, preparation reports, calibration sources, forecast origins, map settings and numerical outputs. The existing [validation guide](VALIDATION.md), [experiment protocol](EXPERIMENT_PROTOCOL.md) and [build log](BUILD_LOG.md) describe research workflows and earlier results.

### Troubleshooting checklist

| Symptom | Check |
|---|---|
| Server does not start | Repository working directory, Python environment, dependencies, occupied port |
| Receiver not listed | Correct COM port, server allow-list, cable/driver, other serial programs |
| No decoded readings | Matching firmware, receiver protocol and verified baud; examine raw capture |
| CSV preview fails | Exact headers, unique labels, ISO timestamps, actual timezone and valid units |
| No forecast-ready locations | Stable GPS, independent calibration, complete hourly history, compatible model/configuration |
| Experimental CSV flag unavailable | Use the explicit JSON above; do not assume the ordinary form activates it |
| Shared horizon rejected | Reduce forecast steps to account for visit-origin offsets |
| Map has too few sites | Check distinct eligible coordinates, measurement window and per-location predictions |
| Unexpected characters such as Â | Known frontend text-encoding issue; retain numerical values and report the UI defect |
| Forecast cache missing | Generate forecast again for the currently opened survey |


## Software verification

Local Windows release-copy results, November 29, 2026:

- 206 automated tests passed, 0 failed, 4 skipped.
- 51 subtests passed.
- Five consecutive focused HTTP regression runs passed after a connection-handling correction.
- 23 focused acquisition tests passed in the original stabilized workspace.
- Earlier five-location demonstration: 144 spatial forecast API cases passed; interactive maps verified manually.

The automated browser test was skipped. Physical AquaMap verification after the latest software changes and a final end-to-end field forecast retest remain pending.

## Scientific limitations

Jupiter is an experimental research platform. Short-session initialization uses synthetic preceding history, provisional sensor calibration, and checkpoint-compatible physical assumptions. These are not observed historical measurements. Field leaf wetness and soil moisture conversions require independent calibration. Derived evapotranspiration and heat stress are model estimates, not direct measurements.

Spatial interpolation estimates values between sites and does not provide calibrated field prediction uncertainty. The results are not validated irrigation prescriptions or agricultural management recommendations. Computational test success must not be confused with prediction accuracy.

## Privacy and deployment

The dashboard is designed for local loopback operation. Keep exact field coordinates, raw sensor recordings, credentials, and private workspaces outside the public repository. Public deployment requires a separate security review and an architecture for communicating with locally connected receivers.

## Documentation

- [Architecture](ARCHITECTURE.md)
- [Hardware](HARDWARE.md)
- [Data format](DATA_FORMAT.md)
- [Physical models](PHYSICS.md)
- [Mathematics](MATHEMATICS.md)
- [QSEN local guide](QSEN_LOCAL_GUIDE.md)
- [Field guide](FARMER_GUIDE.md)
- [Validation](VALIDATION.md)
- [Limitations](LIMITATIONS.md)
- [Build log](BUILD_LOG.md)
- [Historical README](README_LEGACY.md)
