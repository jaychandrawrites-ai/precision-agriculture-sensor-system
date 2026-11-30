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

## Experimental spatial forecasting

1. Open AI Trace and import AquaMap CSV recordings.
2. Specify their recording timezone.
3. Select the bundled QSEN v3 checkpoint.
4. Choose the shared forecast duration and map settings.
5. Select **Generate AI Spatial Forecast**.
6. Explore the variable selector and hour slider.

The experimental CSV configuration uses Arizona-specific settings. Independently measured calibration and compatible field settings are required for regular field forecasting. Live acquisition and experimental CSV forecasting are distinct workflows.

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
