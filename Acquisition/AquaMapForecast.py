"""Offline experimental AquaMap forecasting configuration."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT = (
    ROOT
    / "Examples"
    / "spectral"
    / "qsen-v3-development"
    / "model.json"
)


def aquamap_configuration(latitude, longitude):

    with CHECKPOINT.open(
        "r", encoding="utf-8"
    ) as file:
        model = json.load(file)

    provenance = model["provenance"]
    physics = provenance["assumptions"]

    return {
        "assumptions": {
            "soil": dict(physics["soil"]),
            "crop": dict(physics["crop"]),
            "site": {
                "latitude_deg": float(latitude),
                "timezone": "America/Phoenix",
            },
        },

        "reference_et": {
            "solar_offset_minutes": 4 * longitude,
            "history_hours":
                provenance["reference_et"]["history_hours"],
        },

        "leaf_calibration": {
            "dry_mv": 432.0,
            "wet_mv": 800.0,
            "source": "Unverified experimental assumption",
        },

        "soil_calibration": {
            "source": "Unverified experimental assumption",
            "points": [
                [0.0, 0.0],
                [100.0, 0.5],
            ],
        },

        "hourly": {
            "clock": "observed_at",
            "duplicate_policy": "median_timestamp",
        },

        "cold_start": True,

        "field_profile": {
            "crop": "cotton",
            "stage": "unknown",
            "soil": "unknown",
            "mode": "experimental_aquamap_cold_start",
            "soil_source": "QSEN v3 checkpoint",
            "crop_source": "QSEN v3 checkpoint",
            "validation_status": "Experimental",
            "runtime_azmet": False,
        },
    }
