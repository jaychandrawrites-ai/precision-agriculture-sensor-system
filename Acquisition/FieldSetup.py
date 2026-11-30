
"""Offline reference profiles and visit-specific configuration."""

from dataclasses import asdict
from assumptions import SoilAssumptions


# FAO-56 Tables 12 and 22:
# Initial Kc, mid-season Kc, late-season Kc,
# root depth (m), depletion fraction.

CROPS = {
    "cotton": (0.35, 1.15, 0.50, 1.0, 0.65),
    "corn": (0.30, 1.20, 0.35, 1.0, 0.55),
    "wheat": (0.30, 1.15, 0.25, 1.0, 0.55),
    "alfalfa": (0.40, 1.20, 1.15, 1.0, 0.55),
    "lettuce": (0.70, 1.00, 0.95, 0.3, 0.30),
    "soybean": (0.40, 1.15, 0.50, 0.6, 0.50),
}


# Illustrative soil properties.
# Replace with measured values when available.

SOILS = {
    "sand": (0.12, 0.04),
    "sandy loam": (0.23, 0.10),
    "loam": (0.30, 0.15),
    "clay loam": (0.34, 0.18),
    "clay": (0.40, 0.25),
}


def automatic_setup(profile, location, segment, readings):

    from Acquisition.TraceAnalysis import _coordinates

    crop = profile.get("crop", "cotton")
    stage = profile.get("stage", "unknown")
    soil = profile.get("soil", "unknown")

    # Validate selected field settings.

    if crop not in CROPS or stage not in (
        "initial",
        "development",
        "mid",
        "late",
        "unknown",
    ):
        raise ValueError(
            "Choose a supported crop and growth stage"
        )

    if soil not in (*SOILS, "unknown"):
        raise ValueError(
            "Choose a supported soil type"
        )

    # Obtain site coordinates.

    metadata = segment.get("calibration", {})

    fixes = [
        fix[:2]
        for row in readings
        if not {
            "duplicate_packet",
            "previous_boot_packet"
        }.intersection(row["flags"])
        and (
            fix := _coordinates(
                row["measurements"],
                location,
                row["flags"]
            )
        )
    ]

    point = (
        metadata
        .get("csv_quality", {})
        .get("gps", {})
        .get("location")
    )

    if point is None and fixes:

        from Acquisition.StationaryGPS import (
            stationary_location
        )

        if len(set(fixes)) == 1:
            point = fixes[0]
        else:
            point = stationary_location(
                fixes,
                minimum_samples=2
            )["location"]

    if point is None:
        raise ValueError(
            "No stable site coordinates. "
            "Record a GPS fix or enter "
            "the location coordinates."
        )

    latitude, longitude = map(float, point)

    if abs(latitude) >= 90 or abs(longitude) > 180:
        raise ValueError("Invalid site coordinates")

    imported_csv = bool(readings) and all(
        "receipt_is_import_time" in row["flags"]
        for row in readings
    )

    if imported_csv and profile.get("experimental_aquamap", False):
        from Acquisition.AquaMapForecast import aquamap_configuration

        return aquamap_configuration(
            latitude,
            longitude,
        )

    if abs(latitude) >= 90 or abs(longitude) > 180:
        raise ValueError(
            "Invalid site coordinates"
        )

    # Retrieve sensor calibration.

    # Regular mode requires independent sensor calibration.
    if not (metadata.get("leaf_calibration")
            or profile.get("leaf_calibration")):
        raise ValueError(
            "Save independently measured leaf endpoints and "
            "a verified soil moisture conversion."
        )

    if not (metadata.get("soil_calibration")
            or profile.get("soil_calibration")):
        raise ValueError(
            "Save independently measured leaf endpoints and "
            "a verified soil moisture conversion."
        )

    leaf = (
        metadata.get("leaf_calibration")
        or profile.get("leaf_calibration")
    )

    moisture = (
        metadata.get("soil_calibration")
        or profile.get("soil_calibration")
    )

    # Experimental fallback sensor assumptions.
    if not leaf:
        leaf = {
            "dry_mv": 432.0,
            "wet_mv": 800.0,
            "source": "Unverified experimental default"
        }

    if not moisture:
        moisture = {
            "source": "Unverified experimental default",
            "points": [[0.0, 0.0], [100.0, 0.5]]
        }

    # Initialize physical assumptions.

    soil_parameters = asdict(SoilAssumptions())

    # Apply selected soil profile.

    if soil in SOILS:

        field_capacity, wilting_point = SOILS[soil]

        soil_parameters["field_capacity"] = (
            field_capacity
        )

        soil_parameters["wilting_point"] = (
            wilting_point
        )

    # Apply crop-specific assumptions.
    # Preserve the original cotton configuration
    # for compatibility with the bundled QSEN model.

    if stage != "unknown" or crop != "cotton":

        initial, mid, late, depth, depletion = (
            CROPS[crop]
        )

        kc = {
            "initial": initial,
            "development": (initial + mid) / 2,
            "mid": mid,
            "late": late,
            "unknown": mid,
        }[stage]

        soil_parameters.update(
            root_depth_m=depth,
            depletion_fraction=depletion,
            crop_coefficient=kc,
        )

    # Apply independently measured soil overrides.

    override = profile.get("measured_soil", {})

    for key in ("field_capacity", "wilting_point"):

        if key in override:
            soil_parameters[key] = override[key]

    # Use observation time for imported CSV data.

    imported = bool(readings) and all(
        "receipt_is_import_time" in row["flags"]
        for row in readings
    )

    # Generate the complete field configuration.

    return {
        "cold_start": imported,
        "assumptions": {
            "site": {
                "latitude_deg": latitude,
                "timezone": metadata.get(
                    "timezone", "UTC"
                ),
            },
            "soil": soil_parameters,
        },

        "reference_et": {
            "solar_offset_minutes": 4 * longitude,
        },

        "leaf_calibration": leaf,

        "soil_calibration": moisture,

        "hourly": {
            "clock": (
                "observed_at"
                if imported
                else "received_at"
            ),
        },

        "field_profile": {
            "crop": crop,
            "stage": stage,
            "soil": soil,

            "soil_source": (
                "user measurement override"
                if override
                else "illustrative reference"
            ),

            "crop_source": (
                "legacy cotton assumptions"
                if crop == "cotton"
                and stage == "unknown"
                else "FAO-56 reference"
            ),

            "solar_time": (
                "longitude Ã— 4 minutes; "
                "not civil time"
            ),
        },
    }





