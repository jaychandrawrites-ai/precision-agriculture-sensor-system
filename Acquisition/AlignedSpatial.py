"""Common-valid-time spatial maps for independent AquaMap forecasts."""

import math
from datetime import timedelta

from Acquisition.Hourly import _aware
from Acquisition.TraceAnalysis import _raster, _coordinates
from config import FEATURES


def aligned_forecast_map(
    store,
    survey_id,
    report,
    feature,
    valid_at,
    grid_size=50,
    domain=None,
    diffusion=None,
):
    if type(grid_size) is not int or not 2 <= grid_size <= 100:
        raise ValueError("Map resolution must be an integer from 2 to 100")

    if feature not in FEATURES:
        raise ValueError("Unsupported forecast variable")

    if report.get("survey_id") != survey_id:
        raise ValueError("Forecast belongs to another survey")

    valid = _aware(valid_at)

    locations = {
        location["id"]: location
        for location in store.status(survey_id)["locations"]
    }

    sites = []
    samples = []
    excluded = []

    for details in report["locations"]:
        location = locations[details["id"]]
        candidates = []

        for segment in details["segments"]:
            if not segment.get("forecast"):
                continue

            origin = _aware(
                segment["forecast_origin_utc"]
            )

            if origin >= valid:
                continue

            for prediction in segment["forecast"]:
                if _aware(prediction["timestamp"]) == valid:
                    candidates.append(
                        (origin, segment, prediction)
                    )

        if not candidates:
            excluded.append({
                "location": location["label"],
                "reason": "No prediction at selected time",
            })
            continue

        origin, segment, prediction = max(
            candidates,
            key=lambda item: item[0],
        )

        coordinate = None
        newest = None

        for row in store.segment_readings(
            survey_id, segment["id"]
        ):
            flags = row["flags"]

            if {
                "duplicate_packet",
                "previous_boot_packet",
            }.intersection(flags):
                continue

            stamp = (
                row.get("observed_at")
                or row.get("received_at")
            )

            if not stamp:
                continue

            observed = _aware(stamp)
            received = _aware(row["received_at"])

            if "receipt_is_import_time" in flags:
                received = observed

            if observed > origin or received > origin:
                continue

            if observed <= origin - timedelta(minutes=60):
                continue

            fix = _coordinates(
                row["measurements"],
                location,
                flags,
            )

            if fix and (newest is None or observed > newest):
                coordinate = fix
                newest = observed

        if coordinate is None:
            coordinate = _coordinates({}, location, ())

        if coordinate is None:
            excluded.append({
                "location": location["label"],
                "reason": "No eligible GPS coordinates",
            })
            continue

        value = prediction.get(feature)

        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
        ):
            excluded.append({
                "location": location["label"],
                "reason": "Invalid predicted value",
            })
            continue

        sites.append(tuple(coordinate[:2]))

        samples.append({
            "location_id": location["id"],
            "location_label": location["label"],
            "segment_id": segment["id"],
            "value": value,
            "coordinate_source": coordinate[2],
            "forecast_origin": origin.isoformat(),
            "valid_at": valid.isoformat(),
            "site_lead_hours": int(
                (valid - origin).total_seconds() / 3600
            ),
        })

    if len(set(sites)) < 2:
        raise ValueError(
            f"Only {len(set(sites))} distinct eligible sites. "
            f"Excluded: {excluded}"
        )

    raster = _raster(
        sites,
        samples,
        grid_size,
        domain,
        diffusion,
    )

    return {
        "survey_id": survey_id,
        "feature": feature,
        "valid_at": valid.isoformat(),
        "provenance": "mixed_origin_point_model_forecasts",
        "interpolation": (
            "diffusion" if diffusion is not None else "IDW"
        ),
        "uncertainty": "not estimated",
        "experimental": True,
        "included_locations": len(samples),
        "excluded_locations": len(excluded),
        "exclusion_details": excluded,
        "samples": samples,
        **raster,
    }
