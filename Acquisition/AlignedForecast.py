"""Time-aligned spatial forecasting for independent field visits."""

from datetime import timedelta

from Acquisition.Hourly import _aware
from Acquisition.TraceAnalysis import survey_forecasts


def aligned_survey_forecasts(
    store, survey_id, configuration, checkpoint, steps=24
):
    if type(steps) is not int or not 1 <= steps <= 72:
        raise ValueError("Choose 1 to 72 whole forecast hours")

    readiness = survey_forecasts(
        store, survey_id, configuration, checkpoint
    )

    origins = [
        _aware(segment["latest_hour_utc"])
        for location in readiness["locations"]
        for segment in location["segments"]
        if segment["ready"]
    ]

    if not origins:
        raise ValueError("No forecast-ready field visits")

    latest = max(origins)
    earliest = min(origins)

    offset = int(
        (latest - earliest).total_seconds() / 3600
    )

    internal_steps = steps + offset

    if internal_steps > 72:
        raise ValueError(
            f"Aligned forecast requires {internal_steps} hours; "
            "the maximum supported horizon is 72 hours. "
            "Choose a shorter shared forecast window."
        )

    report = survey_forecasts(
        store,
        survey_id,
        configuration,
        checkpoint,
        steps=internal_steps,
    )

    report["internal_forecast_steps"] = internal_steps
    report["forecast_steps"] = steps

    report["spatial_alignment"] = {
        "origin": latest.isoformat(),
        "first_valid_time": (
            latest + timedelta(hours=1)
        ).isoformat(),
        "last_valid_time": (
            latest + timedelta(hours=steps)
        ).isoformat(),
        "shared_hours": steps,
        "origin_offset_hours": offset,
        "method": "common_valid_timestamp",
        "experimental": True,
    }

    return report
