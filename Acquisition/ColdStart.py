"""Experimental offline initialization for short AquaMap visits."""

from datetime import timedelta

import numpy as np
import pandas as pd

from assumptions import ColdStartAssumptions
from Data.AZMET import WeatherData


def initialize_short_session(weather, reference):
    settings = ColdStartAssumptions()
    observed = weather.values.copy()

    required = [
        "air_temperature_c",
        "relative_humidity_pct",
        "lwi",
        "soil_vwc",
    ]

    if observed.empty:
        raise ValueError("No observed hourly state")

    if not np.isfinite(
        observed[required].to_numpy()
    ).all():
        raise ValueError(
            "Cold start requires valid local sensor readings"
        )

    minimum_hours = max(
        settings.minimum_history_hours,
        reference.history_hours + 2,
    )

    if len(observed) >= minimum_hours:
        return weather

    expected = pd.date_range(
        start=observed.index[0],
        periods=len(observed),
        freq="h",
    )

    if not observed.index.equals(expected):
        raise ValueError(
            "Cold start does not fill internal recording gaps"
        )

    anchor_time = pd.Timestamp(observed.index[0])
    anchor = observed.iloc[0]

    count = max(
        reference.history_hours + 2,
        settings.minimum_history_hours
    ) - 1

    history_index = pd.date_range(
        end=anchor_time.to_pydatetime() - timedelta(hours=1),
        periods=count,
        freq="h",
        name=observed.index.name,
    )

    history = pd.DataFrame(
        np.repeat(
            anchor.to_numpy(dtype=float)[None, :],
            count,
            axis=0,
        ),
        index=history_index,
        columns=observed.columns,
    )

    def cycle(timestamp):
        solar_time = pd.Timestamp(timestamp).to_pydatetime() + timedelta(
            minutes=reference.solar_offset_minutes
        )

        hour = (
            solar_time.hour
            + solar_time.minute / 60.0
        )

        return settings.temperature_amplitude_c * np.cos(
            2.0 * np.pi
            * (hour - settings.peak_temperature_hour)
            / 24.0
        )

    anchor_cycle = cycle(anchor_time)

    history["air_temperature_c"] = [
        np.clip(
            anchor["air_temperature_c"]
            + cycle(timestamp)
            - anchor_cycle,
            -60.0,
            60.0,
        )
        for timestamp in history_index
    ]

    combined = pd.concat([history, observed])

    flags = weather.flags.reindex(
        combined.index,
        fill_value=False,
    )

    flags["assumed_history"] = (
        combined.index.isin(history_index)
    )

    provenance = dict(weather.provenance)

    provenance["cold_start"] = {
        "experimental": True,
        "source": "Local measurements and physical assumptions",
        "external_weather_used": False,
        "assumed_hours": count,
        "observed_hours": len(observed),
        "temperature_amplitude_c":
            settings.temperature_amplitude_c,
        "peak_solar_temperature_hour":
            settings.peak_temperature_hour,
        "anchor_timestamp": anchor_time.isoformat(),
        "humidity_history": "constant initialization",
        "leaf_history": "constant initialization",
        "soil_history": "constant initialization",
        "validation_status": "unvalidated experimental inference",
    }

    return WeatherData(
        combined,
        flags,
        provenance,
    )
