"""Regression tests for experimental AquaMap spatial forecasting."""

import unittest
from unittest.mock import patch
from dataclasses import asdict

import numpy as np
import pandas as pd

from assumptions import Assumptions
from Acquisition.AlignedForecast import aligned_survey_forecasts
from Acquisition.AlignedSpatial import aligned_forecast_map
from Acquisition.AquaMapForecast import aquamap_configuration
from Acquisition.ColdStart import initialize_short_session
from Data.AZMET import WeatherData
from types import SimpleNamespace


class AquaMapReleaseTests(unittest.TestCase):

    def test_checkpoint_compatible_configuration(self):
        config = aquamap_configuration(32.0, -114.0)

        self.assertEqual(
            config["assumptions"]["soil"],
            asdict(Assumptions().soil)
        )

        self.assertEqual(
            config["assumptions"]["crop"],
            asdict(Assumptions().crop)
        )

        self.assertTrue(config["cold_start"])
        self.assertFalse(
            config["field_profile"]["runtime_azmet"]
        )

    @patch("Acquisition.AlignedForecast.survey_forecasts")
    def test_mixed_origin_alignment(self, forecast):
        forecast.side_effect = [
            {
                "locations": [
                    {"segments": [{
                        "ready": True,
                        "latest_hour_utc": "2026-11-26T22:00:00Z"
                    }]},
                    {"segments": [{
                        "ready": True,
                        "latest_hour_utc": "2026-11-27T22:00:00Z"
                    }]}
                ]
            },
            {"locations": [], "forecast_steps": 48}
        ]

        result = aligned_survey_forecasts(
            None, "test", {}, "checkpoint", 24
        )

        self.assertEqual(result["forecast_steps"], 24)
        self.assertEqual(
            result["internal_forecast_steps"], 48
        )

        self.assertEqual(
            forecast.call_args.kwargs["steps"], 48
        )

    def test_invalid_forecast_horizon(self):
        for steps in (0, -1, 73, 1.5, True):
            with self.assertRaises(ValueError):
                aligned_survey_forecasts(
                    None, "test", {}, "checkpoint", steps
                )

    def test_invalid_map_resolution(self):
        for size in (1, 101, 3.5, True):
            with self.assertRaises(ValueError):
                aligned_forecast_map(
                    None, "test", {},
                    "air_temperature_c",
                    "2026-11-27T23:00:00Z",
                    grid_size=size
                )

    def test_cold_start_preserves_observations(self):
        index = pd.date_range(
            "2026-11-27T22:00:00Z",
            periods=1,
            freq="h"
        )

        observed = pd.DataFrame({
            "air_temperature_c": [26.0],
            "relative_humidity_pct": [30.0],
            "lwi": [0.2],
            "soil_vwc": [0.25]
        }, index=index)

        weather = WeatherData(
            observed,
            pd.DataFrame(index=index),
            {}
        )

        reference = SimpleNamespace(
            history_hours=24,
            solar_offset_minutes=-456
        )

        result = initialize_short_session(
            weather, reference
        )

        self.assertEqual(len(result.values), 26)
        self.assertEqual(
            result.flags["assumed_history"].sum(), 25
        )

        self.assertTrue(np.isfinite(
            result.values.to_numpy()
        ).all())

        pd.testing.assert_frame_equal(
            result.values.iloc[-1:],
            observed,
            check_freq=False
        )

        self.assertFalse(
            result.provenance["cold_start"]
            ["external_weather_used"]
        )


if __name__ == "__main__":
    unittest.main()

