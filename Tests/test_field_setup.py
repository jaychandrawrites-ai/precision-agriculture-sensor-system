import unittest

from Acquisition.FieldSetup import automatic_setup
from Acquisition.TraceAnalysis import _prepare_segment
from assumptions import SoilAssumptions


class FieldSetupTests(unittest.TestCase):
    def setUp(self):
        self.profile = {
            "leaf_calibration": {"source": "Synthetic", "dry_mv": 200, "wet_mv": 500},
            "soil_calibration": {"source": "Synthetic verified VWC"},
        }
        self.row = {
            "measurements": {"latitude_deg": 32.0, "longitude_deg": -114.0},
            "flags": ["manual_csv", "receipt_is_import_time"],
            "received_at": "2026-11-01T00:00:00Z",
            "observed_at": "2025-06-01T12:00:00Z",
        }

    def test_legacy_cotton_and_import_clock(self):
        from dataclasses import asdict

        config = automatic_setup(self.profile, {}, {"calibration": {"timezone": "America/Phoenix"}}, [self.row])
        self.assertEqual(config["assumptions"]["site"]["latitude_deg"], 32)
        self.assertEqual(config["reference_et"]["solar_offset_minutes"], -456)
        self.assertEqual(config["assumptions"]["soil"], asdict(SoilAssumptions()))
        rows, resolved = _prepare_segment([self.row], config, self.row["received_at"], self.row["received_at"])
        self.assertEqual(rows[0]["received_at"], self.row["observed_at"])
        self.assertEqual(resolved["hourly"]["duplicate_policy"], "median_timestamp")

    def test_crop_stage_soil_and_missing_information(self):
        profile = dict(self.profile, crop="corn", stage="mid", soil="sand")
        conf = automatic_setup(profile, {}, {}, [self.row])
        self.assertEqual(conf["assumptions"]["soil"]["crop_coefficient"], 1.2)
        self.assertEqual(conf["assumptions"]["soil"]["field_capacity"], .12)
        initial = automatic_setup(dict(profile, stage="initial"), {}, {}, [self.row])
        self.assertEqual(initial["assumptions"]["soil"]["crop_coefficient"], .30)
        self.assertEqual(initial["reference_et"], conf["reference_et"])
        with self.assertRaisesRegex(ValueError, "site coordinates"):
            automatic_setup(profile, {}, {}, [])
        with self.assertRaisesRegex(ValueError, "independently measured"):
            automatic_setup({}, {}, {}, [self.row])
