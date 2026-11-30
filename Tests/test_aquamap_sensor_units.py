
from datetime import datetime, timezone
import math

from Acquisition.AquaMap import AquaMapParser
from Acquisition.TraceImport import _csv_archive


def test_live_aquamap_leaf_conversion():

    parser = AquaMapParser()

    packet = (
        "RX,-45,14.0,AQ,1,154,"
        "32.70,-114.70,"
        "22.8,23.3,117,6.0,"
        "23.71,24.05,0.130"
    )

    reading = parser.feed(
        packet,
        datetime.now(timezone.utc)
    )

    assert math.isclose(
        reading.measurements["leaf_mv"],
        431.6,
        abs_tol=0.001
    )

    assert reading.measurements[
        "soil_moisture_pct"
    ] == 22.8


def test_csv_leaf_conversion():

    payload = (
        "timestamp,leaf_wetness\n"
        "2026-11-27T12:00:00-07:00,0.130\n"
    )

    mapping = {
        "timezone": "America/Phoenix",
        "observed_at": "timestamp",
        "location_label": "Synthetic test",
        "fields": {
            "leaf_mv": {
                "column": "leaf_wetness",
                "unit": "aquamap_adc_ratio"
            }
        }
    }

    archive = _csv_archive(
        payload,
        "Synthetic test",
        mapping
    )

    reading = (
        archive["survey"]["locations"][0]
        ["segments"][0]["records"][0]["reading"]
    )

    assert math.isclose(
        reading["measurements"]["leaf_mv"],
        431.6,
        abs_tol=0.001
    )


def test_invalid_leaf_ratio():

    parser = AquaMapParser()

    packet = (
        "RX,-45,14.0,AQ,1,155,"
        "32.70,-114.70,"
        "22.8,23.3,117,6.0,"
        "23.71,24.05,1.500"
    )

    reading = parser.feed(
        packet,
        datetime.now(timezone.utc)
    )

    assert "leaf_mv" not in reading.measurements
    assert "invalid:leaf_mv" in reading.flags


def test_receiver_listening_message():

    parser = AquaMapParser()

    result = parser.feed(
        "(listening... packets so far: 25)",
        datetime.now(timezone.utc)
    )

    assert result is None
