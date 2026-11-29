"""Offline reference profiles and visit-specific configuration."""
from dataclasses import asdict


from assumptions import SoilAssumptions

# FAO-56 Tables 12 and 22: initial, mid, late Kc, lower root-depth endpoint, p.
CROPS = {
    "cotton": (.35, 1.15, .50, 1., .65),
    "corn": (.30, 1.20, .35, 1., .55),
    "wheat": (.30, 1.15, .25, 1., .55),
    "alfalfa": (.40, 1.20, 1.15, 1., .55),
    "lettuce": (.70, 1., .95, .3, .30),
    "soybean": (.40, 1.15, .50, .6, .50),
}
# Illustrative volumetric values, to be replaced with site measurements.
SOILS = {"sand": (.12, .04), "sandy loam": (.23, .10), "loam": (.30, .15),
         "clay loam": (.34, .18), "clay": (.40, .25)}


def automatic_setup(profile, location, segment, readings):
    from Acquisition.TraceAnalysis import _coordinates

    crop = profile.get("crop", "cotton")
    stage = profile.get("stage", "unknown")
    soil = profile.get("soil", "unknown")
    if crop not in CROPS or stage not in ("initial", "development", "mid", "late", "unknown"):
        raise ValueError("Choose a supported crop and growth stage")
    if soil not in (*SOILS, "unknown"):
        raise ValueError("Choose a supported soil type")
    metadata = segment.get("calibration", {})
    fixes = [fix[:2] for row in readings
             if not {"duplicate_packet", "previous_boot_packet"}.intersection(row["flags"])
             and (fix := _coordinates(row["measurements"], location, row["flags"]))]
    point = metadata.get("csv_quality", {}).get("gps", {}).get("location")
    if point is None and fixes:
        from Acquisition.StationaryGPS import stationary_location
        point = (fixes[0] if len(set(fixes)) == 1 else
                 stationary_location(fixes, minimum_samples=2)["location"])
    if point is None:
        raise ValueError("No stable site coordinates. Record a GPS fix or enter the location coordinates.")
    latitude, longitude = map(float, point)
    if abs(latitude) >= 90 or abs(longitude) > 180:
        raise ValueError("Invalid site coordinates")
    leaf = metadata.get("leaf_calibration") or profile.get("leaf_calibration")
    moisture = metadata.get("soil_calibration") or profile.get("soil_calibration")
    if not leaf or not moisture:
        raise ValueError("Save independently measured leaf endpoints and a verified soil moisture conversion.")
    soil_parameters = asdict(SoilAssumptions())
    if soil in SOILS:
        soil_parameters["field_capacity"], soil_parameters["wilting_point"] = SOILS[soil]
    if stage != "unknown" or crop != "cotton":
        initial, mid, late, depth, depletion = CROPS[crop]
        kc = {"initial": initial, "development": (initial + mid) / 2, "mid": mid,
              "late": late, "unknown": mid}[stage]
        soil_parameters.update(root_depth_m=depth, depletion_fraction=depletion, crop_coefficient=kc)
    override = profile.get("measured_soil", {})
    for key in ("field_capacity", "wilting_point"):
        if key in override:
            soil_parameters[key] = override[key]
    imported = bool(readings) and all("receipt_is_import_time" in row["flags"] for row in readings)
    return {
        "assumptions": {"site": {"latitude_deg": latitude, "timezone": metadata.get("timezone", "UTC")},
                        "soil": soil_parameters},
        "reference_et": {"solar_offset_minutes": 4 * longitude},
        "leaf_calibration": leaf, "soil_calibration": moisture,
        "hourly": {"clock": "observed_at" if imported else "received_at"},
        "field_profile": {"crop": crop, "stage": stage, "soil": soil,
                          "soil_source": "user measurement override" if override else "illustrative reference",
                          "crop_source": "legacy cotton assumptions" if crop == "cotton" and stage == "unknown" else "FAO-56 reference",
                          "solar_time": "longitude × 4 minutes; not civil time"},
    }
