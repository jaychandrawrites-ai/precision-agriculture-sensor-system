"use strict";

const trace = {
  token: document.querySelector('[name="jupiter-token"]').content,
  id: "",
  survey: null,
  receiver: null,
  busy: false,
  readiness: null,
};
const el = id => document.getElementById(id);
const path = (id, action = "") => "/api/trace/" + encodeURIComponent(id) + (action ? "/" + action : "");
const measurements = {
  air_temperature_c: "Air temperature (Â°C)", relative_humidity_pct: "Relative humidity (%)",
  soil_temperature_c: "Soil temperature (Â°C)", soil_moisture_pct: "Soil moisture index (%)",
  soil_ec_us_cm: "Soil conductivity (ÂµS/cm)", soil_ph: "Soil pH", leaf_mv: "Leaf voltage (mV)",
  gps_hdop: "GPS HDOP", gps_satellites: "GPS satellites",
};

async function request(url, payload) {
    const headers = {
        "X-Jupiter-Token": trace.token
    };

    const options = { headers };

    if (payload !== undefined) {
        options.method = "POST";
        headers["Content-Type"] = "application/json";
        options.body = JSON.stringify(payload);
    }

    console.info("[Jupiter] Request:", url);

    let result;

    try {
        result = await fetch(url, options);
    } catch (error) {
        console.error("[Jupiter] Connection error:", error);

        throw new Error(
            "Cannot connect to Jupiter. " +
            "Make sure the local server is running."
        );
    }

    const raw = await result.text();

    let content;

    try {
        content = JSON.parse(raw);
    } catch (error) {
        console.error(
            "[Jupiter] Invalid server response:",
            result.status,
            raw
        );

        throw new Error(
            "Jupiter returned an invalid response. " +
            "HTTP status: " + result.status
        );
    }

    if (!result.ok) {
        console.error(
            "[Jupiter] Request failed:",
            result.status,
            content.error
        );

        throw new Error(
            content.error ||
            "Request failed with HTTP " + result.status
        );
    }

    console.info("[Jupiter] Request successful:", url);

    return content;
}

async function jsonFile(input, required = false) {
  const file = input.files[0];
  if (!file) {
    if (required) throw new Error("Select a JSON file.");
    return undefined;
  }
  if (file.size > 24 * 1024 * 1024) throw new Error("Selected file exceeds the 24 MB upload limit.");
  return JSON.parse(await file.text());
}

async function base64File(file) {
  if (!file || file.size > 24 * 1024 * 1024) throw new Error("Select a raw archive under 24 MB.");
  const bytes = new Uint8Array(await file.arrayBuffer());
  let binary = "";
  for (let index = 0; index < bytes.length; index += 16384) {
    binary += String.fromCharCode(...bytes.subarray(index, index + 16384));
  }
  return btoa(binary);
}

function option(value, label) {
  const item = document.createElement("option");
  item.value = value;
  item.textContent = label;
  return item;
}
function text(tag, content) {
  const node = document.createElement(tag);
  node.textContent = content;
  return node;
}
function setOptions(target, options, emptyLabel = "Select one") {
  const selected = target.value;
  target.replaceChildren(option("", emptyLabel), ...options.map(([value, label]) => option(value, label)));
  if ([...target.options].some(item => item.value === selected)) target.value = selected;
}
function readout(target, entries) {
  target.replaceChildren(...entries.flatMap(([label, value]) => [text("dt", label), text("dd", String(value))]));
}
function setDisabled(id, disabled) {
  for (const control of el(id).querySelectorAll("input, select, button")) control.disabled = disabled;
}
function updateLink(id, query) {
  if (trace.id) el(id).href = path(trace.id, "export") + "?" + query;
  else el(id).removeAttribute("href");
}
function download(query, label) {
  const link = text("a", label);
  link.href = path(trace.id, "export") + "?" + query;
  return link;
}
function shortTime(value) {
  return value ? new Date(value).toLocaleString() : "in progress";
}

function render() {
  const active = trace.survey?.active_segment_id;
  const closed = Boolean(trace.survey?.finished_at);
  const open = Boolean(trace.survey);
  const receiver = trace.receiver || {state: "disconnected", bytes_received: 0, packets_received: 0};
  const latest = receiver.latest;
  const connected = ["connected", "connecting", "reconnecting"].includes(receiver.state) || receiver.native_readiness?.ready === false;
  const blockStart = ["connecting", "reconnecting", "failed"].includes(receiver.state);
  const entries = [["Status", receiver.state], ["Port", receiver.port || "Not connected"],
    ["Baud rate", receiver.baud ?? "â€”"], ["Received bytes", receiver.bytes_received],
    ["Raw frames", receiver.packets_received], ["Buffered bytes", receiver.pending_frame_bytes ?? 0],
    ["Successful parses", receiver.successful_parses ?? 0], ["Parse failures", receiver.parse_failures ?? 0],
    ["Duplicate packets", receiver.duplicate_packets ?? 0],
    ["GPS", latest?.gps_validity?.replace("_", " ") || "Not reported"],
    ["Valid GPS fixes", receiver.valid_gps_fixes ?? 0], ["Invalid GPS reports", receiver.invalid_gps_reports ?? 0],
    ["Native readiness", receiver.native_readiness ? (receiver.native_readiness.ready ? "Verified" : "Waiting for fresh sensors and stable GPS") : "â€”"],
    ["Stationary GPS samples", receiver.native_readiness?.gps.valid_samples ?? "â€”"],
    ["Device restarts", receiver.restart_count ?? 0],
    ["Last frame received", receiver.last_receipt ? shortTime(receiver.last_receipt) : "â€”"],
    ["Latest measurement time", latest?.observed_at ? shortTime(latest.observed_at) : "Not supplied"],
    ["Quality", latest ? latest.flags.join(", ") || "No parser flags" : "Awaiting parsed measurements"]];
  if (receiver.error) entries.push(["Current receiver message", receiver.error]);
  if (receiver.most_recent_error) {
    const error = receiver.most_recent_error;
    entries.push(["Most recent error", error.message],
      ["Error time", shortTime(error.at)], ["Recovery", error.recoverable ? "Reconnectable" : "Reconnect manually"]);
  }
  const report = trace.readiness;
  el("trace-readiness").textContent = report
    ? report.ready_locations + " of " + report.locations.length + " locations ready in the last check."
    : "Forecast readiness has not been checked for these recordings.";
  if (report) {
    const notes = report.locations.flatMap(location => location.segments.map(visit =>
      visit.reason || visit.checkpoint_reason || visit.history_action).filter(Boolean));
    if (notes.length) el("trace-readiness").textContent += " " + [...new Set(notes)].join(" ");
  }
  readout(el("trace-diagnostics"), entries);
  readout(el("trace-measurements"), Object.entries(latest?.measurements || {}).map(
    ([name, value]) => [measurements[name] || name, value]));
  readout(el("trace-devices"), [
    ...Object.entries(receiver.device_packet_counts || {}).map(([key, count]) => ["Device " + key, count + " packets"]),
    ...Object.entries(receiver.missing_measurements || {}).map(([key, count]) => ["Missing " + (measurements[key] || key), count]),
    ...(receiver.recent_restart_boundaries || []).map(item => ["Restart", [item.device_id || "Unknown device",
      item.boot_id || "Unknown boot", shortTime(item.at)].join(" Â· ")]),
  ]);
  readout(el("trace-units"), Object.entries(receiver.configured_units || {}).map(
    ([name, units]) => [measurements[name] || name, units.source + " received Â· " + units.normalized + " stored"]));
  readout(el("trace-calibration"), Object.entries(receiver.calibration || {}).flatMap(([name, calibration]) => {
    const label = name.startsWith("leaf") ? "Leaf wetness calibration" : "Soil moisture calibration";
    const details = [[label, calibration.state.replaceAll("_", " ")]];
    if (calibration.raw_field) details.push(["Raw " + (measurements[calibration.raw_field] || calibration.raw_field), calibration.raw_value]);
    if ("calibrated_value" in calibration) {
      const calibrated = calibration.calibrated_field === "lwi" ? "Calibrated leaf wetness index" : "Calibrated soil water fraction";
      details.push([calibrated, calibration.calibrated_value]);
    }
    return details;
  }));
  const recording = (trace.survey?.locations || []).flatMap(location =>
    location.segments.map(segment => ({label: location.label, ...segment}))).find(segment => segment.id === active);
  const elapsed = recording ? Math.max(0, (Date.now() - Date.parse(recording.started_at)) / 1000) : 0;
  el("trace-recording").textContent = recording
    ? `${recording.label} Â· ${Math.floor(elapsed)} s Â· ${recording.sample_count} parsed samples Â· ${recording.raw_count} raw frames`
    : closed ? "Survey finished." : "No active recording.";
  setDisabled("trace-start", !open || closed || Boolean(active) || blockStart || trace.busy);
  setDisabled("trace-revisit", !open || closed || Boolean(active) || blockStart || !trace.survey?.locations.length || trace.busy);
  setDisabled("trace-replay", !open || closed || Boolean(active) || connected || trace.busy);
  setDisabled("trace-forecast-form", !open || trace.busy);
  setDisabled("trace-ensemble-form", !open || trace.busy);
  setDisabled("trace-map-form", !open || trace.busy);
  el("trace-connect").querySelector("button").disabled =
    !open || closed || Boolean(active) || connected || el("trace-ports").options.length < 2 || trace.busy;
  el("trace-disconnect").disabled = !open || (!connected && receiver.state !== "failed") || trace.busy;
  el("trace-stop").disabled = !open || !active || trace.busy;
  el("trace-finish").disabled = !open || closed || trace.busy;
  el("trace-start-button").textContent = trace.survey?.locations.length ? "Record New Location" : "Start Recording";
  updateLink("trace-export", "format=json");
  updateLink("trace-export-csv", "format=csv");
  updateLink("trace-export-raw", "format=raw");
  const locations = trace.survey?.locations || [];
  setOptions(el("trace-location"), locations.map(value => [value.id, value.label]), "Select a location");
  setOptions(el("trace-replay-location"), locations.map(value => [value.id, value.label]), "Select a location");
  const list = locations.map(location => {
    const article = document.createElement("article");
    article.append(text("h3", location.label),
      text("p", location.manual_coordinates_available ? "Manual coordinates saved" : "GPS provenance is recorded per sample"));
    const body = document.createElement("ul");
    for (const segment of location.segments) {
      const item = text("li", `${shortTime(segment.started_at)} â€“ ${shortTime(segment.ended_at)} Â· ${segment.status} Â· ${segment.sample_count} samples `);
      item.append(download("format=csv&segment=" + encodeURIComponent(segment.id), "Segment CSV"));
      body.append(item);
    }
    article.append(download("format=csv&location=" + encodeURIComponent(location.id), "Location CSV"), body);
    return article;
  });
  el("trace-history").replaceChildren(...(list.length ? list : [text("p", "No locations recorded.")]));
}
async function listSurveys() {
  const surveys = await request("/api/trace");
  setOptions(el("trace-surveys"), surveys.map(item => [item.id, item.label]), "Select a survey");
  el("trace-surveys").value = trace.id;
}
async function refresh() {
  if (!trace.id) { trace.survey = trace.receiver = null; render(); return; }
  const id = trace.id;
  const answer = await request(path(id));
  if (id !== trace.id) return;
  if (trace.survey?.active_segment_id !== answer.survey.active_segment_id) trace.readiness = null;
  trace.survey = answer.survey;
  trace.receiver = answer.receiver;
  render();
}
async function perform(action, payload = {}) {
  const result = await request(path(trace.id, action), payload);
  if (["start", "stop", "finish", "replay"].includes(action)) trace.readiness = null;
  return result;
}
function operation(fn, success = "") {
    return async event => {
        event?.preventDefault();

        const formId =
            event?.currentTarget?.id || "";

        const statusId =
            formId === "trace-forecast-form"
                ? "forecast-status"
                : formId === "trace-ensemble-form"
                    ? "ensemble-status"
                    : null;

        const status = statusId
            ? el(statusId)
            : null;

        function report(message, state) {
            el("trace-alert").textContent = message;

            if (status) {
                status.textContent = message;
                status.dataset.state = state;
            }
        }

        if (trace.busy) {
            if (status) {
                status.textContent =
                    "Another operation is running.";
            }
            return;
        }

        trace.busy = true;

        report(
            "Processing request...",
            "loading"
        );

        try {
            render();

            await fn(event);

            await refresh();

            if (status?.dataset.state === "loading") {
                report(
                    success || "Operation completed.",
                    "success"
                );
            } else if (!status) {
                el("trace-alert").textContent = success;
            }

        } catch (error) {
            console.error(
                "[Jupiter] Operation failed:",
                error
            );

            report(
                "Error: " + error.message,
                "error"
            );

        } finally {
            trace.busy = false;

            try {
                render();
            } catch (error) {
                console.error(
                    "[Jupiter] Render failed:",
                    error
                );

                report(
                    "Display error: " + error.message,
                    "error"
                );
            }
        }
    };
}
function submit(id, fn, success) { el(id).addEventListener("submit", operation(fn, success)); }
function press(id, fn, success) { el(id).addEventListener("click", operation(fn, success)); }
function showResult(result) {
  el("trace-result").hidden = false;
  el("trace-result").textContent = JSON.stringify(result, null, 2);
}
const forecastFeatures = {
  air_temperature_c: measurements.air_temperature_c, relative_humidity_pct: measurements.relative_humidity_pct,
  lwi: "Leaf wetness index (0â€“1)", cotton_heat_stress: "Cotton heat stress index",
  eto_mm_interval: "Reference ET (mm/hour)", eta_mm_interval: "Actual ET (mm/hour)",
};
const mapColor = t => `hsl(${215 - 175 * t}, 65%, 50%)`;
const numeric = value => Number(value.toPrecision(5)).toString();
function mapPanel(canvas, label, range, metadata, inspect) {
  let panel = canvas.parentElement;
  if (!panel.classList.contains("map-panel")) {
    panel = document.createElement("figure");
    panel.className = "map-panel";
    canvas.before(panel);
  }
  const heading = document.createElement("figcaption");
  const feature = forecastFeatures[metadata.feature] || measurements[metadata.feature] || "";
  heading.textContent = [label, feature, metadata.valid_at || metadata.window_end || metadata.window_end_inclusive].filter(Boolean).join(" Â· ");
  const legend = document.createElement("div");
  legend.className = "map-legend";
  const detail = document.createElement("output");
  detail.className = "map-inspection";
  if (range) {
    const [min, max] = range;
    const gradient = document.createElement("span");
    gradient.style.background = min === max ? mapColor(.5) :
      `linear-gradient(to top, ${Array.from({length: 41}, (_, i) => mapColor(i / 40)).join(",")})`;
    const ticks = document.createElement("div");
    for (const fraction of (min === max ? [0] : [1, .75, .5, .25, 0])) {
      const tick = document.createElement("span");
      tick.textContent = numeric(min + fraction * (max - min));
      ticks.append(tick);
    }
    legend.append(gradient, ticks);
  }
  detail.textContent = range ? "Select a map cell to read its value." : "No mapped values.";
  panel.replaceChildren(heading, canvas, legend, detail);
  canvas.onpointermove = canvas.onclick = event => {
    const box = canvas.getBoundingClientRect();
    const result = inspect((event.clientX - box.left) / box.width, (event.clientY - box.top) / box.height);
    detail.textContent = result && Number.isFinite(result.value)
      ? `${result.kind || (metadata.valid_at ? "Spatial forecast estimate" : "Spatial estimate")}: ${numeric(result.value)} Â· ${feature}${result.position || ""}`
      : "No value in this cell.";
  };
}
const markerPosition = (axis, value, count) =>
  (.5 + (value - axis[0]) / (axis.at(-1) - axis[0]) * (count - 1)) / count;
function drawMap(values, id = "trace-map", label = "Observational map", metadata = {}, fixed = null) {
  const canvas = el(id);
  const finite = Array.isArray(values) ? values.flat().filter(Number.isFinite) : [];
  canvas.hidden = !finite.length;
  const rows = values?.length || 0, cols = values?.[0]?.length || 0;
  const range = finite.length ? fixed || [Math.min(...finite), Math.max(...finite)] : null;
  mapPanel(canvas, label, range, metadata, (x, y) => {
    const col = Math.min(cols - 1, Math.max(0, Math.floor(x * cols)));
    const row = rows - 1 - Math.min(rows - 1, Math.max(0, Math.floor(y * rows)));
    const position = metadata.east_m && metadata.north_m
      ? ` Â· East ${numeric(metadata.east_m[col])} m, north ${numeric(metadata.north_m[row])} m` : "";
    if (metadata.east_m && metadata.north_m) {
      const marker = (metadata.samples || []).find(sample =>
        Math.hypot((markerPosition(metadata.east_m, sample.east_m, cols) - x) * canvas.width,
          (1 - markerPosition(metadata.north_m, sample.north_m, rows) - y) * canvas.height) <= 7);
      if (marker) return {value: marker.value, kind: metadata.valid_at ? "Location prediction" : "Measured location summary",
        position: ` Â· East ${numeric(marker.east_m)} m, north ${numeric(marker.north_m)} m`};
    }
    return {value: values?.[row]?.[col], position};
  });
  if (!range) return;
  const [min, max] = range;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  values.forEach((row, y) => row.forEach((v, x) => {
    const t = max > min ? Math.min(1, Math.max(0, (v - min) / (max - min))) : .5;
    ctx.fillStyle = Number.isFinite(v) ? mapColor(t) : "#b8c1c5";
    const width = canvas.width / cols, height = canvas.height / rows;
    ctx.fillRect(x * width, (rows - 1 - y) * height, width + .6, height + .6);
  }));
  if (metadata.east_m && metadata.north_m) {
    for (const sample of metadata.samples || []) {
      if (!Number.isFinite(sample.east_m) || !Number.isFinite(sample.north_m)) continue;
      ctx.beginPath();
      ctx.arc(canvas.width * markerPosition(metadata.east_m, sample.east_m, cols),
        canvas.height * (1 - markerPosition(metadata.north_m, sample.north_m, rows)), 5, 0, 2*Math.PI);
      ctx.fillStyle = "white"; ctx.fill(); ctx.strokeStyle = "black"; ctx.stroke();
    }
  }
  canvas.setAttribute("aria-label", label + ", values from " + numeric(min) + " to " + numeric(max));
}
function drawAdaptive(cells, field, id, label, metadata = {}) {
  const canvas = el(id);
  const values = cells[field].filter((value, i) => cells.inside[i] && Number.isFinite(value));
  canvas.hidden = !values.length;
  if (canvas.hidden) return;
  const ctx = canvas.getContext("2d");
  const min = Math.min(...values), max = Math.max(...values);
  const west = Math.min(...cells.bounds_m.map(cell => cell[0]));
  const south = Math.min(...cells.bounds_m.map(cell => cell[1]));
  const east = Math.max(...cells.bounds_m.map(cell => cell[2]));
  const north = Math.max(...cells.bounds_m.map(cell => cell[3]));
  const sx = canvas.width / (east - west), sy = canvas.height / (north - south);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  cells.bounds_m.forEach(([left, bottom, right, top], index) => {
    const value = cells[field][index];
    if (!cells.inside[index] || !Number.isFinite(value)) return;
    const t = max > min ? (value - min) / (max - min) : .5;
    ctx.fillStyle = mapColor(t);
    ctx.fillRect((left - west) * sx, (north - top) * sy, (right - left) * sx + .6, (top - bottom) * sy + .6);
  });
  mapPanel(canvas, label, [min, max], metadata, (x, y) => {
    const e = west + x * (east - west), n = north - y * (north - south);
    const i = cells.bounds_m.findIndex(([l,b,r,t], index) => cells.inside[index] && l <= e && e <= r && b <= n && n <= t);
    return {value: cells[field][i], position: ` Â· East ${numeric(e)} m, north ${numeric(n)} m`};
  });
  canvas.setAttribute("aria-label", label + ", values from " + min.toFixed(2) + " to " + max.toFixed(2));
}
submit("trace-create", async event => {
  const survey = await request("/api/trace", {label: event.target.elements.label.value});
  trace.id = survey.id;
  trace.readiness = null;
  event.target.reset();
  await listSurveys();
}, "Survey created.");
submit("trace-restore", async event => {
  const archive_bytes = await base64File(event.target.elements.archive.files[0]);
  const survey = await request("/api/trace/restore", {archive_bytes});
  trace.id = survey.id;
  trace.readiness = null;
  await listSurveys();
}, "Survey imported.");
submit("trace-import-batch", async event => {
  const fields = event.target.elements;
  const selected = [...fields.files.files];
  const labels = fields.locations.value.split(",").map(value => value.trim());
  if (fields.locations.value.trim() && labels.length !== selected.length) {
    throw new Error("Enter one location label per file.");
  }
  const files = await Promise.all(selected.map(async (file, index) => ({
    name: file.name, data: await base64File(file), location: labels[index] || null
  })));
  const preview = event.submitter.value === "preview";
  const result = await request("/api/trace/import-csv-batch", {
    label: fields.label.value, timezone: fields.timezone.value.trim(), files, preview
  });
  if (preview) {
    showResult(result);
  } else {
    trace.id = result.id;
    await listSurveys();
    await refresh();
  }
}, "CSV batch processed.");
submit("trace-import-csv", async event => {
  const fields = event.target.elements;
  const survey = await request("/api/trace/import-csv", {label: fields.label.value,
    csv: await base64File(fields.csv.files[0]), mapping: await jsonFile(fields.mapping, true)});
  trace.id = survey.id;
  trace.readiness = null;
  await listSurveys();
}, "Measurements imported.");
submit("trace-connect", async event => perform("connect", {port: event.target.elements.port.value,
  baud: Number(event.target.elements.baud.value), mapping: el("trace-protocol").value || await jsonFile(el("trace-mapping"))}),
"Receiver connection requested.");
for (const action of ["start-all", "stop-all"]) {
  press("trace-" + action, async () => {
    showResult(await request("/api/trace/" + action, {}));
    if (trace.id) await refresh();
  }, "Receiver group results available.");
}
press("trace-aligned-export", () => {
  const seconds = el("trace-alignment");
  if (!seconds.value || !seconds.checkValidity()) throw new Error("Choose a valid alignment interval.");
  window.location.assign("/api/trace/aligned-export?seconds=" + encodeURIComponent(seconds.value));
});
press("trace-disconnect", () => perform("disconnect"), "Receiver disconnected.");
submit("trace-start", async event => {
  const fields = event.target.elements;
  if (Boolean(fields.latitude.value) !== Boolean(fields.longitude.value)) throw new Error("Supply both coordinates or leave both blank.");
  await perform("start", {label: fields.label.value,
    coordinates: fields.latitude.value ? [Number(fields.latitude.value), Number(fields.longitude.value)] : undefined,
    calibration: await jsonFile(fields.calibration)});
  event.target.reset();
}, "Location recording started.");
submit("trace-revisit", event => perform("start", {location_id: event.target.elements.location.value}),
"Revisit recording started.");
press("trace-stop", () => perform("stop"), "Location saved. You can record another location.");
press("trace-finish", () => perform("finish"), "Survey finalized.");
submit("trace-replay", async event => {
  const fields = event.target.elements;
  if (Boolean(fields.location.value) === Boolean(fields.label.value.trim())) {
    throw new Error("Enter a new location name or select one location to revisit.");
  }
  await perform("replay", {archive: await base64File(fields.archive.files[0]),
    label: fields.label.value || undefined, location_id: fields.location.value || undefined,
    mapping: el("trace-protocol").value || await jsonFile(el("trace-mapping"))});
}, "Replay saved as its own recording segment.");
el("trace-models").addEventListener("change", async event => {
  const model = event.target.value, survey = trace.id;
  const status = el("trace-time-requirements");
  const steps = el("trace-forecast-form").elements.steps;
  status.textContent = "";
  steps.max = 72;
  if (!model || !survey) return;
  try {
    const record = await request("/api/trace/" + survey + "/model-requirements", {model});
    if (event.target.value !== model || trace.id !== survey) return;
    steps.max = Math.min(72, record.checkpoint_maximum_forecast_hours ?? 72);
    if (Number(steps.value) > Number(steps.max)) steps.value = steps.max;
    const evaluated = record.validated_horizon_hours;
    status.textContent = record.consecutive_feature_hours + " consecutive hourly feature rows. " +
      record.short_visit_requirement + ". Forecast limit: " + steps.max + " hours. " +
      (evaluated ? "Historically evaluated through hour " + evaluated + "." :
        "Historical evaluation horizon is unavailable.");
  } catch (error) {
    status.textContent = error.message;
  }
});
submit("trace-forecast-form", async event => {
    const action = event.submitter.value;
    const fields = event.target.elements;
    const status = el("forecast-status");

    if (!trace.id) {
        throw new Error(
            "Import or open a survey first."
        );
    }

    if (action === "forecast" &&
        !fields.model.value) {
        throw new Error(
            "Select a saved QSEN model."
        );
    }

    const steps = Number(fields.steps.value);

    if (!Number.isInteger(steps) ||
        steps < 1 || steps > 72) {
        throw new Error(
            "Choose between 1 and 72 forecast hours."
        );
    }

    status.textContent =
        "Preparing automatic field configuration...";

    const configuration =
        await getSharedFieldConfiguration();

    status.textContent =
        action === "readiness"
            ? "Checking sensor data and hourly history..."
            : "Generating QSEN predictions...";

    const report = await perform(action, {
        configuration,
        model: fields.model.value || undefined,
        steps
    });

    trace.readiness = report;

    el("forecast-view").hidden = true;

    showResult(report);

    const total = report.locations.length;
    const ready = report.ready_locations;

    const reasons = [...new Set(
        report.locations.flatMap(location =>
            location.segments.map(visit =>
                visit.reason ||
                visit.checkpoint_reason ||
                visit.history_action
            ).filter(Boolean)
        )
    )];

    if (ready === 0) {
        status.dataset.state = "error";

        status.textContent =
            `0 of ${total} locations are ready. ` +
            (
                reasons.join(" | ") ||
                "Check calibration and hourly history."
            );

        drawMap(
            [],
            "trace-map",
            "Forecast unavailable",
            {}
        );

        drawMap(
            [],
            "trace-spread",
            "Forecast unavailable",
            {}
        );

        return;
    }

    status.dataset.state = "success";

    status.textContent =
        `${ready} of ${total} locations are ready.`;

    if (reasons.length) {
        status.textContent +=
            " Remaining limitations: " +
            reasons.join(" | ");
    }

    if (action === "forecast") {
        setupForecastView(report);

        status.textContent =
            `Forecast generated for ${ready} ` +
            `location(s), covering ${steps} hours.`;
    }

}, "Forecast report available.");
function mapDomain() {
  const fields = ["map-latitude", "map-longitude", "map-radius"].map(id => el(id));
  const resolution = Number(el("map-resolution").value);
  if (!Number.isInteger(resolution) || resolution < 2 || resolution > 100) {
    throw new Error("Choose a map resolution from 2 to 100.");
  }
  if (fields.every(field => !field.value)) return {resolution};
  if (fields.some(field => !field.value || !field.checkValidity())) {
    throw new Error("Enter a valid latitude, longitude and radius.");
  }
  const [latitude, longitude, radius_m] = fields.map(field => Number(field.value));
  return {resolution, domain: {center_lat_lon: [latitude, longitude], radius_m}};
}

submit("trace-ensemble-form", async event => {
  const fields = event.target.elements;
  const configuration =
    await getSharedFieldConfiguration(
        fields.configuration
    );
  const lead = Number(fields.lead.value);
  const members = [...fields.members.selectedOptions].map(item => item.value).filter(Boolean);
  if (members.includes(fields.model.value)) throw new Error("Choose distinct ensemble models.");
  if (!members.length) {
    const forecast = await perform("diffusion-forecast", {
      ...mapDomain(), model: fields.model.value, origin: new Date(fields.origin.value).toISOString(),
      configuration, lead, feature: fields.feature.value,
      diffusion: {iterations: Number(el("map-diffusion-iterations").value)}
    });
    drawMap(forecast.estimate, "trace-map", "Diffusion forecast map", forecast);
    el("trace-spread").hidden = true;
    showResult({lead_hours: lead, feature: forecast.feature, diffusion: forecast.diffusion});
    return;
  }
  const result = await perform("ensemble-map", {configuration,
    model: fields.model.value, members, origin: new Date(fields.origin.value).toISOString(),
    ...mapDomain(), steps: lead, lead, feature: fields.feature.value, adaptive: await jsonFile(fields.adaptive),
    predictive: await jsonFile(fields.predictive)});
  if (result.predictive) {
    if (result.adaptive) {
      const cells = {...result.adaptive, ...result.predictive};
      drawAdaptive(cells, "mean", "trace-map", "Adaptive predictive scenario mean");
      drawAdaptive(cells, "width", "trace-spread", "Adaptive predictive scenario interval width");
    } else {
      drawMap(result.predictive.mean, "trace-map", "Predictive scenario mean");
      drawMap(result.predictive.width, "trace-spread", "Predictive scenario interval width");
    }
  } else if (result.adaptive) {
    drawAdaptive(result.adaptive, "mean", "trace-map", "Adaptive ensemble forecast mean", result);
    drawAdaptive(result.adaptive, "spread", "trace-spread", "Adaptive ensemble model spread", result);
  } else {
    drawMap(result.layers.mean, "trace-map", "Ensemble forecast mean", result);
    drawMap(result.layers.spread, "trace-spread", "Ensemble model spread", result);
  }
  showResult({feature: result.feature, lead_hours: result.lead_hours, ...result.metadata});
}, "Ensemble forecast map available.");
submit("trace-map-form", async event => {
  const fields = event.target.elements;
  const composite = event.submitter.value === "composite";
  const clock = composite ? {} : {timestamp: new Date(fields.timestamp.value).toISOString(),
    window_minutes: Number(fields.window_minutes.value)};
  const result = await perform(composite ? "session-map" : "map", {
    ...mapDomain(), ...clock, feature: fields.feature.value,
    diffusion: {iterations: Number(el("map-diffusion-iterations").value)}
  });
  drawMap(result.estimate, "trace-map", composite ? "Non-simultaneous session composite" : "Observational map Â· observation interval", result);
  el("trace-spread").hidden = true;
  const summary = {...result};
  delete summary.estimate;
  showResult(summary);
}, "Observational map available.");
el("trace-surveys").addEventListener("change", operation(async event => {
  trace.id = event.target.value;
  trace.survey = trace.receiver = null;
  trace.readiness = null;
  el("forecast-view").hidden = true;
  el("trace-result").hidden = el("trace-map").hidden = el("trace-spread").hidden = true;
}));
async function setup() {
  const [ports, jobs] = await Promise.all([request("/api/ports"), request("/api/jobs"), listSurveys()]);
  setOptions(el("trace-ports"), ports.map(value => [value, value]), "Select an enabled port");
  const models = jobs.filter(job => job.status === "complete" &&
    ["model.json", "direct-model.json", "quantile-model.json", "blend.json", "models/classical_ga.json"]
      .some(name => job.artifacts.includes(name)))
    .map(job => [job.id, job.label || job.id]);
  setOptions(el("trace-models"), models, "Check data without a model");
  el("trace-models").value = models.find(([, name]) => name.startsWith("QSEN v3"))?.[0] || "";
  el("trace-models").dispatchEvent(new Event("change"));
  await restoreProfile();
  setOptions(el("trace-ensemble-model"), models, "Select a saved model");
  el("trace-ensemble-members").replaceChildren(...models.map(([value, name]) => option(value, name)));
  render();
}
el("trace-protocol").addEventListener("change", event => {
  if (event.target.value === "aquamap_rx_csv") el("trace-connect").elements.baud.value = "115200";
});
setup().catch(error => { el("trace-alert").textContent = error.message; });
setInterval(() => { if (!trace.busy && trace.id) refresh().catch(() => {}); }, 1200);

async function getSharedFieldConfiguration(
    overrideInput = null
) {
    if (overrideInput?.files?.length) {
        return await jsonFile(overrideInput);
    }

    const fields =
        el("trace-forecast-form").elements;

    const manual = await jsonFile(
        fields.configuration
    );

    if (manual) {
        return manual;
    }

    const profile = fieldProfile(fields);

    await perform("field-profile", {
        profile
    });

    return {
        automatic: profile
    };
}

function fieldProfile(f) {
  const present = (...names) => names.every(name => f[name].value.trim() !== "");
  const profile = {
    crop: f.crop.value,
    stage: f.stage.value,
    soil: f.soil.value,
    experimental_aquamap:
      Boolean(f.experimentalAquamap?.checked)
  };
  if (present("dry", "wet", "leafSource"))
    profile.leaf_calibration = {dry_mv: Number(f.dry.value), wet_mv: Number(f.wet.value), source: f.leafSource.value};
  if (present("soilSource") && (f.verifiedVwc.checked || present("lowReading","lowVwc","highReading","highVwc")))
    profile.soil_calibration = {source: f.soilSource.value, points: f.verifiedVwc.checked ? null :
      [[Number(f.lowReading.value), Number(f.lowVwc.value)], [Number(f.highReading.value), Number(f.highVwc.value)]]};
  if (present("fieldCapacity","wiltingPoint"))
    profile.measured_soil = {field_capacity: Number(f.fieldCapacity.value), wilting_point: Number(f.wiltingPoint.value)};
  return profile;
}
async function restoreProfile() {
  const p = await request("/api/trace/field-profile");
  const f = el("trace-forecast-form").elements;
  const fields = {crop:p.crop, stage:p.stage, soil:p.soil, dry:p.leaf_calibration?.dry_mv,
    wet:p.leaf_calibration?.wet_mv, leafSource:p.leaf_calibration?.source, soilSource:p.soil_calibration?.source,
    lowReading:p.soil_calibration?.points?.[0]?.[0], lowVwc:p.soil_calibration?.points?.[0]?.[1],
    highReading:p.soil_calibration?.points?.[1]?.[0], highVwc:p.soil_calibration?.points?.[1]?.[1],
    fieldCapacity:p.measured_soil?.field_capacity, wiltingPoint:p.measured_soil?.wilting_point};
  for (const [name, value] of Object.entries(fields)) if (value !== undefined) f[name].value = value;
  f.verifiedVwc.checked = Boolean(p.soil_calibration && !p.soil_calibration.points);
}
el("trace-export-config").onclick = async () => {
  const f = el("trace-forecast-form").elements;
  const value = await jsonFile(f.configuration) || {automatic: fieldProfile(f)};
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2)], {type:"application/json"}));
  link.download = "jupiter-field-setup.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};
function setupForecastView(report) {
  const origins = [...new Set(report.locations.flatMap(location => location.segments
    .filter(visit => visit.forecast).map(visit => visit.forecast_origin_utc)))].sort();
  el("forecast-view").hidden = !origins.length;
  if (!origins.length) return;
  const alignedOrigins = report.spatial_alignment
    ? [report.spatial_alignment.origin]
    : origins;

  el("forecast-origin").replaceChildren(
    ...alignedOrigins.map(origin => option(origin, origin))
  );
  el("forecast-variable").replaceChildren(...Object.entries(forecastFeatures).map(([key, label]) => option(key, label)));
  el("forecast-lead").max = report.forecast_steps;
  el("forecast-lead").value = 1;
  updateForecastView();
}
let mapRequest = 0;
async function updateForecastView() {
  if (el("forecast-view").hidden || !trace.readiness) return;
  const serial = ++mapRequest;
  const feature = el("forecast-variable").value, origin = el("forecast-origin").value;
  const lead = Number(el("forecast-lead").value);
  el("forecast-lead-label").value = lead;
  const validTime =
    new Date(origin).getTime() + lead * 3600000;

  const locations = trace.readiness.locations.flatMap(
    location => {
      const visits = location.segments
        .map(visit => ({
          visit,
          prediction: visit.forecast?.find(
            row => new Date(row.timestamp).getTime() === validTime
          )
        }))
        .filter(item => item.prediction)
        .sort((a, b) =>
          new Date(b.visit.forecast_origin_utc) -
          new Date(a.visit.forecast_origin_utc)
        );

      if (!visits.length) return [];

      return [{
        label: location.label,
        forecast: visits[0].visit.forecast,
        prediction: visits[0].prediction
      }];
    }
  );

  const values = locations.flatMap(item => item.forecast.map(row => row[feature])).filter(Number.isFinite);
  el("forecast-points").textContent = locations.map(item =>
    `${item.label}: ${numeric(item.prediction[feature])} Â· ${forecastFeatures[feature]} Â· ${item.prediction.timestamp}`).join(" | ");
  el("trace-spread").hidden = true;
  try {
    const result = await request(path(trace.id,"cached-forecast-map"), {...mapDomain(), origin, feature, lead, forecast_id: trace.readiness.forecast_id});
    if (serial !== mapRequest || el("forecast-view").hidden) return;
    const range = values.length ? values.reduce(([min,max], value) =>
      [Math.min(min,value), Math.max(max,value)], [Infinity,-Infinity]) : null;
    drawMap(result.estimate, "trace-map", "Common-time forecast map", result, range);
  } catch (error) {
    if (serial !== mapRequest || el("forecast-view").hidden) return;
    drawMap([], "trace-map", "Location forecasts only", {feature});
    el("forecast-points").textContent += " Â· " + error.message;
  }
}
for (const id of ["forecast-origin", "forecast-variable", "forecast-lead"])
  el(id).addEventListener(id === "forecast-lead" ? "input" : "change", updateForecastView);


