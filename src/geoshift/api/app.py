"""FastAPI inference service with Pydantic schemas, monitoring, and demo UI."""

import io
import json
import os
import statistics
import time
from collections import Counter, deque
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from geoshift.config import load_config, project_path
from geoshift.inference import GeoShiftPredictor

_INFERENCE_CONFIG = load_config("inference.yml")
_MODEL_CONFIG = load_config("models.yml")
_PATH_CONFIG = load_config("paths.yml")
DEFAULT_SERVING_DIR = project_path(_PATH_CONFIG["models"]["serving"])
DEFAULT_SAMPLES_DIR = project_path(_PATH_CONFIG["assets"]["samples"])
DEFAULT_LOG_PATH = project_path(_PATH_CONFIG["outputs"]["prediction_logs"])


class HealthResponse(BaseModel):
    """Service health status."""

    status: str = Field(..., examples=["ok"])
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    """Active model, calibration, and selective-prediction metadata."""

    backbone: str
    heldout_region: str | None
    num_classes: int
    temperature: float
    target_coverage: float | None
    confidence_threshold: float | None
    device: str


class TopPrediction(BaseModel):
    """Single ranked class prediction."""

    label: str
    probability: float


class PredictionResponse(BaseModel):
    """Calibrated classification response with abstention signal."""

    predicted_class: str
    confidence: float
    abstain: bool
    confidence_threshold: float | None
    temperature: float
    latency_ms: float
    top_predictions: list[TopPrediction]


class MetricsResponse(BaseModel):
    """Operational telemetry and drift-proxy monitoring metrics."""

    total_requests: int
    accepted_count: int
    abstained_count: int
    abstention_rate: float
    avg_confidence: float
    avg_latency_ms: float
    p95_latency_ms: float
    top_predicted_classes: dict[str, int]


class PredictionMonitor:
    """Thread-safe prediction telemetry tracker and JSONL logger."""

    def __init__(
        self,
        log_path: Path | None = None,
        window_size: int = _INFERENCE_CONFIG["monitor_window_size"],
    ) -> None:
        self._lock = Lock()
        self._log_path = log_path
        self._latencies: deque[float] = deque(maxlen=window_size)
        self._confidences: deque[float] = deque(maxlen=window_size)
        self._class_counts: Counter[str] = Counter()
        self._total_requests = 0
        self._abstained_count = 0

    def record(
        self,
        predicted_class: str,
        confidence: float,
        abstain: bool,
        latency_ms: float,
    ) -> None:
        with self._lock:
            self._total_requests += 1
            if abstain:
                self._abstained_count += 1
            self._latencies.append(latency_ms)
            self._confidences.append(confidence)
            self._class_counts[predicted_class] += 1

            if self._log_path is not None:
                try:
                    self._log_path.parent.mkdir(parents=True, exist_ok=True)
                    event = {
                        "timestamp_utc": datetime.now(UTC).isoformat(),
                        "predicted_class": predicted_class,
                        "confidence": round(confidence, 6),
                        "abstain": abstain,
                        "latency_ms": round(latency_ms, 3),
                    }
                    with self._log_path.open("a", encoding="utf-8") as file:
                        file.write(json.dumps(event) + "\n")
                except OSError:
                    # Skip file logging on read-only serverless filesystems
                    pass

    def snapshot(self) -> MetricsResponse:
        with self._lock:
            total = self._total_requests
            abstained = self._abstained_count
            accepted = total - abstained
            abstention_rate = round(abstained / total, 6) if total > 0 else 0.0
            avg_conf = (
                round(statistics.fmean(self._confidences), 6)
                if self._confidences
                else 0.0
            )
            avg_lat = (
                round(statistics.fmean(self._latencies), 3)
                if self._latencies
                else 0.0
            )
            if self._latencies:
                sorted_lats = sorted(self._latencies)
                p95_idx = min(len(sorted_lats) - 1, int(0.95 * (len(sorted_lats) - 1)))
                p95_lat = round(sorted_lats[p95_idx], 3)
            else:
                p95_lat = 0.0

            return MetricsResponse(
                total_requests=total,
                accepted_count=accepted,
                abstained_count=abstained,
                abstention_rate=abstention_rate,
                avg_confidence=avg_conf,
                avg_latency_ms=avg_lat,
                p95_latency_ms=p95_lat,
                top_predicted_classes=dict(
                    self._class_counts.most_common(
                        _INFERENCE_CONFIG["top_predicted_classes"]
                    )
                ),
            )


def _load_reliability_curve(fold_dir: Path) -> list[dict[str, Any]]:
    reliability_path = fold_dir / "reliability.json"
    if not reliability_path.exists():
        raise FileNotFoundError(
            f"Missing validation reliability metadata: {reliability_path}"
        )
    payload = json.loads(reliability_path.read_text(encoding="utf-8"))
    if payload.get("threshold_source") != "in_distribution_validation":
        raise ValueError(
            "Serving thresholds must be sourced from in-distribution validation."
        )
    curve = payload.get("id_selective_prediction")
    if not isinstance(curve, list) or not curve:
        raise ValueError("Reliability metadata is missing ID validation thresholds.")
    return curve


def _load_demo_samples(samples_dir: Path) -> list[dict[str, Any]]:
    manifest_path = samples_dir / "samples.json"
    if not manifest_path.exists():
        return []
    return list(json.loads(manifest_path.read_text(encoding="utf-8")))


_INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>GeoShift — Smart Object Recognition</title>
  <style>
    :root {
      --bg: #0b1120;
      --surface: #111827;
      --surface-2: #1e293b;
      --border: rgba(148, 163, 184, 0.16);
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #6366f1;
      --accent-2: #38bdf8;
      --ok-bg: rgba(16, 185, 129, 0.14);
      --ok-tx: #34d399;
      --warn-bg: rgba(245, 158, 11, 0.15);
      --warn-tx: #fbbf24;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      font-family: Inter, system-ui, -apple-system, sans-serif;
      color: var(--text);
      background:
        radial-gradient(800px 420px at 15% -10%, rgba(99, 102, 241, 0.22), transparent 60%),
        radial-gradient(700px 380px at 90% 0%, rgba(56, 189, 248, 0.14), transparent 55%),
        var(--bg);
      padding: 2rem 1.25rem 3rem;
    }
    .wrap { max-width: 980px; margin: 0 auto; }
    .topbar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 1rem;
      flex-wrap: wrap;
      margin-bottom: 1.75rem;
    }
    .brand { display: flex; align-items: center; gap: 0.75rem; }
    .logo {
      width: 38px; height: 38px; border-radius: 10px;
      background: linear-gradient(135deg, var(--accent), var(--accent-2));
      display: grid; place-items: center; font-weight: 800; font-size: 1.1rem;
      box-shadow: 0 8px 24px rgba(99, 102, 241, 0.35);
    }
    h1 { margin: 0; font-size: 1.45rem; letter-spacing: -0.02em; }
    .tagline { margin: 0.15rem 0 0; color: var(--muted); font-size: 0.9rem; }
    .pill-links { display: flex; align-items: center; gap: 0.6rem; }
    .status-pill {
      display: inline-flex; align-items: center; gap: 0.4rem;
      padding: 0.35rem 0.75rem; border-radius: 999px;
      background: rgba(16, 185, 129, 0.12); color: var(--ok-tx);
      font-size: 0.8rem; font-weight: 600; border: 1px solid rgba(52, 211, 153, 0.25);
    }
    .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--ok-tx); }
    .doc-link {
      color: var(--muted); text-decoration: none; font-size: 0.82rem; font-weight: 500;
      padding: 0.38rem 0.75rem; border-radius: 999px; border: 1px solid var(--border);
      transition: all 0.15s ease;
    }
    .doc-link:hover { color: var(--text); border-color: rgba(148, 163, 184, 0.4); }

    .workspace { display: grid; grid-template-columns: 1.05fr 0.95fr; gap: 1.25rem; align-items: start; }
    @media (max-width: 820px) { .workspace { grid-template-columns: 1fr; } }

    .panel {
      background: rgba(17, 24, 39, 0.82);
      backdrop-filter: blur(12px);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 1.35rem;
    }
    .panel-title {
      font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.08em;
      color: var(--muted); font-weight: 700; margin: 0 0 0.9rem;
    }

    .dropzone {
      border: 1.5px dashed rgba(148, 163, 184, 0.32);
      border-radius: 14px;
      padding: 1.75rem 1rem;
      text-align: center;
      cursor: pointer;
      transition: all 0.2s ease;
      background: rgba(30, 41, 59, 0.35);
      display: block;
    }
    .dropzone:hover, .dropzone.dragover {
      border-color: var(--accent-2);
      background: rgba(56, 189, 248, 0.08);
    }
    .dropzone input { display: none; }
    .drop-icon { font-size: 1.75rem; margin-bottom: 0.35rem; }
    .drop-main { font-weight: 600; font-size: 0.98rem; }
    .drop-sub { color: var(--muted); font-size: 0.82rem; margin-top: 0.25rem; }

    .section-label {
      font-size: 0.8rem; color: var(--muted); font-weight: 600;
      margin: 1.2rem 0 0.5rem; display: flex; justify-content: space-between;
    }
    .mode-group { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.45rem; }
    .mode-btn {
      background: rgba(30, 41, 59, 0.65);
      color: var(--muted);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 0.55rem 0.4rem;
      cursor: pointer;
      text-align: center;
      transition: all 0.15s ease;
    }
    .mode-btn strong { display: block; font-size: 0.85rem; color: var(--text); }
    .mode-btn span { font-size: 0.72rem; color: var(--muted); }
    .mode-btn.active {
      border-color: var(--accent);
      background: rgba(99, 102, 241, 0.18);
      box-shadow: 0 0 0 1px rgba(99, 102, 241, 0.35);
    }

    .sample-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.55rem; }
    .sample-tile {
      position: relative;
      padding: 0;
      border: 2px solid transparent;
      border-radius: 10px;
      overflow: hidden;
      cursor: pointer;
      background: var(--surface-2);
      aspect-ratio: 1 / 1;
      transition: transform 0.18s ease, border-color 0.18s ease;
    }
    .sample-tile:hover { transform: translateY(-2px); border-color: var(--accent-2); }
    .sample-tile.active { border-color: var(--accent); }
    .sample-tile img { width: 100%; height: 100%; object-fit: cover; display: block; }

    .preview-box {
      width: 100%;
      aspect-ratio: 16 / 10;
      border-radius: 12px;
      background: rgba(30, 41, 59, 0.45);
      border: 1px solid var(--border);
      display: grid;
      place-items: center;
      overflow: hidden;
      margin-bottom: 1rem;
    }
    .preview-box img { width: 100%; height: 100%; object-fit: contain; display: none; }
    .preview-placeholder { color: var(--muted); font-size: 0.88rem; text-align: center; padding: 1rem; }

    .result-head { display: flex; justify-content: space-between; align-items: center; gap: 0.75rem; flex-wrap: wrap; }
    .pred-name { font-size: 1.5rem; font-weight: 800; letter-spacing: -0.02em; }
    .badge {
      padding: 0.3rem 0.75rem; border-radius: 999px; font-size: 0.76rem; font-weight: 700;
    }
    .badge.ok { background: var(--ok-bg); color: var(--ok-tx); }
    .badge.warn { background: var(--warn-bg); color: var(--warn-tx); }
    .meta-line { color: var(--muted); font-size: 0.82rem; margin: 0.35rem 0 1rem; }

    .bar-row { display: grid; grid-template-columns: 120px 1fr 48px; align-items: center; gap: 0.65rem; margin: 0.5rem 0; font-size: 0.84rem; }
    .bar-name { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: #e2e8f0; }
    .bar-track { height: 8px; border-radius: 999px; background: rgba(148, 163, 184, 0.16); overflow: hidden; }
    .bar-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, var(--accent), var(--accent-2)); transition: width 0.35s ease; }
    .bar-pct { text-align: right; color: var(--muted); font-variant-numeric: tabular-nums; }

    .stats-bar {
      margin-top: 1.25rem;
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 0.75rem;
    }
    @media (max-width: 640px) { .stats-bar { grid-template-columns: repeat(2, 1fr); } }
    .stat-card {
      background: rgba(17, 24, 39, 0.72);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 0.85rem 1rem;
    }
    .stat-val { font-size: 1.2rem; font-weight: 700; font-variant-numeric: tabular-nums; }
    .stat-lbl { font-size: 0.76rem; color: var(--muted); margin-top: 0.15rem; }

    .spinner {
      width: 24px; height: 24px; border-radius: 50%;
      border: 3px solid rgba(148, 163, 184, 0.25);
      border-top-color: var(--accent-2);
      animation: spin 0.7s linear infinite;
      margin: 0.5rem auto;
    }
    @keyframes spin { to { transform: rotate(360deg); } }
  </style>
</head>
<body>
  <div class="wrap">
    <header class="topbar">
      <div class="brand">
        <div class="logo">G</div>
        <div>
          <h1>GeoShift</h1>
          <p class="tagline">Object recognition that knows when it's not sure</p>
        </div>
      </div>
      <div class="pill-links">
        <span class="status-pill"><span class="dot"></span><span id="modelPill">40 Everyday Objects</span></span>
        <a class="doc-link" href="/docs">API Docs</a>
      </div>
    </header>

    <main class="workspace">
      <section class="panel">
        <p class="panel-title">1. Pick or Drop a Photo</p>

        <label class="dropzone" id="dropzone" for="fileInput">
          <input id="fileInput" type="file" accept="image/*" />
          <div class="drop-icon">📷</div>
          <div class="drop-main">Drop an image here, or click to browse</div>
          <div class="drop-sub">JPG, PNG, or WEBP · Runs instantly on upload</div>
        </label>

        <div class="section-label">
          <span>Confidence Filter</span>
          <span id="modeHint">Skips uncertain guesses</span>
        </div>
        <div class="mode-group" id="modeGroup">
          <button type="button" class="mode-btn" data-cov="0.80">
            <strong>Strict</strong>
            <span>High certainty</span>
          </button>
          <button type="button" class="mode-btn active" data-cov="0.90">
            <strong>Balanced</strong>
            <span>Recommended</span>
          </button>
          <button type="button" class="mode-btn" data-cov="1.00">
            <strong>Full ID Coverage</strong>
            <span>OOD inputs may still be skipped</span>
          </button>
        </div>

        <div id="samplesWrap" style="display:none;">
          <div class="section-label">
            <span>Or tap a sample photo</span>
            <span>Instant test</span>
          </div>
          <div class="sample-grid" id="sampleGrid"></div>
        </div>
      </section>

      <section class="panel">
        <p class="panel-title">2. Prediction</p>
        <div class="preview-box">
          <img id="preview" alt="Selected photo" />
          <div class="preview-placeholder" id="placeholder">
            Choose a sample photo or upload your own to identify the object.
          </div>
        </div>
        <div id="resultArea"></div>
      </section>
    </main>

    <section class="stats-bar">
      <div class="stat-card">
        <div class="stat-val" id="mTotal">0</div>
        <div class="stat-lbl">Photos Analyzed</div>
      </div>
      <div class="stat-card">
        <div class="stat-val" id="mAbstain">0.0%</div>
        <div class="stat-lbl">Marked "Not Sure"</div>
      </div>
      <div class="stat-card">
        <div class="stat-val" id="mConf">0.0%</div>
        <div class="stat-lbl">Avg Confidence</div>
      </div>
      <div class="stat-card">
        <div class="stat-val" id="mLat">0 ms</div>
        <div class="stat-lbl">Response Speed</div>
      </div>
    </section>
  </div>

  <script>
    const fileInput = document.getElementById("fileInput");
    const dropzone = document.getElementById("dropzone");
    const preview = document.getElementById("preview");
    const placeholder = document.getElementById("placeholder");
    const resultArea = document.getElementById("resultArea");
    const modeHint = document.getElementById("modeHint");

    let selectedCoverage = 0.90;
    let reliabilityCurve = [];
    let lastBlob = null;
    let lastFilename = null;

    const hints = {
      "0.80": "Only answers when very confident",
      "0.90": "Skips uncertain guesses",
      "1.00": "Always shows best guess"
    };

    function formatLabel(raw) {
      return raw.replace(/_/g, " ").replace(/\b\w/g, c => c.toUpperCase());
    }

    function thresholdForCoverage(cov) {
      const match = reliabilityCurve.find(p => Math.abs(p.target_coverage - cov) < 1e-4);
      return match ? match.confidence_threshold : null;
    }

    async function refreshStats() {
      try {
        const [mRes, infoRes, relRes] = await Promise.all([
          fetch("/metrics"),
          fetch("/model-info"),
          fetch("/reliability")
        ]);
        if (mRes.ok) {
          const m = await mRes.json();
          document.getElementById("mTotal").textContent = m.total_requests;
          document.getElementById("mAbstain").textContent = (m.abstention_rate * 100).toFixed(1) + "%";
          document.getElementById("mConf").textContent = (m.avg_confidence * 100).toFixed(1) + "%";
          document.getElementById("mLat").textContent = Math.round(m.p95_latency_ms) + " ms";
        }
        if (infoRes.ok) {
          const info = await infoRes.json();
          const friendly = info.backbone === "swin_t" ? "Vision Transformer" : "Vision CNN";
          document.getElementById("modelPill").textContent = `${friendly} · ${info.num_classes} Objects`;
        }
        if (relRes.ok) {
          const rel = await relRes.json();
          reliabilityCurve = rel.curve || [];
        }
      } catch (_) {}
    }

    async function loadSamples() {
      try {
        const res = await fetch("/samples");
        if (!res.ok) return;
        const data = await res.json();
        const samples = data.samples || [];
        if (!samples.length) return;
        const grid = document.getElementById("sampleGrid");
        grid.innerHTML = samples.map((s, idx) => `
          <button type="button" class="sample-tile" data-idx="${idx}" title="Test this photo">
            <img src="/samples/${s.filename}" alt="Sample photo ${idx + 1}" />
          </button>`).join("");
        grid.querySelectorAll(".sample-tile").forEach((btn, idx) => {
          btn.addEventListener("click", async () => {
            grid.querySelectorAll(".sample-tile").forEach(b => b.classList.remove("active"));
            btn.classList.add("active");
            const s = samples[idx];
            const imgUrl = `/samples/${s.filename}`;
            preview.src = imgUrl;
            preview.style.display = "block";
            placeholder.style.display = "none";
            const imgRes = await fetch(imgUrl);
            const blob = await imgRes.blob();
            await runPrediction(blob, s.filename);
          });
        });
        document.getElementById("samplesWrap").style.display = "block";
      } catch (_) {}
    }

    async function runPrediction(blob, filename) {
      lastBlob = blob;
      lastFilename = filename;
      resultArea.innerHTML = `<div class="spinner"></div>`;
      const threshold = thresholdForCoverage(selectedCoverage);
      const query = threshold !== null
        ? `?top_k=5&confidence_threshold=${threshold}`
        : "?top_k=5";
      const formData = new FormData();
      formData.append("file", blob, filename);

      try {
        const res = await fetch(`/predict${query}`, { method: "POST", body: formData });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Could not classify image");

        const badge = data.abstain
          ? `<span class="badge warn">Not Sure — Skipped</span>`
          : `<span class="badge ok">Confident Match</span>`;

        const headline = data.abstain
          ? `Unsure (Top Guess: ${formatLabel(data.predicted_class)})`
          : formatLabel(data.predicted_class);

        const bars = data.top_predictions.map(p => `
          <div class="bar-row">
            <span class="bar-name">${formatLabel(p.label)}</span>
            <div class="bar-track"><div class="bar-fill" style="width:${(p.probability * 100).toFixed(1)}%"></div></div>
            <span class="bar-pct">${(p.probability * 100).toFixed(1)}%</span>
          </div>`).join("");

        resultArea.innerHTML = `
          <div class="result-head">
            <div class="pred-name">${headline}</div>
            ${badge}
          </div>
          <div class="meta-line">Confidence: <strong>${(data.confidence * 100).toFixed(1)}%</strong> · Processed in ${Math.round(data.latency_ms)} ms</div>
          ${bars}`;
        refreshStats();
      } catch (err) {
        resultArea.innerHTML = `<div class="meta-line" style="color:#f87171;">${err.message}</div>`;
      }
    }

    function handleFile(file) {
      if (!file) return;
      document.querySelectorAll(".sample-tile").forEach(b => b.classList.remove("active"));
      preview.src = URL.createObjectURL(file);
      preview.style.display = "block";
      placeholder.style.display = "none";
      runPrediction(file, file.name);
    }

    fileInput.addEventListener("change", () => handleFile(fileInput.files[0]));

    dropzone.addEventListener("dragover", e => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", e => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      handleFile(e.dataTransfer.files[0]);
    });

    document.querySelectorAll(".mode-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".mode-btn").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        selectedCoverage = parseFloat(btn.dataset.cov);
        modeHint.textContent = hints[btn.dataset.cov] || "";
        if (lastBlob) runPrediction(lastBlob, lastFilename);
      });
    });

    refreshStats();
    loadSamples();
  </script>
</body>
</html>
"""


def create_app(
    predictor: GeoShiftPredictor | None = None,
    fold_dir: str | Path | None = None,
    backbone_name: str | None = None,
    target_coverage: float = _INFERENCE_CONFIG["target_coverage"],
    log_path: str | Path | None = DEFAULT_LOG_PATH,
    samples_dir: str | Path | None = DEFAULT_SAMPLES_DIR,
) -> FastAPI:
    """Create a FastAPI app wrapping a GeoShiftPredictor, demo samples, and live monitor."""

    resolved_backbone = backbone_name or os.environ.get(
        "GEOSHIFT_BACKBONE", _MODEL_CONFIG["default_backbone"]
    )
    resolved_target_coverage = float(
        os.environ.get("GEOSHIFT_TARGET_COVERAGE", target_coverage)
    )
    if not 0.0 < resolved_target_coverage <= 1.0:
        raise ValueError("GEOSHIFT_TARGET_COVERAGE must be in (0, 1].")
    heldout_region = os.environ.get(
        "GEOSHIFT_HELDOUT_REGION", _INFERENCE_CONFIG["heldout_region"]
    )
    configured_fold_dir = os.environ.get("GEOSHIFT_FOLD_DIR")
    resolved_fold_dir = Path(
        fold_dir
        or configured_fold_dir
        or DEFAULT_SERVING_DIR / resolved_backbone / f"heldout_{heldout_region}"
    )
    resolved_log_env = os.environ.get("GEOSHIFT_LOG_PATH")
    resolved_log_path = (
        Path(resolved_log_env)
        if resolved_log_env
        else (Path(log_path) if log_path is not None else None)
    )
    resolved_samples_dir = (
        Path(samples_dir) if samples_dir is not None else DEFAULT_SAMPLES_DIR
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if application.state.predictor is None:
            application.state.predictor = GeoShiftPredictor.from_fold_dir(
                fold_dir=resolved_fold_dir,
                backbone_name=resolved_backbone,
                target_coverage=resolved_target_coverage,
            )
            application.state.reliability_curve = _load_reliability_curve(
                resolved_fold_dir
            )
        yield

    application = FastAPI(
        title="GeoShift Inference API",
        version=_INFERENCE_CONFIG["api"]["version"],
        description="Geographic domain-generalization image classifier with calibration, abstention, and monitoring.",
        lifespan=lifespan,
    )
    application.state.predictor = predictor
    application.state.monitor = PredictionMonitor(log_path=resolved_log_path)
    application.state.reliability_curve = (
        _load_reliability_curve(resolved_fold_dir) if predictor is None else []
    )
    application.state.samples_dir = resolved_samples_dir

    @application.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _INDEX_HTML

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            model_loaded=application.state.predictor is not None,
        )

    @application.get("/model-info", response_model=ModelInfoResponse)
    def model_info() -> ModelInfoResponse:
        active_predictor = application.state.predictor
        if active_predictor is None:
            raise HTTPException(status_code=503, detail="Model not loaded.")
        return ModelInfoResponse(**active_predictor.get_model_info())

    @application.get("/reliability")
    def reliability() -> dict[str, Any]:
        return {"curve": application.state.reliability_curve}

    @application.get("/samples")
    def samples() -> dict[str, Any]:
        return {"samples": _load_demo_samples(application.state.samples_dir)}

    @application.get("/samples/{filename}")
    def sample_image(filename: str) -> FileResponse:
        if "/" in filename or "\\" in filename or ".." in filename:
            raise HTTPException(status_code=400, detail="Invalid filename.")
        file_path = application.state.samples_dir / filename
        if not file_path.exists() or not file_path.is_file():
            raise HTTPException(status_code=404, detail="Sample not found.")
        return FileResponse(file_path, media_type="image/jpeg")

    @application.get("/metrics", response_model=MetricsResponse)
    def metrics() -> MetricsResponse:
        return application.state.monitor.snapshot()

    @application.post("/predict", response_model=PredictionResponse)
    async def predict(
        file: UploadFile = File(...),
        top_k: int = Query(default=5, ge=1, le=40),
        confidence_threshold: float | None = Query(default=None, ge=0.0, le=1.0),
    ) -> PredictionResponse:
        active_predictor = application.state.predictor
        if active_predictor is None:
            raise HTTPException(status_code=503, detail="Model not loaded.")

        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        try:
            image = Image.open(io.BytesIO(raw_bytes))
            image.load()
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is not a valid image.",
            ) from exc

        start = time.perf_counter()
        result = active_predictor.predict_image(image, top_k=top_k)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

        effective_threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else result["confidence_threshold"]
        )
        abstain = (
            result["confidence"] < effective_threshold
            if effective_threshold is not None
            else False
        )

        application.state.monitor.record(
            predicted_class=result["predicted_class"],
            confidence=result["confidence"],
            abstain=abstain,
            latency_ms=latency_ms,
        )

        return PredictionResponse(
            predicted_class=result["predicted_class"],
            confidence=result["confidence"],
            abstain=abstain,
            confidence_threshold=effective_threshold,
            temperature=result["temperature"],
            latency_ms=latency_ms,
            top_predictions=result["top_predictions"],
        )

    return application


app = create_app()