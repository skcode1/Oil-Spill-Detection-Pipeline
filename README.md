# SIH26143 — Oil Spill Detection & Vessel Attribution Pipeline

A hybrid neuro-symbolic marine surveillance pipeline that turns Sentinel-1 SAR / optical
satellite imagery into an evidence dossier: where the oil slick is, where it came from
(Lagrangian backtracking), where it is heading (forecasting), and which AIS vessels could
plausibly have released it — with explainable, multi-factor attribution scores instead of a
single opaque guess.

The service layer (`app/services/`) is intentionally not rebuilt between model upgrades:
Stage 1 segmentation, Stage 2 drift, Stage 3 attribution, and Stage 4 briefing all consume
the same deterministic dossier contracts, so stronger open-source weights can be dropped in
without touching the API or route code.

## Repository Structure

```
Oil-Spill-Detection-Pipeline/
├── app/                          # FastAPI service layer
│   ├── __init__.py
│   ├── main.py                   # FastAPI app factory, lifespan, health
│   ├── config.py                 # Pydantic settings loaded from config.yaml
│   ├── errors.py                 # Error envelope and exception classes
│   ├── logging_config.py         # Logging configuration
│   ├── schemas.py                # Pydantic request/response contracts
│   ├── api/
│   │   ├── __init__.py
│   │   ├── deps.py               # Service container and dependency injection
│   │   └── routes.py             # HTTP route handlers
│   └── services/
│       ├── __init__.py
│       ├── age_estimator.py      # Spill age estimation (turbulent spreading law)
│       ├── attribution_service.py# Stage 3: AIS vessel attribution + SAR cross-correlation
│       ├── briefing_service.py   # Stage 4: Gemini 2.5 Flash intelligence narrative
│       ├── detection_service.py  # Stage 1: 5-class SAR segmentation + vectorization
│       ├── drift_service.py      # Stage 2: Lagrangian drift hindcast / forecast
│       ├── geo.py                # Geospatial utilities
│       ├── image_io.py           # SAR image loading and preprocessing
│       ├── incident_store.py     # Incident persistence
│       ├── lookalike_filter.py   # Post-processing false-positive heuristics
│       ├── model_service.py      # Segmentation model wrapper (checkpoint auto-detect)
│       └── pipeline_service.py   # Pipeline orchestration (stages 1-4)
├── src/                          # Research and training scripts
│   ├── ais_pruner.py             # AIS spatio-temporal pruning
│   ├── app.py                    # Legacy API entry (superseded by app/main.py)
│   ├── attribution_engine.py     # Vendor multi-factor attribution scorer
│   ├── cross_match_ais.py        # AIS cross-matching utilities
│   ├── dataset.py                # SAR dataset handling and augmentation
│   ├── detect_and_vectorize.py   # Detection, tiling, and polygon vectorization
│   ├── environment_fetcher.py    # Copernicus Marine / ERA5 metocean fetcher
│   ├── metadata_extractor.py     # GeoTIFF metadata extraction
│   ├── opendrift_engine.py       # OpenDrift physics engine (OpenOil)
│   ├── preprocess.py             # SAR preprocessing and tiling
│   ├── region_registry.py        # Dynamic maritime region registry
│   ├── run_pipeline.py           # Batch pipeline runner
│   ├── simulation_generator.py   # Synthetic AIS / metocean scenario generator
│   ├── split_and_patch.py        # Image tiling utilities
│   └── train.py                  # 5-class DeepLabV3+ training entry point
├── tests/                        # Pytest test suite
│   ├── conftest.py               # Shared fixtures
│   ├── test_api_integration.py   # FastAPI integration tests
│   ├── test_config_and_contracts.py
│   ├── test_dashboard_api_contract.py
│   ├── test_detection_authentic.py
│   ├── test_drift_and_pipeline.py
│   ├── test_model_sanity.py
│   ├── test_production_readiness.py
│   ├── test_scene_pipeline_integration.py
│   ├── test_schemas_and_errors.py
│   └── test_stage4_upgrade.py
├── maritime-surveillance/        # Next.js dashboard consuming the API
│   ├── app/
│   │   ├── page.tsx              # Main dashboard page
│   │   ├── layout.tsx            # Root layout
│   │   └── alerts/page.tsx       # Alerts page
│   └── src/
│       └── SurveillanceMap.tsx   # Leaflet map component (region-agnostic)
├── config.yaml                   # Deployment configuration (all pipeline parameters)
├── pyproject.toml                # Python packaging, dependencies, pytest/ruff config
├── backend/main.py               # Earlier minimal API (superseded by app/main.py)
├── run_benchmark_grid.py         # Benchmark harness
├── scratch_eval_checkpoint.py    # Checkpoint evaluation script
├── stretched.py                  # SAR radiometric stretching utility
├── visualization.py              # Visualization utilities
└── README.md                     # This file
```

## 4-Stage Pipeline Architecture

The pipeline processes a satellite scene through four deterministic stages, with an
optional LLM synthesis layer. Each stage reports its own status (`completed` /
`skipped` / `failed`) so a weak or unavailable stage never hides the rest of the dossier.

```
Sentinel-1 SAR / Optical GeoTIFF
        |
        v
Stage 1: Detection & Lookalike Filtering  (detection_service.py)
        | slick centroid, vertices, polygons
        v
Stage 2: Drift Hindcasting & Forecasting  (drift_service.py)
        | origin point + uncertainty window
        v
Stage 3: AIS Pruning & Vessel Attribution (attribution_service.py)
        | verified evidence dossier JSON
        v
Stage 4: Automated Briefing Generation    (briefing_service.py, optional LLM)
```

### Stage 1 — SAR Detection & Lookalike Filtering

5-class DeepLabV3+ / ResNet-34 segmentation (`segmentation_models_pytorch`) on the
Krestenitis et al. SAR taxonomy:

| Class | Meaning |
|-------|---------|
| 0 | Sea Surface |
| 1 | Oil Spill |
| 2 | Look-Alike |
| 3 | Ship |
| 4 | Land |

- SAR scenes are converted to a 3-channel composite `[VV, VH, VV/VH ratio]`, normalized to `[0, 1]`.
- Sliding-window (512 px, 256 px stride) inference with overlap averaging removes tile seams.
- Class-1 (oil) polygons feed drift and attribution; Class-2 (look-alike) polygons are logged as
  dossier warnings only and never backtracked; Class-3 (ship) polygons within 2 km of a slick are
  flagged as co-located visual candidates ("dark vessel" cue).
- A post-processing lookalike filter applies 9 heuristics across 5 categories (geometry, boundary
  gradient, spatial coherence, scene context, metadata) to classify each detection as `Confirmed`,
  `Lookalike`, or `Unverified`, with per-heuristic indicators and scores.
- `model.confidence_threshold` defaults to `0.90` to keep clean-water scenes free of false slicks.
- Checkpoint architecture is auto-detected at startup (U-Net vs DeepLabV3+), so a legacy 3-class
  checkpoint still loads correctly.

### Stage 2 — Lagrangian Drift Hindcasting & Forecasting

Backtracks the slick to its probable discharge origin and projects its future extent.

- Metocean forcing resolves in strict priority order:
  1. Inline samples supplied in the API payload (`request`)
  2. Per-request `metocean_paths` override (`current_nc` / `wind_nc`, `"netcdf"`)
  3. Per-incident JSON manifest (`environment_json`; overridable via `OILSPILL_METOCEAN_JSON`)
  4. Static `config.yaml` current/wind constants (`"config_fallback"`)
- The active source is reported as `DriftResponse.metocean_source`.
- Live fetch downloads Copernicus Marine surface currents (`uo`, `vo`) and ERA5 10 m winds
  (`u10`, `v10`) centered on the primary slick, enforces CF standard names for OpenDrift's
  `reader_netCDF_CF_generic`, and writes `results/api/{request_id}/metocean/metocean_environment.json`.
- `engine="opendrift"` requires readable NetCDF files (fails loudly with HTTP 502 if unavailable);
  `engine="auto"` uses OpenDrift when available, otherwise falls back to the built-in Lagrangian
  engine.
- `adios` weathering model via `simple-adios`; when unavailable, OpenOil runs with weathering
  disabled (transport-only, clearly flagged).

### Stage 3 — AIS Pruning & Multi-Factor Vessel Attribution

Spatio-temporal filtering of AIS traffic around the drift origin, followed by explainable
multi-factor scoring:

- Temporal window pruning around the estimated release time (±6 hours configurable).
- Spatial bounding-box + Haversine distance pruning around the origin (5 km default buffer).
- Per-vessel feature extraction with weighted scoring:
  - Spatial proximity (30 pts)
  - Temporal alignment (20 pts)
  - Trajectory congruence (10 pts)
  - Kinematic behavior (15 pts)
  - AIS transmission gap anomaly (10 pts)
  - Vessel type risk (5 pts)
- SAR visual cross-correlation: AIS vessels whose position at satellite acquisition time falls
  within 0.75 km of a co-located SAR ship polygon receive a visual confirmation boost
  (`visual_sar_boost_pts`, up to 25 pts × SAR confidence) and the `VISUALLY_CONFIRMED_AT_SLICK`
  evidence flag.
- Dark-vessel alerting: SAR-detected ships near a slick with no matching AIS transponder within
  the time window are emitted as `dark_vessel_alerts`.
- **No synthetic fallback**: when no real AIS pings intersect the envelope, attribution returns
  `candidates: []` with a `zero_ais_candidates_in_envelope` warning. Fabricating culprit vessels is
  hard-blocked via `attribution.allow_synthetic_ais: false` (enforced at FastAPI startup with
  `RuntimeError`).

### Stage 4 — Automated Briefing Generation (Optional LLM)

Google Gemini 2.5 Flash operates strictly downstream of Stage 3 as a read-only analyst that
converts the verified dossier JSON into an NTRO intelligence narrative.

- Input: sanitized dossier JSON (`IntelligenceBriefing` schema); never raw GeoTIFFs or coordinate math.
- Output: `executive_summary`, `primary_suspect_rationale`, `environmental_risk_level`,
  `recommended_next_actions`, and `status` (`completed` | `skipped`).
- Opt-in via `generate_briefing=true`; never blocks the dossier — when `GEMINI_API_KEY` is unset or
  the call fails, the response reports `status="skipped"`.
- Endpoint: `POST /api/v1/briefing`.

### Frontend Integration

The Next.js dashboard (`maritime-surveillance/`) consumes the API and renders slick polygons,
suspect vessel trajectories, and stage status on a Leaflet map:

- Region-agnostic: HUD label and default center (`[20.0, 0.0]`) are driven by incident metadata
  and fall back to neutral "Open Ocean" values.
- `map.fitBounds()` automatically frames each satellite scene, slick polygons, drift trajectory,
  and AIS tracks when a new dossier arrives.
- Keyless basemaps: OpenStreetMap Standard, ESRI Satellite Imagery, Tactical Night Mode.

## Installation & Configuration

### Python Environment

```bash
python -m venv venv
source venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu \
  "torch==2.14.0" "torchvision==0.29.0"
pip install -e .
```

`pyproject.toml` pins all runtime dependencies, including `fastapi`, `uvicorn`, `rasterio`,
`shapely`, `opendrift`, `segmentation-models-pytorch`, `xarray`, `netCDF4`, and `pydantic`.

### Optional Live Metocean (Copernicus + ERA5)

```bash
pip install copernicusmarine cdsapi xarray netCDF4
copernicusmarine login              # saves credentials to ~/.copernicusmarine/
# ~/.cdsapirc:
#   url: https://copernicus.eu
#   key: YOUR_PERSONAL_ACCESS_TOKEN
```

`copernicusmarine` and `cdsapi` are imported lazily, so the package imports cleanly without them;
live fetch then degrades to `config_fallback`.

### Optional LLM Briefing (Gemini 2.5 Flash)

```bash
pip install google-genai
export GEMINI_API_KEY=...
```

### Configuration (`config.yaml`)

All pipeline parameters live in `config.yaml`. Key sections:

| Section | Key parameters |
|---------|---------------|
| `model` | `architecture: deeplabv3plus`, `encoder: resnet34`, `classes: 3` (legacy) / `5` (Krestenitis), `confidence_threshold: 0.90`, `input_size: [512, 512]` |
| `inference` | `tile_size: 512`, `stride: 256`, `min_spill_area_pixels: 50`, `min_slick_area_km2: 0.05`, `ship_buffer_km: 2.0` |
| `lookalike_filter` | `enabled: true`, `heuristic_threshold_count: 3`, `min_confirmed_area_px: 50.0`, `max_confirmed_elongation: 8.0` |
| `ais` | `time_window_hours: 6`, `buffer_distance_m: 5000`, `default_csv: data/processed/simulated_ais_traffic.csv` |
| `attribution` | `weights` (proximity/temporal/trajectory/kinematics/ais_gaps/vessel_type), `allow_synthetic_ais: false`, `discharge_speed_band: [1.5, 6.0]` |
| `pipeline` | `hindcast_hours: 24`, `time_step_minutes: 15`, `particles: 2000`, `oil_type: "GENERIC MEDIUM CRUDE"` |
| `metocean` | `wind_drift_factor: 0.032`, `weathering_model: adios`, `fetch_timeout_sec: 25.0`, `current_nc`, `wind_nc`, `environment_json` |
| `briefing` | `enabled: true`, `model: gemini-2.5-flash`, `temperature: 0.1`, `timeout_sec: 30.0`, `api_key_env: GEMINI_API_KEY` |
| `api` | `title`, `version`, `host: 0.0.0.0`, `port: 8000`, `cors_origins`, `max_upload_mb: 200` |
| `regions` | Dynamic maritime region registry (Strait of Malacca, Persian Gulf TSS, Singapore Strait, English Channel TSS, Gulf of Guinea) |

### Environment Overrides

| Variable | Purpose |
|----------|---------|
| `OILSPILL_MODEL_PATH` | Segmentation checkpoint path |
| `OILSPILL_OUTPUT_DIR` | Output artifacts directory |
| `OILSPILL_AIS_CSV` | Default AIS CSV source |
| `OILSPILL_AUTHENTIC_TEST_DIR` | Authentic test corpus root |
| `OILSPILL_DEVICE` | Torch device (`cpu`, `cuda`, `auto`) |
| `OILSPILL_TILE_BATCH` | Inference tile batch size |
| `OILSPILL_PORT` | FastAPI bind port |
| `OILSPILL_CORS_ORIGINS` | CORS allowed origins |
| `OILSPILL_METOCEAN_JSON` | Override metocean manifest path |
| `OILSPILL_METOCEAN_FETCH_TIMEOUT_SEC` | Live fetch wall-clock cap (seconds) |
| `OILSPILL_BRIEFING_TIMEOUT_SEC` | Gemini call timeout (seconds) |
| `OILSPILL_GEMINI_API_KEY` | Gemini API key |
| `OILSPILL_MAX_UPLOAD_BYTES` | Upload size cap in bytes |
| `OILSPILL_MAX_STEPS` / `OILSPILL_MAX_ENDPOINTS` | Drift integration / payload caps |
| `OILSPILL_TEST_DOWNSCALE` / `OILSPILL_TEST_SCENES_PER_CLASS` | Test-suite speed controls |

## Usage & API Reference

### Running the API

```bash
source venv/bin/activate
uvicorn app.main:app --reload
```

- Swagger UI: `http://127.0.0.1:8000/docs`
- OpenAPI schema: `http://127.0.0.1:8000/openapi.json`
- Health check: `GET http://127.0.0.1:8000/api/v1/health`

### Endpoints (all under `/api/v1`)

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/` | Service index and endpoint map |
| `GET` | `/health` | Model/device/checkpoint info, path readiness, warnings |
| `GET` | `/regions` | Configured search regions and defaults |
| `POST` | `/pipeline` | Full dossier for a server-side scene |
| `POST` | `/pipeline/upload` | Full dossier with multipart scene upload |
| `POST` | `/drift/hindcast` | Backtrace a slick/point to probable origin |
| `POST` | `/drift/forecast` | Forward-drift a slick/point into the future |
| `POST` | `/briefing` | Synthesize NTRO intelligence narrative from a dossier |

### Pipeline Options

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `path` | string | — | Server-side scene path |
| `drift_duration_hours` | float | 24 | Hindcast window length |
| `forecast_duration_hours` | float | 12 | Forecast window length |
| `ais_csv_path` | string | — | AIS CSV source (falls back to `ais.default_csv`) |
| `fetch_live_metocean` | bool | `false` | Download live Copernicus + ERA5 before drift |
| `strict_metocean` | bool | `false` | Reject `config_fallback` with HTTP 502 |
| `generate_briefing` | bool | `false` | Ask Gemini for an NTRO narrative |
| `run_drift` / `run_forecast` / `run_attribution` | bool | `true` | Enable/disable individual stages |
| `engine` | string | `auto` | `auto` \| `lagrangian` \| `opendrift` |
| `weights` | object | — | Per-factor attribution score weights |
| `temporal_window_hours` | float | — | AIS temporal window override |

### Example Commands

Full dossier for a scene already on the server:

```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/pipeline \
  -H 'Content-Type: application/json' \
  -d '{"path": "data/raw/scene.tif",
       "drift_duration_hours": 24,
       "forecast_duration_hours": 12,
       "ais_csv_path": "data/raw/ais_data.csv",
       "fetch_live_metocean": true,
       "generate_briefing": true}' | jq '.stages, .briefing'
```

Upload a scene and skip attribution:

```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/pipeline/upload \
  -F 'file=@data/raw/scene.tif' \
  -F 'options={"run_attribution": false}' | jq '.detection.slicks | length'
```

Backtrace a point to a probable discharge location:

```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/drift/hindcast \
  -H 'Content-Type: application/json' \
  -d '{"source": {"source_lon": 2.01, "source_lat": 50.01, "source_radius_m": 1500},
       "start_time_utc": "2026-05-01T00:00:00Z",
       "duration_hours": 24,
       "engine": "lagrangian"}' | jq '{origin_lon, origin_lat, drift_bearing_deg}'
```

Generate an NTRO briefing from an existing dossier:

```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/briefing \
  -H 'Content-Type: application/json' \
  -d '{"dossier": {"detection": {...}, "drift": {...}, "attribution": {...}}}' \
  | jq '.executive_summary'
```

### Error Handling

Every failure uses a single envelope:
`{"error": {"code": "...", "message": "...", "details": ..., "request_id": "..."}}`

| Status | `error.code` | Typical cause |
|--------|--------------|---------------|
| 400 | `invalid_input` / `invalid_image` / `invalid_ais_source` | Malformed options, empty upload, unreadable scene, unparsable AIS |
| 404 | `artifact_not_found` | Scene, AIS, or NetCDF path missing on server |
| 422 | `validation_error` | Schema violation (e.g., `duration_hours <= 0`, attribution without AIS source) |
| 502 | `drift_engine_failure` | Explicit `opendrift` with unreadable NetCDF |
| 503 | `model_unavailable` | Segmentation checkpoint cannot be loaded |
| 500 | `internal_error` | Unexpected failure (logged with request ID) |

Every response carries `X-Request-Id` and `X-Process-Time-Ms` headers.

## Model Checkpoint & Training

The shipped `models/oil_spill_segmentation_model.pth.bak` is the last sane checkpoint
(3-class U-Net); `config.yaml` points at it. To train a 5-class DeepLabV3+ on the
Krestenitis SAR dataset:

```bash
source venv/bin/activate
python src/train.py \
  --data-root data/raw/SAR_training \
  --epochs 40 --batch-size 8 --learning-rate 3e-4 \
  --save-to models/sar_5class_deeplabv3p_resnet34.pt
```

For hard-negative fine-tuning on lookalike misclassifications:

```bash
python src/train.py \
  --hard-negative-finetune models/sar_5class_deeplabv3p_resnet34.pt \
  --data-root data/raw/SAR_training
```

Training uses a hybrid Cross-Entropy + Dice loss with per-class IoU tracking; the best
checkpoint is selected on Oil Spill IoU. Class weights emphasize Oil (3.0), Look-Alike
(2.0), and Ship (3.5).

**Threshold calibration**: `0.90` is the false-slick-free operating point for clean-water
scenes (0 false pixels at 0.90 vs ~85k at 0.50).

**Known model gap**: the look-alike class is not yet fully separated — biogenic films and
wind slicks can produce confidently-labelled oil pixels at some thresholds. The lookalike
post-processing filter mitigates this without requiring model retraining.

## Testing & CI/CD

### Running Tests

```bash
source venv/bin/activate
pytest tests/ -q -k "not native"
```

The suite uses `pytest` with `pytest-timeout` (600s per test). Fast tests stub only the
pipeline service while exercising the real drift engine, error handlers, multipart parsing,
and OpenAPI generation. Integration tests use synthetic scenes plus temporary artifact
directories.

For the authentic corpus evaluation (requires real checkpoint and test data):

```bash
export OILSPILL_TEST_DOWNSCALE=8
export OILSPILL_TEST_SCENES_PER_CLASS=3
pytest tests/ -v -m "not slow"
```

### Linting

```bash
pip install "ruff==0.14.13"
ruff check app tests src
ruff format --check app tests
```

### GitHub Actions CI (`.github/workflows/ci.yml`)

Two jobs run on every push and pull request:

1. **lint-and-unit** — Installs CPU Torch + test deps, runs `ruff check` and `ruff format --check`,
   then executes config/contract/schema unit tests.
2. **authentic-evaluation** — Runs after lint succeeds; verifies the checkpoint and authentic
   corpus are present (LFS), then runs the full fast test suite with downscale and scene
   limits for speed.

## Security & Known Mitigations

| Risk | Severity | Mitigation |
|------|----------|------------|
| Live metocean fetch hangs or leaks credentials | High | `fetch_timeout_sec` wall-clock cap; credentials in `~/.copernicusmarine` / `~/.cdsapirc` (never in code); lazy imports degrade to `config_fallback` |
| Gemini API key exposure | High | Read from `GEMINI_API_KEY` env only; never logged or returned; never embedded in prompts/responses |
| Prompt injection via dossier | Medium | Dossier is deterministic JSON produced by the pipeline; model instructed not to invent coordinates/scores; output schema-enforced via `response_schema` |
| Malformed metocean manifest | Medium | Parse failures caught and degrade to `config_fallback` with warning; never 5xx the request |
| Explicit `engine=opendrift` with missing NetCDF | Medium | Fails loudly with HTTP 502 instead of silently falling back |
| Large SAR uploads | Medium | `max_upload_mb` cap (`OILSPILL_MAX_UPLOAD_BYTES`); oversized uploads rejected before inference |
| Model checkpoint mismatch | Medium | `model_service` auto-detects checkpoint architecture and infers class count from the segmentation head |
| In-memory upload georeferencing lost | Low | `load_scene_from_bytes` preserves embedded GeoTIFF transform/CRS via `rasterio.MemoryFile` (best-effort) |

### Operational Notes

- Run `copernicusmarine login` and configure `~/.cdsapirc` before enabling live metocean fetch.
- Set `GEMINI_API_KEY` to enable the briefing stage; omit it to run fully deterministic.
- `OILSPILL_METOCEAN_JSON` overrides the manifest path; set it empty to disable manifest use.
- No synthetic AIS tracks are ever fabricated: `attribution.allow_synthetic_ais` is `false` by
  default and raising it to `true` triggers a `RuntimeError` at FastAPI startup.
