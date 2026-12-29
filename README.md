# Penmanshiel · live turbine anomaly monitor · Omega × NVIDIA Nemotron

Fork of [`archetypeai-wind-turbine-demo`](https://github.com/archetypeai/archetypeai-wind-turbine-demo) that adds **NVIDIA Nemotron fault briefs** (with a toggle to compare against Newton C 2.6). Newton Omega + local KNN still decide healthy / fault; when a turbine is committed to `fault`, Nemotron (NVIDIA hosted API, default `nvidia/nemotron-3.5-super-vl-120b-a12b`) gets the flagged window's SCADA statistics next to the healthy peer's over the same hours and returns a short brief — what changed, the likely cause, what to check — shown under the fault entry in the anomaly feed. See [NVIDIA Nemotron fault briefs](#nvidia-nemotron-fault-briefs).

![Anomaly feed with an NVIDIA Nemotron brief under WT09's Oct 17 fault: 78 kW vs WT01's 516 kW, pitch 57° (feathered), stopped 13.2 h in wind — suggests a pitch-system fault or safety trip, with three checks](images/wind-turbine-nemotron-brief.png)

*Recorded with an earlier version of the demo (Omega 1.4, a longer replay). The current replay starts on Oct 25, so this WT09 event isn't in it.*

A side-by-side live demo of [Archetype AI's Newton](https://www.archetypeai.io/) **Inference API** classifying real wind-turbine SCADA telemetry. Five weeks of data from the Penmanshiel wind farm are replayed at hourly cadence in the browser; each ~21-hour window is embedded by Newton Omega 1.5 (one query per window, all four channels) and scored by a **local KNN** against an n-shot library of `healthy` / `fault` reference windows. The verdicts drive the per-turbine state, the anomaly feed, and the SVG blade colours in real time.

**All classification — every state badge, every anomaly feed entry, every blade colour — comes from Newton.** There is no local heuristic; the Flask backend is a thin replay-streamer plus a background Omega classifier (built on the official `archetypeai` Python client). The only other model writes the fault briefs and never changes a verdict: NVIDIA Nemotron by default, or Newton C 2.6 via the feed's toggle.

The dataset features a documented frequency-converter outage on **WT01** in early November 2019. Its healthy peer **WT09** runs the same hardware on the same hill in the same minute-by-minute wind. The demo invites you to watch Newton find the difference.

## What the app does

- **Replays** 888 hourly SCADA ticks (2019-10-25 → 2019-12-01) for WT01 + WT09 over an SSE stream, driven by a **Start / Stop** control.
- **Classifies each 128-sample (~21 h) window** — the four signal channels are embedded together by Newton Omega 1.5 (one session query per window) and scored by a local KNN against the n-shot library (see [Architecture](#architecture)).
- **Runs the classifier in a background thread** and drains `newton_prediction` verdicts onto the SSE stream (21 windows per turbine), paced to the replay timeline so a verdict surfaces as the playhead reaches its window.
- **Emits debounced anomaly events** on strong-majority verdict transitions (`fault` ↔ `healthy`) — see [Anomaly logic](#anomaly-logic) for the why.
- **Renders the dashboard** in the Archetype AI design system (Geist sans + Geist Mono, OKLCH palette, 2 px radii, FlatLogItem-style feed). Following [`agent-skills/DESIGN.md`](https://github.com/archetypeai/agent-skills/blob/main/DESIGN.md) — see [`templates/index.html`](templates/index.html) and [`static/style.css`](static/style.css).

## Dataset

Loaded from `./data/`. The full Penmanshiel release (~2 GB, not committed) is published by Cubico Sustainable Investments on Zenodo via Greenbyte — 14 turbines on the Scottish-Borders site, 2019 calendar-year SCADA at 10-minute cadence, status logs, grid-meter time-series, and PMU readings.

The demo needs (all in the WT01–10 SCADA zip):
- `data/Penmanshiel_WT_static.csv` — turbine metadata (Senvion MM82, 2,050 kW rated, 82 m rotor)
- **WT01 + WT09** full-year 10-minute SCADA — the two turbines replayed live
- **WT05 + WT06** full-year 10-minute SCADA — the n-shot reference turbines (fault outage / autumn-healthy)

The replay window (Oct 25 → Dec 1, about 5,300 rows per turbine) is a slice of those CSVs. The n-shot references are **leakage-free** — they share no turbine-and-time with what we classify, so WT01's November fault is genuinely *unseen* (`_build_library()` asserts this before building):

| Class | Source | Window | Why disjoint from the live data |
|---|---|---|---|
| `healthy` | WT09 | 2019-07-01 → 2019-07-22 | summer — a different time than the live window |
| `healthy` | WT06 | 2019-10-01 → 2019-10-22 | a different turbine (autumn baseline → matches the live season) |
| `fault` | WT05 | 2019-03-08 06:00 → 03-10 00:00 | a different turbine's sustained ~36 h frequency-converter outage |

Per the [`atai-newton-omega-inference-api`](https://github.com/archetypeai/agent-skills/tree/main/skills/atai-newton-omega-inference-api) skill, every window is z-scored per channel with a global scaler fit on the reference pool, so the library and live windows share one reference frame. Healthy windows are capped to balance the KNN vote against the fewer fault windows. **Why cross-turbine for `fault`:** WT01's only 2019 fault is the November event we replay — using it as the reference would be leakage, so the fault class is learned from WT05's *same-type* outage instead, and detecting WT01's is genuine generalization.

### Fetching the data

The dataset lives on Zenodo — either [record 16807304](https://zenodo.org/records/16807304) (newer; also mirrored on [HLRS WindLab](https://windlab.hlrs.de/dataset/zenodo-16807304/resource/b16ea689-f8ca-4873-bf19-81110daf191c)) or [record 5946808](https://zenodo.org/records/5946808) (the original release). Both contain the same WT01–15 Penmanshiel SCADA at 10-minute cadence; the filenames and directory layout below are identical between the two — substitute either record number into the URLs. License: CC-BY-4.0.

You need **two files** for this demo — the SCADA zip that contains WT01 and WT09, plus the static metadata:

```bash
mkdir -p data && cd data

# WT01-10 2019 SCADA (~470 MB zipped, ~1.4 GB extracted; includes WT01 + WT09)
wget https://zenodo.org/api/records/16807304/files/Penmanshiel_SCADA_2019_WT01-10_3112.zip/content \
    -O Penmanshiel_SCADA_2019_WT01-10_3112.zip
# The zip has no top-level folder — extract into the one data_loader expects.
unzip Penmanshiel_SCADA_2019_WT01-10_3112.zip -d Penmanshiel_SCADA_2019_WT01-10_3112
rm Penmanshiel_SCADA_2019_WT01-10_3112.zip

# Static metadata (rated power, hub height, lat/long, etc.)
wget https://zenodo.org/api/records/16807304/files/Penmanshiel_WT_static.csv/content \
    -O Penmanshiel_WT_static.csv

cd ..
```

After extraction your `data/` directory should look like:

```
data/
├── Penmanshiel_WT_static.csv
└── Penmanshiel_SCADA_2019_WT01-10_3112/
    ├── Turbine_Data_Penmanshiel_01_2019-01-01_-_2020-01-01_1042.csv  # WT01 (faulty)
    ├── Turbine_Data_Penmanshiel_09_2019-01-01_-_2020-01-01_1049.csv  # WT09 (healthy peer)
    ├── Turbine_Data_Penmanshiel_02_2019-01-01_-_2020-01-01_1043.csv
    ├── Status_Penmanshiel_01_…csv
    └── … (other turbines and status logs, not used by the demo)
```

At runtime the demo reads only the **WT01** and **WT09** turbine-data CSVs plus the static metadata. The **WT05** and **WT06** CSVs are read once by `build_library.py` to embed the n-shot reference windows (all four turbines are in the same WT01–10 zip). The remaining files in the zip (WT02, WT04, WT07, WT08, WT10, status logs) are harmless extras — `data_loader.discover_turbines()` enumerates whatever is present.

**Optional extras**, not needed for the demo:
- `Penmanshiel_SCADA_2019_WT11-15_3117.zip` — WT11–15 2019 SCADA.
- `Penmanshiel_WT_dataSignalMapping.xlsx` — column-name reference for the SCADA exports.

## Setup

Requires Python 3.11+ (Archetype AI SDK needs ≥ 3.10), Archetype AI API credentials, an NVIDIA API key for the briefs (optional — create one at https://build.nvidia.com/settings/api-keys), and the Penmanshiel dataset.

```bash
# Clone
git clone https://github.com/archetypeai/archetypeai-wind-turbine-demo-nemotron.git
cd archetypeai-wind-turbine-demo-nemotron

# Fetch the dataset (see above) into ./data/

# Credentials
cp .env.example .env
# Edit .env with your ATAI_API_KEY, ATAI_API_ENDPOINT and NVIDIA_API_KEY (nvapi-…, build.nvidia.com)
# Optional: NEMOTRON_MODEL (default nvidia/nemotron-3.5-super-vl-120b-a12b)

# Virtual env — use whichever python3 you have (verified on 3.12 and 3.14).
# No `activate` step: every command below calls .venv/bin/ explicitly.
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Precompute the n-shot reference library once (writes library.json)
.venv/bin/python build_library.py

# Run
.venv/bin/python app.py
open http://127.0.0.1:5050/
```

`build_library.py` embeds the static reference windows offline and saves them to
`library.json`, so the app loads them instantly at runtime instead of re-embedding
on every cold start. If `library.json` is missing (or you change a reference window /
window size / model), the app rebuilds it live on the first **Start** — and you can
re-run `build_library.py` to refresh the file. With the library precomputed, runtime
only needs the **WT01 + WT09** data; the reference turbines (WT05, WT06) are only read
when building the library.

**Free trial:** the free trial also serves Newton Omega 1.5, so classification and Nemotron briefs work there with `ATAI_API_ENDPOINT=https://try.archetypeai.app/api`. Newton C 2.6 briefs need a production account.

**Nemotron models get retired or stop being served to an account** (a 404 or 410 in the brief's error). Pick a current one at https://build.nvidia.com and set `NEMOTRON_MODEL`.

Offline tests: `.venv/bin/pip install pytest && .venv/bin/python -m pytest`.

Press **Start** to begin the replay (and **Stop** to end it). The library load is
near-instant, so classification begins right away.

## Using the UI

- **Top bar**: Archetype AI wordmark · title · live `Building reference library…` / `Newton analysing` / `Newton complete` status pill · connection-state dot (`idle` → `streaming` → `ready`) · **How it works** button (opens a diagram of the offline library, per-window classification and fault-brief flows) · **Start / Stop** button.
- **Timeline strip**: simulated date range with a cursor that advances per tick; `t-now` mono readout on the right.
- **Per-turbine panel** (left and right of the feed):
  - `ANALYSING` / `HEALTHY` / `FAULT` state badge (driven by Newton's *debounced* state).
  - `NEWTON {class} {H/F · X/Y}` verdict badge — updates the vote counter on every prediction, but the colour/pulse only flips on strong-majority verdicts (filters out close 3-2 KNN ties).
  - Animated SVG turbine — rotor spin tracks measured RPM; blade colour mirrors the panel state.
  - Numeric stat row (Power / Wind / Rotor RPM / Pitch / Gear oil) in mono with current-window values.
  - Rolling 96-tick power + wind sparkline.
- **Anomaly feed** (centre column): strong-majority state transitions ("Detected: fault classification", "Recovered: now healthy") with the window range and timestamp. Single 3-2 KNN flickers are intentionally suppressed.
  - Each fault entry gets a **fault brief** — "Analysing window vs. healthy peer…" while it runs, then the observation, likely cause and 2–3 checks.
  - Each fault is briefed by **both** models in parallel. The **Nemotron / Newton C** toggle in the feed header picks which brief every fault row shows (NVIDIA Nemotron by default) — switching never refetches.
- **Omega embeddings panel** (under the grid, collapsed by default): a 2D projection of the embedding space per turbine — see [Embedding panel](#embedding-panel).

## Architecture

The app opens one Inference API session on `omega-embedding` (Newton Omega 1.5) with its window size set to the demo's 128 rows, then embeds each window with one query carrying all four channels. Classification is a plain k-nearest-neighbour vote against an in-memory reference library — entirely on our side. This is the [`atai-newton-omega-inference-api`](https://github.com/archetypeai/agent-skills/tree/main/skills/atai-newton-omega-inference-api) skill's pattern.

```mermaid
flowchart TB
    subgraph offline["Offline, once · build_library.py"]
        direction LR
        ref["Reference windows<br/>WT05 fault · WT06/WT09 healthy"] --> zs1["z-score<br/>global scaler"]
        zs1 --> emb1[["Omega 1.5 session<br/>one query, 4 channels"]]
        emb1 --> lib[("library.json<br/>4×768-d vectors + labels")]
    end

    subgraph live["Per window · BackgroundClassifier"]
        direction LR
        slice["WT01 / WT09 slice<br/>128 rows ≈ 21 h"] --> zs2["z-score<br/>same scaler"]
        zs2 --> emb2[["Omega 1.5 session<br/>one query, 4 channels"]]
        emb2 --> knn["KNN k=5<br/>class + votes"]
    end

    subgraph app["app.py"]
        direction LR
        anom["Strong-margin<br/>state change → anomaly"] -->|"to = fault"| brief[["Fault brief · POST /api/brief<br/>NVIDIA Nemotron or Newton C 2.6<br/>window vs. healthy peer"]]
    end

    lib --> knn
    knn --> anom
    ui(["Browser via SSE<br/>verdicts · anomalies · briefs"])
    knn --> ui
    anom --> ui
    brief -->|"observation · cause · checks"| ui
```

### How it works

1. **Build the library once, offline** (`build_library.py` → `save_library`). The curated reference windows (table above) are sliced, z-scored with a single global scaler fit on the reference pool, embedded (all four channels in one query, returned as one 3072-value vector per window) — then persisted to `library.json` with the scaler and a config fingerprint. Healthy windows are capped (`HEALTHY_CAP`) so the KNN vote isn't swamped by the larger healthy class. `_assert_disjoint()` runs first and raises if any reference window overlaps the live turbines/time — leakage fails loudly rather than silently inflating accuracy. At runtime `_build_library()` loads `library.json` instantly (no embed calls); if it's missing or the fingerprint changed, it rebuilds live. This is the [`atai-newton-omega-model-data-prep`](https://github.com/archetypeai/agent-skills/tree/main/skills/atai-newton-omega-model-data-prep) offline/runtime split.
2. **Classify in the background** (`BackgroundClassifier`). A worker thread walks both live turbines' replay windows, embeds each the same way, runs `_knn(vec, library, k=KNN_K)`, and pushes `newton_prediction` events (with `class`, `votes`, and a `tick_index` mapping the window onto the replay timeline) onto a queue. `app.py` drains that queue and *releases* each prediction when the visible timeline reaches its `tick_index`, so predictions stay aligned with the scrubbing playhead.
3. **One session query per window, with retries** (`_embed_window`). All four channels go in a single request. A `success: false` response or a wrong-sized vector counts as a failure and is retried up to `OMEGA_RETRIES` times, opening a new session first if the old one has ended. An `atexit` hook cancels the session, since an organization may hold at most 16 open sessions on the model.

All of this lives in [`newton_client.py`](newton_client.py); the official [`archetypeai`](https://pypi.org/project/archetypeai/) Python client makes the session calls via `client.requests_post`.

## NVIDIA Nemotron fault briefs

For every non-silent anomaly whose new state is `fault`, the browser calls `POST /api/brief` twice **at the same time** — once with `model: "nemotron"`, once with `model: "newton"` (Newton C 2.6) — with the turbine, window and KNN votes. The replay stream never waits on either. Both results are kept in the page; the feed's toggle only chooses which one each fault row shows. `app.py` caches each brief per (model, turbine, window). `nemotron_client.py`:

1. **Summarises both turbines over the flagged window** at 10-minute cadence — mean / min / max for wind, power, rotor RPM, pitch, gear-oil and generator-bearing temperature, grid frequency — plus hours with wind above cut-in (4 m/s) and hours *stopped in wind* (power ≤ 10 kW above cut-in).
2. **Calls the selected model** with the same prompt, asking for JSON: `observation`, `likely_cause`, `checks[]`.
   - **Nemotron:** `https://integrate.api.nvidia.com/v1/chat/completions`, reasoning off (`chat_template_kwargs: {enable_thinking: false}`).
   - **Newton C 2.6:** `newton-c-2.6` on Archetype's `POST /api/inference/query`, with the prompt in `instruction_prompt`.
   - **Timing (API only, not shown in the UI):** the call is timed alone — after the SCADA statistics, before parsing — and returned as `latency_ms`; a cached brief keeps the time of the call that produced it. Measured on production (2026-12-29) on WT01's Nov 2 window: Nemotron 2.8 s, Newton C 2.6 1.7 s. Both cite feathered pitch and a stopped rotor, and suggest a turbine-side trip rather than a grid outage.
3. **Validates** the reply has all three fields before it reaches the UI; on failure the endpoint returns an error and the row says the model was unavailable for that window.

Neither model sees the turbine status logs, so the cause named is inferred from SCADA alone and is framed as a hypothesis for the operator. Without `NVIDIA_API_KEY` in `.env`, Nemotron briefs show as unavailable; switch the toggle to Newton C, which uses the Archetype key the demo already needs.

## Anomaly logic

KNN on a small n-shot library returns the occasional split (4-1, 3-2) vote on borderline windows. The demo treats a verdict as **strong** only when the winning class leads the runner-up by ≥ `STRONG_MARGIN` votes (with `k=5`: 5-0 or 4-1 qualify; 3-2 doesn't). `app.py:_anomaly_from` commits a state change — and fires an anomaly entry — only on the first strong verdict in a new direction; weak verdicts update the vote counter but don't flip the panel. The per-panel verdict badge surfaces the raw votes so users can see *why* each decision fired.

Validated on held-out windows (none in the library): WT01's November fault is detected as it develops — the onset window still reads healthy, then flips to fault.

WT09, the healthy peer, raises no alerts in this replay. It isn't fault-free all year: its status log records a ~23 h stop starting 2019-10-17 13:29 (*Charging circuit pitch*), before the replay starts. An earlier version of this demo, on Omega 1.4 and a longer replay, flagged that stop; Omega 1.5 doesn't.

## Embedding panel

Click **Omega embeddings · 2D projection** under the grid to expand it. One scatter per turbine, both in the same coordinates:

![Embedding panel: WT01's live trail jumps to the fault reference cluster during the November fault and returns; WT09 stays in the healthy region](images/wind-turbine-embedding-panel.png)

- **Bright ringed dots** — the n-shot library KNN votes against (green = healthy, red = fault).
- **Trail** — the turbine's live windows in replay order, each dot coloured by its KNN verdict, the latest one ringed. Hover a dot for its window.

`projections.py` fits PCA-2 once on the library vectors (numpy SVD, ~30 ms); every `newton_prediction` carries the live window's `coords` through the same axes. PCA only, unlike the SWaT demo's PCA / UMAP toggle: with 26 library points UMAP's layout says little, and t-SNE can't place new points without refitting.

## API surface

| Endpoint | What it returns |
|---|---|
| `GET /` | The dashboard UI |
| `GET /api/scada/<wt_id>` | Downsampled SCADA series for a single turbine (JSON, debug aid) |
| `GET /api/replay?tps=N` | SSE stream: `meta`, `newton_status`, `tick`, `newton_prediction` (with PCA `coords`), `anomaly` (with `votes`), `complete` |
| `GET /api/projections` | PCA-2 library coords for the embedding panel: `{library: [{x, y, label}], explained, loo_accuracy, k}` |
| `POST /api/brief` | Fault brief for one window: `{turbine, window_start, window_end, votes, model: "nemotron" \| "newton"}` → `{observation, likely_cause, checks, model, latency_ms, cached}` |

`tps` (ticks/sec) clamps to `[1, 200]`; the replay duration scales linearly with it. The UI requests a fixed `tps=15` (the Start button) for a steady ~2.5-minute replay, but the endpoint accepts any value. The background classifier runs ahead of the playhead; `app.py` buffers its predictions and releases each one as the visible timeline reaches its `tick_index`, so predictions stay aligned with playback at any speed.

## Project layout

```
app.py                         # Flask + SSE; tick loop; prediction release + anomaly synth; /api/brief, /api/projections
nemotron_client.py             # Window stats vs. peer → fault brief from NVIDIA Nemotron or Newton C 2.6 (JSON)
build_library.py               # Offline: embed reference windows → library.json (run once)
library.json                   # Precomputed n-shot library (scaler + vectors + fingerprint)
newton_client.py               # Omega 1.5 session + local KNN:
                               #   _get_client, ensure_scaler, _scale_frame,
                               #   _get_session / _embed_window (Inference API),
                               #   _knn, save_library / _load_library,
                               #   _build_library (disk → live fallback),
                               #   BackgroundClassifier (worker thread),
                               #   replay_events (pure SCADA tick streamer)
projections.py                 # PCA-2 of the library + leave-one-out KNN accuracy (embedding panel)
data_loader.py                 # CSV reader, window slicing, hourly downsampling
templates/index.html           # Topbar + timeline + 3-column grid
templates/_turbine_card.html   # Reusable panel: state badge, SVG, stats, spark
templates/_how_it_works.html   # "How it works" dialog: inline SVG pipeline diagram
templates/_wordmark.svg        # Archetype AI wordmark (inlined for currentColor)
static/style.css               # OKLCH tokens, Geist fonts, sharp radii, FlatLogItem feed
static/app.js                  # SSE consumer, panel updates, rotor RAF loop, Chart.js spark + embedding scatters
requirements.txt
.env.example
LICENSE                        # Apache-2.0
```

## Lessons learned

- **Leakage discipline drives accuracy, not model tuning.** The first build classified almost everything backwards because the fault reference (WT05, Mar 7–17) was mostly *non-fault* hours and the only healthy reference was summer-only — so the KNN keyed on season and turbine identity, not on fault. Tightening the fault reference to WT05's sustained ~36 h outage, adding an autumn healthy baseline (WT06 Oct) to match the live season, and capping the healthy class fixed it. `_assert_disjoint()` enforces the rule in code.
- **One session, one query per window.** A session sets the window length once, and each query carries every channel. Classifying the replay takes 17 s, against 79 s for the earlier version, which sent one Direct Query request per channel to Omega 1.4. Both raise the same alerts at the same times.
- **A fitted global scaler** puts the library and live windows in one reference frame, so a stopped turbine looks different from a running one.

## Credits

- **SCADA data**: Cubico Sustainable Investments, Penmanshiel wind farm. Zenodo records [16807304](https://zenodo.org/records/16807304) (newer) and [5946808](https://zenodo.org/records/5946808) (original); HLRS WindLab [mirror](https://windlab.hlrs.de/dataset/zenodo-16807304/resource/b16ea689-f8ca-4873-bf19-81110daf191c). CC-BY-4.0.
- **Inference**: Archetype AI Inference API (Newton Omega 1.5, `omega-embedding`) with local KNN classification.
- **Fault briefs**: NVIDIA Nemotron (`nvidia/nemotron-3.5-super-vl-120b-a12b`) via the NVIDIA hosted API, or Newton C 2.6 (`newton-c-2.6`) on `/api/inference/query`.
- **Visual design**: [Archetype AI design system](https://github.com/archetypeai/agent-skills/blob/main/DESIGN.md) — Geist + Geist Mono, OKLCH palette, sharp 2 px radii.

## License

Apache-2.0 — see [LICENSE](LICENSE).
