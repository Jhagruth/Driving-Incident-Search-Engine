# Driving Incident Search Engine for Autonomous Systems

A semantic search engine that retrieves real-world driving incident narratives from the NHTSA complaint database and uses them to support real-time decision-making in autonomous vehicle systems.

![Architecture](Architecture.svg)

---

## Overview

The engine ingests **500,000+ free-text vehicle owner complaints** from NHTSA — genuinely unstructured prose like:

> *"WAS DRIVING ON WET HIGHWAY AT 65 MPH WHEN BRAKES FAILED SUDDENLY. SWERVED TO AVOID TRUCK. NEAR COLLISION."*

It extracts structured signals (speed, weather, road type, action taken, outcome) via regex + NLP, builds a FAISS vector index offline using PySpark, then answers queries in **~3ms at runtime** using pure NumPy — no JVM, no Spark DAG overhead.

---

## Pipeline

### Offline (runs once, builds the index)

| Step | What happens |
|------|-------------|
| 1. Download | Auto-fetches `FLAT_CMPL.zip` (~150MB) from NHTSA — no login or API key required |
| 2. Parse | Reads the tab-delimited flat file, extracts the `CDESCR` narrative field |
| 3. NLP extraction | Regex patterns recover speed, weather, road type, nearby objects, action, and outcome from raw prose |
| 4. PySpark ETL | Normalises features, computes 10-second window statistics |
| 5. Embed | Word2Vec on narrative tokens + numeric features → PCA reduction |
| 6. FAISS index | Builds an ANN index over all complaint embeddings |

### Real-time (per query)

| Step | What happens |
|------|-------------|
| 7. Weight extraction | Pulls trained W2V vocab, scaler, and PCA matrix once after offline build |
| 8. Fast encode | Dict lookup + matrix multiply in pure NumPy — no JVM |
| 9. FAISS search | Top-K approximate nearest neighbours in ~3ms |
| 10. Decision | Weighted vote over retrieved cases → action + confidence |

**Latency comparison:**

| Path | Latency |
|------|---------|
| Old: Spark DAG on 1 row | 400–800ms |
| New: pure NumPy encode | ~3ms |

---

## Variants

| File | Description |
|------|-------------|
| `AV_Search_Engine_large.py` | Full pipeline — lazy Spark init, vectorised date parsing, 1M row capacity, NumPy real-time encoder |
| `AV_Search_Engine_mini.py` | Simplified version — eager Spark init, 100K row default, Spark pipeline used for query encoding |

---

## Install

```bash
pip install pyspark faiss-cpu numpy pandas requests
```

**ARM64 / Jetson (native Hadoop libraries):**

```bash
# Place native .so files in your hadoop-native directory
export LD_LIBRARY_PATH=/path/to/hadoop-native
source venv/bin/activate
python AV_Search_Engine_large.py
```

---

## Usage

```bash
python AV_Search_Engine_large.py
```

The script auto-downloads the NHTSA dataset on first run (~150MB zip, ~700MB extracted). Subsequent runs skip the download.

To query a live situation, edit the `live_situation` dict in `__main__`:

```python
live_situation = {
    "speed_norm":       0.67,   # actual_speed / 150  (e.g. 100 km/h → 0.67)
    "acceleration":    -0.5,    # negative = braking
    "steering_angle":   3.0,
    "visibility_norm":  0.25,   # 0 = blind, 1 = perfect
    "sensor_conf":      0.58,
    "weather_enc":      2.0,    # 0=clear 1=rain 2=fog 3=snow
    "road_enc":         0.0,    # 0=highway 1=urban 2=rural
    "avg_speed_10s":   95.0,
    "max_accel_10s":    0.3,
    "speed_variance":   4.0,
    "lighting":        "dusk",
    "objects_nearby":   ["truck", "car"],
    "scene_tags":       ["highway", "merge"],
    "narrative_tokens": ["foggy", "highway", "truck", "merge", "braking"],
}
```

---

## Output

```
══════════════════════════════════════════════════════════════
  AV DECISION ENGINE — OUTPUT
══════════════════════════════════════════════════════════════
  Decision   : BRAKE
  Confidence : 72.4%
  Supporting : 7 cases
  Dissenting : 3 cases
  Params     : {'deceleration': 'moderate', 'target_speed_kmh': 40}
  All Scores : {'BRAKE': 0.724, 'STOP': 0.18, 'CONTINUE': -0.05}

  Reasoning  : 7 of 10 similar NHTSA narrative cases support 'BRAKE'. 3 dissenting case(s).
══════════════════════════════════════════════════════════════
```

Possible decisions: `BRAKE`, `STOP`, `SWERVE`, `CONTINUE`. If confidence falls below 40%, the engine defaults to `STOP` for safety.

---

## Data Source

**NHTSA Vehicle Owner Complaint Narratives** — public domain US government data, no login required.

- URL: `https://static.nhtsa.gov/odi/ffdd/cmpl/FLAT_CMPL.zip`
- Size: ~150MB compressed, ~700MB extracted
- Records: 500,000+ real-world driving incident reports

---

## Tech Stack

- **PySpark** — distributed ETL, Word2Vec, PCA, StandardScaler (offline)
- **FAISS** — approximate nearest neighbour index (CPU)
- **NumPy / Pandas** — real-time encoding, data wrangling
- **Regex + NLP** — feature extraction from unstructured prose
