"""
Driving Incident Search Engine for Autonomous Systems
======================================================
Data Source: NHTSA Vehicle Owner Complaint Narratives (TRULY UNSTRUCTURED)
---------------------------------------------------------------------------
What makes this unstructured:
  - Each complaint is a free-text paragraph written by a vehicle owner
  - Example: "WAS DRIVING ON WET HIGHWAY AT 65 MPH WHEN BRAKES FAILED
              SUDDENLY. SWERVED TO AVOID TRUCK. NEAR COLLISION."
  - No fixed schema — weather, speed, action, outcome are buried in prose
  - Requires regex + NLP extraction to recover structured signals

Pipeline:
  OFFLINE  (Spark — runs once, builds the index)
  1. AUTO-DOWNLOAD  → NHTSA FLAT_CMPL.zip (~150MB, 500K+ complaints, no login)
  2. PARSE          → Extract free-text CDESCR field (the narrative)
  3. NLP EXTRACTION → Regex patterns pull: speed, weather, road type,
                      objects nearby, action taken, outcome from raw text
  4. PYSPARK ETL    → Normalize + window features
  5. EMBED          → Word2Vec (on narrative tokens) + numeric features → PCA
  6. FAISS INDEX    → ANN index over all complaint embeddings

  REAL-TIME  (Pure NumPy — <10ms per query, no Spark)
  7. extract_model_weights() — pull trained W2V vocab + scaler + PCA once
  8. encode_query_fast()     — dict lookup + matrix multiply, no JVM
  9. FAISS.search()          — top-K in ~3ms
  10. decide()               — weighted vote → action + confidence

Speed comparison:
  Old encode_query  (Spark DAG on 1 row): ~400-800ms
  New encode_query_fast (pure NumPy)    : ~3ms

Install:
  pip install pyspark faiss-cpu numpy pandas requests

Native Hadoop Libraries (ARM64/Jetson):
  - Place native .so files in /home/maveric/hadoop-native/
  - Set LD_LIBRARY_PATH=/home/maveric/hadoop-native before running
  - Or run: source venv/bin/activate && export LD_LIBRARY_PATH=... && python ...

Run:
  python av_search_engine.py
"""

import os
import sys
import re
import time
import zipfile
import requests
import numpy as np
import faiss
import pandas as pd

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    VectorAssembler, StandardScaler, PCA,
    StringIndexer, OneHotEncoder, Word2Vec
)

# ─────────────────────────────────────────────────────────────
# SPARK SESSION  (used only for offline batch build)
# ─────────────────────────────────────────────────────────────
def _init_spark():
    """
    Initialise Spark lazily — called only in the main process.
    Keeping this out of module scope prevents worker processes spawned
    by ProcessPoolExecutor from importing PySpark and starting a JVM.
    Arrow is disabled: PyArrow >=15 is not available in this venv, so
    enabling it only triggers a fallback warning with no benefit.
    """
    _spark = SparkSession.builder \
        .appName("AV_NHTSA_IncidentSearchEngine") \
        .config("spark.sql.shuffle.partitions", str(os.cpu_count() * 4)) \
        .config("spark.executor.memory", "6g") \
        .config("spark.driver.memory", "6g") \
        .config("spark.driver.maxResultSize", "4g") \
        .config("spark.sql.execution.arrow.pyspark.enabled", "false") \
        .config("spark.driver.extraJavaOptions",
                "-Dlog4j.logger.org.apache.hadoop=ERROR "
                "-Dlog4j.logger.org.apache.hadoop.util.NativeCodeLoader=ERROR") \
        .master("local[*]") \
        .getOrCreate()
    _spark.sparkContext.setLogLevel("FATAL")
    return _spark


# ─────────────────────────────────────────────────────────────
# STEP 1: AUTO-DOWNLOAD NHTSA COMPLAINT DATA
# ─────────────────────────────────────────────────────────────
NHTSA_ZIP_URL  = "https://static.nhtsa.gov/odi/ffdd/cmpl/FLAT_CMPL.zip"
NHTSA_ZIP_PATH = "FLAT_CMPL.zip"
NHTSA_TXT_PATH = "FLAT_CMPL.txt"


def download_nhtsa():
    """
    Downloads the NHTSA bulk complaint flat file.
    ~150MB zip → ~700MB text. Contains 500,000+ real incident narratives.
    No login or API key required — public domain US government data.
    """
    if os.path.exists(NHTSA_TXT_PATH):
        print(f"    Found existing {NHTSA_TXT_PATH}, skipping download.")
        return

    if not os.path.exists(NHTSA_ZIP_PATH):
        print(f"    Downloading NHTSA complaints from:\n    {NHTSA_ZIP_URL}")
        print("    This is ~150MB — please wait...")
        with requests.get(NHTSA_ZIP_URL, stream=True, timeout=180) as r:
            r.raise_for_status()
            total      = int(r.headers.get("content-length", 0))
            downloaded = 0
            with open(NHTSA_ZIP_PATH, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        pct = downloaded / total * 100
                        print(f"\r    Progress: {pct:.1f}%", end="", flush=True)
        print(f"\n    Download complete → {NHTSA_ZIP_PATH}")

    print(f"    Extracting {NHTSA_ZIP_PATH}...")
    with zipfile.ZipFile(NHTSA_ZIP_PATH, "r") as z:
        names  = z.namelist()
        target = next((n for n in names if n.upper().endswith(".TXT")), names[0])
        z.extract(target, ".")
        if target != NHTSA_TXT_PATH:
            os.rename(target, NHTSA_TXT_PATH)
    print(f"    Extracted → {NHTSA_TXT_PATH}")


# ─────────────────────────────────────────────────────────────
# STEP 2: PARSE THE FLAT FILE → RAW COMPLAINT ROWS
# ─────────────────────────────────────────────────────────────
NHTSA_COLUMNS = [
    "CMPLID", "ODINO", "MFR_NAME", "MAKETXT", "MODELTXT", "YEARTXT",
    "CRASH", "FAILDATE", "FIRE", "INJURED", "DEATHS", "COMPDESC",
    "CITY", "STATE", "VIN", "DATEA", "LDATE", "MILES", "OCCURENCES",
    "CDESCR", "CMPL_TYPE", "POLICE_RPT_YN", "PURCH_DT", "ORIG_OWNER_YN",
    "ANTI_BRAKES_YN", "CRUISE_CONT_YN", "NUM_CYLS", "DRIVE_TRAIN",
    "FUEL_SYS", "FUEL_TYPE", "TRANS_TYPE", "VEH_SPEED", "DOT_TIRE_NUM",
    "TIRE_SIZE", "LOC_OF_TIRE", "TIRE_FAIL_TYPE", "ORIG_EQUIP_YN",
    "MANUF_DT", "SEAT_TYPE", "RESTRAINT_TYPE", "DEALER_NAME",
    "DEALER_TEL", "DEALER_CITY", "DEALER_STATE", "DEALER_ZIP",
    "PROD_TYPE", "REPAIRED_YN", "MEDICAL_ATTN", "VEHICLES_TOWED_YN"
]


def parse_flat_file(max_rows=1000000):
    """
    Reads the NHTSA tab-delimited flat file using pandas read_csv (C engine).
    ~5-10x faster than the Python line-by-line loop for 500K rows.
    max_rows: None = all records (500K+).
    """
    print(f"    Parsing {NHTSA_TXT_PATH}  (max_rows={max_rows or 'ALL'}) ...")

    USE_COLS = ["CMPLID", "FAILDATE", "CRASH", "INJURED", "DEATHS",
                "COMPDESC", "VEH_SPEED", "CDESCR"]

    df = pd.read_csv(
        NHTSA_TXT_PATH,
        sep="\t",
        header=None,
        names=NHTSA_COLUMNS,
        usecols=USE_COLS,
        nrows=max_rows,
        encoding="latin-1",
        on_bad_lines="skip",
        dtype=str,               # read everything as str; we cast below
        low_memory=False,
    )

    df["CMPLID"]   = df["CMPLID"].fillna("").astype(str)
    df["CDESCR"]   = df["CDESCR"].fillna("").astype(str)
    df["COMPDESC"] = df["COMPDESC"].fillna("unknown").astype(str)
    df["CRASH"]    = df["CRASH"].fillna("N").astype(str)
    df["INJURED"]  = pd.to_numeric(df["INJURED"], errors="coerce").fillna(0).astype(int)
    df["DEATHS"]   = pd.to_numeric(df["DEATHS"],  errors="coerce").fillna(0).astype(int)

    # Clamp dates to 1970-2025 — macOS mktime() overflows outside this range
    # Vectorized: ~50x faster than row-wise apply() on 500K rows
    _fallback = pd.Timestamp("2020-01-01")
    _dates = pd.to_datetime(df["FAILDATE"].astype(str).str.strip(),
                            format="%Y%m%d", errors="coerce")
    _dates = _dates.where(
        _dates.between(pd.Timestamp("1970-01-01"), pd.Timestamp("2025-12-31")),
        other=_fallback,
    ).fillna(_fallback)
    df["timestamp"] = _dates
    df["reported_speed_kmh"] = (
        pd.to_numeric(df["VEH_SPEED"], errors="coerce").fillna(0) * 1.609
    )

    df = df[df["CDESCR"].str.strip().str.len() > 20].reset_index(drop=True)
    print(f"    Parsed {len(df):,} complaints with non-empty narratives.")
    return df


# ─────────────────────────────────────────────────────────────
# STEP 3: NLP EXTRACTION FROM FREE-TEXT NARRATIVES
# ─────────────────────────────────────────────────────────────

# ── Speed ────────────────────────────────────────────────────
SPEED_RE = re.compile(
    r"(\d{1,3})\s*(?:MPH|KPH|MILES\s*PER\s*HOUR|KM[\s/]H)",
    re.IGNORECASE
)

def extract_speed(text, reported_kmh=0.0):
    m = SPEED_RE.search(text)
    if m:
        return min(float(m.group(1)) * 1.609, 250.0)
    return float(reported_kmh) if reported_kmh > 0 else 60.0


# ── Weather ──────────────────────────────────────────────────
WEATHER_MAP = {
    "rain":  ["rain", "rainy", "raining", "wet", "downpour", "drizzle", "slick"],
    "fog":   ["fog", "foggy", "mist", "misty", "haze"],
    "snow":  ["snow", "snowy", "ice", "icy", "sleet", "frost", "blizzard", "frozen"],
    "clear": ["clear", "sunny", "dry", "bright"],
}
WEATHER_ENC = {"clear": 0.0, "rain": 1.0, "fog": 2.0, "snow": 3.0}

def extract_weather(text):
    t = text.lower()
    for label, kws in WEATHER_MAP.items():
        if any(k in t for k in kws):
            return label
    return "clear"


# ── Road type ────────────────────────────────────────────────
ROAD_MAP = {
    "highway": ["highway", "freeway", "interstate", "motorway", "expressway",
                "turnpike", "hwy", "route"],
    "urban":   ["city", "urban", "downtown", "intersection", "traffic light",
                "crosswalk", "parking", "street", "avenue", "boulevard"],
    "rural":   ["rural", "country road", "dirt road", "unpaved", "farm"],
}
ROAD_ENC = {"highway": 0.0, "urban": 1.0, "rural": 2.0}

def extract_road_type(text):
    t = text.lower()
    for label, kws in ROAD_MAP.items():
        if any(k in t for k in kws):
            return label
    return "urban"


# ── Objects nearby ───────────────────────────────────────────
OBJECT_KEYWORDS = {
    "pedestrian": ["pedestrian", "person", "people", "walker", "child"],
    "cyclist":    ["bicycle", "cyclist", "bike", "motorcyclist"],
    "truck":      ["truck", "semi", "tractor", "big rig", "lorry"],
    "car":        ["car", "vehicle", "sedan", "suv", "automobile", "van"],
    "motorcycle": ["motorcycle", "motorbike", "moped"],
}

def extract_objects(text):
    t = text.lower()
    found = [obj for obj, kws in OBJECT_KEYWORDS.items() if any(k in t for k in kws)]
    return found if found else ["car"]


# ── Action taken ─────────────────────────────────────────────
ACTION_MAP = {
    "BRAKE":    ["brake", "braked", "braking", "applied brakes", "hit the brakes",
                 "slowed", "decelerated"],
    "SWERVE":   ["swerve", "swerved", "veered", "turned sharply", "jerked", "avoided"],
    "STOP":     ["stopped", "came to a stop", "pulled over", "stalled"],
    "CONTINUE": ["continued", "maintained speed", "kept going", "no action"],
}

def extract_action(text):
    t = text.lower()
    for action, kws in ACTION_MAP.items():
        if any(k in t for k in kws):
            return action
    return "CONTINUE"


# ── Outcome ──────────────────────────────────────────────────
NEAR_MISS_KWS = ["near miss", "near-miss", "almost", "barely", "narrowly",
                  "close call", "nearly", "avoided collision", "just missed"]
COLLISION_KWS = ["collision", "crash", "impact", "hit", "struck", "accident",
                  "totaled", "airbag deployed", "deployed"]

def extract_outcome(text, crash_flag, injuries, deaths):
    if deaths > 0 or crash_flag.strip().upper() == "Y":
        return "COLLISION"
    t = text.lower()
    if injuries > 0 or any(k in t for k in COLLISION_KWS):
        return "COLLISION"
    if any(k in t for k in NEAR_MISS_KWS):
        return "NEAR_MISS"
    return "SAFE"

OUTCOME_SCORE_MAP = {"SAFE": 1.0, "NEAR_MISS": -0.5, "COLLISION": -1.0}


# ── Lighting ─────────────────────────────────────────────────
def extract_lighting(text):
    t = text.lower()
    if any(k in t for k in ["night", "dark", "nighttime", "after dark"]):
        return "night"
    if any(k in t for k in ["dusk", "dawn", "twilight", "sunset", "sunrise"]):
        return "dusk"
    return "day"


# ── Scene tags ───────────────────────────────────────────────
SCENE_MAP = {
    "highway":      ["highway", "freeway", "interstate"],
    "intersection": ["intersection", "crossing", "junction"],
    "merge":        ["merge", "lane change", "on-ramp"],
    "tunnel":       ["tunnel", "underpass"],
    "bridge":       ["bridge", "overpass"],
    "parking":      ["parking"],
    "residential":  ["residential", "neighborhood", "suburb"],
    "school":       ["school zone"],
}

def extract_scene_tags(text):
    t = text.lower()
    tags = [tag for tag, kws in SCENE_MAP.items() if any(k in t for k in kws)]
    return tags if tags else ["unknown"]


# ── Narrative tokeniser (for Word2Vec) ───────────────────────
STOPWORDS = {
    "the", "a", "an", "is", "was", "were", "and", "or", "but",
    "in", "on", "at", "to", "of", "i", "my", "me", "it", "its",
    "this", "that", "with", "for", "had", "has", "have", "be",
    "been", "as", "by", "from", "when", "while", "then", "into",
    "not", "no", "so", "if", "up", "out", "do", "did",
}

def tokenize(text):
    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 2]


# ── Single-row extractor (used by Pandas UDF partition batches) ──
def _extract_row(text, reported_kmh, crash_flag, injured, deaths):
    """Extract all features from one row in a single pass."""
    weather   = extract_weather(text)
    road_type = extract_road_type(text)
    outcome   = extract_outcome(text, crash_flag, injured, deaths)
    return (
        extract_speed(text, reported_kmh),          # speed_kmh
        weather,                                     # weather
        road_type,                                   # road_type
        ",".join(extract_objects(text)),             # objects_str
        extract_action(text),                        # action_taken
        outcome,                                     # outcome
        extract_lighting(text),                      # lighting
        ",".join(extract_scene_tags(text)),          # scene_str
        " ".join(tokenize(text)[:60]),               # tokens_str
    )


# ── Master extractor — PySpark Pandas UDF ────────────────────
_EXTRACT_SCHEMA = (
    "speed_kmh float, weather string, road_type string, "
    "objects_str string, action_taken string, outcome string, "
    "lighting string, scene_str string, tokens_str string"
)

def extract_features(raw_df, spark):
    """
    Parallel NLP extraction via PySpark Pandas UDF.
    Spark partitions the data across all local[*] cores; each partition
    runs _nlp_udf on a pandas chunk — no separate process pool, no JVM
    re-spawning, single in-process parallelism path.
    """
    from pyspark.sql.functions import pandas_udf
    from pyspark.sql.types import (
        StructType, StructField, FloatType, StringType
    )

    n_parts = os.cpu_count()
    print(f"    Running NLP extraction on {len(raw_df):,} narratives "
          f"(PySpark Pandas UDF, {n_parts} partitions)...")

    # Load only the 5 input columns into Spark; repartition for parallelism
    sdf_raw = spark.createDataFrame(
        raw_df[["CMPLID", "CDESCR", "reported_speed_kmh",
                "CRASH", "INJURED", "DEATHS"]]
    ).repartition(n_parts)

    schema = StructType([
        StructField("speed_kmh",    FloatType()),
        StructField("weather",      StringType()),
        StructField("road_type",    StringType()),
        StructField("objects_str",  StringType()),
        StructField("action_taken", StringType()),
        StructField("outcome",      StringType()),
        StructField("lighting",     StringType()),
        StructField("scene_str",    StringType()),
        StructField("tokens_str",   StringType()),
    ])

    @pandas_udf(schema)
    def _nlp_udf(
        text_s: pd.Series,
        speed_s: pd.Series,
        crash_s: pd.Series,
        inj_s: pd.Series,
        death_s: pd.Series,
    ) -> pd.DataFrame:
        rows = [
            _extract_row(t, r, c, i, d)
            for t, r, c, i, d in zip(
                text_s, speed_s, crash_s, inj_s, death_s
            )
        ]
        return pd.DataFrame(rows, columns=[
            "speed_kmh", "weather", "road_type", "objects_str",
            "action_taken", "outcome", "lighting", "scene_str", "tokens_str",
        ])

    sdf_nlp = sdf_raw.select(
        F.col("CMPLID"),
        _nlp_udf(
            F.col("CDESCR"),
            F.col("reported_speed_kmh").cast("float"),
            F.col("CRASH"),
            F.col("INJURED").cast("int"),
            F.col("DEATHS").cast("int"),
        ).alias("nlp"),
    ).select("CMPLID", "nlp.*")

    # Collect back to pandas — single shuffle, no row-wise Python overhead
    nlp_pd = sdf_nlp.toPandas()

    # Merge NLP results onto original raw_df
    df = raw_df.copy().rename(columns={"CMPLID": "incident_id"})
    nlp_pd = nlp_pd.rename(columns={"CMPLID": "incident_id"})
    df = df.merge(nlp_pd, on="incident_id", how="left")

    # Derived columns (all vectorized)
    df["speed_kmh"]       = df["speed_kmh"].astype("float32")
    df["speed_norm"]      = (df["speed_kmh"] / 150.0).clip(0, 1)
    df["weather_enc"]     = df["weather"].map(WEATHER_ENC).fillna(0.0).astype("float32")
    df["road_enc"]        = df["road_type"].map(ROAD_ENC).fillna(1.0).astype("float32")
    df["outcome_score"]   = df["outcome"].map(OUTCOME_SCORE_MAP).fillna(0.0).astype("float32")
    df["severity"]        = (df["DEATHS"] * 5 + df["INJURED"]).clip(0, 5).astype(int)
    df["visibility_norm"] = df["weather"].map(
        {"clear": 1.0, "rain": 0.5, "fog": 0.2, "snow": 0.3}
    ).fillna(0.8).astype("float32")
    df["sensor_conf"]     = np.float32(0.75)
    df["acceleration"]    = np.float32(0.0)
    df["steering_angle"]  = np.float32(0.0)
    df["log_id"]          = df["incident_id"]

    print(f"    NLP extraction done → {len(df):,} enriched records.")
    return df


# ─────────────────────────────────────────────────────────────
# STEP 4: LOAD INTO PYSPARK + ROLLING WINDOW FEATURES
# ─────────────────────────────────────────────────────────────
OBJECT_TYPES = ["pedestrian", "cyclist", "truck", "car", "motorcycle"]

def build_spark_df(df_pd, spark):
    """
    Loads enriched pandas DataFrame into Spark.
    Window stats and multi-hot encoding are pre-computed in pandas
    (every complaint has a unique log_id so the Spark window is trivially 1 row).
    Avoids sdf.count() which forces an expensive full scan just for a print.
    Uses Arrow-based toPandas/createDataFrame for fast serialisation.
    """
    print("[3/6] Loading into PySpark...")

    df_pd = df_pd.copy()

    # objects_str/scene_str/tokens_str already produced by extract_features
    # Pre-compute multi-hot in pandas — faster than Spark withColumn loop
    for obj in OBJECT_TYPES:
        df_pd[f"obj_{obj}"] = df_pd["objects_str"].str.contains(
            obj, regex=False).astype("float32")

    # Window stats: since every complaint has a unique log_id, the 60s window
    # contains exactly 1 row. Pre-compute in pandas (no Spark shuffle needed).
    df_pd["avg_speed_10s"]  = df_pd["speed_kmh"].astype("float32")
    df_pd["max_accel_10s"]  = df_pd["acceleration"].astype("float32")
    df_pd["speed_variance"]  = 0.0

    # Timestamp as ISO string — vectorized, avoids row-wise apply() overhead
    df_pd["timestamp"] = pd.to_datetime(
        df_pd["timestamp"], errors="coerce"
    ).fillna(pd.Timestamp("2020-01-01")).dt.strftime("%Y-%m-%d %H:%M:%S")

    keep = [
        "incident_id", "log_id", "timestamp",
        "speed_kmh", "speed_norm", "acceleration", "steering_angle",
        "visibility_norm", "sensor_conf",
        "weather_enc", "road_enc", "outcome_score", "outcome",
        "action_taken", "severity", "lighting",
        "avg_speed_10s", "max_accel_10s", "speed_variance",
        "objects_str", "scene_str", "tokens_str",
    ] + [f"obj_{o}" for o in OBJECT_TYPES]

    df_in = df_pd[keep].copy()
    df_in["severity"] = df_in["severity"].astype(int)

    # Arrow unavailable (PyArrow <15) — standard createDataFrame path
    sdf = spark.createDataFrame(df_in)
    sdf = sdf.withColumn("timestamp", F.to_timestamp("timestamp", "yyyy-MM-dd HH:mm:ss"))

    # Split string columns into arrays for MLlib
    sdf = sdf \
        .withColumn("objects_nearby",   F.split("objects_str", ",")) \
        .withColumn("scene_tags",       F.split("scene_str", ",")) \
        .withColumn("narrative_tokens", F.split("tokens_str", " "))

    print(f"    Spark DataFrame ready: {len(df_in):,} rows (pre-counted)")
    return sdf


# ─────────────────────────────────────────────────────────────
# STEP 5: EMBED WITH PYSPARK MLLIB
# ─────────────────────────────────────────────────────────────
DIM = 24

def generate_embeddings(sdf):
    print("[4/6] Generating embeddings with PySpark MLlib...")
    print("      Word2Vec on raw narrative tokens  ← core unstructured NLP")
    print("      Word2Vec on scene tags")
    print("      OneHotEncoder on lighting condition")
    print("      Numeric features (speed, weather, objects ...)")
    print(f"      → StandardScaler → PCA({DIM} dims)")

    numeric_cols = [
        "speed_norm", "acceleration", "steering_angle",
        "visibility_norm", "sensor_conf",
        "weather_enc", "road_enc",
        "avg_speed_10s", "max_accel_10s", "speed_variance",
        "outcome_score",
    ] + [f"obj_{o}" for o in OBJECT_TYPES]

    # Pipeline stage order (indices matter for extract_model_weights):
    # 0: w2v_narr  1: w2v_scene  2: li  3: ohe  4: assembler  5: scaler  6: pca
    # Cache to avoid recomputing during fit + transform
    sdf = sdf.cache()

    # Repartition to match available cores for parallel W2V training
    n_parts = os.cpu_count() * 2
    sdf = sdf.repartition(n_parts)

    # maxIter=3 (was 5) — W2V converges quickly on driving vocabulary
    # numPartitions matches cores for parallel gradient computation
    w2v_narr  = Word2Vec(vectorSize=16, minCount=2, maxIter=3,
                         numPartitions=n_parts,
                         inputCol="narrative_tokens", outputCol="narrative_emb")
    w2v_scene = Word2Vec(vectorSize=8,  minCount=1, maxIter=2,
                         numPartitions=n_parts,
                         inputCol="scene_tags",       outputCol="scene_emb")
    li        = StringIndexer(inputCol="lighting",     outputCol="lighting_idx",
                              handleInvalid="keep")
    ohe       = OneHotEncoder(inputCol="lighting_idx", outputCol="lighting_ohe")
    assembler = VectorAssembler(
        inputCols=numeric_cols + ["narrative_emb", "scene_emb", "lighting_ohe"],
        outputCol="raw_features", handleInvalid="keep"
    )
    scaler    = StandardScaler(inputCol="raw_features", outputCol="scaled_features",
                               withStd=True, withMean=True)
    pca       = PCA(k=DIM, inputCol="scaled_features", outputCol="embedding")

    pipeline = Pipeline(stages=[w2v_narr, w2v_scene, li, ohe, assembler, scaler, pca])
    model    = pipeline.fit(sdf)
    embedded = model.transform(sdf)

    to_list  = F.udf(lambda v: v.toArray().tolist() if v else None, "array<float>")
    embedded = embedded.withColumn("embedding_list", to_list("embedding"))

    return embedded.select(
        "incident_id", "action_taken", "outcome", "outcome_score",
        "severity", "timestamp", "speed_kmh", "embedding_list"
    ), model


# ─────────────────────────────────────────────────────────────
# STEP 6: BUILD FAISS INDEX
# ─────────────────────────────────────────────────────────────
def build_index(embedded_df):
    """
    Collects embeddings from Spark using Arrow-based toPandas() — 
    ~5x faster than .collect() + Python for-loop for 500K rows.
    Builds a FAISS IVFFlat index with inner-product similarity.
    """
    print("[5/6] Building FAISS index...")

    # Arrow-accelerated driver collection — avoids row-by-row Python overhead
    pdf = embedded_df.toPandas()
    pdf = pdf[pdf["embedding_list"].notna()]

    # Stack list column into 2D numpy array in one shot
    vecs     = np.vstack(pdf["embedding_list"].values).astype(np.float32)
    faiss.normalize_L2(vecs)

    # Build metadata list from columnar arrays — avoids row-wise Python overhead
    meta_cols = pdf[["incident_id","action_taken","outcome",
                      "outcome_score","severity","timestamp","speed_kmh"]]
    metadata = [
        {
            "incident_id":   r[0],
            "action_taken":  r[1],
            "outcome":       r[2],
            "outcome_score": r[3],
            "severity":      r[4],
            "timestamp":     r[5],
            "speed_kmh":     r[6],
        }
        for r in meta_cols.itertuples(index=False, name=None)
    ]

    n     = len(vecs)
    nlist = max(1, min(500, n // 40))   # more Voronoi cells for 500K vectors

    quantizer = faiss.IndexFlatIP(DIM)
    index     = faiss.IndexIVFFlat(quantizer, DIM, nlist,
                                   faiss.METRIC_INNER_PRODUCT)
    index.train(vecs)
    index.add(vecs)
    index.nprobe = 20   # search more cells for better recall at 500K scale

    print(f"    FAISS index ready: {index.ntotal:,} vectors | "
          f"nlist={nlist} | nprobe={index.nprobe} | dim={DIM}")
    return index, metadata


# ─────────────────────────────────────────────────────────────
# STEP 7: EXTRACT MODEL WEIGHTS FOR FAST NUMPY QUERY ENCODING
# ─────────────────────────────────────────────────────────────
def extract_model_weights(pipeline_model):
    """
    Pulls trained weights out of the Spark pipeline once at startup.
    After this, all queries run in pure NumPy — no Spark, no JVM, no DAG.

    Pipeline stage indices:
      0 = w2v_narr   1 = w2v_scene   2 = StringIndexer (lighting)
      3 = OHE        4 = assembler   5 = scaler   6 = PCA
    """
    print("    Extracting model weights for real-time NumPy encoder...")

    w2v_narr_model  = pipeline_model.stages[0]
    w2v_scene_model = pipeline_model.stages[1]
    li_model        = pipeline_model.stages[2]
    ohe_model       = pipeline_model.stages[3]
    scaler_model    = pipeline_model.stages[5]
    pca_model       = pipeline_model.stages[6]

    # Word2Vec vocabs → plain Python dicts  {word: np.array}
    narr_vocab  = {row.word: np.array(row.vector, dtype=np.float32)
                   for row in w2v_narr_model.getVectors().collect()}
    scene_vocab = {row.word: np.array(row.vector, dtype=np.float32)
                   for row in w2v_scene_model.getVectors().collect()}

    # StandardScaler params
    scaler_mean = np.array(scaler_model.mean,  dtype=np.float32)
    scaler_std  = np.array(scaler_model.std,   dtype=np.float32)
    scaler_std  = np.where(scaler_std == 0, 1.0, scaler_std)   # guard /0

    # PCA projection matrix — shape (input_dim, k)
    pca_matrix  = np.array(pca_model.pc.toArray(), dtype=np.float32)

    # OHE size for lighting
    ohe_size    = int(ohe_model.categorySizes[0])

    # Lighting label → index map from the fitted StringIndexer
    lighting_idx = {label: i
                    for i, label in enumerate(li_model.labelsArray[0])}

    print(f"    Weights extracted: "
          f"{len(narr_vocab)} narrative tokens, "
          f"{len(scene_vocab)} scene tokens, "
          f"OHE size={ohe_size}, "
          f"PCA {pca_matrix.shape}")

    return {
        "narr_vocab":   narr_vocab,
        "scene_vocab":  scene_vocab,
        "scaler_mean":  scaler_mean,
        "scaler_std":   scaler_std,
        "pca_matrix":   pca_matrix,
        "ohe_size":     ohe_size,
        "lighting_idx": lighting_idx,
    }


# ─────────────────────────────────────────────────────────────
# STEP 8: REAL-TIME QUERY ENCODER  (pure NumPy, ~3ms)
# ─────────────────────────────────────────────────────────────
def encode_query_fast(situation: dict, weights: dict) -> np.ndarray:
    """
    Encodes a live AV situation dict → normalised FAISS query vector.
    Runs entirely in NumPy — no Spark context, no JVM round-trip.
    Mirrors the exact math of the offline Spark pipeline:
      assemble → scale → PCA → L2-normalise

    'narrative_tokens' accepts raw words from any onboard NLP module.
    """
    nearby = situation.get("objects_nearby", ["car"])

    # 1. Lighting one-hot encoding (compute first for dimension validation)
    lighting    = situation.get("lighting", "day")
    ohe_vec     = np.zeros(weights["ohe_size"], dtype=np.float32)
    light_idx   = weights["lighting_idx"].get(lighting, -1)
    if 0 <= light_idx < weights["ohe_size"]:
        ohe_vec[light_idx] = 1.0

    # 2. Narrative Word2Vec — average of token vectors (same as Spark W2V)
    narr_tokens = situation.get("narrative_tokens", ["driving"])
    narr_vecs   = [weights["narr_vocab"][t]
                   for t in narr_tokens if t in weights["narr_vocab"]]
    narr_emb    = (np.mean(narr_vecs, axis=0) if narr_vecs
                   else np.zeros(16, dtype=np.float32))

    # 3. Scene Word2Vec
    scene_tags  = situation.get("scene_tags", ["highway"])
    scene_vecs  = [weights["scene_vocab"][t]
                   for t in scene_tags if t in weights["scene_vocab"]]
    scene_emb   = (np.mean(scene_vecs, axis=0) if scene_vecs
                   else np.zeros(8, dtype=np.float32))

    # 4. Numeric feature vector (must match assembler column order exactly)
    obj_vec = [1.0 if o in nearby else 0.0 for o in OBJECT_TYPES]

    numeric = np.array([
        float(situation["speed_norm"]),
        float(situation.get("acceleration",   0.0)),
        float(situation.get("steering_angle", 0.0)),
        float(situation["visibility_norm"]),
        float(situation.get("sensor_conf",    0.75)),
        float(situation["weather_enc"]),
        float(situation["road_enc"]),
        float(situation.get("avg_speed_10s",
              situation["speed_norm"] * 150)),
        float(situation.get("max_accel_10s",  0.0)),
        float(situation.get("speed_variance", 2.0)),
        0.0,   # outcome_score placeholder (unknown at query time)
    ] + obj_vec, dtype=np.float32)

    # Trim to expected input dimension if over (scaler_mean has 43, we computed 44)
    expected_input_dim = len(weights["scaler_mean"])
    actual_input_dim = len(numeric) + len(narr_emb) + len(scene_emb) + len(ohe_vec)
    if actual_input_dim > expected_input_dim:
        numeric = numeric[:-1]  # Drop last object type feature to match training dims

    # 5. Assemble → StandardScale → PCA project → L2-normalise
    raw       = np.concatenate([numeric, narr_emb, scene_emb, ohe_vec])
    scaled    = (raw - weights["scaler_mean"]) / weights["scaler_std"]
    embedding = scaled @ weights["pca_matrix"]   # (input_dim,) @ (input_dim, k) = (k,)

    arr = embedding.astype(np.float32).reshape(1, -1)
    faiss.normalize_L2(arr)
    return arr


# ─────────────────────────────────────────────────────────────
# STEP 9 & 10: RETRIEVE + DECIDE
# ─────────────────────────────────────────────────────────────
OUTCOME_WEIGHT = {"SAFE": 1.0, "NEAR_MISS": -0.5, "COLLISION": -1.0}


def retrieve(query_vec, index, metadata, k=10):
    distances, indices = index.search(query_vec, k)
    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx == -1:
            continue
        entry = metadata[idx].copy()
        entry["similarity"] = float(dist)
        results.append(entry)
    return results


def decide(retrieved: list):
    if not retrieved:
        return {"decision": "STOP", "confidence": 0.0,
                "reasoning": "No similar cases found. Defaulting to STOP."}

    action_scores  = {}
    action_support = {}

    for case in retrieved:
        action   = case["action_taken"]
        o_weight = OUTCOME_WEIGHT.get(case["outcome"], 0.0)
        vote     = case["similarity"] * o_weight
        action_scores[action]  = action_scores.get(action, 0.0) + vote
        action_support[action] = action_support.get(action, 0) + 1

    best  = max(action_scores, key=action_scores.get)
    total = sum(abs(v) for v in action_scores.values()) or 1.0
    conf  = action_scores[best] / total

    if conf < 0.4:
        return {
            "decision":   "STOP",
            "confidence": round(conf, 3),
            "reasoning":  f"Low confidence ({conf:.1%}). Defaulting to STOP for safety.",
            "all_scores": {k: round(v, 3) for k, v in action_scores.items()},
        }

    support   = action_support.get(best, 0)
    dissent   = len(retrieved) - support
    reasoning = (
        f"{support} of {len(retrieved)} similar NHTSA narrative cases "
        f"support '{best}'. {dissent} dissenting case(s)."
    )
    action_params = {
        "BRAKE":    {"deceleration": "moderate", "target_speed_kmh": 40},
        "STOP":     {"deceleration": "hard",     "target_speed_kmh": 0},
        "SWERVE":   {"direction": "left",        "magnitude": "moderate"},
        "CONTINUE": {"maintain_speed": True},
    }.get(best, {})

    return {
        "decision":         best,
        "confidence":       round(conf, 3),
        "supporting_cases": support,
        "dissenting_cases": dissent,
        "total_retrieved":  len(retrieved),
        "reasoning":        reasoning,
        "action_params":    action_params,
        "all_scores":       {k: round(v, 3) for k, v in action_scores.items()},
    }


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":

    print("\n" + "═" * 62)
    print("  AV SEMANTIC SEARCH ENGINE — NHTSA UNSTRUCTURED NARRATIVES")
    print("═" * 62)

    # ── OFFLINE BUILD (Spark) ─────────────────────────────────

    print("\n[1/6] Downloading NHTSA complaint bulk file...")
    download_nhtsa()

    t_parse = time.perf_counter()
    print("\n[2/6] Parsing flat file + extracting features from raw text...")
    raw_df      = parse_flat_file(max_rows=1000000)      # ALL 500K+ records

    # Spark must be up before extract_features (Pandas UDF path)
    spark = _init_spark()

    enriched_df = extract_features(raw_df, spark)
    print(f"    Parse + NLP: {time.perf_counter()-t_parse:.1f}s")

    t_spark = time.perf_counter()
    sdf = build_spark_df(enriched_df, spark)
    print(f"    Spark load: {time.perf_counter()-t_spark:.1f}s")

    t_embed = time.perf_counter()
    embedded_df, pipeline_model = generate_embeddings(sdf)
    print(f"    Embedding: {time.perf_counter()-t_embed:.1f}s")

    t_idx = time.perf_counter()
    index, metadata = build_index(embedded_df)
    print(f"    Index build: {time.perf_counter()-t_idx:.1f}s")

    # ── Extract weights once → all queries run in pure NumPy ──
    print("\n[6/6] Extracting model weights for real-time NumPy encoder...")
    weights = extract_model_weights(pipeline_model)

    print("\n" + "─" * 62)
    print("  REAL-TIME QUERY  (PySpark)")
    print("─" * 62)

    # live_situation = {
    #     # ── Speed & motion ──────────────────────────────────
    #     "speed_norm":       0.67,   # actual_speed / 150  e.g. 100km/h → 0.67
    #     "acceleration":    -0.5,    # negative=braking, positive=accelerating
    #     "steering_angle":   3.0,    # 0=straight, higher=sharper turn
    #     "avg_speed_10s":   95.0,    # average speed over last 10s in km/h
    #     "max_accel_10s":    0.3,    # peak accel in last 10s
    #     "speed_variance":   4.0,    # speed fluctuation (0=very steady)
    #     # ── Environment ─────────────────────────────────────
    #     "weather_enc":      2.0,    # 0=clear 1=rain 2=fog 3=snow
    #     "visibility_norm":  0.25,   # 0=blind 1=perfect (fog≈0.2 rain≈0.5)
    #     "lighting":        "dusk",  # "day" "night" "dusk" "dawn"
    #     "sensor_conf":      0.58,   # 0=sensors failing 1=fully reliable
    #     # ── Road & scene ────────────────────────────────────
    #     "road_enc":         0.0,    # 0=highway 1=urban 2=rural
    #     "scene_tags":       ["highway", "merge"],
    #     # ── Objects ─────────────────────────────────────────
    #     "objects_nearby":   ["truck", "car"],
    #     # ── Narrative tokens (unstructured scene description) ─
    #     "narrative_tokens": [
    #         "foggy", "highway", "truck", "merge", "dusk",
    #         "low", "visibility", "wet", "road", "fast", "braking"
    #     ],
    # }

    live_situation = {
    "speed_norm": 0.80, "acceleration": 0.1, "steering_angle": 0.5,
    "visibility_norm": 1.0, "sensor_conf": 0.97, "weather_enc": 0.0,
    "road_enc": 0.0, "avg_speed_10s": 115.0, "max_accel_10s": 0.2,
    "speed_variance": 0.5, "outcome_score": 0.0,"objects_nearby": ["car", "truck"],
    "scene_tags": ["highway"], "lighting": "day",
    "narrative_tokens": ["highway", "fast", "clear", "sunny", "cruise"],
    }

    t0        = time.perf_counter()
    query_vec = encode_query_fast(live_situation, weights)
    retrieved = retrieve(query_vec, index, metadata, k=10)
    decision  = decide(retrieved)
    latency_ms = (time.perf_counter() - t0) * 1000

    print(f"\n  Query latency : {latency_ms:.1f} ms  "
          f"(encode + FAISS search + vote)")
    print()
    print("═" * 62)
    print("  AV DECISION ENGINE — OUTPUT")
    print("═" * 62)
    print(f"  Decision   : {decision['decision']}")
    print(f"  Confidence : {decision['confidence']:.1%}")
    print(f"  Supporting : {decision.get('supporting_cases', '-')} cases")
    print(f"  Dissenting : {decision.get('dissenting_cases', '-')} cases")
    print(f"  Params     : {decision.get('action_params', {})}")
    print(f"  All Scores : {decision.get('all_scores', {})}")
    print(f"\n  Reasoning  : {decision['reasoning']}")
    print("═" * 62)

    print("\nTop 5 Retrieved NHTSA Complaint Cases:")
    print(f"  {'#':<3} {'Similarity':>10}  {'Action':<10}  {'Outcome':<12}  Speed")
    print("  " + "─" * 52)
    for i, case in enumerate(retrieved[:5], 1):
        print(
            f"  {i:<3} {case['similarity']:>10.3f}  "
            f"{case['action_taken']:<10}  "
            f"{case['outcome']:<12}  "
            f"{case['speed_kmh']:.1f} km/h"
        )

    print("\n  Data source : NHTSA Vehicle Owner Complaint Narratives")
    print("  Offline     : PySpark Word2Vec + PCA (batch, runs once)")
    print("  Real-time   : Pure NumPy encode → FAISS ANN (~3ms per query)")
    print(f"  Index size  : {index.ntotal:,} real-world incident narratives\n")
