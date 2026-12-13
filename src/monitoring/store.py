"""Small SQLite store for deployment telemetry; scientific files stay read-only."""
from __future__ import annotations

import csv
import io
import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(os.getenv("LIGHTSHIFT_DB_PATH", "data/platform/monitoring.sqlite3"))
_lock = threading.RLock()


def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH, timeout=20)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    return db


def init_db():
    with _lock, connect() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS inspections (
            prediction_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, category TEXT NOT NULL,
            method TEXT NOT NULL, lighting_family TEXT, lighting_factor REAL,
            input_condition TEXT NOT NULL, source_mode TEXT NOT NULL,
            score REAL NOT NULL, threshold REAL, decision TEXT NOT NULL,
            latency_ms REAL NOT NULL, model_version TEXT NOT NULL, calibration_version TEXT NOT NULL,
            calibration_id TEXT,
            actual_label INTEGER, error TEXT
        );
        CREATE INDEX IF NOT EXISTS ix_inspections_created ON inspections(created_at);
        CREATE INDEX IF NOT EXISTS ix_inspections_filter ON inspections(category, method, decision);
        CREATE TABLE IF NOT EXISTS calibrations (
            calibration_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, category TEXT NOT NULL,
            method TEXT NOT NULL, lighting_family TEXT NOT NULL, lighting_factor REAL NOT NULL,
            alpha REAL NOT NULL, sample_count INTEGER NOT NULL, rank INTEGER NOT NULL,
            threshold REAL, status TEXT NOT NULL, artifact_path TEXT, metadata_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS drift_alerts (
            alert_id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
            category TEXT NOT NULL, method TEXT NOT NULL, calibration_version TEXT NOT NULL,
            sample_count INTEGER NOT NULL, reference_count INTEGER NOT NULL, ks_stat REAL,
            ks_pvalue REAL, wasserstein REAL, mean_shift REAL, alert_level TEXT NOT NULL,
            detail_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS service_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
            level TEXT NOT NULL, service TEXT NOT NULL, message TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS periodic_metrics (
            metric_id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
            metric_name TEXT NOT NULL, value REAL NOT NULL, category TEXT, method TEXT
        );
        """)
        columns = {row[1] for row in db.execute("PRAGMA table_info(inspections)")}
        if "calibration_id" not in columns:
            db.execute("ALTER TABLE inspections ADD COLUMN calibration_id TEXT")


def utcnow():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log_prediction(result: dict, *, source_mode: str):
    with _lock, connect() as db:
        db.execute("""INSERT OR REPLACE INTO inspections
        (prediction_id,created_at,category,method,lighting_family,lighting_factor,input_condition,source_mode,
         score,threshold,decision,latency_ms,model_version,calibration_version,calibration_id)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
            result["prediction_id"], result["created_at"], result["category"], result["method"],
            result.get("lighting_family"), result.get("lighting_factor"), result["input_condition"], source_mode,
            result["score"], result.get("threshold"), result["decision"], result["inference_ms"],
            result["model_version"], result["calibration_version"], result.get("calibration_id"),
        ))


def records(*, limit=500, category=None, method=None, decision=None, since=None, source_mode=None,
            memory_bank=None, seed=None):
    clauses, values = [], []
    for col, value in (("category", category), ("method", method), ("decision", decision), ("source_mode", source_mode)):
        if value:
            clauses.append(f"{col}=?"); values.append(value)
    if memory_bank:
        if memory_bank not in {"Vanilla", "B1"}: return []
        from src.serving.engine import METHODS, METHOD_BANK
        method_ids=[m for m in METHODS if METHOD_BANK[m]==memory_bank]
        clauses.append("method IN ("+",".join("?" for _ in method_ids)+")"); values.extend(method_ids)
    if seed is not None:
        if str(seed)!="42": return []
        from src.serving.engine import METHODS
        clauses.append("method IN ("+",".join("?" for _ in METHODS)+")"); values.extend(METHODS)
    if since:
        clauses.append("created_at>=?"); values.append(since)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    with connect() as db:
        rows = db.execute(f"SELECT * FROM inspections{where} ORDER BY created_at DESC LIMIT ?", [*values, min(max(int(limit), 1), 5000)]).fetchall()
        result=[dict(row) for row in rows]
    from src.serving.engine import METHOD_BANK, METHOD_REGISTRY
    for item in result:
        metadata=METHOD_REGISTRY.get(item.get("method"),{})
        item["memory_bank"]=metadata.get("memory_bank", "unknown")
        item["seed"]=metadata.get("seed")
        item["alignment"]=metadata.get("alignment")
        item["threshold_is_infinite"]=item.get("threshold") is None
    return result


def metrics():
    with connect() as db:
        rows = db.execute("SELECT decision, latency_ms FROM inspections WHERE source_mode='production'").fetchall()
        labeled = db.execute("SELECT decision,actual_label FROM inspections WHERE source_mode='production' AND actual_label IS NOT NULL").fetchall()
        errors = db.execute("SELECT count(*) FROM service_events WHERE level='error'").fetchone()[0]
    latencies = sorted(float(row["latency_ms"]) for row in rows)
    n = len(rows)
    def pct(p):
        if not latencies: return None
        import numpy as np
        return float(np.quantile(latencies, p))
    anomalies = sum(row["decision"] == "Anomaly" for row in rows)
    label_metrics = None
    if labeled:
        tp=sum(bool(r["actual_label"]) and r["decision"]=="Anomaly" for r in labeled)
        fp=sum(not bool(r["actual_label"]) and r["decision"]=="Anomaly" for r in labeled)
        fn=sum(bool(r["actual_label"]) and r["decision"]!="Anomaly" for r in labeled)
        tn=len(labeled)-tp-fp-fn
        div=lambda a,b: a/b if b else None
        label_metrics={"labeled_count":len(labeled),"accuracy":div(tp+tn,len(labeled)),
                       "precision":div(tp,tp+fp),"recall":div(tp,tp+fn),"f1":div(2*tp,2*tp+fp+fn),
                       "fpr":div(fp,fp+tn),"fnr":div(fn,fn+tp),"specificity":div(tn,tn+fp)}
    return {"inspection_count": n, "normal_count": n-anomalies, "anomaly_count": anomalies,
            "alert_rate": anomalies/n if n else None, "mean_latency_ms": sum(latencies)/n if n else None,
            "median_latency_ms": pct(.5), "p95_latency_ms": pct(.95), "error_count": errors,
            "alert_rate_is_fpr": False, "labeled_metrics": label_metrics,
            "drift_indicators": ["KS two-sample test", "Wasserstein distance", "mean shift"]}


def set_actual_label(prediction_id: str, label: bool):
    with _lock, connect() as db:
        cur = db.execute("UPDATE inspections SET actual_label=? WHERE prediction_id=?", (int(label), prediction_id))
        return cur.rowcount > 0


def export_csv(rows) -> str:
    if not rows: return ""
    output = io.StringIO(); writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
    writer.writeheader(); writer.writerows(rows)
    return output.getvalue()
