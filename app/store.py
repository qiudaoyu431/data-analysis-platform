"""数据集存储：SQLite 元数据 + 文件落盘，清洗结果 pickle 缓存。"""
from __future__ import annotations

import io
import json
import os
import sqlite3
import uuid
from pathlib import Path

import pandas as pd

from .analysis import clean_dataframe

BASE = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DATA_DIR", BASE / "data"))
UPLOAD_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "platform.db"

SAMPLES = {
    "ecommerce_sales": ("电商销售示例（2025-2026 订单）", "ecommerce_sales.csv"),
    "user_behavior": ("用户行为示例（90天特征）", "user_behavior.csv"),
}


def _conn() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE IF NOT EXISTS datasets(
        id TEXT PRIMARY KEY, name TEXT, source TEXT, rows INTEGER,
        clean_report TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    return conn


def _register(name: str, source: str, raw: pd.DataFrame) -> dict:
    cleaned, report = clean_dataframe(raw)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    ds_id = uuid.uuid4().hex[:12]
    cleaned.to_pickle(UPLOAD_DIR / f"{ds_id}.pkl")
    with _conn() as conn:
        conn.execute("INSERT INTO datasets VALUES (?,?,?,?,?,CURRENT_TIMESTAMP)",
                     (ds_id, name, source, len(cleaned), json.dumps(report, ensure_ascii=False)))
    return {"id": ds_id, "name": name, "source": source,
            "rows": len(cleaned), "clean_report": report}


def load_sample(key: str) -> dict:
    if key not in SAMPLES:
        raise KeyError(key)
    name, fname = SAMPLES[key]
    return _register(name, "sample", pd.read_csv(DATA_DIR / fname))


def load_upload(filename: str, content: bytes) -> dict:
    lower = filename.lower()
    if lower.endswith(".csv"):
        raw = pd.read_csv(io.BytesIO(content))
    elif lower.endswith((".xlsx", ".xls")):
        raw = pd.read_excel(io.BytesIO(content))
    else:
        raise ValueError("仅支持 CSV / Excel 文件")
    if raw.empty:
        raise ValueError("文件为空或无数据行")
    return _register(filename, "upload", raw)


def list_datasets() -> list[dict]:
    with _conn() as conn:
        rows = conn.execute(
            "SELECT id,name,source,rows,created_at FROM datasets ORDER BY created_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def get_dataset(ds_id: str) -> tuple[dict, pd.DataFrame]:
    with _conn() as conn:
        row = conn.execute("SELECT * FROM datasets WHERE id=?", (ds_id,)).fetchone()
    if row is None:
        raise KeyError(ds_id)
    meta = dict(row)
    meta["clean_report"] = json.loads(meta["clean_report"])
    return meta, pd.read_pickle(UPLOAD_DIR / f"{ds_id}.pkl")
