import io
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import analysis
from app.main import app

client = TestClient(app)


@pytest.fixture(scope="module")
def sales():
    raw = pd.read_csv("data/ecommerce_sales.csv")
    cleaned, report = analysis.clean_dataframe(raw)
    return raw, cleaned, report


def test_cleaning_removes_dup_and_missing(sales):
    raw, cleaned, report = sales
    assert report["before"]["duplicate_rows"] > 0
    assert report["before"]["missing_cells"] > 0
    assert report["after"]["duplicate_rows"] == 0
    assert report["after"]["missing_cells"] == 0
    assert len(cleaned) < len(raw)
    # 异常大额被截断
    assert cleaned["amount"].max() < raw["amount"].max()


def test_trend_yoy_mom(sales):
    _, cleaned, _ = sales
    t = analysis.trend_analysis(cleaned, "order_date", "amount")
    assert len(t["monthly"]) == 24
    assert t["monthly"][12]["yoy_pct"] is not None
    assert t["monthly"][1]["mom_pct"] is not None


def test_anomaly_methods(sales):
    _, cleaned, _ = sales
    for method in ("iqr", "zscore", "isolation_forest"):
        r = analysis.detect_anomalies(cleaned, "amount", method)
        assert r["anomaly_count"] > 0, method
        assert 0 < r["anomaly_rate"] < 30, method


def test_segment_users():
    raw = pd.read_csv("data/user_behavior.csv")
    cleaned, _ = analysis.clean_dataframe(raw)
    feats = ["visit_days_90d", "order_count_90d", "avg_order_amount",
             "total_amount_90d", "days_since_last_order"]
    r = analysis.segment_users(cleaned, feats)
    assert r["k"] in range(2, 7)
    assert sum(p["size"] for p in r["profiles"]) == len(cleaned)
    assert r["silhouette"] > 0.1  # 三类客群结构应被识别


def test_forecast_evaluation(sales):
    _, cleaned, _ = sales
    r = analysis.forecast_sales(cleaned, "order_date", "amount")
    assert len(r["forecast"]) == 3
    for model in ("linear_regression", "moving_average_3"):
        assert r["evaluation"][model]["mae"] > 0
        assert r["evaluation"][model]["mape_pct"] < 60


def test_parse_question_grouped(sales):
    _, cleaned, _ = sales
    r = analysis.parse_question("各品类的销售额是多少", cleaned)
    assert r["type"] == "grouped" and r["parsed"]["dimension"] == "品类"
    assert len(r["rows"]) == 5
    r2 = analysis.parse_question("销售额最高的3个地区", cleaned)
    assert len(r2["rows"]) == 3 and r2["rows"][0]["value"] >= r2["rows"][1]["value"]
    r3 = analysis.parse_question("2026年每个月的订单量", cleaned)
    assert r3["parsed"]["year"] == 2026 and len(r3["rows"]) == 12


def test_api_flow_upload_analyze_export():
    r = client.post("/api/datasets/sample/ecommerce_sales")
    assert r.status_code == 200
    ds_id = r.json()["id"]
    assert client.get(f"/api/datasets/{ds_id}/describe").status_code == 200
    assert client.get(f"/api/datasets/{ds_id}/trend").status_code == 200
    assert client.get(f"/api/datasets/{ds_id}/forecast").status_code == 200
    ask = client.post(f"/api/datasets/{ds_id}/ask",
                      json={"question": "各渠道的订单量"})
    assert ask.status_code == 200 and ask.json()["rows"]
    xlsx = client.get(f"/api/datasets/{ds_id}/report.xlsx")
    assert xlsx.status_code == 200 and len(xlsx.content) > 5000
    html = client.get(f"/api/datasets/{ds_id}/report.html")
    assert "数据分析报告" in html.text


def test_api_upload_csv_and_reject_bad():
    csv = "date,amount\n2026-01-01,100\n2026-01-02,200\n"
    r = client.post("/api/datasets/upload",
                    files={"file": ("t.csv", io.BytesIO(csv.encode()), "text/csv")})
    assert r.status_code == 200
    bad = client.post("/api/datasets/upload",
                      files={"file": ("t.txt", io.BytesIO(b"x"), "text/plain")})
    assert bad.status_code == 400
