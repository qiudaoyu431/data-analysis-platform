"""智能数据分析与自动化报表生成平台 API。

启动：uvicorn app.main:app --port 8000 → http://localhost:8000
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import analysis, report, store

app = FastAPI(title="智能数据分析与自动化报表生成平台", version="1.0.0")
BASE = Path(__file__).resolve().parent.parent


def _get(ds_id: str):
    try:
        return store.get_dataset(ds_id)
    except KeyError:
        raise HTTPException(404, "数据集不存在")


def _date_value_cols(df: pd.DataFrame) -> tuple[str | None, str | None]:
    dates = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    nums = [c for c in df.select_dtypes(include="number").columns]
    # 金额类列优先作趋势值
    value = next((c for c in nums if any(k in str(c) for k in
                                         ("amount", "sales", "revenue"))),
                 nums[0] if nums else None)
    return (dates[0] if dates else None), value


@app.get("/api/health")
def health():
    return {"status": "ok", "datasets": len(store.list_datasets()),
            "llm_configured": bool(os.environ.get("LLM_API_KEY"))}


@app.get("/api/samples")
def samples():
    return [{"key": k, "name": v[0]} for k, v in store.SAMPLES.items()]


@app.post("/api/datasets/sample/{key}")
def load_sample(key: str):
    try:
        return store.load_sample(key)
    except KeyError:
        raise HTTPException(404, "示例数据集不存在")


@app.post("/api/datasets/upload")
async def upload(file: UploadFile = File(...)):
    content = await file.read()
    if len(content) > 20 * 1024 * 1024:
        raise HTTPException(413, "文件超过 20MB")
    try:
        return store.load_upload(file.filename or "upload.csv", content)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/datasets")
def datasets():
    return store.list_datasets()


@app.get("/api/datasets/{ds_id}")
def dataset_detail(ds_id: str):
    meta, df = _get(ds_id)
    meta["preview"] = df.head(10).astype(str).to_dict("records")
    meta["columns"] = [str(c) for c in df.columns]
    return meta


@app.get("/api/datasets/{ds_id}/describe")
def describe(ds_id: str):
    _, df = _get(ds_id)
    return analysis.describe(df)


@app.get("/api/datasets/{ds_id}/trend")
def trend(ds_id: str, date_col: str | None = None, value_col: str | None = None):
    _, df = _get(ds_id)
    d, v = _date_value_cols(df)
    date_col, value_col = date_col or d, value_col or v
    if not date_col or not value_col:
        raise HTTPException(400, "缺少日期列或数值列，无法做趋势分析")
    return analysis.trend_analysis(df, date_col, value_col)


class AnomalyReq(BaseModel):
    column: str
    method: str = "iqr"


@app.post("/api/datasets/{ds_id}/anomalies")
def anomalies(ds_id: str, req: AnomalyReq):
    _, df = _get(ds_id)
    if req.column not in df.columns:
        raise HTTPException(400, f"列 {req.column} 不存在")
    try:
        return analysis.detect_anomalies(df, req.column, req.method)
    except ValueError as e:
        raise HTTPException(400, str(e))


class SegmentReq(BaseModel):
    features: list[str] | None = None
    k: int | None = None


@app.post("/api/datasets/{ds_id}/segments")
def segments(ds_id: str, req: SegmentReq = SegmentReq()):
    _, df = _get(ds_id)
    features = req.features or [str(c) for c in
                                 df.select_dtypes(include="number").columns][:5]
    if len(features) < 2:
        raise HTTPException(400, "分群至少需要 2 个数值特征")
    return analysis.segment_users(df, features, req.k)


@app.get("/api/datasets/{ds_id}/forecast")
def forecast(ds_id: str, horizon: int = 3):
    _, df = _get(ds_id)
    d, v = _date_value_cols(df)
    if not d or not v:
        raise HTTPException(400, "缺少日期列或数值列，无法预测")
    try:
        return analysis.forecast_sales(df, d, v, horizon=horizon)
    except ValueError as e:
        raise HTTPException(400, str(e))


class AskReq(BaseModel):
    question: str


@app.post("/api/datasets/{ds_id}/ask")
def ask(ds_id: str, req: AskReq):
    _, df = _get(ds_id)
    try:
        return analysis.parse_question(req.question, df)
    except ValueError as e:
        raise HTTPException(400, str(e))


def _report_inputs(ds_id: str):
    meta, df = _get(ds_id)
    d, v = _date_value_cols(df)
    trend_data = analysis.trend_analysis(df, d, v) if d and v else None
    anomaly_list = []
    for col in df.select_dtypes(include="number").columns[:4]:
        anomaly_list.append(analysis.detect_anomalies(df, str(col), "iqr"))
    return meta, df, trend_data, anomaly_list


@app.get("/api/datasets/{ds_id}/report.xlsx")
def report_xlsx(ds_id: str):
    meta, df, trend_data, anomaly_list = _report_inputs(ds_id)
    content = report.build_excel_report(
        meta["name"], meta["clean_report"], analysis.describe(df),
        trend_data, anomaly_list)
    return Response(content, media_type=(
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
        headers={"Content-Disposition": 'attachment; filename="analysis-report.xlsx"'})


@app.get("/api/datasets/{ds_id}/report.html")
def report_html(ds_id: str):
    meta, df, trend_data, _ = _report_inputs(ds_id)
    return HTMLResponse(report.build_html_report(
        meta["name"], meta["clean_report"], analysis.describe(df), trend_data))


@app.get("/")
def index():
    return FileResponse(BASE / "static" / "index.html")


app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")
