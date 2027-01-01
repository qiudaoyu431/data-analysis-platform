"""智能数据分析核心引擎。

模块划分（面试讲解对应）：
- clean_dataframe      数据清洗流水线：类型推断→去重→缺失填充→异常截断，产出前后对比报告
- describe             探索分析：描述统计 / 相关性 / 分布直方图
- trend_analysis       趋势：按月聚合、同比、环比、移动平均
- detect_anomalies     异常检测：IQR / Z-score / 孤立森林 三种方法
- segment_users        KMeans 用户分群（标准化 + 轮廓系数选 k）
- forecast_sales       销量预测：线性回归 vs 移动平均，留出集真实评估 MAE/MAPE
- parse_question       自然语言问数：规则解析中文问题 → 结构化指标查询
"""
from __future__ import annotations

import re
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, silhouette_score
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------- 清洗
def clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """清洗流水线，返回 (清洗后 df, 报告)。每一步都记录影响行数。"""
    before = _profile(df)
    steps = []
    out = df.copy()

    # 1) 类型推断：能转数值的列转数值，能转日期的列转日期
    for col in out.columns:
        if not (pd.api.types.is_numeric_dtype(out[col]) or pd.api.types.is_datetime64_any_dtype(out[col])):
            num = pd.to_numeric(out[col], errors="coerce")
            if num.notna().mean() > 0.9:
                out[col] = num
                steps.append(f"列 {col} 推断为数值型")
                continue
            dt = pd.to_datetime(out[col], errors="coerce")
            if dt.notna().mean() > 0.9:
                out[col] = dt
                steps.append(f"列 {col} 推断为日期型")

    # 2) 去重（整行重复）
    dup = int(out.duplicated().sum())
    if dup:
        out = out.drop_duplicates()
        steps.append(f"删除整行重复 {dup} 行")

    # 3) 缺失填充：数值列中位数（抗异常），类别列众数，日期列前向填充后丢弃残余
    for col in out.columns:
        miss = int(out[col].isna().sum())
        if not miss:
            continue
        if pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].fillna(out[col].median())
            steps.append(f"列 {col} 缺失 {miss} 个 → 中位数填充")
        elif pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].ffill()
            steps.append(f"列 {col} 缺失 {miss} 个 → 前向填充")
        else:
            mode = out[col].mode(dropna=True)
            out[col] = out[col].fillna(mode.iloc[0] if len(mode) else "未知")
            steps.append(f"列 {col} 缺失 {miss} 个 → 众数填充")

    # 4) 异常截断：数值列 IQR 法 winsorize（不删行，截断到 [Q1-3IQR, Q3+3IQR]）
    for col in out.select_dtypes(include=[np.number]).columns:
        q1, q3 = out[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr == 0:
            continue
        lo, hi = q1 - 3 * iqr, q3 + 3 * iqr
        n_out = int(((out[col] < lo) | (out[col] > hi)).sum())
        if n_out:
            out[col] = out[col].clip(lo, hi)
            steps.append(f"列 {col} 异常值 {n_out} 个 → IQR(3倍) 截断到 [{lo:.1f}, {hi:.1f}]")

    out = out.reset_index(drop=True)
    return out, {"before": before, "after": _profile(out), "steps": steps}


def _profile(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)), "cols": int(df.shape[1]),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "columns": [
            {"name": str(c), "dtype": str(df[c].dtype),
             "missing": int(df[c].isna().sum()),
             "unique": int(df[c].nunique(dropna=True))}
            for c in df.columns
        ],
    }


# ---------------------------------------------------------------- 探索分析
def describe(df: pd.DataFrame) -> dict:
    numeric = df.select_dtypes(include=[np.number])
    stats = []
    for col in numeric.columns:
        s = numeric[col].dropna()
        stats.append({
            "column": str(col), "count": int(s.count()),
            "mean": round(float(s.mean()), 2), "std": round(float(s.std()), 2),
            "min": round(float(s.min()), 2), "p25": round(float(s.quantile(.25)), 2),
            "median": round(float(s.median()), 2), "p75": round(float(s.quantile(.75)), 2),
            "max": round(float(s.max()), 2),
        })
    corr = []
    if numeric.shape[1] >= 2:
        cm = numeric.corr(numeric_only=True)
        for i, a in enumerate(cm.columns):
            for b in cm.columns[i + 1:]:
                corr.append({"a": str(a), "b": str(b), "r": round(float(cm.loc[a, b]), 3)})
        corr.sort(key=lambda x: -abs(x["r"]))
    histograms = {}
    for col in numeric.columns[:6]:
        counts, edges = np.histogram(numeric[col].dropna(), bins=12)
        histograms[str(col)] = {
            "counts": counts.tolist(),
            "edges": [round(float(e), 2) for e in edges],
        }
    cats = {}
    for col in df.select_dtypes(include=["object", "string", "category"]).columns[:6]:
        vc = df[col].value_counts(dropna=False).head(10)
        cats[str(col)] = [{"value": str(k), "count": int(v)} for k, v in vc.items()]
    return {"numeric_stats": stats, "correlations": corr,
            "histograms": histograms, "categories": cats}


# ---------------------------------------------------------------- 趋势
def trend_analysis(df: pd.DataFrame, date_col: str, value_col: str,
                   agg: str = "sum") -> dict:
    """按月聚合 + 同比/环比 + 3期移动平均。"""
    s = df[[date_col, value_col]].dropna().copy()
    s[date_col] = pd.to_datetime(s[date_col])
    monthly = s.set_index(date_col)[value_col].resample("ME").agg(agg)
    mom = monthly.pct_change(1) * 100          # 环比
    yoy = monthly.pct_change(12) * 100         # 同比（需 >=13 个月）
    ma3 = monthly.rolling(3).mean()
    rows = []
    for ts in monthly.index:
        rows.append({
            "month": ts.strftime("%Y-%m"),
            "value": round(float(monthly[ts]), 2),
            "mom_pct": None if pd.isna(mom[ts]) else round(float(mom[ts]), 2),
            "yoy_pct": None if pd.isna(yoy[ts]) else round(float(yoy[ts]), 2),
            "ma3": None if pd.isna(ma3[ts]) else round(float(ma3[ts]), 2),
        })
    return {"date_col": date_col, "value_col": value_col, "agg": agg, "monthly": rows}


# ---------------------------------------------------------------- 异常检测
def detect_anomalies(df: pd.DataFrame, column: str, method: str = "iqr",
                     contamination: float = 0.02) -> dict:
    s = df[column].dropna()
    if method == "iqr":
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask = (s < lo) | (s > hi)
        detail = {"q1": round(float(q1), 2), "q3": round(float(q3), 2),
                  "lower": round(float(lo), 2), "upper": round(float(hi), 2)}
    elif method == "zscore":
        # 稳健 Z-score（中位数/MAD）：金额类重尾分布下经典 z-score 会被异常值
        # 本身抬高均值与标准差而漏检，MAD 版本抗污染，阈值 3.5（Iglewicz-Hoaglin）
        med = s.median()
        mad = (s - med).abs().median()
        rz = 0.6745 * (s - med) / mad if mad else s * 0
        mask = rz.abs() > 3.5
        detail = {"median": round(float(med), 2), "mad": round(float(mad), 2),
                  "threshold": "|robust z| > 3.5"}
    elif method == "isolation_forest":
        # 多变量：用全部数值列建模，报告在目标列上的异常行
        X = df.select_dtypes(include=[np.number]).dropna()
        model = IsolationForest(contamination=contamination, random_state=42)
        pred = model.fit_predict(X)
        mask = pd.Series(pred == -1, index=X.index).reindex(s.index).fillna(False)
        detail = {"contamination": contamination,
                  "features": [str(c) for c in X.columns]}
    else:
        raise ValueError(f"未知方法: {method}")
    idx = s[mask].index
    return {
        "column": column, "method": method, "detail": detail,
        "total": int(len(s)), "anomaly_count": int(mask.sum()),
        "anomaly_rate": round(float(mask.mean()) * 100, 2),
        "samples": [{"index": int(i), "value": round(float(df.at[i, column]), 2)}
                    for i in list(idx)[:20]],
    }


# ---------------------------------------------------------------- 分群
def segment_users(df: pd.DataFrame, features: list[str],
                  k: int | None = None) -> dict:
    """KMeans 分群：标准化 → (未指定 k 时用轮廓系数在 2..6 选) → 簇画像。"""
    X = df[features].dropna()
    Xs = StandardScaler().fit_transform(X)
    scores = {}
    if k is None:
        for cand in range(2, 7):
            labels = KMeans(n_clusters=cand, n_init=10, random_state=42).fit_predict(Xs)
            scores[cand] = round(float(silhouette_score(Xs, labels)), 4)
        k = max(scores, key=scores.get)
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xs)
    labels = pd.Series(km.labels_, index=X.index)
    sil = round(float(silhouette_score(Xs, km.labels_)), 4)
    profiles = []
    for c in range(k):
        sub = X[labels == c]
        profiles.append({
            "cluster": c, "size": int(len(sub)),
            "share_pct": round(len(sub) / len(X) * 100, 1),
            "means": {f: round(float(sub[f].mean()), 2) for f in features},
        })
    # 按总消费类特征排序命名：用第一个特征均值做粗略标签在前端完成，这里只给数据
    return {"k": int(k), "silhouette": sil, "silhouette_by_k": scores,
            "features": features, "profiles": profiles}


# ---------------------------------------------------------------- 预测
def forecast_sales(df: pd.DataFrame, date_col: str, value_col: str,
                   horizon: int = 3, holdout: int = 3) -> dict:
    """月度序列预测：线性回归（趋势+月份季节哑变量）vs 移动平均。

    最后 holdout 个月作留出集真实评估 MAE/MAPE，再用全量数据外推 horizon 个月。
    """
    s = df[[date_col, value_col]].dropna().copy()
    s[date_col] = pd.to_datetime(s[date_col])
    monthly = s.set_index(date_col)[value_col].resample("ME").sum()
    if len(monthly) < holdout + 8:
        raise ValueError("月度数据不足，至少需要 11 个月")
    y = monthly.values.astype(float)
    t = np.arange(len(y))

    def design(tt, months):
        cols = [tt, tt ** 2 / 100.0]  # 趋势 + 轻微二次项
        for m in range(2, 13):
            cols.append((months == m).astype(float))
        return np.column_stack(cols)

    months = monthly.index.month.values
    X = design(t, months)
    # 留出评估
    lr = LinearRegression().fit(X[:-holdout], y[:-holdout])
    pred_lr = lr.predict(X[-holdout:])
    ma_pred = np.array([y[-holdout - 3 + i: -holdout + i].mean() if i else y[-holdout - 3:-holdout].mean()
                        for i in range(holdout)])
    def metrics(pred):
        mae = mean_absolute_error(y[-holdout:], pred)
        mape = np.mean(np.abs((y[-holdout:] - pred) / y[-holdout:])) * 100
        return {"mae": round(float(mae), 2), "mape_pct": round(float(mape), 2)}
    # 全量训练 + 外推
    lr_full = LinearRegression().fit(X, y)
    future_idx = pd.date_range(monthly.index[-1] + pd.offsets.MonthEnd(1),
                                periods=horizon, freq="ME")
    ft = np.arange(len(y), len(y) + horizon)
    fpred = lr_full.predict(design(ft, future_idx.month.values))
    return {
        "history": [{"month": ts.strftime("%Y-%m"), "value": round(float(v), 2)}
                    for ts, v in monthly.items()],
        "holdout_months": [ts.strftime("%Y-%m") for ts in monthly.index[-holdout:]],
        "evaluation": {
            "linear_regression": {**metrics(pred_lr),
                                  "pred": [round(float(p), 2) for p in pred_lr]},
            "moving_average_3": {**metrics(ma_pred),
                                 "pred": [round(float(p), 2) for p in ma_pred]},
            "actual": [round(float(v), 2) for v in y[-holdout:]],
        },
        "forecast": [{"month": ts.strftime("%Y-%m"), "value": round(float(v), 2)}
                     for ts, v in zip(future_idx, fpred)],
    }


# ---------------------------------------------------------------- 自然语言问数
# 指标词典：中文说法 -> (列名候选, 聚合方式)
METRICS = {
    "销售额": (["amount", "total_amount_90d", "sales"], "sum"),
    "销售金额": (["amount", "total_amount_90d"], "sum"),
    "订单量": (["order_id", "order_count_90d"], "count"),
    "订单数": (["order_id", "order_count_90d"], "count"),
    "销量": (["quantity"], "sum"),
    "客单价": (["avg_order_amount", "amount"], "mean"),
    "用户数": (["user_id"], "nunique"),
    "访问天数": (["visit_days_90d"], "mean"),
}
# 维度词典：中文说法 -> 列名候选
DIMENSIONS = {
    "品类": ["category"], "类别": ["category"], "地区": ["region"],
    "区域": ["region"], "渠道": ["channel"], "城市等级": ["city_tier"],
    "月份": ["__month__"], "月": ["__month__"],
}


def parse_question(question: str, df: pd.DataFrame) -> dict:
    """规则解析：指标 + 维度 + TopN + 时间过滤，返回结构化查询与结果。

    例：「各品类的销售额是多少」「销售额最高的3个地区」「2026年每个月的订单量」
    生产环境可把解析层换成 LLM function calling，执行层不变（见面试文档）。
    """
    q = question.strip()
    metric_name, metric_col, agg = None, None, "sum"
    for name, (cands, a) in METRICS.items():
        if name in q:
            col = next((c for c in cands if c in df.columns), None)
            if col:
                metric_name, metric_col, agg = name, col, a
                break
    if metric_col is None:  # 兜底：第一个数值列求和
        nums = df.select_dtypes(include=[np.number]).columns
        if len(nums) == 0:
            raise ValueError("数据中没有可分析的数值列")
        metric_name, metric_col, agg = str(nums[0]), str(nums[0]), "sum"

    dim_name, dim_col = None, None
    for name, cands in DIMENSIONS.items():
        if name in q:
            col = next((c for c in cands
                        if c == "__month__" or c in df.columns), None)
            if col:
                dim_name, dim_col = name, col
                break

    topn = None
    m = re.search(r"(?:最高|最大|最多|前|top)的?\s*(\d+)", q, re.I)
    if m:
        topn = int(m.group(1))
    year = None
    m = re.search(r"(20\d{2})\s*年", q)
    if m:
        year = int(m.group(1))

    work = df.copy()
    date_cols = [c for c in work.columns
                 if pd.api.types.is_datetime64_any_dtype(work[c])]
    if year and date_cols:
        work = work[work[date_cols[0]].dt.year == year]

    parsed = {"metric": metric_name, "metric_col": metric_col, "agg": agg,
              "dimension": dim_name, "topn": topn, "year": year}
    if dim_col is None:
        val = _aggregate(work[metric_col], agg)
        return {"parsed": parsed, "type": "scalar",
                "answer": f"{(str(year)+'年') if year else ''}{metric_name}为 {val:,.2f}",
                "value": round(float(val), 2)}
    if dim_col == "__month__":
        if not date_cols:
            raise ValueError("数据中没有日期列，无法按月统计")
        work["__month__"] = work[date_cols[0]].dt.strftime("%Y-%m")
        dim_col = "__month__"
    grouped = work.groupby(dim_col)[metric_col].agg(
        {"sum": "sum", "count": "count", "mean": "mean", "nunique": "nunique"}[agg])
    grouped = grouped.sort_values(ascending=False)
    if dim_col == "__month__":
        grouped = grouped.sort_index()
    if topn:
        grouped = grouped.head(topn)
    rows = [{"key": str(k), "value": round(float(v), 2)} for k, v in grouped.items()]
    top = rows[0] if rows else None
    answer = (f"按{dim_name}统计{metric_name}，最高的是 {top['key']}（{top['value']:,.2f}），"
              f"共 {len(rows)} 组") if top else "无数据"
    return {"parsed": parsed, "type": "grouped", "answer": answer, "rows": rows}


def _aggregate(s: pd.Series, agg: str) -> float:
    return {"sum": s.sum, "count": s.count, "mean": s.mean,
            "nunique": s.nunique}[agg]()
