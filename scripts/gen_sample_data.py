"""生成两份示例数据集（固定随机种子，可复现）。

1. ecommerce_sales.csv  电商销售：2025-01 ~ 2026-12 两年订单，故意注入
   缺失值、重复行、异常金额，方便演示清洗流水线。
2. user_behavior.csv    用户行为：用户级特征（访问/下单/客单价等），
   供 KMeans 分群演示。
"""
import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(42)
OUT = Path(__file__).resolve().parent.parent / "data"


def gen_sales() -> pd.DataFrame:
    days = pd.date_range("2025-01-01", "2026-12-31", freq="D")
    categories = ["数码", "服饰", "家居", "美妆", "食品"]
    regions = ["华东", "华北", "华南", "华中", "西部"]
    channels = ["APP", "小程序", "PC", "线下"]
    rows = []
    oid = 1
    for d in days:
        # 基础量 + 年增长 + 周末效应 + 双11/618 大促峰值
        base = 28 + (d - days[0]).days * 0.02
        if d.weekday() >= 5:
            base *= 1.35
        if (d.month, d.day) in [(11, 11), (6, 18), (12, 12)]:
            base *= 4.5
        n = rng.poisson(base)
        for _ in range(n):
            cat = rng.choice(categories, p=[.3, .25, .2, .15, .1])
            price_base = {"数码": 1800, "服饰": 320, "家居": 450, "美妆": 260, "食品": 90}[cat]
            qty = int(rng.integers(1, 5))
            amount = round(float(rng.lognormal(np.log(price_base), 0.45)) * qty, 2)
            rows.append({
                "order_id": f"SO{oid:06d}", "order_date": d.date().isoformat(),
                "category": cat, "region": rng.choice(regions),
                "channel": rng.choice(channels, p=[.45, .3, .15, .1]),
                "quantity": qty, "amount": amount,
                "user_id": f"U{rng.integers(1, 3000):05d}",
            })
            oid += 1
    df = pd.DataFrame(rows)
    # 注入脏数据：缺失、重复、异常金额
    idx = rng.choice(df.index, 60, replace=False)
    df.loc[idx[:30], "amount"] = np.nan
    df.loc[idx[30:45], "region"] = None
    df.loc[idx[45:], "quantity"] = np.nan
    df = pd.concat([df, df.sample(40, random_state=1)], ignore_index=True)  # 重复行
    bad = rng.choice(df.index, 12, replace=False)
    df.loc[bad, "amount"] = df.loc[bad, "amount"].fillna(1000) * 100  # 异常大额
    return df.sample(frac=1, random_state=2).reset_index(drop=True)


def gen_users() -> pd.DataFrame:
    # 三类潜在客群：高价值活跃 / 普通 / 沉睡低频
    groups = [
        (400, dict(visits=(38, 9), orders=(16, 4), avg_amount=(850, 200), recency=(6, 4))),
        (900, dict(visits=(16, 6), orders=(5, 2), avg_amount=(320, 110), recency=(28, 14))),
        (700, dict(visits=(4, 2.5), orders=(1, 0.8), avg_amount=(150, 70), recency=(95, 40))),
    ]
    rows = []
    uid = 1
    for n, spec in groups:
        for _ in range(n):
            v = max(0, rng.normal(*spec["visits"]))
            o = max(0, min(v, rng.normal(*spec["orders"])))
            avg = max(20, rng.normal(*spec["avg_amount"]))
            rows.append({
                "user_id": f"U{uid:05d}",
                "visit_days_90d": round(v), "order_count_90d": round(o),
                "avg_order_amount": round(avg, 2),
                "total_amount_90d": round(o * avg, 2),
                "days_since_last_order": max(0, round(rng.normal(*spec["recency"]))),
                "city_tier": rng.choice(["一线", "新一线", "二线", "三线以下"], p=[.25, .3, .28, .17]),
            })
            uid += 1
    df = pd.DataFrame(rows)
    idx = rng.choice(df.index, 25, replace=False)
    df.loc[idx, "avg_order_amount"] = np.nan
    return df.sample(frac=1, random_state=3).reset_index(drop=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    s, u = gen_sales(), gen_users()
    s.to_csv(OUT / "ecommerce_sales.csv", index=False)
    u.to_csv(OUT / "user_behavior.csv", index=False)
    print(f"sales {len(s)} rows, users {len(u)} rows -> {OUT}")
