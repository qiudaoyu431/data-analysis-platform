"""报表生成：Excel（openpyxl 多 sheet 带格式）与 HTML 报表。"""
from __future__ import annotations

import io
import pandas as pd
from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule, DataBarRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

HEADER_FILL = PatternFill("solid", fgColor="1F4E79")
HEADER_FONT = Font(color="FFFFFF", bold=True, size=11)
TITLE_FONT = Font(bold=True, size=14, color="1F4E79")


def _write_table(ws, df: pd.DataFrame, title: str, start_row: int = 1) -> int:
    ws.cell(row=start_row, column=1, value=title).font = TITLE_FONT
    hr = start_row + 1
    for j, col in enumerate(df.columns, 1):
        c = ws.cell(row=hr, column=j, value=str(col))
        c.fill, c.font = HEADER_FILL, HEADER_FONT
        c.alignment = Alignment(horizontal="center")
    for i, (_, row) in enumerate(df.iterrows(), hr + 1):
        for j, v in enumerate(row, 1):
            c = ws.cell(row=i, column=j, value=v)
            if isinstance(v, float):
                c.number_format = '#,##0.00'
    for j, col in enumerate(df.columns, 1):
        ws.column_dimensions[get_column_letter(j)].width = max(
            14, min(28, len(str(col)) * 2 + 6))
    ws.freeze_panes = ws.cell(row=hr + 1, column=1).coordinate
    return hr + 1 + len(df)


def build_excel_report(dataset_name: str, clean_report: dict, desc: dict,
                       trend: dict | None, anomalies: list[dict]) -> bytes:
    wb = Workbook()

    # Sheet1 概览与清洗报告
    ws = wb.active
    ws.title = "概览与清洗"
    ws.cell(row=1, column=1, value=f"数据分析报告：{dataset_name}").font = TITLE_FONT
    b, a = clean_report["before"], clean_report["after"]
    overview = pd.DataFrame([
        ["行数", b["rows"], a["rows"]], ["列数", b["cols"], a["cols"]],
        ["缺失单元格", b["missing_cells"], a["missing_cells"]],
        ["重复行", b["duplicate_rows"], a["duplicate_rows"]],
    ], columns=["指标", "清洗前", "清洗后"])
    r = _write_table(ws, overview, "数据概览（清洗前后对比）", 3)
    ws.cell(row=r + 1, column=1, value="清洗步骤").font = TITLE_FONT
    for i, step in enumerate(clean_report["steps"], r + 2):
        ws.cell(row=i, column=1, value=f"{i - r - 1}. {step}")

    # Sheet2 描述统计 + 数据条
    ws2 = wb.create_sheet("描述统计")
    stats = pd.DataFrame(desc["numeric_stats"])
    if not stats.empty:
        end = _write_table(ws2, stats, "数值列描述统计")
        mean_col = list(stats.columns).index("mean") + 1
        rng = f"{get_column_letter(mean_col)}3:{get_column_letter(mean_col)}{end - 1}"
        ws2.conditional_formatting.add(rng, DataBarRule(
            start_type="min", end_type="max", color="5B9BD5"))

    # Sheet3 相关性
    if desc["correlations"]:
        ws3 = wb.create_sheet("相关性")
        _write_table(ws3, pd.DataFrame(desc["correlations"]), "数值列相关性（Pearson）")

    # Sheet4 趋势
    if trend and trend["monthly"]:
        ws4 = wb.create_sheet("月度趋势")
        tdf = pd.DataFrame(trend["monthly"])
        end = _write_table(ws4, tdf, f"月度趋势：{trend['value_col']}（{trend['agg']}）")
        for col_name in ("mom_pct", "yoy_pct"):
            if col_name in tdf.columns:
                j = list(tdf.columns).index(col_name) + 1
                rng = f"{get_column_letter(j)}3:{get_column_letter(j)}{end - 1}"
                ws4.conditional_formatting.add(rng, CellIsRule(
                    operator="lessThan", formula=["0"], font=Font(color="C00000")))
                ws4.conditional_formatting.add(rng, CellIsRule(
                    operator="greaterThan", formula=["0"], font=Font(color="006100")))

    # Sheet5 异常检测汇总
    if anomalies:
        ws5 = wb.create_sheet("异常检测")
        adf = pd.DataFrame([{
            "列": x["column"], "方法": x["method"], "总量": x["total"],
            "异常数": x["anomaly_count"], "异常率%": x["anomaly_rate"],
        } for x in anomalies])
        _write_table(ws5, adf, "异常检测汇总")

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def build_html_report(dataset_name: str, clean_report: dict, desc: dict,
                      trend: dict | None) -> str:
    b, a = clean_report["before"], clean_report["after"]
    steps = "".join(f"<li>{s}</li>" for s in clean_report["steps"]) or "<li>无需清洗</li>"
    stats_rows = "".join(
        "<tr>" + "".join(f"<td>{row[k]}</td>" for k in
                         ["column", "count", "mean", "std", "min", "median", "max"]) + "</tr>"
        for row in desc["numeric_stats"])
    trend_rows = ""
    if trend:
        trend_rows = "".join(
            f"<tr><td>{m['month']}</td><td>{m['value']:,.2f}</td>"
            f"<td>{'' if m['mom_pct'] is None else str(m['mom_pct']) + '%'}</td>"
            f"<td>{'' if m['yoy_pct'] is None else str(m['yoy_pct']) + '%'}</td></tr>"
            for m in trend["monthly"])
    return f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>数据分析报告 - {dataset_name}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:900px;margin:32px auto;padding:0 16px;color:#1f2937}}
h1{{color:#1f4e79}}table{{border-collapse:collapse;width:100%;margin:12px 0}}
th{{background:#1f4e79;color:#fff;padding:8px}}td{{border:1px solid #d1d5db;padding:6px 8px;text-align:right}}
td:first-child{{text-align:left}}</style></head><body>
<h1>数据分析报告：{dataset_name}</h1>
<p>清洗前 {b['rows']} 行 / 缺失 {b['missing_cells']} 格 / 重复 {b['duplicate_rows']} 行 →
清洗后 {a['rows']} 行 / 缺失 {a['missing_cells']} 格 / 重复 {a['duplicate_rows']} 行。</p>
<h2>清洗步骤</h2><ul>{steps}</ul>
<h2>描述统计</h2><table><tr><th>列</th><th>计数</th><th>均值</th><th>标准差</th>
<th>最小</th><th>中位数</th><th>最大</th></tr>{stats_rows}</table>
{'<h2>月度趋势</h2><table><tr><th>月份</th><th>值</th><th>环比</th><th>同比</th></tr>' + trend_rows + '</table>' if trend_rows else ''}
<p style="color:#6b7280">由智能数据分析平台自动生成</p></body></html>"""
