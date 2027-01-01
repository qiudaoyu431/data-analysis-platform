# 智能数据分析与自动化报表生成平台

面向业务分析场景的数据分析平台：接入 CSV/Excel 或内置示例数据后，自动完成**数据清洗 → 探索分析 → 趋势/异常/分群/预测 → 自然语言问数 → Excel/HTML 报表导出**的完整链路。

**核心特点：无需任何付费 API Key 即可完整演示。** 自然语言问数用规则解析（指标词典 + 维度词典 + TopN/年份提取），并预留 LLM 解析接口。

## 功能一览

| 模块 | 实现 |
|---|---|
| 数据源接入 | 上传 CSV/Excel（≤20MB）；内置电商销售（29,244 行，2025–2026 两年订单）、用户行为（2,000 用户 90 天特征）两份生成数据，含真实脏数据 |
| 清洗流水线 | 类型推断 → 整行去重 → 缺失填充（数值中位数/类别众数/日期前向）→ IQR(3倍) 异常截断，产出前后对比报告与逐步日志 |
| 探索分析 | 描述统计、Pearson 相关性排序、分布直方图、类别 Top10 |
| 趋势分析 | 按月聚合、环比、同比、3 期移动平均 |
| 异常检测 | IQR / 稳健 Z-score（中位数+MAD）/ 孤立森林（多变量）三种方法 |
| 用户分群 | KMeans + 标准化，轮廓系数在 k=2..6 自动选 k，输出簇画像 |
| 销量预测 | 线性回归（趋势+季节哑变量）vs 移动平均，留出最后 3 个月真实评估 MAE/MAPE |
| 自然语言问数 | 「各品类的销售额」「销售额最高的3个地区」「2026年每个月的订单量」→ 结构化查询 + 文字答案 |
| 报表生成 | Excel 多 Sheet（概览清洗/描述统计/相关性/月度趋势/异常检测，带数据条与条件格式）；HTML 报表 |

## 架构

```mermaid
flowchart LR
    U[上传 CSV/Excel<br/>或内置示例] --> C[清洗流水线<br/>类型推断/去重/填充/截断]
    C --> S[(SQLite 元数据<br/>+ pickle 缓存)]
    S --> E[探索分析]
    S --> T[趋势 同比/环比]
    S --> A[异常检测 三方法]
    S --> G[KMeans 分群]
    S --> F[预测 + 留出评估]
    S --> Q[自然语言问数<br/>规则解析]
    E & T & A --> R[Excel / HTML 报表]
    Q -.可选.-> L[LLM 解析<br/>OpenAI-compatible]
```

## 快速启动

```bash
docker compose up --build        # 打开 http://localhost:8000
# 或本地运行
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --port 8000
```

打开页面后点「载入电商销售示例」，即可依次体验清洗报告、问数、趋势、预测、异常、分群与报表下载。

重新生成示例数据：`.venv/bin/python scripts/gen_sample_data.py`（固定种子，可复现）。

## 真实验证结果

- **pytest 8 passed**：清洗去重/填充/截断、趋势同比环比、三种异常检测、分群、预测评估、问数解析（分组/TopN/年份）、API 全流程上传→分析→导出、非法文件拒绝。
- **清洗实测**（电商示例）：29,244 → 29,204 行，删除重复 40 行，填充缺失 60 格，amount 异常 1,188 个截断到 [-5,461.7, 8,388.3]。
- **预测实测**（月销售额，留出最后 3 个月）：线性回归 MAE 277,426（MAPE 9.22%）优于移动平均 MAE 402,631（MAPE 13.03%）；外推 2027-01~03 约 289/286/304 万元。
- **分群实测**（用户行为）：轮廓系数选 k=2（0.644），分出高价值活跃群 400 人（20%，90 天消费均值 9,606 元）与其余 1,600 人（均值 932 元）。生成数据实际含三类客群，普通与沉睡两类距离较近被合并——这是轮廓系数的真实结论，README 不粉饰。
- **异常检测实测**（amount 列）：IQR 检出 10.46%、稳健 Z-score 12.84%、孤立森林 2.00%（contamination 参数控制）。金额是多品类混合的重尾分布，单变量方法检出率偏高，生产应分品类建模，见面试文档。

## API 摘要

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/datasets/sample/{key}` | 载入示例（ecommerce_sales / user_behavior） |
| POST | `/api/datasets/upload` | 上传 CSV/Excel，自动清洗 |
| GET | `/api/datasets/{id}/describe` | 描述统计/相关性/分布 |
| GET | `/api/datasets/{id}/trend` | 月度趋势+同比环比 |
| POST | `/api/datasets/{id}/anomalies` | 异常检测 `{column, method}` |
| POST | `/api/datasets/{id}/segments` | KMeans 分群 `{features?, k?}` |
| GET | `/api/datasets/{id}/forecast` | 预测+留出评估 |
| POST | `/api/datasets/{id}/ask` | 自然语言问数 `{question}` |
| GET | `/api/datasets/{id}/report.xlsx` / `report.html` | 报表导出 |

## 设计取舍

- **清洗用截断不用删行**：异常订单可能是真实大促订单，winsorize 保留行数与结构；阈值用 3 倍 IQR（比 1.5 倍保守），避免误伤数码等高客单品类。
- **稳健 Z-score 而非经典 Z-score**：金额重尾分布下异常值本身抬高均值/标准差，经典法在清洗后数据上检出 0 条；中位数+MAD 抗污染。
- **预测先评估再外推**：任何预测都先在留出集上和移动平均基线比 MAE/MAPE，打不过基线的模型不该上线。
- **问数解析与执行分离**：规则解析产出结构化查询（指标/维度/聚合/过滤），执行层与解析方式无关，换 LLM function calling 只需替换解析层。
- **数据存储**：SQLite 存元数据与清洗报告，清洗后 DataFrame pickle 落盘；单机演示足够，生产换对象存储+Parquet。

## 目录

```
app/analysis.py   分析引擎（清洗/探索/趋势/异常/分群/预测/问数）
app/report.py     Excel/HTML 报表生成
app/store.py      数据集存储（SQLite + pickle）
app/main.py       FastAPI 接口
static/index.html Vue 3 单页（canvas 手绘趋势图，无图表库依赖）
scripts/          示例数据生成（固定种子）
tests/            pytest 8 项
docs/面试讲解.md   3 分钟讲稿 + 高频追问
```
