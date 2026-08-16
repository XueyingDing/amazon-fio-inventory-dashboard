# FBA Inventory Health & Capacity Dashboard

A Streamlit + Plotly dashboard that turns daily FBA-style inventory and
warehouse-capacity snapshots into a self-serve view of stockout risk, excess
inventory, aged stock, and fulfillment-center capacity pressure.

This is a portfolio project built to demonstrate Business Intelligence
Engineering skills — data modeling, metric definition, grain-aware
aggregation, and dashboard design — for an Amazon BIE interview. **All data is
synthetic.** No real Amazon systems, data, or deployments are involved.

## 1. Project Overview

The dashboard reads two snapshot-grain CSVs (inventory and warehouse
capacity), computes inventory-health risk flags per SKU, and presents them
through KPI cards, four charts, and a sortable, exportable exception table.
Sidebar filters (date range, fulfillment center, category, seller) drive every
view, with a data-quality check running on every load.

## 2. Business Problem

FBA sellers and the operations teams supporting them need to answer a
recurring set of questions from a single source of truth:

- Which SKUs are about to stock out, and how urgently?
- Which SKUs are overstocked or aging out, tying up capital and warehouse space?
- Which fulfillment centers are approaching capacity limits?
- Where should someone look first today?

Without a shared, well-defined view, these questions get answered ad hoc from
spreadsheets with inconsistent logic — different people compute "days of
supply" or "aged inventory" differently, and capacity numbers get mixed up
with SKU-level detail they were never meant to be joined against.

## 3. Target Users

- **Inventory / supply chain analysts** triaging daily stockout and excess exceptions.
- **Category or seller managers** reviewing health for their own SKUs.
- **FC capacity planners** monitoring warehouse utilization trends.
- **BI/analytics stakeholders** who need a consistent metric layer instead of one-off spreadsheet logic.

## 4. Business Decisions Supported

- Prioritizing which SKUs need expedited inbound shipments today.
- Deciding which excess or aged inventory should be discounted, removed, or flagged for seller outreach.
- Flagging fulfillment centers approaching capacity limits before they become a constraint.
- Investigating SKUs with zero forecasted demand (a listing or forecasting problem, not an inventory one).

## 5. Dashboard Preview

![Dashboard preview](assets/dashboard.png)

## 6. Dataset Grains

| Dataset | Grain | Notes |
|---|---|---|
| `inventory_snapshot.csv` | `snapshot_date x fulfillment_center x seller_id x sku` | One row per SKU per day. Each SKU has a fixed seller, category, and fulfillment center. |
| `capacity_snapshot.csv` | `snapshot_date x fulfillment_center` | One row per fulfillment center per day. **No seller or SKU dimension.** |

The mismatch in grain between these two datasets is intentional and drives
several of the analytical decisions below — capacity is a property of a
building, not of the SKUs stored in it.

## 7. KPI Definitions and Formulas

**Calculated fields** (computed on the latest snapshot only):

```
forecast_daily_demand = forecast_demand_30d / 30
days_of_supply        = available_units / forecast_daily_demand
                         (zero/undefined demand -> infinite days of supply, not an error)
excess_units           = max(available_units - forecast_daily_demand * 90, 0)
```

**Risk flags and thresholds:**

| Flag | Condition |
|---|---|
| No Demand | `forecast_daily_demand <= 0` |
| Stockout Risk | `forecast_daily_demand > 0` and `days_of_supply < 7` |
| Excess Inventory | `forecast_daily_demand > 0` and `days_of_supply > 90` |
| Aged Inventory | `available_units > 0` and `aged_units_90d / available_units > 25%` |

`risk_status` is assigned by priority (first match wins): **No Demand >
Stockout Risk > Excess Inventory > Aged Inventory > Healthy.** A SKU with no
forecasted demand is flagged before anything else, since a broken forecast or
listing is the more urgent root cause to investigate.

**KPI cards** (all computed at the latest selected snapshot date):

| KPI | Formula |
|---|---|
| Total Available Units | `SUM(available_units)` |
| Current Capacity Utilization | `SUM(used_capacity_cuft) / SUM(total_capacity_cuft)` for selected FCs |
| Distinct Stockout-Risk SKUs | `COUNT(DISTINCT sku)` where `risk_status = 'Stockout Risk'` |
| Excess Inventory Units | `SUM(excess_units)` where `risk_status = 'Excess Inventory'` |
| Weighted Aged Inventory Rate | `SUM(aged_units_90d) / SUM(available_units)` |

Every ratio above is computed from aggregated numerators and denominators —
never as an average of per-row percentages (see §12).

## 8. Visualization Choices

| Chart | Why this form |
|---|---|
| **Line — capacity utilization by FC over time** | Time series is the right form for a trend question; an 85% reference line gives an immediate visual threshold. |
| **Horizontal bar — stockout-risk SKUs by category** | Ranking a small number of nominal categories by a single count is exactly what a sorted bar chart is for. |
| **Scatter/bubble — units sold vs. days of supply** | Four encodings at once (velocity, supply runway, SKU size, risk status) surface outliers a table can't — e.g. high-velocity SKUs about to stock out. |
| **Heatmap — FC x category stockout concentration** | A two-dimensional categorical cross-tab of a single magnitude is the canonical heatmap use case; direct cell labels avoid ambiguity at low counts. |
| **Exception table** | Charts surface patterns; the table gives the row-level, actionable detail (with a CSV export) needed to actually act. |

## 9. Data-Quality Validations

Both `generate_data.py` and `app.py` independently check, on every run:

- Duplicate rows at the inventory grain (`snapshot_date x fulfillment_center x seller_id x sku`)
- Duplicate rows at the capacity grain (`snapshot_date x fulfillment_center`)
- Missing values across both datasets
- Negative values in any numeric column
- `aged_units_90d` exceeding `available_units`
- `used_capacity_cuft` exceeding `total_capacity_cuft`

The dashboard shows a concise PASS/WARNING banner near the top, with an
expandable detail table underneath.

## 10. Project Structure

```
amazon-fio-inventory-dashboard/
├── app.py                       # Streamlit dashboard
├── generate_data.py             # Synthetic data generator + validation summary
├── requirements.txt             # streamlit, pandas, numpy, plotly
├── .streamlit/
│   └── config.toml              # Theme configuration
├── data/
│   ├── inventory_snapshot.csv
│   └── capacity_snapshot.csv
└── assets/
    └── dashboard.png            # Screenshot used in this README
```

## 11. Installation and Run Instructions (Windows)

```powershell
# 1. Clone the repository
git clone <repo-url>
cd amazon-fio-inventory-dashboard

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) regenerate the synthetic data — CSVs are already committed
python generate_data.py

# 5. Run the dashboard
streamlit run app.py
```

Streamlit will open the app in your browser at `http://localhost:8501`.

## 12. Important Analytical Decisions

- **Use the latest snapshot for current inventory metrics.** KPI cards, the
  bar chart, scatter plot, heatmap, and exception table all filter to the
  most recent snapshot date within the selected range.
- **Never sum snapshot inventory across dates.** `available_units` and
  related fields are point-in-time on-hand quantities; summing them across
  days would double-count stock, not measure trend.
- **Never duplicate FC-level capacity through a SKU-level join.**
  `capacity_snapshot.csv` is never merged with SKU-level rows. Because
  capacity's grain is coarser than inventory's, a naive join would fan out
  one capacity row into many duplicate rows, inflating any aggregate built on
  top of it.
- **Calculate weighted ratios from aggregated numerators and denominators.**
  Capacity utilization and the aged inventory rate are both `SUM(...) /
  SUM(...)`, not a mean of per-row percentages — the latter silently
  overweights small-denominator rows.
- **Capacity utilization ignores seller and category filters by design.**
  Since `capacity_snapshot.csv` has no seller or SKU dimension, filtering it
  by those fields would require fabricating an allocation the source data
  doesn't contain. Capacity metrics respond only to date range and
  fulfillment-center filters — this is explained in-app under Metric
  Definitions.

## 13. Limitations

- **Synthetic data.** All sellers, SKUs, sales, and capacity figures are
  randomly generated (`numpy.random.default_rng(42)`) for demonstration
  purposes and do not reflect real Amazon sellers, products, or operations.
- **In-memory Pandas processing.** The app loads both CSVs fully into memory
  on each session; it has not been tested or optimized for datasets beyond
  the ~13,500-row scale generated here.
- **No production authentication or alerting.** There is no login, access
  control, or automated notification layer — this is a local analytical
  prototype, not a deployed service.

## 14. Possible Production Architecture

This prototype intentionally keeps everything in flat files and a single
Streamlit process. A production version of the same analytical model could
look like:

- **Ingestion:** raw inventory and capacity feeds landing in S3 (or read
  directly from an operational source system).
- **Transformation:** an ETL pipeline or dbt project applying the same grain
  rules and calculated fields codified here, with tests enforcing the
  data-quality checks in §9.
- **Storage:** governed, query-optimized analytics tables in Redshift,
  modeled at the same two grains (snapshot x FC x seller x SKU, and
  snapshot x FC).
- **Consumption:** a semantic layer and visualization tool such as
  QuickSight or Tableau, with the same KPI and risk-flag definitions
  reimplemented as certified metrics.

## 15. AI-Assisted Development

The business requirements, KPI and risk-flag definitions, dataset grains,
visualization choices, and data-quality criteria in this project were
human-defined. Claude Code was used as an implementation and debugging
assistant — generating the synthetic dataset, scaffolding the Streamlit/Plotly
code, and helping identify and fix correctness issues (e.g., safe handling of
zero/infinite demand, exception-table sort order) during review. Every
requirement and design decision documented here reflects intentional choices
made before and during implementation, not autonomous AI decision-making.

## 16. Relationship to an Amazon BIE Role

This project was built to demonstrate the core mechanics of Business
Intelligence Engineering work relevant to Amazon's retail and fulfillment
domain: translating ambiguous business questions ("what's at risk?") into
precise, testable metric definitions; respecting dataset grain so aggregates
stay correct; choosing visualization forms that match the analytical
question instead of defaulting to whatever's easiest; and building in
data-quality checks rather than assuming clean data. It does not use real
Amazon data, was not deployed at Amazon, and makes no claims of measured
business impact — it is a scoped demonstration of the analytical judgment
that role requires.
