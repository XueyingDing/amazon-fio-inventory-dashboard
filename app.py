"""FBA Inventory Health & Capacity Dashboard.

A Tableau-style Streamlit dashboard built on synthetic Amazon FBA-style
seller and SKU data. Reads two snapshot-grain CSVs produced by
generate_data.py:

    data/inventory_snapshot.csv  (snapshot_date x fulfillment_center x seller_id x sku)
    data/capacity_snapshot.csv   (snapshot_date x fulfillment_center)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ----------------------------------------------------------------------------
# Paths & constants
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
INVENTORY_PATH = DATA_DIR / "inventory_snapshot.csv"
CAPACITY_PATH = DATA_DIR / "capacity_snapshot.csv"

INVENTORY_COLUMNS = [
    "snapshot_date",
    "fulfillment_center",
    "seller_id",
    "sku",
    "category",
    "available_units",
    "inbound_units",
    "units_sold_30d",
    "forecast_demand_30d",
    "aged_units_90d",
]
CAPACITY_COLUMNS = [
    "snapshot_date",
    "fulfillment_center",
    "used_capacity_cuft",
    "total_capacity_cuft",
]

# Risk thresholds
STOCKOUT_DAYS_THRESHOLD = 7
EXCESS_DAYS_THRESHOLD = 90
AGED_RATIO_THRESHOLD = 0.25
CAPACITY_WARNING_LINE = 0.85
DAYS_OF_SUPPLY_Y_CAP = 120  # visible chart range; true value always shown in hover

# Risk status: ordered most-to-least urgent (also the flag-priority order).
RISK_ORDER = ["No Demand", "Stockout Risk", "Excess Inventory", "Aged Inventory", "Healthy"]
RISK_COLORS = {
    "Healthy": "#2a78d6",
    "No Demand": "#6b6a66",
    "Excess Inventory": "#eb6834",
    "Aged Inventory": "#b5651d",
    "Stockout Risk": "#d03b3b",
}
RISK_SYMBOLS = {
    "Healthy": "circle",
    "No Demand": "x",
    "Excess Inventory": "square",
    "Aged Inventory": "diamond",
    "Stockout Risk": "triangle-up",
}
RECOMMENDED_ACTIONS = {
    "No Demand": "Review forecast and product listing",
    "Stockout Risk": "Expedite inbound inventory or rebalance stock",
    "Excess Inventory": "Reduce inbound inventory or consider promotion",
    "Aged Inventory": "Consider markdown, removal, or seller outreach",
    "Healthy": "Continue monitoring",
}
EXCEPTION_STATUSES = ["No Demand", "Stockout Risk", "Excess Inventory", "Aged Inventory"]

FC_CATEGORICAL_PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
RED_SEQUENTIAL_SCALE = [
    [0.0, "#fdf1ef"],
    [0.25, "#f5b8ab"],
    [0.5, "#ec835a"],
    [0.75, "#d03b3b"],
    [1.0, "#7a1f1f"],
]
NEUTRAL_GRAY = "#898781"


# ----------------------------------------------------------------------------
# Data loading & quality
# ----------------------------------------------------------------------------
@st.cache_data
def load_data():
    inventory_df = pd.read_csv(INVENTORY_PATH, parse_dates=["snapshot_date"])
    capacity_df = pd.read_csv(CAPACITY_PATH, parse_dates=["snapshot_date"])
    inventory_df["snapshot_date"] = inventory_df["snapshot_date"].dt.date
    capacity_df["snapshot_date"] = capacity_df["snapshot_date"].dt.date
    return inventory_df, capacity_df


def assess_data_quality(inventory_df: pd.DataFrame, capacity_df: pd.DataFrame) -> pd.DataFrame:
    """Run the six source-data integrity checks against the full, unfiltered data."""
    inv_numeric = ["available_units", "inbound_units", "units_sold_30d", "forecast_demand_30d", "aged_units_90d"]
    cap_numeric = ["used_capacity_cuft", "total_capacity_cuft"]

    checks = [
        (
            "Inventory grain duplicates",
            int(inventory_df.duplicated(["snapshot_date", "fulfillment_center", "seller_id", "sku"]).sum()),
        ),
        (
            "Capacity grain duplicates",
            int(capacity_df.duplicated(["snapshot_date", "fulfillment_center"]).sum()),
        ),
        ("Missing values (inventory + capacity)", int(inventory_df.isna().sum().sum() + capacity_df.isna().sum().sum())),
        (
            "Negative numeric values (inventory + capacity)",
            int((inventory_df[inv_numeric] < 0).sum().sum() + (capacity_df[cap_numeric] < 0).sum().sum()),
        ),
        ("aged_units_90d > available_units", int((inventory_df["aged_units_90d"] > inventory_df["available_units"]).sum())),
        ("used_capacity_cuft > total_capacity_cuft", int((capacity_df["used_capacity_cuft"] > capacity_df["total_capacity_cuft"]).sum())),
    ]
    return pd.DataFrame(checks, columns=["Check", "Issue count"])


# ----------------------------------------------------------------------------
# Calculated fields (applied only to the latest-snapshot slice)
# ----------------------------------------------------------------------------
def compute_risk_fields(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    forecast_daily_demand = df["forecast_demand_30d"] / 30.0

    with np.errstate(divide="ignore", invalid="ignore"):
        days_of_supply = np.where(
            forecast_daily_demand > 0,
            df["available_units"] / forecast_daily_demand,
            np.inf,
        )
        aged_ratio = np.where(
            df["available_units"] > 0,
            df["aged_units_90d"] / df["available_units"],
            0.0,
        )

    df["forecast_daily_demand"] = forecast_daily_demand
    df["days_of_supply"] = days_of_supply
    df["aged_ratio"] = aged_ratio

    no_demand_flag = forecast_daily_demand <= 0
    stockout_flag = (forecast_daily_demand > 0) & (days_of_supply < STOCKOUT_DAYS_THRESHOLD)
    excess_flag = (forecast_daily_demand > 0) & (days_of_supply > EXCESS_DAYS_THRESHOLD)
    aged_flag = (df["available_units"] > 0) & (aged_ratio > AGED_RATIO_THRESHOLD)

    df["no_demand_flag"] = no_demand_flag
    df["stockout_flag"] = stockout_flag
    df["excess_flag"] = excess_flag
    df["aged_flag"] = aged_flag
    df["excess_units"] = np.maximum(df["available_units"] - forecast_daily_demand * 90, 0)

    risk_status = np.select(
        [no_demand_flag, stockout_flag, excess_flag, aged_flag],
        ["No Demand", "Stockout Risk", "Excess Inventory", "Aged Inventory"],
        default="Healthy",
    )
    df["risk_status"] = risk_status
    df["recommended_action"] = df["risk_status"].map(RECOMMENDED_ACTIONS)

    # Chart-friendly, capped view of days_of_supply; the real value (including
    # infinite runway for zero-demand SKUs) is preserved for hover display.
    df["days_of_supply_plot"] = np.clip(df["days_of_supply"], 0, DAYS_OF_SUPPLY_Y_CAP)
    is_finite = np.isfinite(df["days_of_supply"])
    # Substitute a placeholder before rounding — np.where still evaluates both
    # branches elementwise, and rounding +inf into an int raises OverflowError.
    rounded_days = np.round(np.where(is_finite, df["days_of_supply"], 0)).astype(int)
    df["days_of_supply_display"] = np.where(
        is_finite,
        rounded_days.astype(str) + " days",
        "No forecasted demand",
    )
    return df


# ----------------------------------------------------------------------------
# Formatting helpers
# ----------------------------------------------------------------------------
def fmt_int(n) -> str:
    return f"{n:,.0f}"


def fmt_pct(x) -> str:
    return f"{x:.1%}" if np.isfinite(x) else "N/A"


def safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else float("nan")


# ----------------------------------------------------------------------------
# Chart builders
# ----------------------------------------------------------------------------
def build_capacity_trend_chart(capacity_trend_df: pd.DataFrame) -> go.Figure:
    df = capacity_trend_df.copy()
    df["utilization"] = df["used_capacity_cuft"] / df["total_capacity_cuft"]
    fc_order = sorted(df["fulfillment_center"].unique())
    color_map = {fc: FC_CATEGORICAL_PALETTE[i % len(FC_CATEGORICAL_PALETTE)] for i, fc in enumerate(fc_order)}

    fig = px.line(
        df.sort_values("snapshot_date"),
        x="snapshot_date",
        y="utilization",
        color="fulfillment_center",
        category_orders={"fulfillment_center": fc_order},
        color_discrete_map=color_map,
        title="Is any fulfillment center running out of storage capacity?",
        labels={"snapshot_date": "Date", "utilization": "Capacity Utilization", "fulfillment_center": "Fulfillment Center"},
    )
    fig.update_traces(line=dict(width=2), hovertemplate="%{y:.1%}<extra>%{fullData.name}</extra>")
    fig.add_hline(
        y=CAPACITY_WARNING_LINE,
        line_dash="dash",
        line_color="#d03b3b",
        annotation_text="85% warning threshold",
        annotation_position="top left",
        annotation_font_color="#d03b3b",
    )
    fig.update_yaxes(tickformat=".0%", title="Capacity Utilization")
    fig.update_layout(
        hovermode="x unified",
        plot_bgcolor="#fcfcfb",
        paper_bgcolor="#fcfcfb",
        legend_title_text="Fulfillment Center",
        margin=dict(t=60, b=40, l=40, r=20),
    )
    return fig


def build_stockout_bar_chart(latest_df: pd.DataFrame) -> go.Figure:
    stockout = latest_df[latest_df["risk_status"] == "Stockout Risk"]
    counts = (
        stockout.groupby("category")["sku"].nunique().reindex(sorted(latest_df["category"].unique()), fill_value=0)
    )
    counts = counts.sort_values(ascending=True).reset_index()
    counts.columns = ["category", "stockout_skus"]

    fig = px.bar(
        counts,
        x="stockout_skus",
        y="category",
        orientation="h",
        title="Which categories have the most stockout-risk SKUs right now?",
        labels={"stockout_skus": "Distinct Stockout-Risk SKUs", "category": "Category"},
        color_discrete_sequence=["#d03b3b"],
    )
    fig.update_traces(hovertemplate="%{y}: %{x} SKUs<extra></extra>")
    fig.update_layout(
        plot_bgcolor="#fcfcfb",
        paper_bgcolor="#fcfcfb",
        margin=dict(t=60, b=40, l=40, r=20),
    )
    return fig


def build_scatter_chart(latest_df: pd.DataFrame) -> go.Figure:
    df = latest_df.copy()
    fig = px.scatter(
        df,
        x="units_sold_30d",
        y="days_of_supply_plot",
        size="available_units",
        color="risk_status",
        symbol="risk_status",
        category_orders={"risk_status": RISK_ORDER},
        color_discrete_map=RISK_COLORS,
        symbol_map=RISK_SYMBOLS,
        size_max=32,
        custom_data=[
            "seller_id",
            "sku",
            "category",
            "fulfillment_center",
            "inbound_units",
            "days_of_supply_display",
            "available_units",
        ],
        title="How does sales velocity relate to days of supply and risk?",
        labels={"units_sold_30d": "Units Sold (30d)", "days_of_supply_plot": "Days of Supply"},
    )
    fig.update_traces(
        marker=dict(line=dict(width=0.5, color="rgba(11,11,11,0.25)")),
        hovertemplate=(
            "Seller: %{customdata[0]}<br>"
            "SKU: %{customdata[1]}<br>"
            "Category: %{customdata[2]}<br>"
            "Fulfillment Center: %{customdata[3]}<br>"
            "Inbound Units: %{customdata[4]}<br>"
            "Available Units: %{customdata[6]}<br>"
            "Days of Supply: %{customdata[5]}<br>"
            "Units Sold (30d): %{x}<extra>%{fullData.name}</extra>"
        ),
    )
    fig.add_hline(y=STOCKOUT_DAYS_THRESHOLD, line_dash="dot", line_color="#898781", opacity=0.6)
    fig.add_hline(y=EXCESS_DAYS_THRESHOLD, line_dash="dot", line_color="#898781", opacity=0.6)
    fig.update_yaxes(range=[0, DAYS_OF_SUPPLY_Y_CAP], title="Days of Supply (capped at 120 for readability)")
    fig.update_layout(
        plot_bgcolor="#fcfcfb",
        paper_bgcolor="#fcfcfb",
        legend_title_text="Risk Status",
        margin=dict(t=60, b=40, l=40, r=20),
    )
    return fig


def build_heatmap_chart(latest_df: pd.DataFrame) -> go.Figure:
    stockout = latest_df[latest_df["risk_status"] == "Stockout Risk"]
    fcs = sorted(latest_df["fulfillment_center"].unique())
    categories = sorted(latest_df["category"].unique())

    pivot = (
        stockout.pivot_table(index="fulfillment_center", columns="category", values="sku", aggfunc="nunique", fill_value=0)
        .reindex(index=fcs, columns=categories, fill_value=0)
    )

    z = pivot.values
    z_max = z.max() if z.size else 0

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=pivot.columns,
            y=pivot.index,
            colorscale=RED_SEQUENTIAL_SCALE,
            colorbar=dict(title="Stockout-<br>Risk SKUs"),
            xgap=2,
            ygap=2,
            hovertemplate="FC: %{y}<br>Category: %{x}<br>Stockout-Risk SKUs: %{z}<extra></extra>",
        )
    )
    # Direct labels so a 0 cell (near-white on this scale) reads unambiguously
    # instead of blending into the chart background; text color flips to
    # white once the cell fill is dark enough to need it.
    for row_i, fc in enumerate(pivot.index):
        for col_i, cat in enumerate(pivot.columns):
            value = z[row_i, col_i]
            text_color = "#ffffff" if z_max > 0 and value > z_max * 0.6 else "#0b0b0b"
            fig.add_annotation(x=cat, y=fc, text=str(int(value)), showarrow=False, font=dict(color=text_color, size=12))
    fig.update_layout(
        title="Where do stockout risks concentrate across FCs and categories?",
        plot_bgcolor="#fcfcfb",
        paper_bgcolor="#fcfcfb",
        margin=dict(t=60, b=40, l=40, r=20),
    )
    return fig


def build_exception_table(latest_df: pd.DataFrame) -> pd.DataFrame:
    exceptions = latest_df[latest_df["risk_status"].isin(EXCEPTION_STATUSES)].copy()
    priority = {status: i for i, status in enumerate(RISK_ORDER)}
    exceptions["_priority"] = exceptions["risk_status"].map(priority)

    # Within each risk group, rank by the metric that actually drives urgency
    # for that group (lower _urgency_key = shown first). Stockout Risk: fewer
    # days of supply is worse. Excess/Aged/No Demand: more excess units, a
    # higher aged ratio, or more stranded units respectively is worse — so
    # those are ranked on the negative of the metric to sort descending.
    exceptions["_urgency_key"] = np.select(
        [
            exceptions["risk_status"] == "Stockout Risk",
            exceptions["risk_status"] == "Excess Inventory",
            exceptions["risk_status"] == "Aged Inventory",
            exceptions["risk_status"] == "No Demand",
        ],
        [
            exceptions["days_of_supply"],
            -exceptions["excess_units"],
            -exceptions["aged_ratio"],
            -exceptions["available_units"],
        ],
        default=0.0,
    )
    exceptions = exceptions.sort_values(["_priority", "_urgency_key"], ascending=[True, True])

    columns = [
        "seller_id",
        "sku",
        "fulfillment_center",
        "category",
        "available_units",
        "inbound_units",
        "units_sold_30d",
        "forecast_demand_30d",
        "days_of_supply",
        "risk_status",
        "recommended_action",
    ]
    out = exceptions[columns].copy()
    out["days_of_supply"] = out["days_of_supply"].replace([np.inf], np.nan).round(1)
    return out.reset_index(drop=True)


# ----------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="FBA Inventory Health & Capacity Dashboard", layout="wide", page_icon="📦")

    st.title("FBA Inventory Health & Capacity Dashboard")
    st.caption("Built on synthetic seller and SKU data generated for portfolio/demo purposes — not real Amazon data.")

    inventory_df, capacity_df = load_data()

    missing_inv_cols = set(INVENTORY_COLUMNS) - set(inventory_df.columns)
    missing_cap_cols = set(CAPACITY_COLUMNS) - set(capacity_df.columns)
    if missing_inv_cols or missing_cap_cols:
        st.error(f"Missing expected columns — inventory: {missing_inv_cols or 'none'}, capacity: {missing_cap_cols or 'none'}")
        st.stop()

    # ---- Data quality banner -------------------------------------------------
    quality_df = assess_data_quality(inventory_df, capacity_df)
    quality_pass = (quality_df["Issue count"] == 0).all()
    if quality_pass:
        st.success("Data Quality: PASS — no duplicates, missing values, negatives, or grain violations found.")
    else:
        issues = quality_df[quality_df["Issue count"] > 0]
        summary = "; ".join(f"{row.Check} ({row['Issue count']})" for row in issues.itertuples())
        st.warning(f"Data Quality: WARNING — {summary}")

    with st.expander("Data quality detail"):
        st.dataframe(quality_df, use_container_width=True, hide_index=True)

    # ---- Sidebar filters -------------------------------------------------
    st.sidebar.header("Filters")

    min_date, max_date = inventory_df["snapshot_date"].min(), inventory_df["snapshot_date"].max()
    date_range = st.sidebar.date_input("Snapshot date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date, end_date = min_date, max_date

    fc_options = sorted(inventory_df["fulfillment_center"].unique())
    selected_fcs = st.sidebar.multiselect("Fulfillment center", fc_options, default=fc_options)

    category_options = sorted(inventory_df["category"].unique())
    selected_categories = st.sidebar.multiselect("Category", category_options, default=category_options)

    seller_options = sorted(inventory_df["seller_id"].unique())
    selected_sellers = st.sidebar.multiselect("Seller", seller_options, default=seller_options)

    if not selected_fcs or not selected_categories or not selected_sellers:
        st.info("Select at least one fulfillment center, category, and seller in the sidebar to see results.")
        st.stop()

    # ---- Apply filters -----------------------------------------------------
    # Date + FC scope every table; capacity intentionally never sees the
    # category/seller filters (see Metric Definitions below).
    date_fc_mask_inv = (
        (inventory_df["snapshot_date"] >= start_date)
        & (inventory_df["snapshot_date"] <= end_date)
        & (inventory_df["fulfillment_center"].isin(selected_fcs))
    )
    date_scoped_inventory = inventory_df[date_fc_mask_inv]

    if date_scoped_inventory.empty:
        st.info("No data available for the selected date range and fulfillment centers.")
        st.stop()

    latest_date = date_scoped_inventory["snapshot_date"].max()
    full_refresh_date = inventory_df["snapshot_date"].max()

    latest_snapshot = date_scoped_inventory[
        (date_scoped_inventory["snapshot_date"] == latest_date)
        & (date_scoped_inventory["category"].isin(selected_categories))
        & (date_scoped_inventory["seller_id"].isin(selected_sellers))
    ]
    latest_snapshot = compute_risk_fields(latest_snapshot)

    capacity_trend = capacity_df[
        (capacity_df["snapshot_date"] >= start_date)
        & (capacity_df["snapshot_date"] <= end_date)
        & (capacity_df["fulfillment_center"].isin(selected_fcs))
    ]
    capacity_latest = capacity_trend[capacity_trend["snapshot_date"] == latest_date]

    # ---- Header metadata -----------------------------------------------------
    meta_col1, meta_col2 = st.columns(2)
    meta_col1.caption(f"**Latest selected snapshot:** {latest_date.isoformat()}")
    meta_col2.caption(f"**Full data refresh date:** {full_refresh_date.isoformat()}")

    # ---- KPI cards -----------------------------------------------------------
    total_available_units = latest_snapshot["available_units"].sum()
    current_utilization = safe_ratio(capacity_latest["used_capacity_cuft"].sum(), capacity_latest["total_capacity_cuft"].sum())
    stockout_skus = latest_snapshot.loc[latest_snapshot["risk_status"] == "Stockout Risk", "sku"].nunique()
    excess_units = latest_snapshot.loc[latest_snapshot["risk_status"] == "Excess Inventory", "excess_units"].sum()
    weighted_aged_rate = safe_ratio(latest_snapshot["aged_units_90d"].sum(), latest_snapshot["available_units"].sum())

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Available Units", fmt_int(total_available_units), help="SUM(available_units) at the latest selected snapshot.")
    k2.metric(
        "Current Capacity Utilization",
        fmt_pct(current_utilization),
        help="SUM(used_capacity_cuft) / SUM(total_capacity_cuft) for selected FCs at the latest date. Not affected by category/seller filters.",
    )
    k3.metric("Distinct Stockout-Risk SKUs", fmt_int(stockout_skus), help="Count of distinct SKUs flagged Stockout Risk at the latest snapshot.")
    k4.metric("Excess Inventory Units", fmt_int(excess_units), help="SUM(excess_units) for SKUs flagged Excess Inventory at the latest snapshot.")
    k5.metric(
        "Weighted Aged Inventory Rate",
        fmt_pct(weighted_aged_rate),
        help="SUM(aged_units_90d) / SUM(available_units) at the latest snapshot — a portfolio-weighted rate, not an average of per-SKU percentages.",
    )

    st.divider()

    # ---- Charts ---------------------------------------------------------------
    st.plotly_chart(build_capacity_trend_chart(capacity_trend), use_container_width=True)

    col_left, col_right = st.columns(2)
    col_left.plotly_chart(build_stockout_bar_chart(latest_snapshot), use_container_width=True)
    col_right.plotly_chart(build_heatmap_chart(latest_snapshot), use_container_width=True)

    st.plotly_chart(build_scatter_chart(latest_snapshot), use_container_width=True)

    st.divider()

    # ---- Exception table --------------------------------------------------
    st.subheader("Exception Table — SKUs Needing Attention")
    exception_table = build_exception_table(latest_snapshot)
    st.dataframe(exception_table, use_container_width=True, hide_index=True)
    st.download_button(
        "Download filtered exception table (CSV)",
        data=exception_table.to_csv(index=False).encode("utf-8"),
        file_name=f"exception_table_{latest_date.isoformat()}.csv",
        mime="text/csv",
    )

    st.divider()

    # ---- Metric definitions -----------------------------------------------
    with st.expander("Metric Definitions"):
        st.markdown(
            f"""
**Snapshot grain.** `inventory_snapshot.csv` is a point-in-time snapshot at
`snapshot_date x fulfillment_center x seller_id x sku`. KPI cards, the bar
chart, scatter plot, heatmap, and exception table all use **only the latest
snapshot date within the selected date range** — inventory levels are never
summed across dates, since that would double-count on-hand stock.

**Total Available Units** — `SUM(available_units)` at the latest selected snapshot.

**Current Capacity Utilization** — `SUM(used_capacity_cuft) / SUM(total_capacity_cuft)`
at the latest selected snapshot, aggregated first and divided second (never an
average of per-row percentages).

**Distinct Stockout-Risk SKUs** — count of distinct SKUs with `risk_status = 'Stockout Risk'`.

**Excess Inventory Units** — `SUM(excess_units)` for SKUs with `risk_status = 'Excess Inventory'`.

**Weighted Aged Inventory Rate** — `SUM(aged_units_90d) / SUM(available_units)`
across the latest snapshot — a portfolio-weighted rate, not a mean of individual
SKU aged percentages.

**Calculated fields**
- `forecast_daily_demand = forecast_demand_30d / 30`
- `days_of_supply = available_units / forecast_daily_demand` (undefined/zero
  demand is treated as infinite days of supply, not divide-by-zero error)
- `stockout_flag`: demand > 0 **and** days_of_supply < {STOCKOUT_DAYS_THRESHOLD}
- `excess_flag`: demand > 0 **and** days_of_supply > {EXCESS_DAYS_THRESHOLD}
- `aged_flag`: available_units > 0 **and** aged_units_90d / available_units > {AGED_RATIO_THRESHOLD:.0%}
- `excess_units = max(available_units - forecast_daily_demand * 90, 0)`

**Risk status priority** (first match wins): {" > ".join(RISK_ORDER[:-1])} > Healthy.
A SKU with zero forecasted demand is flagged **No Demand** even if it also happens
to look "excess" or "aged," since a broken forecast/listing is the more urgent
root cause to investigate.

**Why capacity utilization ignores seller and category filters.**
`capacity_snapshot.csv` is stored at `snapshot_date x fulfillment_center` grain
only — it has no seller or SKU dimension. A warehouse's used/total cubic feet is
a property of the building, not of who sells what inside it, so there is no
valid way to subset it by seller or category without fabricating an allocation
the source data doesn't contain. Capacity metrics and the capacity trend chart
therefore respond only to the **date range** and **fulfillment center** filters.
            """
        )


if __name__ == "__main__":
    main()
