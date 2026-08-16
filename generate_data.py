"""Generate synthetic FBA inventory and capacity snapshot data for the
FBA Inventory Health & Capacity Dashboard portfolio project.

Produces:
    data/inventory_snapshot.csv  (grain: snapshot_date x fulfillment_center x seller_id x sku)
    data/capacity_snapshot.csv   (grain: snapshot_date x fulfillment_center)
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
N_DAYS = 45
N_SELLERS = 80
N_SKUS = 300

START_DATE = pd.Timestamp("2026-07-01")
DATES = pd.date_range(START_DATE, periods=N_DAYS, freq="D")

FULFILLMENT_CENTERS = ["ATL2", "DFW7", "ORD5", "PHX3", "SEA6"]
CATEGORIES = ["Electronics", "Home", "Beauty", "Apparel", "Toys"]

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

# ----------------------------------------------------------------------------
# SKU master: consistent seller, category, fulfillment center, and behavior
# profile assigned once per SKU (not per day).
# ----------------------------------------------------------------------------
seller_ids = [f"SELLER-{i:03d}" for i in range(1, N_SELLERS + 1)]
sku_ids = [f"SKU-{i:05d}" for i in range(1, N_SKUS + 1)]

sku_seller = rng.choice(seller_ids, size=N_SKUS)
sku_category = rng.choice(CATEGORIES, size=N_SKUS)
# Skew SKU->FC assignment so warehouses carry uneven inventory loads,
# which combined with capacity below produces a genuinely "tight" FC.
sku_fc = rng.choice(FULFILLMENT_CENTERS, size=N_SKUS, p=[0.30, 0.25, 0.20, 0.15, 0.10])

# Behavior profiles drive realistic inventory-health scenarios.
PROFILE_NAMES = ["normal", "low_stock", "excess", "aged", "high_demand"]
PROFILE_PROBS = [0.50, 0.18, 0.15, 0.12, 0.05]
sku_profile = rng.choice(PROFILE_NAMES, size=N_SKUS, p=PROFILE_PROBS)

PROFILE_BASE_AVAIL = {
    "normal": (80, 260),
    "low_stock": (0, 25),
    "excess": (420, 900),
    "aged": (120, 380),
    "high_demand": (60, 180),
}
PROFILE_AGED_FRAC = {
    "normal": (0.00, 0.06),
    "low_stock": (0.00, 0.05),
    "excess": (0.04, 0.15),
    "aged": (0.35, 0.65),
    "high_demand": (0.00, 0.04),
}
PROFILE_DAILY_DEMAND = {
    "normal": (2, 8),
    "low_stock": (3, 9),
    "excess": (1, 4),
    "aged": (0.5, 3),
    "high_demand": (8, 20),
}
PROFILE_INBOUND_LAMBDA = {
    "normal": (2, 8),
    "low_stock": (5, 14),
    "excess": (1, 5),
    "aged": (0, 3),
    "high_demand": (6, 16),
}

base_avail = np.array([rng.uniform(*PROFILE_BASE_AVAIL[p]) for p in sku_profile])
aged_frac_center = np.array([rng.uniform(*PROFILE_AGED_FRAC[p]) for p in sku_profile])
daily_demand_base = np.array([rng.uniform(*PROFILE_DAILY_DEMAND[p]) for p in sku_profile])
inbound_lambda = np.array([rng.uniform(*PROFILE_INBOUND_LAMBDA[p]) for p in sku_profile])

# ----------------------------------------------------------------------------
# Daily time series per SKU (mean-reverting random walks for realism)
# ----------------------------------------------------------------------------
available = np.zeros((N_SKUS, N_DAYS))
units_sold_30d = np.zeros((N_SKUS, N_DAYS))
available[:, 0] = base_avail
units_sold_30d[:, 0] = daily_demand_base * 30

REVERSION = 0.08
for t in range(1, N_DAYS):
    avail_shock = rng.normal(0, np.maximum(base_avail * 0.04, 1.0))
    available[:, t] = available[:, t - 1] + avail_shock - REVERSION * (
        available[:, t - 1] - base_avail
    )

    demand_shock = rng.normal(0, np.maximum(daily_demand_base * 30 * 0.05, 1.0))
    units_sold_30d[:, t] = units_sold_30d[:, t - 1] + demand_shock - REVERSION * (
        units_sold_30d[:, t - 1] - daily_demand_base * 30
    )

available = np.clip(available, 0, None)
units_sold_30d = np.clip(units_sold_30d, 0, None)

# Forecast demand: actual 30-day sales plus forecast error noise.
forecast_error = rng.normal(0, 0.15, size=(N_SKUS, N_DAYS))
forecast_demand_30d = np.clip(units_sold_30d * (1 + forecast_error), 0, None)

# Inbound units: base Poisson arrivals with occasional larger restock events.
inbound_base = rng.poisson(np.repeat(inbound_lambda[:, None], N_DAYS, axis=1))
restock_event = rng.random((N_SKUS, N_DAYS)) < 0.08
restock_boost = rng.poisson(25, size=(N_SKUS, N_DAYS)) * restock_event
inbound_units = inbound_base + restock_boost

# Aged units: profile-driven fraction of available stock, with daily noise,
# always clipped so aged never exceeds available.
aged_noise = rng.normal(0, 0.03, size=(N_SKUS, N_DAYS))
aged_frac_daily = np.clip(aged_frac_center[:, None] + aged_noise, 0, 1)
aged_units_90d = np.minimum(available * aged_frac_daily, available)

# ----------------------------------------------------------------------------
# Assemble inventory_snapshot.csv
# ----------------------------------------------------------------------------
date_col = np.repeat(DATES.values, N_SKUS)
sku_col = np.tile(sku_ids, N_DAYS)
seller_col = np.tile(sku_seller, N_DAYS)
category_col = np.tile(sku_category, N_DAYS)
fc_col = np.tile(sku_fc, N_DAYS)

inventory_df = pd.DataFrame(
    {
        "snapshot_date": date_col,
        "fulfillment_center": fc_col,
        "seller_id": seller_col,
        "sku": sku_col,
        "category": category_col,
        "available_units": np.round(available.T.reshape(-1)).astype(int),
        "inbound_units": inbound_units.T.reshape(-1).astype(int),
        "units_sold_30d": np.round(units_sold_30d.T.reshape(-1)).astype(int),
        "forecast_demand_30d": np.round(forecast_demand_30d.T.reshape(-1)).astype(int),
        "aged_units_90d": np.round(aged_units_90d.T.reshape(-1)).astype(int),
    }
)

inventory_df["snapshot_date"] = pd.to_datetime(inventory_df["snapshot_date"]).dt.date

# Final safety clip: aged_units_90d must never exceed available_units.
inventory_df["aged_units_90d"] = np.minimum(
    inventory_df["aged_units_90d"], inventory_df["available_units"]
)

inventory_df = inventory_df.sort_values(
    ["snapshot_date", "fulfillment_center", "seller_id", "sku"]
).reset_index(drop=True)

# ----------------------------------------------------------------------------
# Assemble capacity_snapshot.csv
# Used capacity is derived from each FC's actual assigned inventory volume so
# the two datasets tell a consistent story, then scaled against a fixed total
# capacity per FC. One FC is deliberately sized tight to model a
# high-utilization warehouse.
# ----------------------------------------------------------------------------
UNIT_CUFT_BY_CATEGORY = {
    "Electronics": 0.4,
    "Home": 1.2,
    "Beauty": 0.2,
    "Apparel": 0.6,
    "Toys": 0.8,
}
sku_cuft = np.array([UNIT_CUFT_BY_CATEGORY[c] for c in sku_category])

raw_cuft = available * sku_cuft[:, None]  # (N_SKUS, N_DAYS)

fc_daily_raw_cuft = {}
for fc in FULFILLMENT_CENTERS:
    mask = sku_fc == fc
    fc_daily_raw_cuft[fc] = raw_cuft[mask].sum(axis=0)  # length N_DAYS

# Target long-run utilization per FC; ORD5 runs tight on purpose.
TARGET_UTILIZATION = {
    "ATL2": 0.60,
    "DFW7": 0.65,
    "ORD5": 0.93,
    "PHX3": 0.55,
    "SEA6": 0.70,
}

capacity_rows = []
for fc in FULFILLMENT_CENTERS:
    daily_raw = fc_daily_raw_cuft[fc]
    total_capacity = daily_raw.max() / TARGET_UTILIZATION[fc]
    used_noise = rng.normal(0, total_capacity * 0.01, size=N_DAYS)
    used = np.clip(daily_raw + used_noise, 0, total_capacity * 0.995)
    for t in range(N_DAYS):
        capacity_rows.append(
            {
                "snapshot_date": DATES[t].date(),
                "fulfillment_center": fc,
                "used_capacity_cuft": round(used[t]),
                "total_capacity_cuft": round(total_capacity),
            }
        )

capacity_df = pd.DataFrame(capacity_rows)
capacity_df = capacity_df.sort_values(["snapshot_date", "fulfillment_center"]).reset_index(
    drop=True
)

# ----------------------------------------------------------------------------
# Save
# ----------------------------------------------------------------------------
inventory_path = DATA_DIR / "inventory_snapshot.csv"
capacity_path = DATA_DIR / "capacity_snapshot.csv"
inventory_df.to_csv(inventory_path, index=False)
capacity_df.to_csv(capacity_path, index=False)

# ----------------------------------------------------------------------------
# Validation summary
# ----------------------------------------------------------------------------
inv_numeric_cols = [
    "available_units",
    "inbound_units",
    "units_sold_30d",
    "forecast_demand_30d",
    "aged_units_90d",
]
cap_numeric_cols = ["used_capacity_cuft", "total_capacity_cuft"]

inv_dupes = inventory_df.duplicated(
    subset=["snapshot_date", "fulfillment_center", "seller_id", "sku"]
).sum()
cap_dupes = capacity_df.duplicated(subset=["snapshot_date", "fulfillment_center"]).sum()

inv_missing = inventory_df.isna().sum().sum()
cap_missing = capacity_df.isna().sum().sum()

inv_negatives = (inventory_df[inv_numeric_cols] < 0).sum().sum()
cap_negatives = (capacity_df[cap_numeric_cols] < 0).sum().sum()

aged_exceeds_available = (inventory_df["aged_units_90d"] > inventory_df["available_units"]).any()
used_exceeds_total = (capacity_df["used_capacity_cuft"] > capacity_df["total_capacity_cuft"]).any()

print("=" * 60)
print("FBA Inventory & Capacity Snapshot Generation Summary")
print("=" * 60)
print(f"inventory_snapshot.csv rows: {len(inventory_df):,}")
print(f"capacity_snapshot.csv rows:  {len(capacity_df):,}")
print(
    f"Date range: {inventory_df['snapshot_date'].min()} to "
    f"{inventory_df['snapshot_date'].max()} ({N_DAYS} days)"
)
print(f"Inventory duplicate rows (by grain): {inv_dupes}")
print(f"Capacity duplicate rows (by grain):  {cap_dupes}")
print(f"Inventory missing values: {inv_missing}")
print(f"Capacity missing values:  {cap_missing}")
print(f"Inventory negative values: {inv_negatives}")
print(f"Capacity negative values:  {cap_negatives}")
print(f"Aged units ever exceed available units: {aged_exceeds_available}")
print(f"Used capacity ever exceeds total capacity: {used_exceeds_total}")
print("=" * 60)
print(f"Saved: {inventory_path}")
print(f"Saved: {capacity_path}")
