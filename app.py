import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# UAC CARE TRANSITION & PLACEMENT OUTCOME ANALYTICS
# ============================================================

st.set_page_config(
    page_title="UAC Care Transition Analytics",
    page_icon="📊",
    layout="wide"
)

# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_data():

    df = pd.read_csv("UAC_final_analysis.csv")

    df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values("date").reset_index(drop=True)

    return df


data = load_data()

# ============================================================
# TITLE
# ============================================================

st.title("UAC Care Transition & Placement Outcome Analytics")

st.markdown(
    """
    **Care pipeline:** CBP Apprehension → CBP Custody → HHS Care → Sponsor Discharge

    This dashboard analyzes transition flows, system inventory,
    discharge performance and potential bottleneck periods.
    """
)

st.divider()

# ============================================================
# SIDEBAR FILTERS
# ============================================================

st.sidebar.header("Dashboard Filters")

min_date = data["date"].min().date()
max_date = data["date"].max().date()

start_date = st.sidebar.date_input(
    "Start date",
    min_date,
    min_value=min_date,
    max_value=max_date
)

end_date = st.sidebar.date_input(
    "End date",
    max_date,
    min_value=min_date,
    max_value=max_date
)

if start_date > end_date:
    st.error("Start date must be before end date.")
    st.stop()

filtered = data[
    (data["date"].dt.date >= start_date) &
    (data["date"].dt.date <= end_date)
].copy()

# ============================================================
# KPI CALCULATIONS
# ============================================================

total_apprehended = filtered[
    "children_apprehended_cbp"
].sum()

total_transferred = filtered[
    "children_transferred_out_cbp"
].sum()

total_discharged = filtered[
    "children_discharged_hhs"
].sum()

transfer_efficiency = (
    total_transferred / total_apprehended * 100
    if total_apprehended > 0 else np.nan
)

avg_discharge_effectiveness = filtered[
    "discharge_effectiveness_pct"
].mean()

avg_inventory = (
    filtered["children_in_cbp_custody"] +
    filtered["children_in_hhs_care"]
).mean()

peak_inventory = (
    filtered["children_in_cbp_custody"] +
    filtered["children_in_hhs_care"]
).max()

avg_stability = filtered[
    "discharge_stability_pct"
].mean()

# ============================================================
# KPI CARDS
# ============================================================

st.subheader("Key Performance Indicators")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Transfer Efficiency",
        f"{transfer_efficiency:.2f}%"
    )

with col2:
    st.metric(
        "HHS Discharge Effectiveness",
        f"{avg_discharge_effectiveness:.2f}%"
    )

with col3:
    st.metric(
        "Pipeline Throughput",
        f"{total_discharged:,.0f}"
    )

col4, col5, col6 = st.columns(3)

with col4:
    st.metric(
        "Average System Inventory",
        f"{avg_inventory:,.0f}"
    )

with col5:
    st.metric(
        "Peak System Inventory",
        f"{peak_inventory:,.0f}"
    )

with col6:
    st.metric(
        "Discharge Stability",
        f"{avg_stability:.2f}%"
    )

st.divider()

# ============================================================
# 1. CARE PIPELINE INVENTORY
# ============================================================

st.subheader("1. Care Pipeline Inventory")

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    filtered["date"],
    filtered["children_in_cbp_custody"],
    label="CBP Custody"
)

ax.plot(
    filtered["date"],
    filtered["children_in_hhs_care"],
    label="HHS Care"
)

ax.set_xlabel("Date")
ax.set_ylabel("Number of Children")
ax.set_title("Children in CBP and HHS Care Over Time")
ax.legend()
ax.grid(True)

st.pyplot(fig)
plt.close(fig)

# ============================================================
# 2. APPREHENSIONS VS TRANSFERS
# ============================================================

st.subheader("2. CBP Inflow vs Transfer Outflow")

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    filtered["date"],
    filtered["children_apprehended_cbp"],
    label="Apprehended"
)

ax.plot(
    filtered["date"],
    filtered["children_transferred_out_cbp"],
    label="Transferred Out of CBP"
)

ax.set_xlabel("Date")
ax.set_ylabel("Children")
ax.set_title("CBP Apprehensions vs Transfers")
ax.legend()
ax.grid(True)

st.pyplot(fig)
plt.close(fig)

# ============================================================
# 3. HHS TRANSFERS VS DISCHARGES
# ============================================================

st.subheader("3. HHS Inflow vs Discharge Outflow")

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    filtered["date"],
    filtered["children_transferred_out_cbp"],
    label="Transferred to HHS"
)

ax.plot(
    filtered["date"],
    filtered["children_discharged_hhs"],
    label="Discharged from HHS"
)

ax.set_xlabel("Date")
ax.set_ylabel("Children")
ax.set_title("HHS Inflow vs Discharge Outflow")
ax.legend()
ax.grid(True)

st.pyplot(fig)
plt.close(fig)

# ============================================================
# 4. HHS POPULATION
# ============================================================

st.subheader("4. Children in HHS Care")

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    filtered["date"],
    filtered["children_in_hhs_care"]
)

ax.set_xlabel("Date")
ax.set_ylabel("Children")
ax.set_title("HHS Care Population Over Time")
ax.grid(True)

st.pyplot(fig)
plt.close(fig)

# ============================================================
# 5. SYSTEM INVENTORY / BACKLOG
# ============================================================

# Recalculate derived columns on the filtered slice
filtered["total_system_inventory"] = (
    filtered["children_in_cbp_custody"] +
    filtered["children_in_hhs_care"]
)

filtered["inventory_change"] = (
    filtered["total_system_inventory"].diff()
)

filtered["inventory_change_ma7"] = (
    filtered["inventory_change"]
    .rolling(7, min_periods=3)
    .mean()
)

st.subheader("5. Potential Bottleneck / Inventory Growth")

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    filtered["date"],
    filtered["inventory_change_ma7"],
    label="7-observation Average Inventory Change"
)

ax.axhline(
    0,
    linestyle="--"
)

ax.set_xlabel("Date")
ax.set_ylabel("Inventory Change")
ax.set_title("System Inventory Growth / Clearing")
ax.legend()
ax.grid(True)

st.pyplot(fig)
plt.close(fig)

# ============================================================
# 6. DISCHARGE EFFECTIVENESS
# ============================================================

st.subheader("6. HHS Discharge Effectiveness")

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    filtered["date"],
    filtered["discharge_effectiveness_pct"],
    label="Daily Discharge Effectiveness"
)

ax.axhline(
    filtered["discharge_effectiveness_pct"].mean(),
    linestyle="--",
    label="Average"
)

ax.set_xlabel("Date")
ax.set_ylabel("Percentage")
ax.set_title("HHS Discharge Effectiveness Over Time")
ax.legend()
ax.grid(True)

st.pyplot(fig)
plt.close(fig)

# ============================================================
# 7. OPERATIONAL STABILITY
# ============================================================

st.subheader("7. Operational Discharge Stability")

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    filtered["date"],
    filtered["discharge_stability_pct"],
    label="Discharge Stability"
)

ax.axhline(
    80,
    linestyle="--",
    label="80% Reference"
)

ax.set_xlabel("Date")
ax.set_ylabel("Stability (%)")
ax.set_title("Operational Discharge Stability")
ax.legend()
ax.grid(True)

st.pyplot(fig)
plt.close(fig)

# ============================================================
# 8. BOTTLENECK TABLE
# ============================================================

st.subheader("8. Potential Bottleneck Periods")

bottlenecks = (
    filtered[
        [
            "date",
            "total_system_inventory",
            "inventory_change_ma7",
            "children_in_cbp_custody",
            "children_in_hhs_care"
        ]
    ]
    .dropna()
    .sort_values(
        "inventory_change_ma7",
        ascending=False
    )
    .head(10)
)

st.dataframe(
    bottlenecks,
    use_container_width=True
)

# ============================================================
# 9. YEARLY SUMMARY
# ============================================================

st.subheader("9. Yearly Performance")

yearly = filtered.groupby(
    filtered["date"].dt.year
).agg(
    Apprehended=("children_apprehended_cbp", "sum"),
    Transferred=("children_transferred_out_cbp", "sum"),
    Discharged=("children_discharged_hhs", "sum"),
    Average_HHS_Care=("children_in_hhs_care", "mean")
).reset_index()

yearly.columns = [
    "Year",
    "Apprehended",
    "Transferred",
    "Discharged",
    "Average HHS Care"
]

st.dataframe(
    yearly.round(2),
    use_container_width=True
)

# ============================================================
# 10. PROJECT INTERPRETATION
# ============================================================

st.subheader("10. Project Interpretation")

st.markdown(
    """
    ### Key analytical points

    **Transfer efficiency:**  
    The transfer-to-apprehension ratio is a flow-balance proxy.
    It should not be interpreted as the percentage of individual
    children successfully transferred on the same day.

    **HHS discharge effectiveness:**  
    This measures daily discharge turnover relative to the
    observed HHS-care population.

    **Pipeline throughput:**  
    Total HHS discharges represent the observed final output
    of the care pipeline during the selected period.

    **Backlog identification:**  
    Sustained positive inventory change indicates periods where
    observed system inventory is increasing and may warrant
    investigation for potential bottlenecks.

    **Operational stability:**  
    The stability measure represents consistency of discharge
    activity. It is not a measure of long-term child welfare
    outcomes because the dataset contains no post-discharge
    safety information.
    """
)

st.divider()

st.caption(
    "UAC Care Transition & Placement Outcome Analytics | "
    "Data-driven operational analysis"
)
