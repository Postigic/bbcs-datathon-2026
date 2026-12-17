from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd
import seaborn as sns
import streamlit as st

st.set_page_config(page_title="HDB Rental Dashboard", layout="wide")

DATA_DIR = Path(__file__).parent / "datasets" / "processed"
LATEST_FROM = "2025-Q4"  # latest period for the heatmaps: 2025-Q4 to 2026-Q3

@st.cache_data
def load_data(data_dir):
    d = Path(data_dir)
    mr = pd.read_csv(d / "median_rent_approvals_clean.csv")
    rpf = pd.read_csv(d / "rental_approvals_clean.csv")
    cases = pd.read_csv(d / "active_cases_clean.csv")
    pop = pd.read_csv(d / "population_clean.csv")

    mr_core = mr[mr["is_core"]].copy()
    rpf_core = rpf[rpf["is_core"] & (rpf["quarter"] != "2026-Q4")].copy()  # 2026-Q4 only partial data
    cases_core = cases[cases["is_study_period"]].copy()
    pop_core = pop[pop["is_study_period"]].copy()
    return mr_core, rpf_core, cases_core, pop_core

try:
    mr_core, rpf_core, cases_core, pop_core = load_data(str(DATA_DIR))
except FileNotFoundError as e:
    st.error(f"Could not find the data files: {e}\n\nExpected them in {DATA_DIR}")
    st.stop()

all_flat_types = sorted(rpf_core["flat_type_short"].unique())

# Sidebar
st.sidebar.header("Filters")
flat_sel = st.sidebar.multiselect("Flat type", all_flat_types, default=all_flat_types)
show_surge = st.sidebar.checkbox("Highlight the 2022-Q1 to 2023-Q3 surge", value=True)

if not flat_sel:
    st.warning("Select at least one flat type.")
    st.stop()

rpf_sel = rpf_core[rpf_core["flat_type_short"].isin(flat_sel)]

# Header
st.title("HDB Rental Market, 2021 to 2026")

rent_by_year = rpf_core.groupby("year")["monthly_rent"].median()
rent_idx = rent_by_year / rent_by_year[2021] * 100
pop_idx = pop_core.set_index("year")
cases_idx = cases_core.set_index("year")

c1, c2, c3, c4 = st.columns(4)
c1.metric(f"Median rent, {rent_idx.index.max()}", f"{rent_idx.iloc[-1] - 100:+.0f}% vs 2021")
c2.metric(f"Non-residents, {pop_idx.index.max()}", f"{pop_idx['idx_non_residents'].iloc[-1] - 100:+.0f}% vs 2021")
c3.metric(f"Total population, {pop_idx.index.max()}", f"{pop_idx['idx_total_population'].iloc[-1] - 100:+.0f}% vs 2021")
c4.metric(f"Rental supply, {cases_idx.index.max()}", f"{cases_idx['idx_cases'].iloc[-1] - 100:+.0f}% vs 2021")

st.divider()

# Key findings
st.header("Key findings")
st.markdown(
    """
    1. Rents rose about 50 to 60% from 2021, almost all of it during the 2022-Q1 to 2023-Q3 surge, and have crept up slowly since.
    2. All flat types rose by a similar amount. 3-room grew slightly slower. Executive ends highest, but it has fewer rentals, so its lead is uncertain.
    3. Cheaper outer towns rose the most in percentage terms (Woodlands, Choa Chu Kang, Sembawang). Central and mature towns rose the least (Bukit Merah, Kallang/Whampoa, Queenstown, Serangoon).
    4. Outer towns are still the cheapest (Woodlands, Choa Chu Kang, Bukit Panjang, Sembawang, Sengkang, Yishun), and Central and Queenstown cost the most. Outside the central towns, rents for the same flat type vary fairly little.
    5. Since 2021, non-residents grew about 35% and total population about 14%, while rental supply stayed roughly flat. This lines up with the surge, but does not prove it caused it.
    6. Medians computed from the cleaned data match HDB's published medians, so the cleaning did not distort the results.
    """
)

st.divider()

# 1. Validation
st.header("1. Data check: computed vs published median rent")

rpf_medians = rpf_sel.groupby(["quarter", "town", "flat_type_short"], as_index=False)["monthly_rent"].median()
published_vs_rpf = mr_core[mr_core["flat_type_short"].isin(flat_sel)].dropna(subset=["median_rent"]).merge(rpf_medians, on=["quarter", "town", "flat_type_short"])

fig, ax = plt.subplots(figsize=(7, 7))

sns.scatterplot(data=published_vs_rpf, x="median_rent", y="monthly_rent", hue="flat_type_short", hue_order=sorted(published_vs_rpf["flat_type_short"].unique()), alpha=0.5, ax=ax)
ax.axline((2000, 2000), slope=1, color="grey", ls="--", lw=1)

ax.set_title("Computed vs Published Median Rent (per Town, Flat Type, Quarter)")
ax.set_xlabel("Published median rent (S$)")
ax.set_ylabel("Median rent computed from cleaned data (S$)")
ax.legend(title="Flat Type")

plt.tight_layout()

within_5 = ((published_vs_rpf["monthly_rent"] - published_vs_rpf["median_rent"]).abs() / published_vs_rpf["median_rent"] <= 0.05).mean()

left, right = st.columns([2, 3])
with left:
    st.pyplot(fig)
with right:
    st.markdown(
        "Points sit on the diagonal across the whole price range, with no lean above or below it. "
        "Our cleaning removed duplicates and outliers without shifting rents up or down."
    )
    st.metric("Town, flat type and quarter cells compared", f"{len(published_vs_rpf):,}")
    st.metric("Cells within 5% of published median", f"{within_5:.1%}")
plt.close(fig)

st.divider()

# 2. Flat type trends
st.header("2. Change in rent vs 2021 average, by flat type")

fig, axes = plt.subplots(1, 2, figsize=(20, 5), sharey=True)

quarters = sorted(rpf_core["quarter"].unique())
start = quarters.index("2022-Q1")
end = quarters.index("2023-Q3")

for ax, stat in zip(axes, ["median", "mean"]):
    df = rpf_sel.groupby(["flat_type_short", "quarter"], as_index=False)["monthly_rent"].agg(stat)
    base = df[df["quarter"].str.startswith("2021")].groupby("flat_type_short")["monthly_rent"].mean()
    df["pct_change"] = (df["monthly_rent"] / df["flat_type_short"].map(base) - 1) * 100

    sns.lineplot(data=df, x="quarter", y="pct_change", hue="flat_type_short", hue_order=sorted(df["flat_type_short"].unique()), ax=ax)

    if show_surge:
        ax.axvspan(start, end, color="red", alpha=0.15, zorder=0)
        ax.text((start + end) / 2, 0.97, "Surge", ha="center", va="top", fontsize=12, transform=ax.get_xaxis_transform())
    ax.set_title(f"{stat.title()} Rent")
    ax.tick_params(axis="x", rotation=45)

    for tick in ax.get_xticklabels():
        tick.set_horizontalalignment("right")

axes[0].set_ylabel("% change vs 2021 average")
axes[0].legend(title="Flat Type")
if axes[1].get_legend() is not None:
    axes[1].get_legend().remove()
fig.suptitle("Change in Rent vs 2021 Average, by Flat Type")

plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.markdown(
    "All flat types rose together, almost entirely during the surge. "
    "The median looks flat afterwards because rents are quoted in round numbers; "
    "the mean shows rents still creeping up. 3-room grew slightly slower than the rest."
)

st.divider()

# 3. Town growth heatmap
st.header("3. Change in median rent since 2021, by town and flat type")

min_growth = st.slider("Minimum rentals per cell", 10, 150, 50, step=10, key="min_growth", help="About 4 rentals a month at 50.")

base = rpf_sel[rpf_sel["year"] == 2021].groupby(["town", "flat_type_short"])["monthly_rent"].agg(["median", "size"])
latest = rpf_sel[rpf_sel["quarter"] >= LATEST_FROM].groupby(["town", "flat_type_short"])["monthly_rent"].agg(["median", "size"])

summary = base.join(latest, lsuffix="_base", rsuffix="_latest", how="inner")
summary = summary[(summary["size_base"] >= min_growth) & (summary["size_latest"] >= min_growth)]
summary["pct_change"] = (summary["median_latest"] / summary["median_base"] - 1)

heat = summary["pct_change"].unstack()

if heat.empty:
    st.info("No cells meet the minimum rentals. Lower the slider.")
else:
    fig, ax = plt.subplots(figsize=(8, max(5, 0.45 * len(heat))))

    sns.heatmap(heat, annot=True, fmt=".0%", cmap="Reds", cbar_kws={"label": "% change vs 2021", "format": mtick.PercentFormatter(1.0, decimals=0)}, ax=ax)

    ax.set_title("Change in Median Rent, from 2021 to [2025-Q4, 2026-Q3], by Town and Flat Type")
    ax.set_xlabel("Flat Type")
    ax.set_ylabel("Town")

    plt.tight_layout()

    left, right = st.columns([2, 3])
    with left:
        st.pyplot(fig)
    with right:
        st.markdown(
            "Cheaper outer towns such as Woodlands, Choa Chu Kang and Sembawang rose the most in percentage terms. "
            "Central and mature towns such as Bukit Merah, Kallang/Whampoa, Queenstown and Serangoon rose the least. "
            f"Blank cells had fewer than {min_growth} rentals in either period."
        )
        stacked = heat.stack().sort_values(ascending=False)
        st.markdown("**Largest increases**")
        for (town, ft), v in stacked.head(3).items():
            st.write(f"{town.title()}, {ft}: {v:.0%}")
        st.markdown("**Smallest increases**")
        for (town, ft), v in stacked.tail(3).items():
            st.write(f"{town.title()}, {ft}: {v:.0%}")
    plt.close(fig)

st.divider()

# 4. Drivers
st.header("4. Rent vs population and rental supply (2021 = 100)")

fig, ax = plt.subplots(figsize=(10, 5))

rent_by_year_sel = rpf_sel.groupby("year")["monthly_rent"].median()
rent_idx_sel = (rent_by_year_sel / rent_by_year_sel[2021] * 100).rename("Median rent")

drivers = pd.concat([
    rent_idx_sel,
    pop_core.set_index("year")["idx_non_residents"].rename("Non-residents"),
    pop_core.set_index("year")["idx_total_population"].rename("Total population"),
    cases_core.set_index("year")["idx_cases"].rename("Rental supply (active cases)"),
], axis=1)

drivers.plot(ax=ax, marker="o")

ax.axhline(100, color="grey", ls="--", lw=0.8)
ax.set_title("Rent vs Population and Rental Supply (2021 = 100)")
ax.set_xlabel("Year")
ax.set_ylabel("Index (2021 = 100)")
ax.set_xticks(drivers.index)

plt.tight_layout()

left, right = st.columns([3, 2])
with left:
    st.pyplot(fig)
with right:
    st.markdown(
        "Non-residents, the group most likely to rent, rose sharply in 2022 and 2023, "
        "while rental supply stayed roughly flat. Rents rose faster than either. "
        "With about six yearly points, this shows the trends line up, not that one caused the other."
    )
    st.caption("The rent line follows the flat types selected in the sidebar. The other lines cover everyone.")
plt.close(fig)

st.divider()

# 5. Best value
st.header("5. Best value: median rent by town and flat type")

min_value = st.slider("Minimum rentals per cell", 10, 150, 50, step=10, key="min_value", help="About 4 rentals a month at 50.")

latest = rpf_sel[rpf_sel["quarter"] >= LATEST_FROM].groupby(["town", "flat_type_short"])["monthly_rent"].agg(["median", "size"])
latest = latest[latest["size"] >= min_value]

rent = latest["median"].unstack()

if rent.empty:
    st.info("No cells meet the minimum rentals. Lower the slider.")
else:
    fig, ax = plt.subplots(figsize=(8, max(5, 0.45 * len(rent))))

    pct_vs_median_town = rent / rent.median() - 1

    sns.heatmap(pct_vs_median_town, annot=rent, fmt=".0f", cmap="RdYlGn_r", center=0, cbar_kws={"label": "% above/below median town, same flat type", "format": mtick.PercentFormatter(1.0, decimals=0)}, ax=ax)

    ax.set_title("Median Rent (S$), 2025-Q4 to 2026-Q3, by Town and Flat Type\nColour: compared with median town for that flat type")
    ax.set_xlabel("Flat Type")
    ax.set_ylabel("Town")

    plt.tight_layout()

    left, right = st.columns([2, 3])
    with left:
        st.pyplot(fig)
    with right:
        st.markdown(
            "Green is cheaper than the typical town for that flat type, red is pricier. "
            "Outer towns such as Woodlands, Choa Chu Kang, Bukit Panjang, Sembawang, Sengkang and Yishun are the cheapest. "
            "Central and Queenstown cost the most. Outside the central towns, rents vary fairly little. "
            "This compares price only, not location or amenities."
        )
        ft = st.selectbox("Cheapest towns for", rent.columns)
        cheapest = latest.xs(ft, level="flat_type_short").sort_values("median").rename(columns={"median": "Median rent (S$)", "size": "Rentals"})
        st.dataframe(cheapest)
    plt.close(fig)

st.divider()

# Data preview
with st.expander("Preview the cleaned data"):
    tab_a, tab_b, tab_c, tab_d = st.tabs(["Rental approvals", "Published medians", "Active cases", "Population"])
    tab_a.dataframe(rpf_core.head(200))
    tab_b.dataframe(mr_core.head(200))
    tab_c.dataframe(cases_core)
    tab_d.dataframe(pop_core)
