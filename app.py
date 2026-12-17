"""
HDB Rental Dashboard (Streamlit)

Run from VS Code's terminal:
    streamlit run app.py

Expects the cleaned CSVs in  ./datasets/processed/  (next to this file):
    median_rent_approvals_clean.csv
    rental_approvals_clean.csv
    active_cases_clean.csv
    population_clean.csv
"""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd
import seaborn as sns
import streamlit as st

# --------------------------------------------------------------------------
# Page setup
# --------------------------------------------------------------------------
st.set_page_config(page_title="HDB Rental Dashboard", page_icon="🏠", layout="wide")

DATA_DIR = Path(__file__).parent / "datasets" / "processed"
LATEST_FROM = "2025-Q4"  # "latest" window used in the heatmaps (2025-Q4 to 2026-Q3)


# --------------------------------------------------------------------------
# Data loading (cached so filters feel instant)
# --------------------------------------------------------------------------
@st.cache_data
def load_data(data_dir: str):
    d = Path(data_dir)
    mr = pd.read_csv(d / "median_rent_approvals_clean.csv")
    rpf = pd.read_csv(d / "rental_approvals_clean.csv")
    cases = pd.read_csv(d / "active_cases_clean.csv")
    pop = pd.read_csv(d / "population_clean.csv")

    mr_core = mr[mr["is_core"]].copy()
    rpf_core = rpf[rpf["is_core"]].copy()
    cases_core = cases[cases["is_study_period"]].copy()
    pop_core = pop[pop["is_study_period"]].copy()

    # 2026-Q4 is only partial data, and mr_core has no 2026-Q4 anyway
    rpf_core = rpf_core[rpf_core["quarter"] != "2026-Q4"]
    return mr_core, rpf_core, cases_core, pop_core


try:
    mr_core, rpf_core, cases_core, pop_core = load_data(str(DATA_DIR))
except FileNotFoundError as e:
    st.error(
        f"Could not find the data files.\n\n`{e}`\n\n"
        f"Put the 4 cleaned CSVs in:\n\n`{DATA_DIR}`"
    )
    st.stop()

all_flat_types = sorted(rpf_core["flat_type_short"].dropna().unique())

# --------------------------------------------------------------------------
# Sidebar filters
# --------------------------------------------------------------------------
st.sidebar.header("Filters")

flat_sel = st.sidebar.multiselect(
    "Flat type", all_flat_types, default=all_flat_types,
    help="Applies to every chart.",
)
min_rentals = st.sidebar.slider(
    "Min. rentals per cell (heatmaps)", 0, 150, 50, step=10,
    help="Town / flat-type cells with fewer rentals are hidden. "
         "50 per year is roughly 4 rentals a month.",
)
show_surge = st.sidebar.checkbox("Highlight the 2022-Q1 → 2023-Q3 surge", value=True)

if not flat_sel:
    st.warning("Select at least one flat type in the sidebar.")
    st.stop()

# --------------------------------------------------------------------------
# Header + headline numbers
# --------------------------------------------------------------------------
st.title("🏠 HDB Rental Market, 2021 – 2026")
st.caption(
    "Rental approvals, published median rents, population and rental supply. "
    "Use the sidebar to filter flat types."
)

rent_by_year = rpf_core.groupby("year")["monthly_rent"].median()
rent_idx = rent_by_year / rent_by_year[2021] * 100
pop_idx = pop_core.set_index("year")
cases_idx = cases_core.set_index("year")

c1, c2, c3, c4 = st.columns(4)
c1.metric(
    f"Median rent index ({rent_idx.index.max()})",
    f"{rent_idx.iloc[-1]:.0f}",
    f"{rent_idx.iloc[-1] - 100:+.0f}% vs 2021",
)
c2.metric(
    f"Non-residents index ({pop_idx.index.max()})",
    f"{pop_idx['idx_non_residents'].iloc[-1]:.0f}",
    f"{pop_idx['idx_non_residents'].iloc[-1] - 100:+.0f}% vs 2021",
)
c3.metric(
    f"Total population index ({pop_idx.index.max()})",
    f"{pop_idx['idx_total_population'].iloc[-1]:.0f}",
    f"{pop_idx['idx_total_population'].iloc[-1] - 100:+.0f}% vs 2021",
)
c4.metric(
    f"Rental supply index ({cases_idx.index.max()})",
    f"{cases_idx['idx_cases'].iloc[-1]:.0f}",
    f"{cases_idx['idx_cases'].iloc[-1] - 100:+.0f}% vs 2021",
)

st.divider()

# --------------------------------------------------------------------------
# Key findings
# --------------------------------------------------------------------------
st.header("Key findings")
st.markdown(
    """
1. **Rents rose sharply, then plateaued.** Between 2022-Q1 and 2023-Q3 rents jumped from roughly
   2021 levels to about **50% above** the 2021 average, and have stayed around **50–60%** above since.
2. **The surge hit every flat type.** All flat types move almost in lockstep during the surge.
   Executive flats end highest (~65% above 2021 by 2026-Q3); 3-room flats have the lowest mean rent growth.
3. **Increases were broad-based, but uneven by town.** Median rents are up **~48% to ~70%** depending on town and
   flat type. The biggest rises are in places like Pasir Ris (EXEC), Bedok (EXEC), Jurong West (4-RM)
   and Choa Chu Kang (3-RM); the smallest in Serangoon, Kallang/Whampoa and Bukit Merah.
4. **Pricier towns grew more slowly in % terms.** Central, Queenstown and Bukit Merah sit at the top
   of the price ranking, yet their % increases (~50–57%) are below those of many outer-area towns (60%+),
   so the gap between towns narrowed in relative terms.
5. **Demand grew while supply barely moved.** Since 2021, non-resident population is up ~35% and total
   population ~14%, while active rental cases (a proxy for rental supply) stayed within ~97–102.
   Rents rose faster than either population measure. *This is a correlation, not proof of causation.*
6. **The cleaned data matches the published figures.** Medians computed from the cleaned approvals data sit
   on the 45° line against the published medians, with only a handful of small outliers.
"""
)

st.divider()


# --------------------------------------------------------------------------
# Chart 1: computed vs published
# --------------------------------------------------------------------------
st.header("1. Data check: computed vs published median rent")

rpf_medians = (
    rpf_core[rpf_core["flat_type_short"].isin(flat_sel)]
    .groupby(["quarter", "town", "flat_type_short"], as_index=False)["monthly_rent"]
    .median()
)
published_vs_rpf = (
    mr_core[mr_core["flat_type_short"].isin(flat_sel)]
    .dropna(subset=["median_rent"])
    .merge(rpf_medians, on=["quarter", "town", "flat_type_short"])
)

fig, ax = plt.subplots(figsize=(7, 7))
sns.scatterplot(
    data=published_vs_rpf, x="median_rent", y="monthly_rent",
    hue="flat_type_short", hue_order=sorted(published_vs_rpf["flat_type_short"].unique()),
    alpha=0.5, ax=ax,
)
ax.axline((2000, 2000), slope=1, color="grey", ls="--", lw=1)
ax.set_title("Computed vs Published Median Rent (per Town, Flat Type, Quarter)")
ax.set_xlabel("Published median rent (S$)")
ax.set_ylabel("Median rent computed from cleaned data (S$)")
ax.legend(title="Flat Type")
plt.tight_layout()

left, right = st.columns([1, 1])
with left:
    st.pyplot(fig)
with right:
    st.markdown(
        "**Finding:** points sit almost exactly on the dashed 45° line, so the rents "
        "computed from the cleaned approvals data agree with the published medians. "
        "This validates the cleaning pipeline before using it for the rest of the analysis."
    )
    st.metric("Town / flat-type / quarter points compared", f"{len(published_vs_rpf):,}")
plt.close(fig)

st.divider()

# --------------------------------------------------------------------------
# Chart 2: change vs 2021 average
# --------------------------------------------------------------------------
st.header("2. Change in rent vs 2021 average, by flat type")

quarters = sorted(rpf_core["quarter"].unique())
start = quarters.index("2022-Q1")
end = quarters.index("2023-Q3")
rpf_sel = rpf_core[rpf_core["flat_type_short"].isin(flat_sel)]

fig, axes = plt.subplots(1, 2, figsize=(20, 5), sharey=True)
for ax, stat in zip(axes, ["median", "mean"]):
    df = rpf_sel.groupby(["flat_type_short", "quarter"], as_index=False)["monthly_rent"].agg(stat)
    base = df[df["quarter"].str.startswith("2021")].groupby("flat_type_short")["monthly_rent"].mean()
    df["pct_change"] = (df["monthly_rent"] / df["flat_type_short"].map(base) - 1) * 100

    sns.lineplot(
        data=df, x="quarter", y="pct_change", hue="flat_type_short",
        hue_order=sorted(df["flat_type_short"].unique()), ax=ax,
    )
    if show_surge:
        ax.axvspan(start, end, color="red", alpha=0.15, zorder=0)
        ax.text((start + end) / 2, 0.97, "Surge", ha="center", va="top",
                fontsize=12, transform=ax.get_xaxis_transform())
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
    "**Finding:** rents climbed from about 0% to ~50% above the 2021 average during the "
    "surge window, then flattened. The *median* line is step-like (landlords tend to quote round "
    "numbers), while the *mean* keeps creeping upward and shows Executive flats pulling ahead by 2026."
)

st.divider()

# --------------------------------------------------------------------------
# Chart 3: % change heatmap
# --------------------------------------------------------------------------
st.header("3. Change in median rent since 2021, by town and flat type")

base = (
    rpf_core[(rpf_core["year"] == 2021) & rpf_core["flat_type_short"].isin(flat_sel)]
    .groupby(["town", "flat_type_short"])["monthly_rent"].agg(["median", "size"])
)
latest = (
    rpf_core[(rpf_core["quarter"] >= LATEST_FROM) & rpf_core["flat_type_short"].isin(flat_sel)]
    .groupby(["town", "flat_type_short"])["monthly_rent"].agg(["median", "size"])
)
summary = base.join(latest, lsuffix="_base", rsuffix="_latest", how="inner")
summary = summary[(summary["size_base"] >= min_rentals) & (summary["size_latest"] >= min_rentals)]
summary["pct_change"] = summary["median_latest"] / summary["median_base"] - 1
heat = summary["pct_change"].unstack()

if heat.empty:
    st.info("No town / flat-type cells meet the minimum-rentals threshold. Lower it in the sidebar.")
else:
    fig, ax = plt.subplots(figsize=(8, max(5, 0.45 * len(heat))))
    sns.heatmap(
        heat, annot=True, fmt=".0%", cmap="Reds",
        cbar_kws={"label": "% change vs 2021", "format": mtick.PercentFormatter(1.0, decimals=0)},
        ax=ax,
    )
    ax.set_title("Change in Median Rent, from 2021 to [2025-Q4, 2026-Q3], by Town and Flat Type")
    ax.set_xlabel("Flat Type")
    ax.set_ylabel("Town")
    plt.tight_layout()

    left, right = st.columns([3, 2])
    with left:
        st.pyplot(fig)
    with right:
        st.markdown(
            "**Finding:** every town and flat type is up by roughly **48–70%**. "
            "Darker cells are the biggest rises, led by Pasir Ris EXEC (70%), Bedok EXEC and "
            "Jurong West 4-RM (67%), and Choa Chu Kang 3-RM (66%). "
            "The lightest cells are Serangoon, Kallang/Whampoa and Bukit Merah (~48%)."
        )
        stacked = heat.stack().sort_values(ascending=False)
        top, bottom = stacked.head(3), stacked.tail(3)
        st.markdown("**Top 3 (current filters)**")
        for (town, ft), v in top.items():
            st.write(f"{town.title()} · {ft}: {v:.0%}")
        st.markdown("**Bottom 3 (current filters)**")
        for (town, ft), v in bottom.items():
            st.write(f"{town.title()} · {ft}: {v:.0%}")
    plt.close(fig)

st.divider()

# --------------------------------------------------------------------------
# Chart 4: drivers
# --------------------------------------------------------------------------
st.header("4. Rent vs population and rental supply (2021 = 100)")

rent_idx_sel = (
    rpf_sel.groupby("year")["monthly_rent"].median()
)
rent_idx_sel = (rent_idx_sel / rent_idx_sel[2021] * 100).rename("Median rent")

drivers = pd.concat(
    [
        rent_idx_sel,
        pop_core.set_index("year")["idx_non_residents"].rename("Non-residents"),
        pop_core.set_index("year")["idx_total_population"].rename("Total population"),
        cases_core.set_index("year")["idx_cases"].rename("Rental supply (active cases)"),
    ],
    axis=1,
)

fig, ax = plt.subplots(figsize=(10, 5))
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
        "**Finding:** rent (index ~150) rose much faster than total population (~114) and "
        "non-residents (~135), while rental supply stayed essentially flat (~97–102). "
        "Growing demand against a stagnant supply is consistent with the rent surge, "
        "though this chart alone does not prove causation."
    )
    st.caption("Rent index follows the flat types selected in the sidebar; the other lines are not flat-type specific.")
plt.close(fig)

st.divider()

# --------------------------------------------------------------------------
# Chart 5: absolute rent heatmap
# --------------------------------------------------------------------------
st.header("5. Where is rent highest? Median rent by town and flat type")

latest5 = (
    rpf_core[(rpf_core["quarter"] >= LATEST_FROM) & rpf_core["flat_type_short"].isin(flat_sel)]
    .groupby(["town", "flat_type_short"])["monthly_rent"].agg(["median", "size"])
)
latest5 = latest5[latest5["size"] >= min_rentals]
rent = latest5["median"].unstack()

if rent.empty:
    st.info("No town / flat-type cells meet the minimum-rentals threshold. Lower it in the sidebar.")
else:
    pct_vs_median_town = rent / rent.median() - 1
    fig, ax = plt.subplots(figsize=(8, max(5, 0.45 * len(rent))))
    sns.heatmap(
        pct_vs_median_town, annot=rent, fmt=".0f", cmap="RdYlGn_r", center=0,
        cbar_kws={
            "label": "% above/below median town, same flat type",
            "format": mtick.PercentFormatter(1.0, decimals=0),
        },
        ax=ax,
    )
    ax.set_title(
        "Median Rent (S$), 2025-Q4 to 2026-Q3, by Town and Flat Type\n"
        "Colour: compared with median town for that flat type"
    )
    ax.set_xlabel("Flat Type")
    ax.set_ylabel("Town")
    plt.tight_layout()

    left, right = st.columns([3, 2])
    with left:
        st.pyplot(fig)
    with right:
        st.markdown(
            "**Finding:** **Central** is the most expensive area by a wide margin "
            "(e.g. 5-RM ≈ S$5,100, 4-RM ≈ S$4,400), followed by Queenstown, Bukit Merah and Clementi. "
            "The cheapest are the outer-area towns such as Woodlands, Sengkang, Yishun, "
            "Choa Chu Kang and Bukit Panjang. The gap between the most and least expensive towns "
            "is roughly **+30% to −12%** around the median town."
        )
        st.markdown("**Most expensive cells (current filters)**")
        for (town, ft), v in rent.stack().sort_values(ascending=False).head(5).items():
            st.write(f"{town.title()} · {ft}: S${v:,.0f}")
    plt.close(fig)

st.divider()

# --------------------------------------------------------------------------
# Data preview
# --------------------------------------------------------------------------
with st.expander("Preview the cleaned data"):
    tab_a, tab_b, tab_c, tab_d = st.tabs(
        ["Rental approvals", "Published medians", "Active cases", "Population"]
    )
    tab_a.dataframe(rpf_core.head(200))
    tab_b.dataframe(mr_core.head(200))
    tab_c.dataframe(cases_core)
    tab_d.dataframe(pop_core)