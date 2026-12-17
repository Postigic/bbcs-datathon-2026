import pandas as pd

RAW_PATH = "datasets/raw/IndicatorsOnPopulationAnnual.csv"

START_YEAR = 2006     # same start as the active cases file
BASE_YEAR = 2021      # index = 100 in this year 
STUDY_START = 2021    # same period as the approvals file

# Only these series are needed; the file has 29 (age ratios, density, etc.)
SERIES = {
    "Total Population": "total_population",
    "Resident Population": "residents",
    "Singapore Citizen Population": "citizens",
    "Permanent Resident Population": "permanent_residents",
    "Non-Resident Population": "non_residents",
}

def clean_population(path=RAW_PATH):
    df = pd.read_csv(path)

    #1. Text: trim spaces
    df["DataSeries"] = df["DataSeries"].str.strip()

    #2. Keep the series we need, then turn years from columns into rows
    df = df[df["DataSeries"].isin(SERIES)].copy()
    df["DataSeries"] = df["DataSeries"].map(SERIES)
    df = df.set_index("DataSeries").T   #.T flips the table: one row per year
    df.index.name = "year"
    df = df.reset_index()
    df.columns.name = None

    #3. Numbers (older cells hold "na", so the whole file is read as text)
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype(int)
    for col in SERIES.values():
        df[col] = pd.to_numeric(df[col], errors="coerce")

    #4. Keep the same period as the active cases file
    df = df[df["year"] >= START_YEAR].sort_values("year").reset_index(drop=True)

    #5. Check: residents + non-residents = total (flagged, not dropped)
    df["flag_sum_mismatch"] = (df["residents"] + df["non_residents"]) != df["total_population"]

    #6. For each series: yoy (% vs last year) and idx (BASE_YEAR = 100)
    base = df[df["year"] == BASE_YEAR].iloc[0]
    for col in ["total_population", "residents", "non_residents"]:
        df[col + "_yoy_pct"] = (df[col].pct_change() * 100).round(1)
        df["idx_" + col] = (df[col] / base[col] * 100).round(1)

    #7. Flag the rows in the study period (kept, not dropped)
    df["is_study_period"] = df["year"] >= STUDY_START
    return df

if __name__ == "__main__":
    df = clean_population()
    df.to_csv("datasets/processed/population_clean.csv", index=False)
    
    print("rows:", len(df))
    print("years:", df["year"].min(), "to", df["year"].max())
    print(df[["flag_sum_mismatch", "is_study_period"]].sum())
    print(df.loc[df["is_study_period"], ["year", "non_residents", "non_residents_yoy_pct", "idx_non_residents", "idx_residents"]])
