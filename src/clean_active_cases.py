import pandas as pd

RAW_PATH = "datasets/raw/Activecasesofrentingoutofflat.csv"

BASE_YEAR = 2021      # index = 100 in this year (same base for every index in the project)
STUDY_START = 2021    # same period as the approvals file


def clean_active_cases(path=RAW_PATH):
    df = pd.read_csv(path)

    #1. Column names: trim spaces and lower-case
    df.columns = df.columns.str.strip().str.lower()

    #2. Numbers
    df["financial_year"] = pd.to_numeric(df["financial_year"], errors="coerce").astype("Int64")
    df["no_active_cases"] = pd.to_numeric(df["no_active_cases"], errors="coerce")

    #3. Year column that matches the other files.
    #    FY2020 = count at 31 Mar 2021 (HDB Key Statistics 2021 shows 58,171), so add 1.
    df["year"] = df["financial_year"] + 1
    df = df.sort_values("year").reset_index(drop=True) 

    #4. Year-on-year change and index (BASE_YEAR = 100)
    #   First row has no previous year, so it stays blank.
    df["cases_yoy_pct"] = (df["no_active_cases"].pct_change() * 100).round(1) 
    base = df.loc[df["year"] == BASE_YEAR, "no_active_cases"].iloc[0]
    df["idx_cases"] = (df["no_active_cases"] / base * 100).round(1)

    #5. Flag the rows in the study period (kept, not dropped)
    df["is_study_period"] = df["year"] >= STUDY_START
    return df


if __name__ == "__main__":
    df = clean_active_cases()
    df.to_csv("datasets/processed/active_cases_clean.csv", index=False)
    print("rows:", len(df))
    print("years:", df["year"].min(), "to", df["year"].max())
    print(df[["is_study_period"]].sum())
    print(df.loc[df["is_study_period"], ["year", "no_active_cases", "idx_cases", "cases_yoy_pct"]])