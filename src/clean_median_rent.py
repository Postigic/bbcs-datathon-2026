import pandas as pd

RAW_PATH = "datasets/raw/MedianRentByTownAndFlatType.csv"

START_QUARTER = "2021-Q1" 

# error thresholds
LOW = 0.4
HIGH = 2.0

def clean_median_rent(path=RAW_PATH):
    df = pd.read_csv(path)

    #1. Text: trim spaces and upper-case
    for col in ["town", "flat_type"]:
        df[col] = df[col].str.strip().str.upper()

    #2. Label matches with approvals file
    df = df.rename(columns={"flat_type": "flat_type_short"})
    
    #3. Keep the reason a cell is blank BEFORE converting to numbers
    df["rent_status"] = "published"
    df.loc[df["median_rent"] == "-", "rent_status"] = "suppressed"     
    df.loc[df["median_rent"] == "na", "rent_status"] = "not_applicable"

    #4. Rent to number ("-" and "na" become blank)
    df["median_rent"] = pd.to_numeric(df["median_rent"], errors="coerce")

    #5. Year column, then keep the same period as the approvals file
    df["year"] = df["quarter"].str[:4].astype(int)
    df = df[df["quarter"] >= START_QUARTER].copy()

    #6. Rent outlier flags 
    median = df.groupby(["town", "flat_type_short", "year"])["median_rent"].transform("median")
    df["rent_ratio"] = df["median_rent"] / median   
    df["flag_low_rent"] = df["rent_ratio"] < LOW
    df["flag_high_rent"] = df["rent_ratio"] > HIGH
    df["flag_thin_type"] = df["flat_type_short"] == "1-RM"

    #7. Core = published value, no rent flag not 1-room
    df["is_core"] = (df["rent_status"] == "published") & ~(df["flag_low_rent"] | df["flag_high_rent"] | df["flag_thin_type"])
    return df

if __name__ == "__main__":
    df = clean_median_rent()
    df.to_csv("datasets/processed/median_rent_approvals_clean.csv", index=False)

    print(f"rows: {len(df)}")
    print(f"quarters: {df["quarter"].min()} to {df["quarter"].max()}\n")

    print(df["rent_status"].value_counts(), "\n")
    
    print(df[["flag_low_rent", "flag_high_rent", "flag_thin_type", "is_core"]].sum(), "\n")
    
    print(f"flat types: {sorted(df["flat_type_short"].unique())}")
    print(f"towns: {df["town"].nunique()}\n")
    
    print(f"suspect row: {df[df["flag_low_rent"]]}")
