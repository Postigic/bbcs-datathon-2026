import pandas as pd

RAW_PATH = "datasets/raw/RentingOutofFlatsfromJan2021.csv"

FLAT_SHORT = {"1-ROOM": '1-RM', "2-ROOM": '2-RM', "3-ROOM": '3-RM', "4-ROOM": '4-RM', "5-ROOM": '5-RM', "EXECUTIVE": 'EXEC'}

LOW = 0.4 # rent below 0.4, possible room rental
HIGH = 2.0 # rent above 2.0, possible error / special case

def clean_rental_approvals(path=RAW_PATH):
    df = pd.read_csv(path)

    #1. Text: trim spaces and upper-case
    for col in ["town", "block", "street_name", "flat_type"]:
        df[col] = df[col].str.strip().str.upper()

    #2. Dates
    date = pd.to_datetime(df["rent_approval_date"], format="%Y-%m")
    df["year"] = date.dt.year
    df["quarter"] = df["year"].astype(str) + "-Q" + date.dt.quarter.astype(str)

    #3. Flat type label that matches the median-rent file
    df["flat_type_short"] = df["flat_type"].map(FLAT_SHORT)

    # 4. Flag duplicates
    key = ["rent_approval_date", "town", "block", "street_name", "flat_type", "monthly_rent"]
    df["dup_count"] = df.groupby(key)["monthly_rent"].transform("size")
    df["is_duplicate_group"] = df["dup_count"] > 1

    # 5. Rent outlier flags
    median = df.groupby(["town", "flat_type", "year"])["monthly_rent"].transform("median")
    df["rent_ratio"] = df["monthly_rent"] / median
    df["flag_low_rent"] = df["rent_ratio"] < LOW
    df["flag_high_rent"] = df["rent_ratio"] > HIGH
    df["flag_thin_type"] = df["flat_type"] == "1-ROOM"

    #6. Core = no rent flag and not 1-room (is_duplicate_group only for sensitivity check) 
    df["is_core"] = ~(df["flag_low_rent"] | df["flag_high_rent"] | df["flag_thin_type"])
    return df

if __name__ == "__main__":
    df = clean_rental_approvals()
    df.to_csv("datasets/processed/rental_approvals_clean.csv", index=False)

    print(f"rows: {len(df)}\n")
    print(df[["is_duplicate_group", "flag_low_rent", "flag_high_rent","flag_thin_type", "is_core"]].sum(), "\n")

    core = df[df["is_core"]]
    no_dups = core[~core["is_duplicate_group"]]

    print(f"core rows: {len(core)}, no dups: {len(no_dups)}")
    print(pd.DataFrame({"core": core.groupby("flat_type_short")["monthly_rent"].median(), 
                        "no_dups": no_dups.groupby("flat_type_short")["monthly_rent"].median()}))
