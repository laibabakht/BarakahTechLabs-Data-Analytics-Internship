
import pandas as pd
from rapidfuzz import fuzz
from itertools import combinations
from pathlib import Path

# ==================================
# STEP 1: LOAD DATASET
# ==================================

file_path = Path("messy_ecommerce_sales_data.csv")

df = pd.read_csv(file_path)

print("ORIGINAL DATASET SHAPE:", df.shape)

print("\nFIRST 5 RECORDS:")
print(df.head())


# ==================================
# STEP 2: CLEAN COLUMN NAMES
# ==================================

df.columns = df.columns.str.strip()

print("\nCLEAN COLUMN NAMES:")
print(df.columns.tolist())


# ==================================
# STEP 3: CHECK MISSING VALUES
# ==================================

print("\nMISSING VALUES:")
print(df.isnull().sum())


# ==================================
# STEP 4: REMOVE EXACT DUPLICATES
# ==================================

before = len(df)

df = df.drop_duplicates()

after = len(df)

print("\nEXACT DUPLICATES REMOVED:", before - after)


# ==================================
# STEP 5: CLEAN CUSTOMER NAMES
# ==================================

df["Customer_Name"] = (
    df["Customer_Name"]
    .astype("string")
    .str.strip()
    .str.replace(r"\s+", " ", regex=True)
    .str.title()
)

print("\nCLEANED CUSTOMER NAMES:")
print(df["Customer_Name"].head(10))


# ==================================
# STEP 6: GET UNIQUE CUSTOMER NAMES
# ==================================

names = (
    df["Customer_Name"]
    .dropna()
    .unique()
    .tolist()
)

print("\nTOTAL UNIQUE CUSTOMER NAMES:", len(names))



# STEP 7: IMPROVED FUZZY MATCHING

matches = []

for name1, name2 in combinations(names, 2):

    # Compare only the actual name portion
    # Ignore generated customer IDs
    if name1.startswith("Customer_") and name2.startswith("Customer_"):
        continue

    score = fuzz.ratio(name1, name2)

    if score >= 85 and score < 100:

        matches.append({
            "Customer_Name_1": name1,
            "Customer_Name_2": name2,
            "Similarity_Score": round(score, 2)
        })

matches_df = pd.DataFrame(
    matches,
    columns=[
        "Customer_Name_1",
        "Customer_Name_2",
        "Similarity_Score"
    ]
)

print("\nIMPROVED FUZZY MATCHING RESULTS:")
print(matches_df.head(20))
print("Total Possible Matches:", len(matches_df))


# ==================================
# STEP 8: CREATE MATCHING REPORT
# ==================================

matches_df = pd.DataFrame(
    matches,
    columns=[
        "Customer_Name_1",
        "Customer_Name_2",
        "Similarity_Score"
    ]
)

print("\nPOSSIBLE SIMILAR CUSTOMER NAMES:")
print(matches_df.head(20))

matches_df.to_csv(
    "possible_customer_matches.csv",
    index=False
)


# ==================================
# STEP 9: SAVE CLEANED DATASET
# ==================================

df.to_csv(
    "deduplicated_ecommerce.csv",
    index=False
)


# ==================================
# STEP 10: FINAL REPORT
# ==================================

print("\n========== FINAL REPORT ==========")

print("Original Records:", before)
print("Final Records:", after)

print("Duplicates Removed:", before - after)

print("Unique Customer Names:", len(names))

print("Possible Similar Name Pairs:", len(matches_df))

print("\nOUTPUT FILES CREATED:")
print("1. deduplicated_ecommerce.csv")
print("2. possible_customer_matches.csv")

print("\nTASK 4 COMPLETED SUCCESSFULLY!")
