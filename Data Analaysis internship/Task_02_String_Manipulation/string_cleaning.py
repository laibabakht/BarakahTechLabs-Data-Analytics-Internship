
import pandas as pd
import os

# ==========================================
# 1. LOAD ORIGINAL DATASET
# ==========================================

df = pd.read_csv("dirty_cafe_sales.csv")

print("\n========== ORIGINAL DATASET ==========")
print(df.head())
print("\nDataset Shape:", df.shape)

# Save original copy for comparison
original_df = df.copy()


# ==========================================
# 2. CREATE OUTPUT FOLDER
# ==========================================

os.makedirs("cleaned_data", exist_ok=True)


# ==========================================
# 3. REMOVE EXTRA WHITESPACE
# ==========================================

def clean_whitespace(series):

    return (
        series.astype("string")
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )


# ==========================================
# 4. CREATE MAPPING DICTIONARIES
# ==========================================

item_mapping = {
    "coffee": "Coffee",
    "tea": "Tea",
    "cake": "Cake",
    "cookie": "Cookie",
    "salad": "Salad",
    "juice": "Juice",
    "smoothie": "Smoothie",
    "sandwich": "Sandwich"
}

payment_mapping = {
    "cash": "Cash",
    "credit card": "Credit Card",
    "creditcard": "Credit Card",
    "digital wallet": "Digital Wallet",
    "digitalwallet": "Digital Wallet"
}

location_mapping = {
    "in-store": "In-store",
    "instore": "In-store",
    "in store": "In-store",
    "takeaway": "Takeaway",
    "take away": "Takeaway"
}


# ==========================================
# 5. STANDARDIZE CATEGORIES
# ==========================================

def standardize_category(series, mapping):

    cleaned = clean_whitespace(series)

    normalized = cleaned.str.casefold()

    invalid_values = normalized.isin(
        ["error", "unknown", ""]
    )

    standardized = normalized.map(mapping)

    # Keep other valid values, with standardized capitalization
    standardized = standardized.fillna(
        normalized.str.title()
    )

    # Convert invalid values into missing values
    standardized = standardized.mask(
        invalid_values,
        pd.NA
    )

    return standardized


# ==========================================
# 6. APPLY CLEANING TO COLUMNS
# ==========================================

df["Item"] = standardize_category(
    df["Item"], item_mapping
)

df["Payment Method"] = standardize_category(
    df["Payment Method"], payment_mapping
)

df["Location"] = standardize_category(
    df["Location"], location_mapping
)


# ==========================================
# 7. CLEAN TRANSACTION ID
# ==========================================

df["Transaction ID"] = (
    df["Transaction ID"]
    .astype("string")
    .str.strip()
    .str.upper()
)


# ==========================================
# 8. BEFORE VS AFTER COMPARISON
# ==========================================

columns = ["Item", "Payment Method", "Location"]

print("\n========== BEFORE VS AFTER CLEANING ==========")

for column in columns:

    print("\nColumn:", column)

    print("\nBEFORE CLEANING:")
    print(
        original_df[column]
        .value_counts(dropna=False)
        .head(10)
    )

    print("\nAFTER CLEANING:")
    print(
        df[column]
        .value_counts(dropna=False)
        .head(10)
    )

    print("\n----------------------------------")


# ==========================================
# 9. DISPLAY STANDARDIZED UNIQUE VALUES
# ==========================================

print("\n========== STANDARDIZED UNIQUE VALUES ==========")

for column in columns:

    print("\n", column)
    print(df[column].dropna().unique())


# ==========================================
# 10. CHECK MISSING VALUES
# ==========================================

print("\n========== MISSING VALUES AFTER CLEANING ==========")

print(df[columns].isnull().sum())


# ==========================================
# 11. SAVE CLEANED DATASET
# ==========================================

df.to_csv(
    "cleaned_data/cafe_sales_string_cleaned.csv",
    index=False
)

print("\nCleaned dataset saved successfully!")


# ==========================================
# 12. FINAL SUMMARY
# ==========================================

print("\n========== FINAL SUMMARY ==========")

print("Original Dataset Shape:", original_df.shape)
print("Cleaned Dataset Shape:", df.shape)

print("\nTask 2 Cleaning Script Finished!")
