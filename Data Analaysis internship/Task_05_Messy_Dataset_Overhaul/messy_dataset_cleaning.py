
import pandas as pd
import numpy as np
from pathlib import Path
from zipfile import ZipFile, is_zipfile
from io import BytesIO

print("========== TASK 5 STARTED ==========")

file_path = Path("dirty_cafe_sales.csv")
output_folder = Path("output")
output_folder.mkdir(exist_ok=True)

# STEP 1: Read ZIP or normal CSV
if not file_path.exists():
    raise FileNotFoundError("Dataset file not found!")

if is_zipfile(file_path):
    print("ZIP file detected. Extracting CSV...")
    with ZipFile(file_path, "r") as archive:
        csv_files = [
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        if not csv_files:
            raise ValueError("No CSV found inside ZIP file!")

        df = pd.read_csv(
            BytesIO(archive.read(csv_files[0]))
        )
else:
    df = pd.read_csv(file_path)

# STEP 2: Validate dataset
if len(df.columns) != 8:
    raise ValueError("Expected 8 columns. Dataset structure is incorrect.")

print("\nOriginal Dataset Shape:", df.shape)
print(df.head())

# STEP 3: Clean column names
df.columns = (
    df.columns.astype(str)
    .str.strip()
    .str.lower()
    .str.replace(r"[^a-z0-9]+", "_", regex=True)
    .str.strip("_")
)

# STEP 4: Replace invalid values
df.replace(
    ["ERROR", "UNKNOWN", "error", "unknown", "", " "],
    np.nan,
    inplace=True
)

# STEP 5: Convert numeric columns
numeric_columns = [
    "quantity",
    "price_per_unit",
    "total_spent"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# STEP 6: Clean text columns
text_columns = ["item", "payment_method", "location"]

for col in text_columns:
    df[col] = (
        df[col].astype("string").str.strip().str.title()
    )

# STEP 7: Clean dates
df["transaction_date"] = pd.to_datetime(
    df["transaction_date"],
    errors="coerce",
    format="mixed"
)

# STEP 8: Handle missing numeric values
for col in ["quantity", "price_per_unit"]:
    median = df[col].median()

    if pd.notna(median):
        df[col] = df[col].fillna(median)

# STEP 9: Calculate missing totals
calculated = df["quantity"] * df["price_per_unit"]

df["total_spent"] = df["total_spent"].fillna(calculated)

df["calculated_total"] = calculated

df["total_mismatch"] = (
    df["total_spent"].notna()
    & calculated.notna()
    & ~np.isclose(
        df["total_spent"],
        calculated,
        rtol=0.01,
        atol=0.01
    )
)

# STEP 10: Fill missing text
for col in text_columns:
    df[col] = df[col].fillna("Not Recorded")

# STEP 11: Detect outliers using IQR
outlier_report = pd.DataFrame()

for col in numeric_columns:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    outlier_report[col + "_outlier"] = (
        (df[col] < lower) | (df[col] > upper)
    )

# STEP 12: Check duplicates
duplicate_count = df.duplicated().sum()

# STEP 13: Data quality report
quality_report = pd.DataFrame({
    "Column": df.columns,
    "Missing_Values": [
        df[col].isna().sum() for col in df.columns
    ],
    "Data_Type": [
        str(df[col].dtype) for col in df.columns
    ],
    "Unique_Values": [
        df[col].nunique() for col in df.columns
    ]
})

# STEP 14: Export files
df.to_csv(
    output_folder / "cafe_sales_cleaned.csv",
    index=False
)

outlier_report.to_csv(
    output_folder / "outlier_report.csv",
    index=False
)

quality_report.to_csv(
    output_folder / "data_quality_report.csv",
    index=False
)

# STEP 15: Final summary
print("\n========== TASK 5 COMPLETED ==========")
print("Final Rows:", len(df))
print("Final Columns:", len(df.columns))
print("Duplicate Rows:", duplicate_count)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nOutput files saved successfully!")
print("Final Shape:", df.shape)
