
import pandas as pd
import os

# ==================================================
# TASK 1: MISSING VALUE IMPUTATION STRATEGIES
# ==================================================

print("\n" + "=" * 55)
print("       TASK 1: DATA CLEANING PROJECT")
print("=" * 55)

# STEP 1: LOAD DATASET
df = pd.read_csv("synthetic_dataset.csv")

print("\n1. ORIGINAL DATASET")
print(df.head())

print("\nDataset Shape:", df.shape)
print("Total Rows:", len(df))
print("Total Columns:", len(df.columns))


# STEP 2: CHECK DATA INFORMATION
print("\n2. DATASET INFORMATION")
print(df.info())


# STEP 3: MISSING VALUES ANALYSIS
print("\n3. MISSING VALUES ANALYSIS")

missing_count = df.isnull().sum()
missing_percentage = (missing_count / len(df)) * 100

missing_report = pd.DataFrame({
    "Missing Count": missing_count,
    "Missing Percentage": missing_percentage.round(2)
})

print(missing_report)

print("\nTotal Missing Values:", missing_count.sum())


# STEP 4: CREATE SEPARATE COPIES
df_forward = df.copy()
df_mean = df.copy()
df_median = df.copy()
df_mode = df.copy()
df_clean = df.copy()


# STEP 5: FORWARD FILL
print("\n4. FORWARD FILL IMPUTATION")

df_forward = df_forward.ffill()

print("Remaining Missing Values:")
print(df_forward.isnull().sum())


# STEP 6: MEAN IMPUTATION
print("\n5. MEAN IMPUTATION")

numeric_columns = df.select_dtypes(include="number").columns

for column in numeric_columns:
    mean_value = df[column].mean()
    df_mean[column] = df_mean[column].fillna(mean_value)

print("Remaining Missing Values:")
print(df_mean.isnull().sum())


# STEP 7: MEDIAN IMPUTATION
print("\n6. MEDIAN IMPUTATION")

for column in numeric_columns:
    median_value = df[column].median()
    df_median[column] = df_median[column].fillna(median_value)

print("Remaining Missing Values:")
print(df_median.isnull().sum())


# STEP 8: MODE IMPUTATION
print("\n7. MODE IMPUTATION")

categorical_columns = df.select_dtypes(
    include=["object", "str", "category"]
).columns

for column in categorical_columns:
    mode_values = df[column].mode(dropna=True)

    if not mode_values.empty:
        mode_value = mode_values.iloc[0]
        df_mode[column] = df_mode[column].fillna(mode_value)

print("Remaining Missing Values:")
print(df_mode.isnull().sum())


# STEP 9: COMBINED IMPUTATION
print("\n8. COMBINED IMPUTATION")

for column in numeric_columns:
    median_value = df[column].median()
    df_clean[column] = df_clean[column].fillna(median_value)

for column in categorical_columns:
    mode_values = df[column].mode(dropna=True)

    if not mode_values.empty:
        mode_value = mode_values.iloc[0]
        df_clean[column] = df_clean[column].fillna(mode_value)

print("Remaining Missing Values:")
print(df_clean.isnull().sum())


# STEP 10: ROW DROPPING
print("\n9. ROW DROPPING")

df_dropped = df.dropna()

print("Original Rows:", len(df))
print("Remaining Rows:", len(df_dropped))
print("Removed Rows:", len(df) - len(df_dropped))


# STEP 11: MEAN VS MEDIAN COMPARISON
print("\n10. MEAN VS MEDIAN COMPARISON")

comparison = pd.DataFrame({
    "Mean": df[numeric_columns].mean(),
    "Median": df[numeric_columns].median()
})

print(comparison.round(2))


# STEP 12: COMPARE CLEANING STRATEGIES
print("\n11. STRATEGY COMPARISON")

strategies = {
    "Original": df,
    "Forward Fill": df_forward,
    "Mean": df_mean,
    "Median": df_median,
    "Mode": df_mode,
    "Combined": df_clean,
    "Row Dropping": df_dropped
}

strategy_report = pd.DataFrame({
    name: {
        "Remaining Rows": len(data),
        "Remaining Missing Values": data.isnull().sum().sum()
    }
    for name, data in strategies.items()
}).T

print(strategy_report)


# STEP 13: SAVE CLEANED DATASETS
print("\n12. SAVING CLEANED DATASETS")

output_folder = "cleaned_data"
os.makedirs(output_folder, exist_ok=True)

df_forward.to_csv(
    os.path.join(output_folder, "forward_fill.csv"),
    index=False
)

df_mean.to_csv(
    os.path.join(output_folder, "mean_imputation.csv"),
    index=False
)

df_median.to_csv(
    os.path.join(output_folder, "median_imputation.csv"),
    index=False
)

df_mode.to_csv(
    os.path.join(output_folder, "mode_imputation.csv"),
    index=False
)

df_clean.to_csv(
    os.path.join(output_folder, "combined_cleaned.csv"),
    index=False
)

df_dropped.to_csv(
    os.path.join(output_folder, "rows_dropped.csv"),
    index=False
)


# STEP 14: SAVE REPORTS
missing_report.to_csv(
    os.path.join(output_folder, "missing_values_report.csv")
)

comparison.to_csv(
    os.path.join(output_folder, "mean_median_comparison.csv")
)

strategy_report.to_csv(
    os.path.join(output_folder, "strategy_comparison.csv")
)


# STEP 15: FINAL VALIDATION
print("\n13. FINAL VALIDATION")

print("Original Dataset Missing Values:",
      df.isnull().sum().sum())

print("Combined Dataset Missing Values:",
      df_clean.isnull().sum().sum())

print("Original Dataset Rows:", len(df))
print("Cleaned Dataset Rows:", len(df_clean))


# FINAL MESSAGE
print("\n" + "=" * 55)
print("       TASK 1 COMPLETED SUCCESSFULLY!")
print("=" * 55)

print("\nAll reports and cleaned files saved in:")
print(output_folder)

print("\nFiles created:")
for file in sorted(os.listdir(output_folder)):
    print("-", file)

# STEP: SKEWNESS ANALYSIS
print("\n14. SKEWNESS ANALYSIS")

for column in numeric_columns:
    skew_value = df[column].skew()

    print("\nColumn:", column)
    print("Skewness:", round(skew_value, 2))

    if skew_value > 0.5:
        print("Data is positively skewed. Median may be better.")
    elif skew_value < -0.5:
        print("Data is negatively skewed. Median may be better.")
    else:
        print("Data is approximately symmetric. Mean may be suitable.")