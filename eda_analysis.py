
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# =====================================
# 1. LOAD DATASET
# =====================================

df = pd.read_csv(
    "dataset.csv",
    encoding="utf-8-sig"
)

print("========== DATASET LOADED ==========")
print(df.head())

print("\nDataset Shape:", df.shape)

# Create output folders
os.makedirs("EDA_Results/charts", exist_ok=True)

# =====================================
# 2. DATA STRUCTURE
# =====================================

data_structure = pd.DataFrame({
    "Column": df.columns,
    "Data Type": df.dtypes.astype(str).values,
    "Non-Null Count": df.notnull().sum().values
})

data_structure.to_csv(
    "EDA_Results/data_structure.csv", index=False
)

print("\nData Structure:")
print(data_structure)

# =====================================
# 3. MISSING VALUES
# =====================================

missing_values = pd.DataFrame({
    "Column": df.columns,
    "Missing Count": df.isnull().sum().values,
    "Missing Percentage": (
        df.isnull().sum().values / len(df) * 100
    ).round(2)
})

missing_values.to_csv(
    "EDA_Results/missing_values.csv", index=False
)

print("\nMissing Values:")
print(missing_values)

# =====================================
# 4. DUPLICATE RECORDS
# =====================================

duplicates = df[df.duplicated(keep=False)]

duplicate_summary = pd.DataFrame({
    "Metric": ["Total Records", "Duplicate Records"],
    "Count": [len(df), df.duplicated().sum()]
})

duplicate_summary.to_csv(
    "EDA_Results/duplicates.csv", index=False
)

# =====================================
# 5. STATISTICAL SUMMARY
# =====================================

df["Quote_Length"] = df["Quote"].astype(str).str.len()

df["Tags_Count"] = (
    df["Tags"].fillna("").apply(
        lambda x: len([tag for tag in x.split(",") if tag.strip()])
    )
)

statistical_summary = df[
    ["Quote_Length", "Tags_Count"]
].describe().T

statistical_summary.to_csv(
    "EDA_Results/statistical_summary.csv"
)

print("\nStatistical Summary:")
print(statistical_summary)

# =====================================
# 6. AUTHOR ANALYSIS
# =====================================

author_analysis = (
    df["Author"]
    .value_counts()
    .reset_index()
)

author_analysis.columns = ["Author", "Quote_Count"]

author_analysis.to_csv(
    "EDA_Results/author_analysis.csv", index=False
)

print("\nAuthor Analysis:")
print(author_analysis.head(10))

# =====================================
# 7. TAG ANALYSIS
# =====================================

all_tags = (
    df["Tags"]
    .dropna()
    .str.split(",")
    .explode()
    .str.strip()
)

tag_analysis = (
    all_tags[all_tags != ""]
    .value_counts()
    .reset_index()
)

tag_analysis.columns = ["Tag", "Frequency"]

tag_analysis.to_csv(
    "EDA_Results/tag_analysis.csv", index=False
)

print("\nTop Tags:")
print(tag_analysis.head(10))

# =====================================
# 8. CHART 1 - AUTHOR DISTRIBUTION
# =====================================

plt.figure(figsize=(10, 6))

sns.barplot(
    data=author_analysis.head(10),
    x="Quote_Count",
    y="Author"
)

plt.title("Top 10 Authors by Quote Count")
plt.xlabel("Number of Quotes")
plt.ylabel("Author")
plt.tight_layout()

plt.savefig(
    "EDA_Results/charts/author_distribution.png"
)

plt.close()

# =====================================
# 9. CHART 2 - QUOTE LENGTH
# =====================================

plt.figure(figsize=(10, 6))

sns.histplot(
    df["Quote_Length"],
    bins=15,
    kde=True
)

plt.title("Quote Length Distribution")
plt.xlabel("Quote Length")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig(
    "EDA_Results/charts/quote_length_distribution.png"
)

plt.close()

# =====================================
# 10. CHART 3 - TOP TAGS
# =====================================

plt.figure(figsize=(10, 6))

sns.barplot(
    data=tag_analysis.head(10),
    x="Frequency",
    y="Tag"
)

plt.title("Top 10 Frequently Used Tags")
plt.xlabel("Frequency")
plt.ylabel("Tags")
plt.tight_layout()

plt.savefig(
    "EDA_Results/charts/top_tags.png"
)

plt.close()

# =====================================
# 11. FINAL RESULTS
# =====================================

print("\n========== EDA COMPLETED ==========")

print("Total Records:", len(df))
print("Total Columns:", len(df.columns))

print("Duplicate Records:", df.duplicated().sum())

print(
    "Total Missing Values:",
    df.isnull().sum().sum()
)

print("\nAll EDA files saved successfully!")

print("Check the EDA_Results folder.")
