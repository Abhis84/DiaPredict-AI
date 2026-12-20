from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import zscore
from tabulate import tabulate

# -------------------------------------------------
# Read Excel
# -------------------------------------------------

file = Path(__file__).resolve().parent / "student_performance.xlsx"

df = pd.read_excel(file)

# Drop trailing summary/aggregate rows (e.g., blank row followed by Count, Sum, Average, etc.)
summary_labels = {
    "count", "sum", "average", "mean", "maximum", "maximun",
    "minimum", "minimun", "median", "mode", "std dev p", "std dev s",
    "variance p", "variance s",
}
first_col = df.columns[0]
df = df.dropna(subset=[first_col])
df = df[~df[first_col].astype(str).str.strip().str.lower().isin(summary_labels)].reset_index(drop=True)

print("\nDataset Loaded Successfully.")
print("Rows :", len(df))
print("Columns :", len(df.columns))

# -------------------------------------------------
# Detect Score Column
# -------------------------------------------------

possible = ["Total Score","Total Marks","Percentage","Score"]

score_col = next((c for c in possible if c in df.columns), None)

if score_col is None:
    raise Exception("Score column not found.")

marks = pd.to_numeric(df[score_col], errors="coerce").fillna(0)

# -------------------------------------------------
# Student ID Column
# -------------------------------------------------

id_col = next(
    (
        c
        for c in [
            "Student Name",
            "Student ID",
            "Roll No",
            "Roll Number"
        ]
        if c in df.columns
    ),
    df.columns[0],
)

# -------------------------------------------------
# Result DataFrame
# -------------------------------------------------

result = pd.DataFrame()

result["Student"] = df[id_col]
result["Score"] = marks
result["Percentage"] = marks

# -------------------------------------------------
# Grade
# -------------------------------------------------

def grade(x):

    if x>=90:
        return "A+"
    elif x>=80:
        return "A"
    elif x>=70:
        return "B"
    elif x>=60:
        return "C"
    elif x>=50:
        return "D"
    else:
        return "F"

result["Grade"] = result["Percentage"].apply(grade)

result["Result"] = np.where(result["Percentage"]>=50,"Pass","Fail")

result["Rank"] = (
    result["Percentage"]
    .rank(method="dense",ascending=False)
    .astype(int)
)

if result["Percentage"].std() == 0:
    result["Z-Score"] = 0.0
else:
    result["Z-Score"] = zscore(result["Percentage"])

# -------------------------------------------------
# Terminal Output
# -------------------------------------------------

print("\n==============================")
print("CLASS SUMMARY")
print("==============================")

print("Total Students :",len(result))
print("Average Score :",round(result["Percentage"].mean(),2))
print("Highest Score :",result["Percentage"].max())
print("Lowest Score :",result["Percentage"].min())
print("Pass :",sum(result["Result"]=="Pass"))
print("Fail :",sum(result["Result"]=="Fail"))

# -------------------------------------------------
# Grade Distribution
# -------------------------------------------------

print("\nGRADE DISTRIBUTION")

print(
    tabulate(
        result["Grade"].value_counts().reset_index(),
        headers=["Grade","Students"],
        tablefmt="pretty",
        showindex=False,
    )
)

# -------------------------------------------------
# Top Performers
# -------------------------------------------------

print("\nTOP 10 STUDENTS")

print(
    tabulate(
        result.sort_values("Percentage",ascending=False)
        .head(10),
        headers="keys",
        tablefmt="pretty",
        showindex=False,
    )
)

# -------------------------------------------------
# Bottom Performers
# -------------------------------------------------

print("\nBOTTOM 10 STUDENTS")

print(
    tabulate(
        result.sort_values("Percentage")
        .head(10),
        headers="keys",
        tablefmt="pretty",
        showindex=False,
    )
)

# -------------------------------------------------
# Subject Analysis
# -------------------------------------------------

subject_cols=[]

keywords=[
"math",
"science",
"english",
"computer",
"physics",
"chem",
"bio",
"hindi",
"subject"
]

for col in df.columns:

    if any(k in str(col).lower() for k in keywords):

        subject_cols.append(col)

if len(subject_cols)>0:

    summary=[]

    for col in subject_cols:

        s=pd.to_numeric(df[col],errors="coerce")

        summary.append(
            [
                col,
                round(s.mean(),2),
                s.max(),
                s.min(),
                round(s.std(),2)
            ]
        )

    print("\nSUBJECT ANALYSIS")

    print(
        tabulate(
            summary,
            headers=["Subject","Average","Highest","Lowest","Std Dev"],
            tablefmt="pretty"
        )
    )

# -------------------------------------------------
# Correlation
# -------------------------------------------------

numeric=df.select_dtypes(include=np.number)

print("\nCorrelation Matrix\n")

print(numeric.corr())

# -------------------------------------------------
# Graph 1
# -------------------------------------------------

plt.figure(figsize=(8,5))

sns.histplot(result["Percentage"],bins=10,kde=True)

plt.title("Percentage Distribution")

plt.xlabel("Percentage")

plt.show()

# -------------------------------------------------
# Graph 2
# -------------------------------------------------

plt.figure(figsize=(6,6))

result["Grade"].value_counts().plot(
    kind="pie",
    autopct="%1.1f%%"
)

plt.ylabel("")

plt.title("Grade Distribution")

plt.show()

# -------------------------------------------------
# Graph 3
# -------------------------------------------------

plt.figure(figsize=(8,5))

result["Grade"].value_counts().plot(kind="bar")

plt.title("Grade Count")

plt.xlabel("Grade")

plt.ylabel("Students")

plt.show()

# -------------------------------------------------
# Graph 4
# -------------------------------------------------

if len(subject_cols)>0:

    averages=[]

    for col in subject_cols:

        averages.append(pd.to_numeric(df[col], errors="coerce").mean())

    plt.figure(figsize=(9,5))

    plt.bar(subject_cols,averages)

    plt.xticks(rotation=45)

    plt.title("Subject Average")

    plt.show()

# -------------------------------------------------
# Graph 5
# -------------------------------------------------

plt.figure(figsize=(8,6))

sns.heatmap(
    numeric.corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.show()

# -------------------------------------------------
# Graph 6
# -------------------------------------------------

if "Attendance Percentage" in df.columns:

    plt.figure(figsize=(8,5))

    sns.scatterplot(
        x=df["Attendance Percentage"],
        y=result["Percentage"]
    )

    plt.title("Attendance vs Score")

    plt.show()

print("\nAnalysis Completed Successfully.")