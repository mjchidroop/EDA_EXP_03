# Experiment 03 – Univariate Analysis of Delhi Air Quality Data

## Overview

Perform univariate analysis on the Delhi air quality dataset by analyzing distribution, central tendency, spread, scaling, standardization, outlier detection, and inequality of PM2.5, PM10, NO2, and Ozone.

## Dataset

Update the dataset path/URL before running. The code expects columns for pollutants (PM2.5, PM10, NO2, Ozone).

## Requirements

- Python 3
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn

## Program

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Q1. Load and preprocess the dataset
url = "delhi_air_quality.csv"
df = pd.read_csv(url)

cols = ["PM2.5", "PM10", "NO2", "Ozone"]

df = df[[c for c in cols if c in df.columns]].copy()

for c in df.columns:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df = df.dropna(how="all")
df = df.fillna(df.median(numeric_only=True))

print("Shape after preprocessing:", df.shape)
print(df.head())

# Q2. Distribution analysis using histograms
for c in df.columns:
    plt.figure(figsize=(6, 4))
    sns.histplot(df[c], kde=True, bins=30)
    plt.title(f"Distribution of {c}")
    plt.xlabel(c)
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()

# Q3. Numerical summary (Mean, Median, Mode, Min, Q1, Q3, Max)
summary = pd.DataFrame({
    "Mean": df.mean(),
    "Median": df.median(),
    "Mode": df.mode().iloc[0],
    "Min": df.min(),
    "Q1": df.quantile(0.25),
    "Q3": df.quantile(0.75),
    "Max": df.max(),
})
print("\nNumerical Summary:\n", summary)

# Q4. Measures of spread (Range, Variance, Std Dev, CV)
spread = pd.DataFrame({
    "Range": df.max() - df.min(),
    "Variance": df.var(),
    "Std Dev": df.std(),
    "CV (%)": (df.std() / df.mean()) * 100,
})
print("\nMeasures of Spread:\n", spread)

# Q5. Box plots and IQR outlier detection
for c in df.columns:
    plt.figure(figsize=(6, 4))
    sns.boxplot(x=df[c])
    plt.title(f"Box Plot of {c}")
    plt.xlabel(c)
    plt.tight_layout()
    plt.show()

outlier_info = {}
for c in df.columns:
    Q1 = df[c].quantile(0.25)
    Q3 = df[c].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = df[(df[c] < lower) | (df[c] > upper)][c]
    outlier_info[c] = {
        "Lower Bound": lower,
        "Upper Bound": upper,
        "Outlier Count": len(outliers),
    }

outlier_df = pd.DataFrame(outlier_info).T
print("\nOutlier Detection (IQR Method):\n", outlier_df)

# Q6. Min-Max scaling
minmax_scaler = MinMaxScaler()
df_minmax = pd.DataFrame(
    minmax_scaler.fit_transform(df),
    columns=df.columns,
    index=df.index,
)
print("\nMin-Max Scaled Values (first 5 rows):\n", df_minmax.head())

# Q7. Z-score standardization
std_scaler = StandardScaler()
df_zscore = pd.DataFrame(
    std_scaler.fit_transform(df),
    columns=df.columns,
    index=df.index,
)
print("\nZ-Score Standardized Values (first 5 rows):\n", df_zscore.head())

# Q8. Gini coefficient
def gini_coefficient(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    cumulative = np.cumsum(x)
    return (n + 1 - 2 * np.sum(cumulative) / cumulative[-1]) / n

gini = pd.Series(
    {c: gini_coefficient(df[c].values) for c in df.columns},
    name="Gini Coefficient",
)
print("\nGini Coefficient:\n", gini)
```

## Output

Run the program and record:
- Histograms for each pollutant
- Numerical summary table
- Spread measures table
- Box plots and outlier summary
- Min-Max scaled values
- Z-score standardized values
- Gini coefficients

## Interpretation

- PM2.5 and PM10 exhibit right-skewed distributions with high variability and numerous high-end outliers, indicating episodic pollution spikes.
- NO2 and Ozone show comparatively moderate spread but still contain outlier observations.
- High coefficient of variation values indicate strong relative dispersion in pollutant concentrations.
- The IQR method flags a notable number of high-value outliers, consistent with pollution events.
- Min-Max scaling compresses all variables into [0, 1], while Z-score standardization centers them at zero with unit variance.
- Gini coefficient values close to 1 suggest highly unequal concentration distributions, driven by a small number of very high readings.

## Result

The Delhi air quality dataset was successfully loaded, preprocessed, and analyzed using univariate techniques covering distribution, central tendency, spread, scaling, standardization, outlier detection, and inequality measures for PM2.5, PM10, NO2, and Ozone.
