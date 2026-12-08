# -*- coding: utf-8 -*-
# Effect of publication year on CD_5 (Park et al., 2023) with reference-count dummies (Tables S4-S5, Fig. S15C).
# Python version of: reghdfe cd_5 controls i.year ib51.references_category, absorb(fields) vce(robust),
# followed by margins year; statsmodels OLS with HC1 robust standard errors.

import os
from pathlib import Path

import pandas as pd
import numpy as np
import statsmodels.api as sm

REGRESSION_INPUT_DIR = Path(os.environ.get("CD_INDEX_REGRESSION_INPUT_DIR", "path/to/SciSciNet"))
REGRESSION_OUTPUT_DIR = Path(os.environ.get("CD_INDEX_REGRESSION_OUTPUT_DIR", "regression_results/park_data_v3"))
REGRESSION_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------
# Read and prepare the data
# ----------------------------
data = pd.read_csv(REGRESSION_INPUT_DIR / "SciSciNet_1930_2017_journal_excluding_art_history_philosophy_nan_processed_10y_and_max_window_v3.csv")

# Keep relevant columns
data = data[["PaperID", "cd_5", "year", "Field_Name", "Team_Size", "references_before", "forward_citations_5"]]

# 1945–2010 window
mask=(data["year"] >= 1945) & (data["year"] <= 2010)
data=data[mask]
data.reset_index(drop=True, inplace=True)

# Require at least one backward reference and one 5y forward citation
mask=(data["references_before"] > 0) & (data["forward_citations_5"] > 0)
data = data[mask]
data.reset_index(drop=True, inplace=True)

# Rename for consistency with later code
data = data.rename(columns={"references_before": "references", "year": "Year"})

# Drop rows with missing essentials
data = data.dropna(subset=["cd_5", "Year", "Field_Name", "Team_Size"])
data.reset_index(drop=True, inplace=True)

# Convert Year to integer 
data["Year"] = data["Year"].astype(int)

# ----------------------------
# Construct controls (field × year aggregates)
# ----------------------------
group_keys = ["Year", "Field_Name"]

data["no_of_papers_subfield_t"] = data.groupby(group_keys)["PaperID"].transform("size")
data["no_of_references_subfield_t"] = data.groupby(group_keys)["references"].transform("sum")
data["no_of_authors_subfield_t"] = data.groupby(group_keys)["Team_Size"].transform("sum")

data["no_of_references_mean_subfield_t"] = (
    data["no_of_references_subfield_t"] / data["no_of_papers_subfield_t"]
)
data["no_of_authors_mean_subfield_t"] = (
    data["no_of_authors_subfield_t"] / data["no_of_papers_subfield_t"]
)

# Reference categories: cap at 51 and create dummies with 51 as base (ib51 in Stata)
data["references_category"] = data["references"].clip(upper=51)

# ----------------------------
# Fixed effects via dummies
# (Stata: i.year and absorb(fields); we include field dummies explicitly)
# ----------------------------
# Year dummies with the earliest observed year as the reference category
year_min = int(data["Year"].min())
year_dummies = pd.get_dummies(data["Year"], prefix="Year")
base_year_col = f"Year_{year_min}"
if base_year_col in year_dummies.columns:
    year_dummies = year_dummies.drop(columns=[base_year_col])

# Field fixed effects (absorb(fields) in Stata). Drop one to avoid collinearity.
field_dummies = pd.get_dummies(data["Field_Name"], prefix="Field")
# Choose a stable baseline (first column alphabetically)
field_base_col = sorted(field_dummies.columns)[0]
field_dummies = field_dummies.drop(columns=[field_base_col])

# Reference-category dummies with 51 as base (ib51)
ref_dummies = pd.get_dummies(data["references_category"], prefix="Reference")
ref_base_col = "Reference_51"
if ref_base_col in ref_dummies.columns:
    ref_dummies = ref_dummies.drop(columns=[ref_base_col])

# ----------------------------
# Design matrix and outcome
# ----------------------------
X = pd.concat(
    [
        year_dummies,
        field_dummies,
        ref_dummies,
        data[["no_of_authors_mean_subfield_t", "no_of_references_mean_subfield_t", "no_of_papers_subfield_t"]],
    ],
    axis=1,
).astype(float)

# Add intercept explicitly
X = sm.add_constant(X, has_constant="add")

y = data["cd_5"].astype(float)

# ----------------------------
# Fit OLS with heteroskedasticity-robust (HC1) covariance (Stata's robust)
# ----------------------------
ols_res = sm.OLS(y, X, hasconst=True).fit(cov_type="HC1")

# ----------------------------
# Coefficient table with robust SEs and 95% CIs
# ----------------------------
conf = ols_res.conf_int(alpha=0.05)
coef_table = pd.DataFrame(
    {
        "coef": ols_res.params,
        "robust_se": ols_res.bse,
        "t": ols_res.tvalues,
        "p>|t|": ols_res.pvalues,
        "ci_lower": conf[0],
        "ci_upper": conf[1],
    }
)
coef_table.index.name = "variable"
coef_table.sort_index(inplace=True)

print("\nAdjusted R-squared (OLS with robust SEs):", round(ols_res.rsquared_adj, 6))
print("\nRobust coefficient table (HC1) for n={0} observations:".format(len(data)))
print(coef_table.head(15))  # print a snippet; save full table below

# Save full coefficient table to CSV
coef_table.to_csv(REGRESSION_OUTPUT_DIR / "regression_park_data_coef_table_v3.csv")


# ----------------------------
# MARGINS by year (average adjusted predictions) + 95% CIs
# Stata: `margins year` using robust VCE and the delta method.
# We produce the mean predicted value if EVERY observation were set to year = t,
# while holding everything else as observed (including fields, references, and controls).
# SE is computed as sqrt(xbar' * V_beta * xbar), where xbar is the column-wise mean
# of the counterfactual design matrix and V_beta is the robust covariance of params.
# ----------------------------
years = np.sort(data["Year"].unique())

# Identify year-dummy columns present in X (e.g., Year_1946, Year_1947, ...; base year omitted)
year_cols = [c for c in X.columns if c.startswith("Year_")]
cov_beta = ols_res.cov_params().values  # robust covariance matrix
beta = ols_res.params.values

margins_records = []

# Set one category at a time; all others stay 0
for t in years:
    # Start from X and zero out all year dummies
    X_cf = X.copy()
    X_cf.loc[:, year_cols] = 0.0

    # If the year has an explicit dummy column, flip it on; otherwise it's the base year (all zeros)
    col_t = f"Year_{t}"
    if col_t in X_cf.columns:
        X_cf[col_t] = 1.0
    # else: base category -> all year dummies remain 0

    # Mean design vector across observations (xbar), including the intercept
    xbar = X_cf.mean(axis=0).values  # shape: (k,)

    # Margin (mean prediction) and robust SE via delta method
    margin = float(np.dot(xbar, beta))
    se = float(np.sqrt(xbar @ cov_beta @ xbar))
    ci_lo = margin - 1.96 * se
    ci_hi = margin + 1.96 * se

    margins_records.append(
        {"Year": int(t), "margins": margin, "se": se, "ci_lower": ci_lo, "ci_upper": ci_hi}
    )

margins_df = pd.DataFrame(margins_records).sort_values("Year").reset_index(drop=True)
print("\nMargins (first 10 rows):")
print(margins_df.head(10))

# Save margins
margins_df.to_csv(REGRESSION_OUTPUT_DIR / "regression_park_data_margins_v3.csv", index=False)

# ----------------------------
# Summary of the saved files
# ----------------------------
print("\nModel fitted with HC1 robust covariance. Full coefficient table saved to 'regression_park_data_coef_table_v3.csv'.")
print("Year-wise margins with 95% CIs saved to 'regression_park_data_margins_v3.csv'.")
