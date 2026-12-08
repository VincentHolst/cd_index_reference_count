# -*- coding: utf-8 -*-
# Effect of collaboration distance on CD_max (Lin et al., 2023) with reference-count dummies (Table S3, Fig. S15B).
# Python version of: reghdfe cd_max controls i.Distance_category ib51.references_category, absorb(fields) vce(robust),
# followed by margins Distance_category; statsmodels OLS with HC1 robust standard errors.

import os
from pathlib import Path

import pandas as pd
import numpy as np
import statsmodels.api as sm

REGRESSION_INPUT_DIR = Path(os.environ.get("CD_INDEX_REGRESSION_INPUT_DIR", "path/to/SciSciNet"))
REGRESSION_OUTPUT_DIR = Path(os.environ.get("CD_INDEX_REGRESSION_OUTPUT_DIR", "regression_results/remote_team_data_v3"))
REGRESSION_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------
# Read and prepare the data
# ----------------------------
data = pd.read_csv(REGRESSION_INPUT_DIR / "SciSciNet_1930_2017_journal_excluding_art_history_philosophy_nan_processed_10y_and_max_window_v3.csv")

# Keep relevant columns
data = data[["PaperID", "cd_max", "year", "Field_Name", "Team_Size", "references_before_month", "forward_citations_5"]]

# 1945–2017 window
mask = (data["year"] >= 1945) & (data["year"] <= 2017)
data = data[mask]
data.reset_index(drop=True, inplace=True)

# Require at least one backward reference and one 5y forward citation
mask = (data["references_before_month"] > 0) & (data["forward_citations_5"] > 0)
data = data[mask]
data.reset_index(drop=True, inplace=True)

# Rename for consistency with later code
data = data.rename(columns={"references_before_month": "references", "year": "Year"})

# Drop rows with missing essentials
data = data.dropna(subset=["cd_max", "Year", "Field_Name", "Team_Size"])
data.reset_index(drop=True, inplace=True)

# Convert Year and Team_Size to integers
data["Year"] = data["Year"].astype(int)
data["Team_Size"] = data["Team_Size"].astype(int)

# Merge data to entries from replication data provided by Lin et al. (2023) to obtain Distance_category
remote_team_data_raw=pd.read_csv(REGRESSION_INPUT_DIR / "remote_team_data_1945_2017_paper_id_distance_category.csv")
data = pd.merge(data, remote_team_data_raw, on='PaperID', how='left')
remote_team_data_paper_ids=remote_team_data_raw.PaperID.values
mask=data.PaperID.isin(remote_team_data_paper_ids)
data=data[mask]
data.reset_index(drop=True, inplace=True)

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
# (Stata: i.Distance_category and absorb(fields); we include field dummies explicitly)
# ----------------------------
# Distance_category dummies with Distance_category="0" as the reference category
distance_category_dummies = pd.get_dummies(data["Distance_category"], prefix="Distance_category")
base_distance_category_col = "Distance_category_0"
if base_distance_category_col in distance_category_dummies.columns:
    distance_category_dummies = distance_category_dummies.drop(columns=[base_distance_category_col])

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
        distance_category_dummies,
        field_dummies,
        ref_dummies,
        data[["no_of_authors_mean_subfield_t", "no_of_references_mean_subfield_t", "no_of_papers_subfield_t"]],
    ],
    axis=1,
).astype(float)

# Add intercept explicitly
X = sm.add_constant(X, has_constant="add")

y = data["cd_max"].astype(float)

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
coef_table.to_csv(REGRESSION_OUTPUT_DIR / "regression_remote_team_data_coef_table_v3.csv")

# ----------------------------
# MARGINS by Distance_category (average adjusted predictions) + 95% CIs
# Stata: `margins Distance_category` using robust VCE and the delta method.
# We produce the mean predicted value if EVERY observation were set to Distance_category = t,
# while holding everything else as observed (including fields, references, and controls).
# SE is computed as sqrt(xbar' * V_beta * xbar), where xbar is the column-wise mean
# of the counterfactual design matrix and V_beta is the robust covariance of params.
# ----------------------------

#Order distance categories as "0", "(0, 200]", "(200, 400]", "(400, 600]", "600+"
distance_categories=["0", "(0, 200]", "(200, 400]", "(400, 600]", "600+"]

# Identify distance category-dummy columns present in X (e.g., Distance_category_0, Distance_category_1, ...; base Distance_category omitted)
distance_category_cols = [c for c in X.columns if c.startswith("Distance_category_")]
cov_beta = ols_res.cov_params().values  # robust covariance matrix
beta = ols_res.params.values

margins_records = []

# Set one category at a time; all others stay 0
for t in distance_categories:
    # Start from X and zero out all distance category dummies
    X_cf = X.copy()
    X_cf.loc[:, distance_category_cols] = 0.0

    # If the distance category has an explicit dummy column, flip it on; otherwise it's the base category (all zeros)
    col_t = f"Distance_category_{t}"
    if col_t in X_cf.columns:
        X_cf[col_t] = 1.0
    # else: base category -> all distance category dummies remain 0

    # Mean design vector across observations (xbar), including the intercept
    xbar = X_cf.mean(axis=0).values  # shape: (k,)

    # Margin (mean prediction) and robust SE via delta method
    margin = float(np.dot(xbar, beta))
    se = float(np.sqrt(xbar @ cov_beta @ xbar))
    ci_lo = margin - 1.96 * se
    ci_hi = margin + 1.96 * se

    margins_records.append(
        {"Distance_category": t, "margins": margin, "se": se, "ci_lower": ci_lo, "ci_upper": ci_hi}
    )

margins_df = pd.DataFrame(margins_records).reset_index(drop=True)
print("\nMargins:")
print(margins_df)

# Save margins
margins_df.to_csv(REGRESSION_OUTPUT_DIR / "regression_remote_team_data_margins_v3.csv", index=False)

# ----------------------------
# Summary of the saved files
# ----------------------------
print("\nModel fitted with HC1 robust covariance. Full coefficient table saved to 'regression_remote_team_data_coef_table_v3.csv'.")
print("Distance category margins with 95% CIs saved to 'regression_remote_team_data_margins_v3.csv'.")
