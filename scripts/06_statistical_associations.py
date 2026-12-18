import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load datasets

df = pd.read_csv("data/SHED_2025_numeric.csv")

df_encoded = pd.read_csv(
    "data/SHED_2025_encoded.csv"
)

partitions = pd.read_csv(
    "data/SHED_2025_partitions.csv"
)

# Retrieve training respondent IDs

train_ids = partitions.loc[
    partitions["partition"] == "train",
    "shedid"
]

# Construct training datasets

df_train = df[
    df["shedid"].isin(train_ids)
].copy()

df_encoded_train = df_encoded[
    df_encoded["shedid"].isin(train_ids)
].copy()

# Validate dimensions

print("Original training dataset:", df_train.shape)

print("Encoded training dataset:",
      df_encoded_train.shape)



# ============================================================
# PEARSON CORRELATION ANALYSIS
# ============================================================

from pathlib import Path

# Create output directories if they do not exist

Path("figures").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

# ------------------------------------------------------------
# 1. Select quantitative variables
# ------------------------------------------------------------

quantitative_variables = [
    "ppage",
    "pphhsize",
    "ppkid017"
]

# ------------------------------------------------------------
# 2. Calculate Pearson correlation matrix
# ------------------------------------------------------------

pearson_matrix = df_train[
    quantitative_variables
].corr(method="pearson")

print("\nPearson Correlation Matrix:")
print(pearson_matrix.round(4))

# Save numerical results with full precision

pearson_matrix.to_csv(
    "results/pearson_correlation_matrix.csv"
)

# ------------------------------------------------------------
# 3. Configure visualisation style
# ------------------------------------------------------------

sns.set_theme(
    style="white",
    context="paper",
    font_scale=1.3
)

# Descriptive variable labels

variable_labels = {
    "ppage": "Age",
    "pphhsize": "Household size",
    "ppkid017": "Number of children"
}

plot_matrix = pearson_matrix.rename(
    index=variable_labels,
    columns=variable_labels
)

# Custom diverging colour palette

cmap = sns.diverging_palette(
    240,
    10,
    s=85,
    l=45,
    as_cmap=True
)

# ------------------------------------------------------------
# 4. Generate publication-quality heatmap
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 6))

sns.heatmap(
    plot_matrix,
    annot=True,
    fmt=".3f",
    cmap=cmap,
    vmin=-1,
    vmax=1,
    center=0,
    square=True,
    linewidths=1.5,
    linecolor="white",
    annot_kws={
        "size": 14,
        "weight": "bold"
    },
    cbar_kws={
        "label": "Pearson correlation coefficient",
        "shrink": 0.8,
        "ticks": [-1, -0.5, 0, 0.5, 1]
    },
    ax=ax
)

# Figure title

ax.set_title(
    "Pearson Correlation Matrix",
    fontsize=17,
    fontweight="bold",
    pad=20
)

# Format axis labels

ax.tick_params(axis="both", length=0)

plt.xticks(rotation=30, ha="right")
plt.yticks(rotation=0)

plt.tight_layout()

# ------------------------------------------------------------
# 5. Save publication-quality figures
# ------------------------------------------------------------

# Vector PDF for LaTeX manuscript

fig.savefig(
    "figures/pearson_correlation_matrix.pdf",
    bbox_inches="tight",
    facecolor="white"
)

# High-resolution PNG

fig.savefig(
    "figures/pearson_correlation_matrix.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

# ------------------------------------------------------------
# 6. Display and close figure
# ------------------------------------------------------------

plt.show()
plt.close(fig)

print("\nPearson correlation analysis completed.")
print("Numerical results saved in results/.")
print("PDF and PNG figures saved in figures/.")


# ============================================================
# SPEARMAN RANK CORRELATION ANALYSIS
# ============================================================

# ------------------------------------------------------------
# 1. Select quantitative and ordinal variables
# ------------------------------------------------------------

ordinal_variables = [
    "ppeduc5",
    "ppinc7",
    "I9",
    "I21_a",
    "FL0"
]

spearman_variables = (
    quantitative_variables + ordinal_variables
)

# ------------------------------------------------------------
# 2. Calculate Spearman correlation matrix
# ------------------------------------------------------------

spearman_matrix = df_train[
    spearman_variables
].corr(method="spearman")

print("\nSpearman Correlation Matrix:")
print(spearman_matrix.round(4))

# Save numerical results

spearman_matrix.to_csv(
    "results/spearman_correlation_matrix.csv"
)

# ------------------------------------------------------------
# 3. Descriptive variable labels
# ------------------------------------------------------------

spearman_labels = {
    "ppage": "Age",
    "pphhsize": "Household size",
    "ppkid017": "Number of children",
    "ppeduc5": "Education",
    "ppinc7": "Household income",
    "I9": "Income variability",
    "I21_a": "Income change",
    "FL0": "Risk tolerance"
}

plot_matrix = spearman_matrix.rename(
    index=spearman_labels,
    columns=spearman_labels
)

# ------------------------------------------------------------
# 4. Generate publication-quality heatmap
# ------------------------------------------------------------

sns.set_theme(
    style="white",
    context="paper",
    font_scale=1.3
)

fig, ax = plt.subplots(figsize=(11, 9))

cmap = sns.diverging_palette(
    240, 10,
    s=85,
    l=45,
    as_cmap=True
)

sns.heatmap(
    plot_matrix,
    annot=True,
    fmt=".3f",
    cmap=cmap,
    vmin=-1,
    vmax=1,
    center=0,
    square=True,
    linewidths=1.5,
    linecolor="white",
    annot_kws={
        "size": 11,
        "weight": "bold"
    },
    cbar_kws={
        "label": "Spearman correlation coefficient",
        "shrink": 0.8,
        "ticks": [-1, -0.5, 0, 0.5, 1]
    },
    ax=ax
)

ax.set_title(
    "Spearman Rank Correlation Matrix",
    fontsize=17,
    fontweight="bold",
    pad=20
)

ax.tick_params(axis="both", length=0)

plt.xticks(rotation=40, ha="right")
plt.yticks(rotation=0)

plt.tight_layout()

# ------------------------------------------------------------
# 5. Save publication-quality figures
# ------------------------------------------------------------

fig.savefig(
    "figures/spearman_correlation_matrix.pdf",
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    "figures/spearman_correlation_matrix.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

# ------------------------------------------------------------
# 6. Display and close figure
# ------------------------------------------------------------

plt.show()
plt.close(fig)

print("\nSpearman correlation analysis completed.")


# ============================================================
# CHI-SQUARE TEST AND CRAMER'S V
# ============================================================

from scipy.stats import chi2_contingency

# Construct observed contingency table

observed = pd.crosstab(
    df_train["pprent"],
    df_train["ppemploy"]
)

print("\nObserved frequencies:")
print(observed)

# Perform Chi-square test of independence

chi2, p_value, dof, expected = chi2_contingency(
    observed,
    correction=False
)

# Construct expected frequency table

expected_table = pd.DataFrame(
    expected,
    index=observed.index,
    columns=observed.columns
)

print("\nExpected frequencies:")
print(expected_table.round(3))

# Calculate Cramer's V

n = observed.to_numpy().sum()

r, c = observed.shape

cramers_v = np.sqrt(
    chi2 / (n * min(r - 1, c - 1))
)

# Display results

print("\nChi-square statistic:", round(chi2, 4))
print("Degrees of freedom:", dof)
print("P-value:", p_value)
print("Cramer's V:", round(cramers_v, 4))

# Check expected frequencies

print("Minimum expected frequency:", expected.min())
print("Cells with expected frequency below 5:",
      (expected < 5).sum())


# ============================================================
# CHI-SQUARE AND CRAMER'S V ASSOCIATION MATRIX
# ============================================================

from itertools import combinations
from scipy.stats import chi2_contingency

# ------------------------------------------------------------
# 1. Classify categorical variables
# ------------------------------------------------------------

nominal_variables = [
    "ppemploy",
    "ppmarit5",
    "pprent",
    "ppethm"
]

binary_variables = [
    "ppgender",
    "D1I"
]

categorical_variables = (
    nominal_variables
    + binary_variables
    + ordinal_variables
)

# ------------------------------------------------------------
# 2. Initialise association matrix
# ------------------------------------------------------------

cramers_matrix = pd.DataFrame(
    np.nan,
    index=categorical_variables,
    columns=categorical_variables
)

association_results = []

# ------------------------------------------------------------
# 3. Calculate pairwise associations
# ------------------------------------------------------------

for var1, var2 in combinations(categorical_variables, 2):

    # Avoid repeating ordinal-ordinal associations

    if var1 in ordinal_variables and var2 in ordinal_variables:
        continue

    # Reserve binary-binary association for Phi coefficient

    if var1 in binary_variables and var2 in binary_variables:
        continue

    # Construct contingency table

    observed = pd.crosstab(
        df_train[var1],
        df_train[var2]
    )

    # Chi-square test

    chi2, p_value, dof, expected = chi2_contingency(
        observed,
        correction=False
    )

    # Calculate Cramer's V

    n = observed.to_numpy().sum()
    r, c = observed.shape

    v = np.sqrt(
        chi2 / (n * min(r - 1, c - 1))
    )

    # Expected frequency diagnostics

    low_expected = (expected < 5).sum()

    low_expected_pct = (
        low_expected / expected.size * 100
    )

    approximation_ok = (
        expected.min() >= 1
        and low_expected_pct <= 20
    )

    # Populate symmetric association matrix

    cramers_matrix.loc[var1, var2] = v
    cramers_matrix.loc[var2, var1] = v

    # Store detailed statistical results

    association_results.append({
        "Variable_1": var1,
        "Variable_2": var2,
        "Chi_square": chi2,
        "Degrees_of_freedom": dof,
        "P_value": p_value,
        "Cramers_V": v,
        "Minimum_expected": expected.min(),
        "Cells_below_5": low_expected,
        "Percentage_below_5": low_expected_pct,
        "Approximation_OK": approximation_ok
    })

# ------------------------------------------------------------
# 4. Construct and inspect results
# ------------------------------------------------------------

cramers_results = pd.DataFrame(
    association_results
).sort_values("Cramers_V", ascending=False)

print("\nCramer's V Association Matrix:")
print(cramers_matrix.round(4))

print("\nNumber of associations:", len(cramers_results))

print("\nStrongest categorical associations:")

print(
    cramers_results[
        ["Variable_1", "Variable_2", "Cramers_V", "P_value"]
    ].head(10).to_string(index=False)
)

print("\nExpected frequency problems:")

print(
    cramers_results[
        ~cramers_results["Approximation_OK"]
    ].to_string(index=False)
)

# ------------------------------------------------------------
# 5. Save numerical results
# ------------------------------------------------------------

cramers_matrix.to_csv(
    "results/cramers_v_matrix.csv"
)

cramers_results.to_csv(
    "results/chi_square_cramers_v_results.csv",
    index=False
)

# ------------------------------------------------------------
# 6. Descriptive variable labels
# ------------------------------------------------------------

cramers_labels = {
    "ppemploy": "Employment status",
    "ppmarit5": "Marital status",
    "pprent": "Housing tenure",
    "ppethm": "Race and ethnicity",
    "ppgender": "Gender",
    "D1I": "Retirement status",
    "ppeduc5": "Education",
    "ppinc7": "Household income",
    "I9": "Income variability",
    "I21_a": "Income change",
    "FL0": "Risk tolerance"
}

plot_matrix = cramers_matrix.rename(
    index=cramers_labels,
    columns=cramers_labels
)

# ------------------------------------------------------------
# 7. Publication-quality heatmap
# ------------------------------------------------------------

sns.set_theme(
    style="white",
    context="paper",
    font_scale=1.3
)

fig, ax = plt.subplots(figsize=(13, 10))

sns.heatmap(
    plot_matrix,
    mask=plot_matrix.isna(),
    annot=True,
    fmt=".3f",
    cmap="Blues",
    vmin=0,
    vmax=1,
    square=True,
    linewidths=1.2,
    linecolor="white",
    annot_kws={
        "size": 11,
        "weight": "bold"
    },
    cbar_kws={
        "label": "Cramer's V",
        "shrink": 0.8,
        "ticks": [0, 0.25, 0.5, 0.75, 1]
    },
    ax=ax
)

ax.set_facecolor("#EEEEEE")

ax.set_title(
    "Categorical Association Matrix — Cramer's V",
    fontsize=17,
    fontweight="bold",
    pad=20
)

ax.tick_params(axis="both", length=0)

plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)

plt.tight_layout()

# ------------------------------------------------------------
# 8. Save publication-quality figures
# ------------------------------------------------------------

fig.savefig(
    "figures/cramers_v_matrix.pdf",
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    "figures/cramers_v_matrix.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()
plt.close(fig)

print("\nCategorical association analysis completed.")


# ============================================================
# PHI COEFFICIENT
# ============================================================

# Construct contingency table

phi_table = pd.crosstab(
    df_encoded_train["ppgender"],
    df_encoded_train["D1I"]
)

print("\nPhi coefficient contingency table:")
print(phi_table)

# Calculate Phi coefficient using Pearson correlation

phi = df_encoded_train["ppgender"].corr(
    df_encoded_train["D1I"],
    method="pearson"
)

print("\nPhi coefficient:", round(phi, 4))

# Save numerical results

phi_results = pd.DataFrame({
    "Variable_1": ["ppgender"],
    "Variable_2": ["D1I"],
    "Phi": [phi]
})

phi_results.to_csv(
    "results/phi_coefficient.csv",
    index=False
)

phi_table.to_csv(
    "results/phi_contingency_table.csv"
)

print(
    cramers_results[
        ~cramers_results["Approximation_OK"]
    ]
)


# ============================================================
# POINT-BISERIAL CORRELATION ANALYSIS
# ============================================================

from scipy.stats import pointbiserialr

# ------------------------------------------------------------
# 1. Initialise correlation matrix
# ------------------------------------------------------------

point_biserial_matrix = pd.DataFrame(
    index=binary_variables,
    columns=quantitative_variables,
    dtype=float
)

point_biserial_results = []

# ------------------------------------------------------------
# 2. Calculate pairwise associations
# ------------------------------------------------------------

for binary_var in binary_variables:

    for quantitative_var in quantitative_variables:

        binary = df_encoded_train[binary_var]
        quantitative = df_encoded_train[quantitative_var]

        # Point-biserial correlation

        coefficient, p_value = pointbiserialr(
            binary,
            quantitative
        )

        # Conditional means

        mean_0 = quantitative[binary == 0].mean()
        mean_1 = quantitative[binary == 1].mean()

        # Populate matrix

        point_biserial_matrix.loc[
            binary_var, quantitative_var
        ] = coefficient

        # Store detailed results

        point_biserial_results.append({
            "Binary_variable": binary_var,
            "Quantitative_variable": quantitative_var,
            "Mean_group_0": mean_0,
            "Mean_group_1": mean_1,
            "Mean_difference": mean_1 - mean_0,
            "Point_biserial": coefficient,
            "P_value": p_value
        })

# ------------------------------------------------------------
# 3. Display numerical results
# ------------------------------------------------------------

point_biserial_results = pd.DataFrame(
    point_biserial_results
)

print("\nPoint-biserial Correlation Matrix:")
print(point_biserial_matrix.round(4))

print("\nDetailed point-biserial results:")
print(
    point_biserial_results.round(4).to_string(index=False)
)

# ------------------------------------------------------------
# 4. Save numerical results
# ------------------------------------------------------------

point_biserial_matrix.to_csv(
    "results/point_biserial_matrix.csv"
)

point_biserial_results.to_csv(
    "results/point_biserial_results.csv",
    index=False
)

# ------------------------------------------------------------
# 5. Descriptive variable labels
# ------------------------------------------------------------

point_biserial_labels = {
    "ppgender": "Gender",
    "D1I": "Retirement status",
    "ppage": "Age",
    "pphhsize": "Household size",
    "ppkid017": "Number of children"
}

plot_matrix = point_biserial_matrix.rename(
    index=point_biserial_labels,
    columns=point_biserial_labels
)

# ------------------------------------------------------------
# 6. Generate heatmap
# ------------------------------------------------------------

sns.set_theme(
    style="white",
    context="paper",
    font_scale=1.3
)

fig, ax = plt.subplots(figsize=(9, 4.5))

sns.heatmap(
    plot_matrix,
    annot=True,
    fmt=".3f",
    cmap=sns.diverging_palette(
        240, 10, s=85, l=45, as_cmap=True
    ),
    vmin=-1,
    vmax=1,
    center=0,
    square=True,
    linewidths=1.5,
    linecolor="white",
    annot_kws={
        "size": 14,
        "weight": "bold"
    },
    cbar_kws={
        "label": "Point-biserial correlation",
        "ticks": [-1, -0.5, 0, 0.5, 1]
    },
    ax=ax
)

ax.set_title(
    "Point-biserial Correlation Matrix",
    fontsize=17,
    fontweight="bold",
    pad=20
)

ax.tick_params(axis="both", length=0)

plt.xticks(rotation=25, ha="right")
plt.yticks(rotation=0)

plt.tight_layout()

# ------------------------------------------------------------
# 7. Save figures
# ------------------------------------------------------------

fig.savefig(
    "figures/point_biserial_matrix.pdf",
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    "figures/point_biserial_matrix.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()
plt.close(fig)

print("\nPoint-biserial correlation analysis completed.")


# ============================================================
# CORRELATION RATIO (ETA)
# ============================================================

# ------------------------------------------------------------
# 1. Define correlation ratio function
# ------------------------------------------------------------

def correlation_ratio(categories, values):

    overall_mean = values.mean()

    # Total sum of squares

    ss_total = ((values - overall_mean) ** 2).sum()

    # Between-group sum of squares

    ss_between = 0.0

    for category in categories.unique():

        group = values[categories == category]

        n_group = len(group)

        group_mean = group.mean()

        ss_between += (
            n_group * (group_mean - overall_mean) ** 2
        )

    # Calculate eta squared and eta

    eta_squared = (
        ss_between / ss_total if ss_total > 0 else np.nan
    )

    eta = np.sqrt(eta_squared)

    return eta, eta_squared


# ------------------------------------------------------------
# 2. Initialise matrices
# ------------------------------------------------------------

eta_matrix = pd.DataFrame(
    index=nominal_variables,
    columns=quantitative_variables,
    dtype=float
)

eta_squared_matrix = eta_matrix.copy()

eta_results = []

eta_group_means = []


# ------------------------------------------------------------
# 3. Calculate pairwise associations
# ------------------------------------------------------------

for nominal_var in nominal_variables:

    for quantitative_var in quantitative_variables:

        categories = df_train[nominal_var]

        values = df_train[quantitative_var]

        eta, eta_squared = correlation_ratio(
            categories,
            values
        )

        # Populate matrices

        eta_matrix.loc[
            nominal_var, quantitative_var
        ] = eta

        eta_squared_matrix.loc[
            nominal_var, quantitative_var
        ] = eta_squared

        # Store detailed association results

        eta_results.append({
            "Nominal_variable": nominal_var,
            "Quantitative_variable": quantitative_var,
            "Eta": eta,
            "Eta_squared": eta_squared,
            "Variance_accounted_for_pct": eta_squared * 100
        })

        # Calculate conditional means

        for category in sorted(categories.unique()):

            group = values[categories == category]

            eta_group_means.append({
                "Nominal_variable": nominal_var,
                "Quantitative_variable": quantitative_var,
                "Category": category,
                "Group_size": len(group),
                "Group_mean": group.mean()
            })


# ------------------------------------------------------------
# 4. Construct results DataFrames
# ------------------------------------------------------------

eta_results = pd.DataFrame(
    eta_results
).sort_values("Eta", ascending=False)

eta_group_means = pd.DataFrame(eta_group_means)


# ------------------------------------------------------------
# 5. Display numerical results
# ------------------------------------------------------------

print("\nCorrelation Ratio Matrix (Eta):")
print(eta_matrix.round(4))

print("\nEta Squared Matrix:")
print(eta_squared_matrix.round(4))

print("\nDetailed correlation ratio results:")
print(
    eta_results.round(4).to_string(index=False)
)

print("\nNumber of associations:", len(eta_results))


# ------------------------------------------------------------
# 6. Save numerical results
# ------------------------------------------------------------

eta_matrix.to_csv(
    "results/eta_matrix.csv"
)

eta_squared_matrix.to_csv(
    "results/eta_squared_matrix.csv"
)

eta_results.to_csv(
    "results/correlation_ratio_results.csv",
    index=False
)

eta_group_means.to_csv(
    "results/eta_group_means.csv",
    index=False
)


# ------------------------------------------------------------
# 7. Descriptive variable labels
# ------------------------------------------------------------

eta_labels = {
    "ppemploy": "Employment status",
    "ppmarit5": "Marital status",
    "pprent": "Housing tenure",
    "ppethm": "Race and ethnicity",
    "ppage": "Age",
    "pphhsize": "Household size",
    "ppkid017": "Number of children"
}

plot_matrix = eta_matrix.rename(
    index=eta_labels,
    columns=eta_labels
)


# ------------------------------------------------------------
# 8. Generate publication-quality heatmap
# ------------------------------------------------------------

sns.set_theme(
    style="white",
    context="paper",
    font_scale=1.3
)

fig, ax = plt.subplots(figsize=(9, 7))

sns.heatmap(
    plot_matrix,
    annot=True,
    fmt=".3f",
    cmap="Blues",
    vmin=0,
    vmax=1,
    square=True,
    linewidths=1.5,
    linecolor="white",
    annot_kws={
        "size": 14,
        "weight": "bold"
    },
    cbar_kws={
        "label": "Correlation ratio (η)",
        "shrink": 0.8,
        "ticks": [0, 0.25, 0.5, 0.75, 1]
    },
    ax=ax
)

ax.set_title(
    "Correlation Ratio Matrix",
    fontsize=17,
    fontweight="bold",
    pad=20
)

ax.tick_params(axis="both", length=0)

plt.xticks(rotation=25, ha="right")
plt.yticks(rotation=0)

plt.tight_layout()


# ------------------------------------------------------------
# 9. Save publication-quality figures
# ------------------------------------------------------------

fig.savefig(
    "figures/eta_matrix.pdf",
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    "figures/eta_matrix.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()
plt.close(fig)

print("\nCorrelation ratio analysis completed.")


# ============================================================
# VARIANCE INFLATION FACTOR (VIF)
# ============================================================

# ------------------------------------------------------------
# 1. Exclude technical variables and dependent variables
# ------------------------------------------------------------

excluded_variables = [
    "shedid",
    "year",
    "weight",
    "weight_pop",
    "panel_weight",
    "panel_weight_pop",
    "state_id",
    "ppreg4",
    "ppreg9",
    "ppmsacat",
    "EF1",
    "I20",
    "K21_c",
    "BNPL1"
]

# Specification B: Including risk tolerance

features_B = [
    col for col in df_encoded_train.columns
    if col not in excluded_variables
]

# Specification A: Excluding risk tolerance

features_A = [
    col for col in features_B
    if col != "FL0"
]

X_A = df_encoded_train[features_A].astype(float)
X_B = df_encoded_train[features_B].astype(float)

# Verify dimensions and data quality

assert X_A.shape == (10347, 31)
assert X_B.shape == (10347, 32)

assert np.isfinite(X_A.to_numpy()).all()
assert np.isfinite(X_B.to_numpy()).all()

print("\nSpecification A:", X_A.shape)
print("Specification B:", X_B.shape)


# ------------------------------------------------------------
# 2. Define VIF function
# ------------------------------------------------------------

def calculate_vif(X):

    results = []

    for variable in X.columns:

        # Predictor being explained

        y = X[variable].to_numpy()

        # All remaining predictors

        X_other = X.drop(
            columns=variable
        ).to_numpy()

        # Include intercept

        X_other = np.column_stack([
            np.ones(len(X_other)),
            X_other
        ])

        # Estimate auxiliary OLS regression

        beta = np.linalg.lstsq(
            X_other,
            y,
            rcond=None
        )[0]

        # Predicted values

        y_hat = X_other @ beta

        # Residual sum of squares

        ss_residual = ((y - y_hat) ** 2).sum()

        # Total sum of squares

        ss_total = ((y - y.mean()) ** 2).sum()

        # Check for constant predictors

        if ss_total == 0:
            raise ValueError(
                f"Constant predictor: {variable}"
            )

        # Calculate R-squared

        r_squared = 1 - ss_residual / ss_total

        # Calculate tolerance

        tolerance = ss_residual / ss_total

        # Calculate VIF

        vif = (
            1 / tolerance
            if tolerance > np.finfo(float).eps
            else np.inf
        )

        results.append({
            "Variable": variable,
            "R_squared": r_squared,
            "Tolerance": tolerance,
            "VIF": vif,
            "SE_inflation": np.sqrt(vif)
        })

    return pd.DataFrame(results)


# ------------------------------------------------------------
# 3. Calculate VIF for both specifications
# ------------------------------------------------------------

vif_A = calculate_vif(X_A)

vif_B = calculate_vif(X_B)

print("\nSpecification A — VIF results:")

print(
    vif_A.sort_values(
        "VIF", ascending=False
    ).round(4).to_string(index=False)
)

print("\nSpecification B — VIF results:")

print(
    vif_B.sort_values(
        "VIF", ascending=False
    ).round(4).to_string(index=False)
)


# ------------------------------------------------------------
# 4. Compare both specifications
# ------------------------------------------------------------

vif_comparison = vif_A.merge(
    vif_B,
    on="Variable",
    how="outer",
    suffixes=("_A", "_B")
)

vif_comparison["VIF_change"] = (
    vif_comparison["VIF_B"]
    - vif_comparison["VIF_A"]
)

vif_comparison = vif_comparison.sort_values(
    "VIF_B",
    ascending=False
)

print("\nVIF comparison:")

print(
    vif_comparison[
        [
            "Variable",
            "VIF_A",
            "VIF_B",
            "VIF_change"
        ]
    ].round(4).to_string(index=False)
)


# ------------------------------------------------------------
# 5. Identify potentially problematic predictors
# ------------------------------------------------------------

for name, results in [
    ("A", vif_A),
    ("B", vif_B)
]:

    print(f"\nSpecification {name}:")

    print("Maximum VIF:", results["VIF"].max())

    print("Mean VIF:", results["VIF"].mean())

    print(
        "Predictors with VIF >= 5:",
        (results["VIF"] >= 5).sum()
    )

    print(
        "Predictors with VIF >= 10:",
        (results["VIF"] >= 10).sum()
    )


# ------------------------------------------------------------
# 6. Save numerical results
# ------------------------------------------------------------

vif_A.to_csv(
    "results/vif_specification_A.csv",
    index=False
)

vif_B.to_csv(
    "results/vif_specification_B.csv",
    index=False
)

vif_comparison.to_csv(
    "results/vif_comparison.csv",
    index=False
)


# ------------------------------------------------------------
# 7. Prepare descriptive labels
# ------------------------------------------------------------

vif_labels = {
    "ppage": "Age",
    "pphhsize": "Household size",
    "ppkid017": "Number of children",
    "FL0": "Risk tolerance",
    "ppgender": "Gender",
    "D1I": "Retirement status",
    "ppeduc5": "Education",
    "ppinc7": "Household income",
    "ppemploy": "Employment status",
    "ppmarit5": "Marital status",
    "pprent": "Housing tenure",
    "I9": "Income variability",
    "I21_a": "Income change",
    "ppethm": "Race and ethnicity"
}


def descriptive_label(variable):

    if variable in vif_labels:
        return vif_labels[variable]

    base, category = variable.rsplit("_", 1)

    return (
        f"{vif_labels.get(base, base)} "
        f"(category {category})"
    )


# ------------------------------------------------------------
# 8. Prepare plotting data
# ------------------------------------------------------------

plot_data = pd.concat([
    vif_A.assign(Specification="A"),
    vif_B.assign(Specification="B")
], ignore_index=True)

plot_data["Label"] = (
    plot_data["Variable"].map(descriptive_label)
)

ordered_labels = [
    descriptive_label(variable)
    for variable in vif_comparison["Variable"]
]

# Handle infinite VIF values explicitly in the plot

finite_values = plot_data.loc[
    np.isfinite(plot_data["VIF"]), "VIF"
]

plot_limit = max(10, finite_values.max()) * 1.10

plot_data["Plot_VIF"] = (
    plot_data["VIF"].replace(np.inf, plot_limit)
)


# ------------------------------------------------------------
# 9. Generate publication-quality figure
# ------------------------------------------------------------

sns.set_theme(
    style="whitegrid",
    context="paper",
    font_scale=1.2
)

fig, ax = plt.subplots(figsize=(12, 15))

sns.barplot(
    data=plot_data,
    x="Plot_VIF",
    y="Label",
    hue="Specification",
    order=ordered_labels,
    hue_order=["A", "B"],
    palette=["#4477AA", "#CC6677"],
    errorbar=None,
    ax=ax
)

# Reference thresholds

ax.axvline(
    x=1,
    color="grey",
    linestyle=":",
    linewidth=1
)

ax.axvline(
    x=5,
    color="darkorange",
    linestyle="--",
    linewidth=1.5
)

ax.axvline(
    x=10,
    color="darkred",
    linestyle="--",
    linewidth=1.5
)

ax.set_title(
    "Variance Inflation Factor by Model Specification",
    fontsize=17,
    fontweight="bold",
    pad=20
)

ax.set_xlabel("Variance Inflation Factor")
ax.set_ylabel("Explanatory variable")

ax.set_xlim(0, plot_limit * 1.05)

ax.legend(
    title="Specification",
    loc="lower right"
)

# Identify capped infinite values if present

if np.isinf(plot_data["VIF"]).any():

    ax.text(
        0.01,
        -0.04,
        "Infinite VIF values are displayed at the plot limit.",
        transform=ax.transAxes,
        fontsize=10
    )

sns.despine()

plt.tight_layout()


# ------------------------------------------------------------
# 10. Save publication-quality figures
# ------------------------------------------------------------

fig.savefig(
    "figures/vif_comparison.pdf",
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    "figures/vif_comparison.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()
plt.close(fig)

print("\nVIF analysis completed.")


# ============================================================
# MATRIX RANK AND CONDITION NUMBER
# ============================================================

from pathlib import Path

Path("results").mkdir(exist_ok=True)

# ------------------------------------------------------------
# 1. Define matrix diagnostics function
# ------------------------------------------------------------

def matrix_diagnostics(X, specification):

    results = []

    # Convert DataFrame into NumPy array

    X_original = X.to_numpy(dtype=float)

    n_observations, n_predictors = X_original.shape

    # Verify that all values are finite

    assert np.isfinite(X_original).all()

    # --------------------------------------------------------
    # Standardise predictors
    # --------------------------------------------------------

    means = X_original.mean(axis=0)

    stds = X_original.std(axis=0, ddof=0)

    # Check for constant predictors

    if np.any(stds == 0):

        constant_columns = X.columns[stds == 0].tolist()

        raise ValueError(
            f"Constant predictors detected: {constant_columns}"
        )

    X_standardised = (
        X_original - means
    ) / stds

    # --------------------------------------------------------
    # Add intercept to both design matrices
    # --------------------------------------------------------

    intercept = np.ones((n_observations, 1))

    X_original = np.column_stack([
        intercept,
        X_original
    ])

    X_standardised = np.column_stack([
        intercept,
        X_standardised
    ])

    # --------------------------------------------------------
    # Analyse both representations
    # --------------------------------------------------------

    matrices = {
        "Original": X_original,
        "Standardised": X_standardised
    }

    for representation, matrix in matrices.items():

        # Matrix dimensions

        n_rows, n_columns = matrix.shape

        # Calculate matrix rank

        rank = np.linalg.matrix_rank(matrix)

        # Check whether matrix has full column rank

        full_rank = rank == n_columns

        # Singular Value Decomposition

        singular_values = np.linalg.svd(
            matrix,
            compute_uv=False
        )

        # Largest and smallest singular values

        sigma_max = singular_values.max()

        sigma_min = singular_values.min()

        # Calculate condition number

        condition_number = (
            sigma_max / sigma_min
            if sigma_min > 0
            else np.inf
        )

        # Store diagnostic results

        results.append({
            "Specification": specification,
            "Representation": representation,
            "Observations": n_rows,
            "Predictors": n_predictors,
            "Columns_with_intercept": n_columns,
            "Matrix_rank": rank,
            "Rank_deficiency": n_columns - rank,
            "Full_column_rank": full_rank,
            "Largest_singular_value": sigma_max,
            "Smallest_singular_value": sigma_min,
            "Condition_number": condition_number
        })

    return pd.DataFrame(results)


# ------------------------------------------------------------
# 2. Calculate diagnostics for both specifications
# ------------------------------------------------------------

diagnostics_A = matrix_diagnostics(
    X_A,
    specification="A"
)

diagnostics_B = matrix_diagnostics(
    X_B,
    specification="B"
)

# Combine results

matrix_results = pd.concat(
    [diagnostics_A, diagnostics_B],
    ignore_index=True
)


# ------------------------------------------------------------
# 3. Display detailed results
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("MATRIX RANK AND CONDITION NUMBER")
print("=" * 70)

print(
    matrix_results.round(4).to_string(index=False)
)


# ------------------------------------------------------------
# 4. Display matrix rank summary
# ------------------------------------------------------------

print("\nMatrix Rank Summary:")

rank_summary = matrix_results[
    [
        "Specification",
        "Representation",
        "Columns_with_intercept",
        "Matrix_rank",
        "Rank_deficiency",
        "Full_column_rank"
    ]
]

print(rank_summary.to_string(index=False))


# ------------------------------------------------------------
# 5. Display condition number summary
# ------------------------------------------------------------

print("\nCondition Number Summary:")

condition_summary = matrix_results.pivot(
    index="Specification",
    columns="Representation",
    values="Condition_number"
)

print(condition_summary.round(4))


# ------------------------------------------------------------
# 6. Check for rank deficiency
# ------------------------------------------------------------

print("\nRank Deficiency Check:")

if matrix_results["Full_column_rank"].all():

    print(
        "All design matrices have full column rank."
    )

else:

    print("WARNING: Numerical rank deficiency detected.")

    print(
        matrix_results[
            ~matrix_results["Full_column_rank"]
        ].to_string(index=False)
    )


# ------------------------------------------------------------
# 7. Save numerical results
# ------------------------------------------------------------

matrix_results.to_csv(
    "results/matrix_diagnostics.csv",
    index=False
)

rank_summary.to_csv(
    "results/matrix_rank_summary.csv",
    index=False
)

condition_summary.to_csv(
    "results/condition_number_summary.csv"
)

print("\nMatrix diagnostics completed.")


