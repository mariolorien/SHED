import pandas as pd
import numpy as np
import statsmodels.api as sm

from scipy.stats import norm
from pathlib import Path

# ============================================================
# LOAD DATA AND PARTITIONS
# ============================================================

df = pd.read_csv("data/SHED_2025_encoded.csv")

partitions = pd.read_csv(
    "data/SHED_2025_partitions.csv"
)

# Select training respondents

train_ids = partitions.loc[
    partitions["partition"] == "train",
    "shedid"
]

df_train = df[
    df["shedid"].isin(train_ids)
].copy()

assert len(df_train) == 10347
assert df_train["shedid"].is_unique

print("Training dataset dimensions:", df_train.shape)

Path("results").mkdir(exist_ok=True)
Path("figures").mkdir(exist_ok=True)

# ============================================================
# DEFINE MODEL SPECIFICATIONS
# ============================================================

features_A = [

    # Quantitative variables
    "ppage",
    "pphhsize",
    "ppkid017",

    # Binary variables
    "ppgender",
    "D1I",

    # Educational attainment
    "ppeduc5_1",
    "ppeduc5_3",
    "ppeduc5_4",
    "ppeduc5_5",

    # Household income
    "ppinc7_1",
    "ppinc7_2",
    "ppinc7_3",
    "ppinc7_5",
    "ppinc7_6",
    "ppinc7_7",

    # Employment status
    "ppemploy_2",
    "ppemploy_3",

    # Marital status
    "ppmarit5_2",
    "ppmarit5_3",
    "ppmarit5_4",
    "ppmarit5_5",

    # Housing tenure
    "pprent_2",
    "pprent_3",

    # Income variability
    "I9_2",
    "I9_3",

    # Income change
    "I21_a_1",
    "I21_a_3",

    # Race and ethnicity
    "ppethm_2",
    "ppethm_3",
    "ppethm_4",
    "ppethm_5"
]

features_B = features_A + ["FL0"]

assert len(features_A) == 31
assert len(features_B) == 32

print("\nSpecification A:", len(features_A), "features")
print("Specification B:", len(features_B), "features")


# ============================================================
# M1 - EMERGENCY SAVINGS
# SPECIFICATION A
# ============================================================

X = df_train[features_A].astype(float)

# Add the intercept

X = sm.add_constant(X, has_constant="add")

# Dependent variable

y = df_train["EF1"].astype(float)

# Survey weights

w = df_train["weight"].astype(float)

# ------------------------------------------------------------
# Validation
# ------------------------------------------------------------

assert X.shape == (10347, 32)

assert np.isfinite(X.to_numpy()).all()

assert y.isin([0, 1]).all()

assert np.isfinite(w).all()

assert (w > 0).all()

assert np.linalg.matrix_rank(X.to_numpy()) == 32

print("\nDesign matrix:", X.shape)
print("Dependent variable:", y.shape)
print("Survey weights:", w.shape)

print("\nOutcome distribution:")
print(y.value_counts().sort_index())

print("\nWeighted probability of emergency savings:")
print(np.average(y, weights=w))


# ============================================================
# WEIGHTED PARAMETER ESTIMATION
# ============================================================

model_A = sm.GLM(
    endog=y,
    exog=X,
    family=sm.families.Binomial(),
    freq_weights=w
)

fit_A = model_A.fit(
    maxiter=200,
    tol=1e-10
)

assert fit_A.converged, "Model failed to converge."

beta_A = fit_A.params

p_A = fit_A.predict(X)

print("\nModel convergence:", fit_A.converged)

print("Number of iterations:",
      fit_A.fit_history["iteration"])

print("\nEstimated coefficients:")
print(beta_A.round(6))

print("\nPredicted probability range:")
print("Minimum:", p_A.min())
print("Maximum:", p_A.max())


# ============================================================
# ROBUST SANDWICH VARIANCE ESTIMATION
# ============================================================

X_np = X.to_numpy(dtype=float)

y_np = y.to_numpy(dtype=float)

w_np = w.to_numpy(dtype=float)

p_np = np.asarray(p_A, dtype=float)

# ------------------------------------------------------------
# 1. Bread: negative weighted Hessian
# ------------------------------------------------------------

curvature = w_np * p_np * (1 - p_np)

bread = X_np.T @ (
    curvature[:, None] * X_np
)

# ------------------------------------------------------------
# 2. Individual weighted score contributions
# ------------------------------------------------------------

weighted_residuals = w_np * (y_np - p_np)

scores = X_np * weighted_residuals[:, None]

# ------------------------------------------------------------
# 3. Meat: outer products of weighted scores
# ------------------------------------------------------------

meat = scores.T @ scores

# ------------------------------------------------------------
# 4. Sandwich variance-covariance matrix
# ------------------------------------------------------------

bread_inverse = np.linalg.solve(
    bread,
    np.eye(bread.shape[0])
)

robust_cov = (
    bread_inverse
    @ meat
    @ bread_inverse.T
)

# Ensure numerical symmetry

robust_cov = (
    robust_cov + robust_cov.T
) / 2

# ------------------------------------------------------------
# 5. Robust standard errors
# ------------------------------------------------------------

assert np.isfinite(robust_cov).all()

assert (np.diag(robust_cov) > 0).all()

robust_se = np.sqrt(
    np.diag(robust_cov)
)

print("\nBread matrix dimensions:", bread.shape)
print("Score matrix dimensions:", scores.shape)
print("Meat matrix dimensions:", meat.shape)
print("Covariance matrix dimensions:", robust_cov.shape)


# ============================================================
# STATISTICAL INFERENCE
# ============================================================

coefficients = beta_A.to_numpy()

# Wald statistics

z_statistics = coefficients / robust_se

# Two-sided p-values

p_values = 2 * norm.sf(
    np.abs(z_statistics)
)

# 95% confidence intervals

critical_value = norm.ppf(0.975)

ci_lower = coefficients - critical_value * robust_se

ci_upper = coefficients + critical_value * robust_se

# Odds ratios

odds_ratios = np.exp(coefficients)

# Construct coefficient table

results_A = pd.DataFrame({

    "Variable": X.columns,

    "Coefficient": coefficients,

    "Robust_SE": robust_se,

    "Wald_z": z_statistics,

    "P_value": p_values,

    "CI_lower": ci_lower,

    "CI_upper": ci_upper,

    "Odds_ratio": odds_ratios

})

print("\nM1 - Emergency Savings - Specification A")

print(
    results_A.round(6).to_string(index=False)
)


# ============================================================
# PRELIMINARY MODEL VALIDATION
# ============================================================

# The score function should be approximately zero

total_score = scores.sum(axis=0)

max_score = np.abs(total_score).max()

print("\nMaximum absolute score:")
print(max_score)

# Compare observed and predicted weighted proportions

observed_mean = np.average(
    y_np, weights=w_np
)

predicted_mean = np.average(
    p_np, weights=w_np
)

print("\nObserved weighted probability:")
print(observed_mean)

print("\nPredicted weighted probability:")
print(predicted_mean)

print("\nAbsolute difference:")
print(abs(observed_mean - predicted_mean))

# Validate intercept score condition

assert np.isclose(
    observed_mean,
    predicted_mean,
    atol=1e-7,
    rtol=0
)

# Check the normalised score

assert max_score / w_np.sum() < 1e-6

print("\nPreliminary validation passed.")


# ============================================================
# SAVE RESULTS
# ============================================================

results_A.to_csv(
    "results/M1_EF1_specification_A_coefficients.csv",
    index=False
)

covariance_df = pd.DataFrame(
    robust_cov,
    index=X.columns,
    columns=X.columns
)

covariance_df.to_csv(
    "results/M1_EF1_specification_A_covariance.csv"
)

print("\nM1 Specification A estimation completed.")


# ============================================================
# REUSABLE WEIGHTED BINARY LOGISTIC REGRESSION FUNCTION
# ============================================================

def estimate_weighted_logit(data, features, outcome):

    # --------------------------------------------------------
    # 1. Construct regression inputs
    # --------------------------------------------------------

    X = data[features].astype(float)

    X = sm.add_constant(
        X,
        has_constant="add"
    )

    y = data[outcome].astype(float)

    w = data["weight"].astype(float)

    # Validate inputs

    assert np.isfinite(X.to_numpy()).all()
    assert y.isin([0, 1]).all()
    assert y.nunique() == 2
    assert np.isfinite(w).all()
    assert (w > 0).all()

    assert np.linalg.matrix_rank(
        X.to_numpy()
    ) == X.shape[1]

    # --------------------------------------------------------
    # 2. Weighted pseudo-maximum likelihood estimation
    # --------------------------------------------------------

    model = sm.GLM(
        endog=y,
        exog=X,
        family=sm.families.Binomial(),
        freq_weights=w
    )

    fit = model.fit(
        maxiter=200,
        tol=1e-10
    )

    assert fit.converged

    beta = fit.params

    p = fit.predict(X)

    # --------------------------------------------------------
    # 3. Convert inputs to NumPy arrays
    # --------------------------------------------------------

    X_np = X.to_numpy(dtype=float)
    y_np = y.to_numpy(dtype=float)
    w_np = w.to_numpy(dtype=float)
    p_np = np.asarray(p, dtype=float)

    # --------------------------------------------------------
    # 4. Robust sandwich covariance matrix
    # --------------------------------------------------------

    curvature = w_np * p_np * (1 - p_np)

    bread = X_np.T @ (
        curvature[:, None] * X_np
    )

    weighted_residuals = w_np * (y_np - p_np)

    scores = X_np * weighted_residuals[:, None]

    meat = scores.T @ scores

    bread_inverse = np.linalg.solve(
        bread,
        np.eye(bread.shape[0])
    )

    robust_cov = (
        bread_inverse
        @ meat
        @ bread_inverse.T
    )

    robust_cov = (
        robust_cov + robust_cov.T
    ) / 2

    assert np.isfinite(robust_cov).all()
    assert (np.diag(robust_cov) > 0).all()

    robust_se = np.sqrt(
        np.diag(robust_cov)
    )

    # --------------------------------------------------------
    # 5. Statistical inference
    # --------------------------------------------------------

    coefficients = beta.to_numpy()

    z_statistics = coefficients / robust_se

    p_values = 2 * norm.sf(
        np.abs(z_statistics)
    )

    critical_value = norm.ppf(0.975)

    ci_lower = (
        coefficients - critical_value * robust_se
    )

    ci_upper = (
        coefficients + critical_value * robust_se
    )

    results = pd.DataFrame({

        "Variable": X.columns,

        "Coefficient": coefficients,

        "Robust_SE": robust_se,

        "Wald_z": z_statistics,

        "P_value": p_values,

        "CI_lower": ci_lower,

        "CI_upper": ci_upper,

        "Odds_ratio": np.exp(coefficients)

    })

    covariance = pd.DataFrame(
        robust_cov,
        index=X.columns,
        columns=X.columns
    )

    # --------------------------------------------------------
    # 6. Numerical validation
    # --------------------------------------------------------

    max_score = np.abs(
        scores.sum(axis=0)
    ).max()

    observed_mean = np.average(
        y_np,
        weights=w_np
    )

    predicted_mean = np.average(
        p_np,
        weights=w_np
    )

    assert np.isclose(
        observed_mean,
        predicted_mean,
        atol=1e-7,
        rtol=0
    )

    assert max_score / w_np.sum() < 1e-6

    diagnostics = {

        "Observations": len(y),

        "Parameters": X.shape[1],

        "Converged": fit.converged,

        "Iterations": fit.fit_history["iteration"],

        "Max_absolute_score": max_score,

        "Observed_weighted_probability": observed_mean,

        "Predicted_weighted_probability": predicted_mean,

        "Absolute_probability_difference":
            abs(observed_mean - predicted_mean),

        "Minimum_predicted_probability": p_np.min(),

        "Maximum_predicted_probability": p_np.max()

    }

    return fit, results, covariance, diagnostics

# ============================================================
# M1 - EMERGENCY SAVINGS
# SPECIFICATION B
# ============================================================

fit_B, results_B, covariance_B, diagnostics_B = (
    estimate_weighted_logit(
        data=df_train,
        features=features_B,
        outcome="EF1"
    )
)

assert diagnostics_B["Observations"] == 10347

assert diagnostics_B["Parameters"] == 33

print("\n" + "=" * 60)

print("M1 - EMERGENCY SAVINGS - SPECIFICATION B")

print("=" * 60)

print("\nEstimated coefficients:")

print(
    results_B.round(6).to_string(index=False)
)

print("\nModel diagnostics:")

for key, value in diagnostics_B.items():

    print(f"{key}: {value}")

# ============================================================
# EXTRACT FINANCIAL RISK TOLERANCE COEFFICIENT
# ============================================================

risk_result = results_B.loc[
    results_B["Variable"] == "FL0"
].copy()

risk_result["Odds_change_percent"] = (
    risk_result["Odds_ratio"] - 1
) * 100

risk_result["OR_CI_lower"] = np.exp(
    risk_result["CI_lower"]
)

risk_result["OR_CI_upper"] = np.exp(
    risk_result["CI_upper"]
)

print("\n" + "=" * 60)

print("FINANCIAL RISK TOLERANCE - PRINCIPAL RESULT")

print("=" * 60)

for column in risk_result.columns:

    print(
        f"{column}: "
        f"{risk_result[column].iloc[0]}"
    )

    # ============================================================
# SAVE SPECIFICATION B RESULTS
# ============================================================

results_B.to_csv(
    "results/M1_EF1_specification_B_coefficients.csv",
    index=False
)

covariance_B.to_csv(
    "results/M1_EF1_specification_B_covariance.csv"
)

pd.DataFrame([diagnostics_B]).to_csv(
    "results/M1_EF1_specification_B_diagnostics.csv",
    index=False
)

risk_result.to_csv(
    "results/M1_EF1_specification_B_risk_tolerance.csv",
    index=False
)

print("\nSpecification B results saved successfully.")


# ============================================================
# M1 - COMPARISON OF SPECIFICATIONS A AND B
# ============================================================

comparison_AB = results_A.merge(
    results_B,
    on="Variable",
    suffixes=("_A", "_B"),
    how="outer",
    validate="one_to_one"
)

comparison_AB["Coefficient_change"] = (
    comparison_AB["Coefficient_B"]
    - comparison_AB["Coefficient_A"]
)

comparison_AB["Absolute_coefficient_change"] = (
    comparison_AB["Coefficient_change"].abs()
)

comparison_AB["Significant_A"] = (
    comparison_AB["P_value_A"] < 0.05
).where(comparison_AB["P_value_A"].notna())

comparison_AB["Significant_B"] = (
    comparison_AB["P_value_B"] < 0.05
)

comparison_AB.to_csv(
    "results/M1_EF1_specification_comparison.csv",
    index=False
)

# Examine the largest socioeconomic coefficient changes

common_features = comparison_AB[
    comparison_AB["Variable"].isin(features_A)
].copy()

largest_changes = common_features.sort_values(
    "Absolute_coefficient_change",
    ascending=False
)

print("\nLargest socioeconomic coefficient changes:")

print(
    largest_changes[[
        "Variable",
        "Coefficient_A",
        "Coefficient_B",
        "Coefficient_change",
        "P_value_A",
        "P_value_B"
    ]].head(10).round(6).to_string(index=False)
)


# ============================================================
# COEFFICIENT VISUALISATION
# ============================================================

import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(
    style="whitegrid",
    context="paper",
    font_scale=1.15
)

variable_labels = {

    "ppage": "Age",
    "pphhsize": "Household size",
    "ppkid017": "Number of children",
    "ppgender": "Female",
    "D1I": "Retired",

    "ppeduc5_1": "Less than high school",
    "ppeduc5_3": "Some college / associate",
    "ppeduc5_4": "Bachelor's degree",
    "ppeduc5_5": "Master's degree or higher",

    "ppinc7_1": "Income below $10,000",
    "ppinc7_2": "Income $10,000–24,999",
    "ppinc7_3": "Income $25,000–49,999",
    "ppinc7_5": "Income $75,000–99,999",
    "ppinc7_6": "Income $100,000–149,999",
    "ppinc7_7": "Income $150,000 or more",

    "ppemploy_2": "Part-time employment",
    "ppemploy_3": "Not working",

    "ppmarit5_2": "Widowed",
    "ppmarit5_3": "Divorced",
    "ppmarit5_4": "Separated",
    "ppmarit5_5": "Never married",

    "pprent_2": "Renting",
    "pprent_3": "Living rent-free",

    "I9_2": "Income occasionally varies",
    "I9_3": "Income often varies",

    "I21_a_1": "Income decreased",
    "I21_a_3": "Income increased",

    "ppethm_2": "Black non-Hispanic",
    "ppethm_3": "Other non-Hispanic",
    "ppethm_4": "Hispanic",
    "ppethm_5": "Multiracial non-Hispanic",

    "FL0": "Financial risk tolerance"
}

plot_data = (
    comparison_AB
    .set_index("Variable")
    .loc[features_B]
    .reset_index()
)

plot_data["Label"] = (
    plot_data["Variable"].map(variable_labels)
)

positions = np.arange(len(plot_data))

fig, ax = plt.subplots(
    figsize=(10, 14)
)

# ------------------------------------------------------------
# Plot both specifications
# ------------------------------------------------------------

for specification, offset, colour, marker in [

    ("A", -0.15, "#999999", "o"),
    ("B",  0.15, "#4477AA", "s")

]:

    coef = plot_data[
        f"Coefficient_{specification}"
    ].to_numpy()

    lower = plot_data[
        f"CI_lower_{specification}"
    ].to_numpy()

    upper = plot_data[
        f"CI_upper_{specification}"
    ].to_numpy()

    valid = np.isfinite(coef)

    ax.errorbar(
        coef[valid],
        positions[valid] + offset,
        xerr=[
            coef[valid] - lower[valid],
            upper[valid] - coef[valid]
        ],
        fmt=marker,
        color=colour,
        markersize=5,
        elinewidth=1.4,
        capsize=2,
        label=f"Specification {specification}"
    )

# Null coefficient

ax.axvline(
    0,
    color="black",
    linestyle="--",
    linewidth=1
)

ax.set_yticks(positions)

ax.set_yticklabels(plot_data["Label"])

ax.invert_yaxis()

# Highlight our principal research variable

ax.get_yticklabels()[-1].set_fontweight("bold")

ax.get_yticklabels()[-1].set_color("#4477AA")

ax.set_xlabel(
    "Estimated coefficient (log-odds)"
)

ax.set_ylabel("")

ax.set_title(
    "Emergency Savings: Comparison of Model Specifications",
    fontweight="bold",
    pad=18
)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.035),
    ncol=2,
    frameon=False
)

ax.grid(axis="y", visible=False)

sns.despine(ax=ax)

fig.tight_layout()

# ------------------------------------------------------------
# Save publication-quality figures
# ------------------------------------------------------------

fig.savefig(
    "figures/M1_EF1_coefficient_comparison.pdf",
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    "figures/M1_EF1_coefficient_comparison.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()

# ============================================================
# AVERAGE PROBABILITY CONTRASTS
# ============================================================

from scipy.special import expit

def probability_contrast(
    data, fit, covariance, variable,
    mode="binary", group=None, maximum=None
):

    data = data.copy()

    # Avoid increments beyond the observed range
    if maximum is not None:
        data = data[data[variable] < maximum].copy()

    features = [
        col for col in fit.params.index
        if col != "const"
    ]

    X0 = data[features].astype(float).copy()
    X1 = X0.copy()

    # Define the two prediction scenarios
    if mode == "increment":

        X1[variable] = X0[variable] + 1

    elif mode == "categorical":

        # Set all indicators to zero (reference category)
        X0[group] = 0
        X1[group] = 0

        # Activate the selected category
        X1[variable] = 1

    else:

        X0[variable] = 0
        X1[variable] = 1

    # Add intercept and preserve coefficient order
    X0 = sm.add_constant(
        X0, has_constant="add"
    )[fit.params.index].to_numpy()

    X1 = sm.add_constant(
        X1, has_constant="add"
    )[fit.params.index].to_numpy()

    beta = fit.params.to_numpy()

    V = covariance.loc[
        fit.params.index,
        fit.params.index
    ].to_numpy()

    weights = data["weight"].to_numpy()
    weights = weights / weights.sum()

    # Individual predicted probabilities
    p0 = expit(X0 @ beta)
    p1 = expit(X1 @ beta)

    # Weighted average predicted probabilities
    probability_0 = np.sum(weights * p0)
    probability_1 = np.sum(weights * p1)

    # Average discrete probability contrast
    ame = probability_1 - probability_0

    # Delta-method gradient
    gradient = (
        X1.T @ (weights * p1 * (1 - p1))
        -
        X0.T @ (weights * p0 * (1 - p0))
    )

    variance = gradient @ V @ gradient
    se = np.sqrt(max(variance, 0))

    critical_value = norm.ppf(0.975)

    return {

        "Observations": len(data),

        "Probability_0_percent": probability_0 * 100,

        "Probability_1_percent": probability_1 * 100,

        "AME_pp": ame * 100,

        "Robust_SE_pp": se * 100,

        "CI_lower_pp": (
            ame - critical_value * se
        ) * 100,

        "CI_upper_pp": (
            ame + critical_value * se
        ) * 100
    }

# ============================================================
# SELECT ECONOMIC CONTRASTS
# ============================================================

education_group = [
    col for col in features_A
    if col.startswith("ppeduc5_")
]

income_group = [
    col for col in features_A
    if col.startswith("ppinc7_")
]

tenure_group = [
    col for col in features_A
    if col.startswith("pprent_")
]

variability_group = [
    col for col in features_A
    if col.startswith("I9_")
]

contrasts = [

    ("FL0", "Financial risk tolerance (+1 point)",
     "increment", None, 10),

    ("ppage", "Age (+1 year)",
     "increment", None, 98),

    ("pphhsize", "Household size (+1 member)",
     "increment", None, 12),

    ("ppgender", "Female vs male",
     "binary", None, None),

    ("D1I", "Retired vs non-retired",
     "binary", None, None),

    ("ppeduc5_4", "Bachelor's degree",
     "categorical", education_group, None),

    ("ppeduc5_5", "Master's degree or higher",
     "categorical", education_group, None),

    ("ppinc7_7", "Income $150,000 or more",
     "categorical", income_group, None),

    ("pprent_2", "Renting",
     "categorical", tenure_group, None),

    ("I9_3", "Frequently varying income",
     "categorical", variability_group, None)
]

# ============================================================
# COMPUTE CONTRASTS FOR BOTH SPECIFICATIONS
# ============================================================

ame_results = []

models = {

    "A": (fit_A, covariance_df),

    "B": (fit_B, covariance_B)
}

for specification, (fit, covariance) in models.items():

    for variable, label, mode, group, maximum in contrasts:

        if variable not in fit.params.index:
            continue

        result = probability_contrast(
            data=df_train,
            fit=fit,
            covariance=covariance,
            variable=variable,
            mode=mode,
            group=group,
            maximum=maximum
        )

        result["Variable"] = variable
        result["Label"] = label
        result["Specification"] = specification

        ame_results.append(result)

ame_results = pd.DataFrame(ame_results)

print("\nAVERAGE PROBABILITY CONTRASTS")

print(
    ame_results[[
        "Specification",
        "Label",
        "Probability_0_percent",
        "Probability_1_percent",
        "AME_pp",
        "CI_lower_pp",
        "CI_upper_pp"
    ]].round(4).to_string(index=False)
)

ame_results.to_csv(
    "results/M1_EF1_average_marginal_effects.csv",
    index=False
)