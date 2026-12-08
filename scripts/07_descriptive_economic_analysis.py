# ============================================================
# WEIGHTED DESCRIPTIVE ECONOMIC ANALYSIS
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

Path("results").mkdir(exist_ok=True)
Path("figures").mkdir(exist_ok=True)

# ------------------------------------------------------------
# 1. Load data and partitions
# ------------------------------------------------------------

df = pd.read_csv("data/SHED_2025_numeric.csv")

partitions = pd.read_csv(
    "data/SHED_2025_partitions.csv"
)

train_ids = partitions.loc[
    partitions["partition"] == "train",
    "shedid"
]

df_train = df[
    df["shedid"].isin(train_ids)
].copy()

assert len(df_train) == 10347

# ------------------------------------------------------------
# 2. Define survey weights
# ------------------------------------------------------------

weights = df_train["weight"]

assert np.isfinite(weights).all()
assert (weights > 0).all()

# ------------------------------------------------------------
# 3. Define quantitative variables
# ------------------------------------------------------------

quantitative_variables = {
    "ppage": "Age",
    "pphhsize": "Household size",
    "ppkid017": "Number of children"
}

# ------------------------------------------------------------
# 4. Calculate weighted descriptive statistics
# ------------------------------------------------------------

descriptive_results = []

for variable, label in quantitative_variables.items():

    x = df_train[variable]

    assert np.isfinite(x).all()

    # Weighted mean

    weighted_mean = np.average(
        x,
        weights=weights
    )

    # Weighted variance

    weighted_variance = np.average(
        (x - weighted_mean) ** 2,
        weights=weights
    )

    # Weighted standard deviation

    weighted_std = np.sqrt(weighted_variance)

    descriptive_results.append({
        "Variable": variable,
        "Description": label,
        "Observations": len(x),
        "Weighted_mean": weighted_mean,
        "Weighted_std": weighted_std,
        "Minimum": x.min(),
        "Maximum": x.max()
    })

# ------------------------------------------------------------
# 5. Construct and display results
# ------------------------------------------------------------

weighted_descriptive = pd.DataFrame(
    descriptive_results
)

print("\nWeighted Descriptive Statistics:")

print(
    weighted_descriptive.round(4).to_string(index=False)
)

# ------------------------------------------------------------
# 6. Save results
# ------------------------------------------------------------

weighted_descriptive.to_csv(
    "results/weighted_descriptive_quantitative.csv",
    index=False
)

print("\nWeighted descriptive analysis completed.")

# ============================================================
# WEIGHTED DESCRIPTIVE STATISTICS — CATEGORICAL VARIABLES
# ============================================================

# ------------------------------------------------------------
# 1. Define categorical variables
# ------------------------------------------------------------

categorical_variables = {
    "ppgender": "Gender",
    "D1I": "Retirement status",
    "ppemploy": "Employment status",
    "ppmarit5": "Marital status",
    "pprent": "Housing tenure",
    "ppethm": "Race and ethnicity",
    "ppeduc5": "Educational attainment",
    "ppinc7": "Household income",
    "I9": "Income variability",
    "I21_a": "Income change",
    "FL0": "Risk tolerance"
}

# ------------------------------------------------------------
# 2. Calculate weighted and unweighted distributions
# ------------------------------------------------------------

categorical_results = []

total_weight = weights.sum()

n = len(df_train)

for variable, label in categorical_variables.items():

    for category in sorted(df_train[variable].unique()):

        # Identify observations belonging to category

        mask = df_train[variable] == category

        # Unweighted frequency and percentage

        count = mask.sum()

        unweighted_pct = (count / n) * 100

        # Weighted frequency and percentage

        weighted_frequency = weights[mask].sum()

        weighted_pct = (
            weighted_frequency / total_weight
        ) * 100

        # Difference in percentage points

        difference = weighted_pct - unweighted_pct

        categorical_results.append({
            "Variable": variable,
            "Description": label,
            "Category": category,
            "Unweighted_count": count,
            "Unweighted_pct": unweighted_pct,
            "Weighted_frequency": weighted_frequency,
            "Weighted_pct": weighted_pct,
            "Difference_pp": difference
        })

# ------------------------------------------------------------
# 3. Construct results DataFrame
# ------------------------------------------------------------

weighted_categorical = pd.DataFrame(
    categorical_results
)

# ------------------------------------------------------------
# 4. Display results by variable
# ------------------------------------------------------------

for variable, label in categorical_variables.items():

    print(f"\n{label} ({variable}):")

    subset = weighted_categorical[
        weighted_categorical["Variable"] == variable
    ]

    print(
        subset[
            [
                "Category",
                "Unweighted_count",
                "Unweighted_pct",
                "Weighted_pct",
                "Difference_pp"
            ]
        ].round(4).to_string(index=False)
    )

# ------------------------------------------------------------
# 5. Verify percentage totals
# ------------------------------------------------------------

percentage_check = weighted_categorical.groupby(
    "Variable"
)[
    ["Unweighted_pct", "Weighted_pct"]
].sum()

print("\nPercentage validation:")
print(percentage_check.round(4))

assert np.allclose(
    percentage_check.to_numpy(), 100
)

# ------------------------------------------------------------
# 6. Save results
# ------------------------------------------------------------

weighted_categorical.to_csv(
    "results/weighted_descriptive_categorical.csv",
    index=False
)

print("\nWeighted categorical analysis completed.")


# ============================================================
# WEIGHTED OUTCOME DISTRIBUTIONS
# ============================================================

outcome_variables = {
    "EF1": "Emergency savings",
    "I20": "Spending relative to income",
    "K21_c": "Non-retirement investments",
    "BNPL1": "Buy now, pay later"
}

outcome_results = []

for variable, label in outcome_variables.items():

    for category in sorted(df_train[variable].unique()):

        mask = df_train[variable] == category

        count = mask.sum()

        unweighted_pct = count / len(df_train) * 100

        weighted_pct = (
            weights[mask].sum() / weights.sum()
        ) * 100

        outcome_results.append({
            "Variable": variable,
            "Description": label,
            "Category": category,
            "Unweighted_count": count,
            "Unweighted_pct": unweighted_pct,
            "Weighted_pct": weighted_pct,
            "Difference_pp": weighted_pct - unweighted_pct
        })

# Construct results DataFrame

weighted_outcomes = pd.DataFrame(outcome_results)

# Display results

print("\nWeighted Economic Outcome Distributions:")

print(
    weighted_outcomes.round(4).to_string(index=False)
)

# Validate percentages

percentage_check = weighted_outcomes.groupby(
    "Variable"
)[["Unweighted_pct", "Weighted_pct"]].sum()

assert np.allclose(
    percentage_check.to_numpy(), 100
)

# Save numerical results

weighted_outcomes.to_csv(
    "results/weighted_outcome_distributions.csv",
    index=False
)

print("\nWeighted outcome analysis completed.")


# ============================================================
# RISK TOLERANCE ACROSS SOCIOECONOMIC GROUPS
# ============================================================

# ------------------------------------------------------------
# 1. Prepare socioeconomic groups
# ------------------------------------------------------------

group_data = df_train.copy()

# Age groups

group_data["age_group"] = pd.cut(
    group_data["ppage"],
    bins=[18, 30, 45, 60, 75, np.inf],
    labels=["18–29", "30–44", "45–59", "60–74", "75+"],
    right=False
)

# Household size groups

group_data["household_group"] = pd.cut(
    group_data["pphhsize"],
    bins=[1, 2, 3, 4, 5, np.inf],
    labels=["1", "2", "3", "4", "5+"],
    right=False
)

# Number of children groups

group_data["children_group"] = pd.cut(
    group_data["ppkid017"],
    bins=[0, 1, 2, 3, np.inf],
    labels=["0", "1", "2", "3+"],
    right=False
)

socioeconomic_groups = {
    "age_group": "Age group",
    "household_group": "Household size",
    "children_group": "Number of children",
    "ppgender": "Gender",
    "D1I": "Retirement status",
    "ppemploy": "Employment status",
    "ppmarit5": "Marital status",
    "pprent": "Housing tenure",
    "ppethm": "Race and ethnicity",
    "ppeduc5": "Educational attainment",
    "ppinc7": "Household income",
    "I9": "Income variability",
    "I21_a": "Income change"
}

assert group_data[list(socioeconomic_groups)].notna().all().all()

# ------------------------------------------------------------
# 2. Calculate weighted risk tolerance by group
# ------------------------------------------------------------

risk_results = []
risk_distributions = []

for variable, description in socioeconomic_groups.items():

    for category, group in group_data.groupby(
        variable,
        observed=True,
        sort=True
    ):

        x = group["FL0"].to_numpy(dtype=int)
        w = group["weight"].to_numpy()

        # Weighted mean

        weighted_mean = np.average(x, weights=w)

        # Weighted standard deviation

        weighted_std = np.sqrt(
            np.average(
                (x - weighted_mean) ** 2,
                weights=w
            )
        )

        # Weighted distribution across scores 0–10

        weighted_counts = np.bincount(
            x,
            weights=w,
            minlength=11
        )

        proportions = weighted_counts / w.sum()

        # Weighted median

        weighted_median = np.searchsorted(
            np.cumsum(proportions),
            0.5
        )

        # Kish effective sample size within each group

        effective_n = w.sum() ** 2 / (w ** 2).sum()

        risk_results.append({
            "Variable": variable,
            "Description": description,
            "Category": category,
            "Observations": len(group),
            "Effective_sample_size": effective_n,
            "Weighted_mean": weighted_mean,
            "Weighted_std": weighted_std,
            "Weighted_median": weighted_median,
            "Below_midpoint_pct": proportions[:5].sum() * 100,
            "Midpoint_pct": proportions[5] * 100,
            "Above_midpoint_pct": proportions[6:].sum() * 100
        })

        # Store complete conditional distribution

        for score, proportion in enumerate(proportions):

            risk_distributions.append({
                "Variable": variable,
                "Category": category,
                "Risk_score": score,
                "Weighted_pct": proportion * 100
            })

# ------------------------------------------------------------
# 3. Construct results DataFrames
# ------------------------------------------------------------

risk_results = pd.DataFrame(risk_results)

risk_distributions = pd.DataFrame(risk_distributions)

# Validate conditional percentages

assert np.allclose(
    risk_distributions.groupby(
        ["Variable", "Category"]
    )["Weighted_pct"].sum(),
    100
)

# ------------------------------------------------------------
# 4. Display results
# ------------------------------------------------------------

for variable, description in socioeconomic_groups.items():

    print(f"\nRisk tolerance by {description}:")

    subset = risk_results[
        risk_results["Variable"] == variable
    ]

    print(
        subset[
            [
                "Category",
                "Observations",
                "Effective_sample_size",
                "Weighted_mean",
                "Weighted_std",
                "Weighted_median",
                "Above_midpoint_pct"
            ]
        ].round(4).to_string(index=False)
    )

# ------------------------------------------------------------
# 5. Save numerical results
# ------------------------------------------------------------

risk_results.to_csv(
    "results/risk_tolerance_socioeconomic_groups.csv",
    index=False
)

risk_distributions.to_csv(
    "results/risk_tolerance_conditional_distributions.csv",
    index=False
)

# ------------------------------------------------------------
# 6. Prepare selected variables for visualisation
# ------------------------------------------------------------

selected_variables = [
    "ppgender",
    "age_group",
    "ppeduc5",
    "ppinc7"
]

overall_mean = np.average(
    df_train["FL0"],
    weights=weights
)

# Retrieve original category descriptions

encoding_dictionary = pd.read_csv(
    "data/SHED_2025_encoding_dictionary.csv"
)

encoding_dictionary["numeric_code"] = pd.to_numeric(
    encoding_dictionary["numeric_code"],
    errors="coerce"
)

category_labels = {
    (row["source_variable"], row["numeric_code"]):
        str(row["original_label"])
    for _, row in encoding_dictionary.iterrows()
}

# ------------------------------------------------------------
# 7. Generate publication-quality figure
# ------------------------------------------------------------

import textwrap

sns.set_theme(
    style="whitegrid",
    context="paper",
    font_scale=1.2
)

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

for ax, variable in zip(axes.flat, selected_variables):

    subset = risk_results[
        risk_results["Variable"] == variable
    ].copy()

    subset["Category_label"] = [
        textwrap.fill(
            category_labels.get(
                (variable, category),
                str(category)
            ),
            width=26
        )
        for category in subset["Category"]
    ]

    sns.barplot(
        data=subset,
        x="Weighted_mean",
        y="Category_label",
        color="#4477AA",
        errorbar=None,
        ax=ax
    )

    ax.bar_label(
        ax.containers[0],
        fmt="%.2f",
        padding=4,
        fontsize=11
    )

    # Overall weighted mean as reference

    ax.axvline(
        overall_mean,
        color="#CC6677",
        linestyle="--",
        linewidth=1.5,
        label="Overall weighted mean"
    )

    ax.set_title(
        socioeconomic_groups[variable],
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlim(0, 10)
    ax.set_xlabel("Weighted mean risk tolerance")
    ax.set_ylabel("")
    ax.legend(loc="lower right")

    sns.despine(ax=ax)

fig.suptitle(
    "Risk Tolerance Across Socioeconomic Groups",
    fontsize=19,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.95])

# ------------------------------------------------------------
# 8. Save figures
# ------------------------------------------------------------

fig.savefig(
    "figures/risk_tolerance_socioeconomic_groups.pdf",
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    "figures/risk_tolerance_socioeconomic_groups.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()
plt.close(fig)

print("\nOverall weighted mean risk tolerance:", overall_mean)

print("\nRisk tolerance subgroup analysis completed.")


# ============================================================
# RISK TOLERANCE AND EMERGENCY SAVINGS (EF1)
# ============================================================

# ------------------------------------------------------------
# 1. Overall weighted probability
# ------------------------------------------------------------

overall_ef1 = np.average(
    df_train["EF1"],
    weights=df_train["weight"]
)

print("\nOverall weighted probability of emergency savings:")
print(round(overall_ef1, 4))


# ------------------------------------------------------------
# 2. Conditional probabilities by risk tolerance
# ------------------------------------------------------------

ef1_results = []

for score in range(11):

    group = df_train[
        df_train["FL0"] == score
    ]

    # Dependent variable

    y = group["EF1"].to_numpy()

    # Survey weights

    w = group["weight"].to_numpy()

    # Validate observations

    assert len(group) > 0
    assert np.isin(y, [0, 1]).all()

    # Unweighted probability

    unweighted_probability = y.mean()

    # Weighted probability

    weighted_probability = np.average(
        y,
        weights=w
    )

    # Kish effective sample size

    effective_n = (
        w.sum() ** 2 / (w ** 2).sum()
    )

    # Difference from overall weighted probability

    difference_pp = (
        weighted_probability - overall_ef1
    ) * 100

    # Store results

    ef1_results.append({
        "Risk_score": score,
        "Observations": len(group),
        "Emergency_savings_count": y.sum(),
        "Effective_sample_size": effective_n,
        "Total_weight": w.sum(),
        "Unweighted_probability": unweighted_probability,
        "Weighted_probability": weighted_probability,
        "Weighted_percentage": weighted_probability * 100,
        "Difference_from_overall_pp": difference_pp
    })


# ------------------------------------------------------------
# 3. Construct results DataFrame
# ------------------------------------------------------------

ef1_results = pd.DataFrame(ef1_results)

print("\nEmergency savings by risk tolerance score:")

print(
    ef1_results.round(4).to_string(index=False)
)


# ------------------------------------------------------------
# 4. Validate results
# ------------------------------------------------------------

# All training respondents must be represented

assert ef1_results["Observations"].sum() == len(df_train)

# All probabilities must be between zero and one

assert ef1_results["Weighted_probability"].between(
    0, 1
).all()

# Reconstruct the overall weighted probability

reconstructed_probability = np.average(
    ef1_results["Weighted_probability"],
    weights=ef1_results["Total_weight"]
)

assert np.isclose(
    reconstructed_probability,
    overall_ef1
)

print("\nProbability validation passed.")


# ------------------------------------------------------------
# 5. Save numerical results
# ------------------------------------------------------------

ef1_results.to_csv(
    "results/risk_tolerance_emergency_savings.csv",
    index=False
)


# ------------------------------------------------------------
# 6. Generate publication-quality figure
# ------------------------------------------------------------

sns.set_theme(
    style="whitegrid",
    context="paper",
    font_scale=1.3
)

fig, ax = plt.subplots(figsize=(11, 6.5))

# Weighted conditional probability

ax.plot(
    ef1_results["Risk_score"],
    ef1_results["Weighted_percentage"],
    color="#4477AA",
    marker="o",
    markersize=8,
    linewidth=2.5,
    label="Weighted proportion"
)

# Unweighted conditional probability

ax.plot(
    ef1_results["Risk_score"],
    ef1_results["Unweighted_probability"] * 100,
    color="#999999",
    marker="s",
    markersize=5,
    linewidth=1.5,
    linestyle="--",
    label="Unweighted proportion"
)

# Overall weighted probability

ax.axhline(
    overall_ef1 * 100,
    color="#CC6677",
    linestyle=":",
    linewidth=2,
    label="Overall weighted proportion"
)

# Annotate weighted percentages

for _, row in ef1_results.iterrows():

    ax.annotate(
        f'{row["Weighted_percentage"]:.1f}%',
        (
            row["Risk_score"],
            row["Weighted_percentage"]
        ),
        textcoords="offset points",
        xytext=(0, 12),
        ha="center",
        fontsize=10,
        fontweight="bold",
        color="#4477AA"
    )

# Formatting

ax.set_title(
    "Risk Tolerance and Emergency Savings",
    fontsize=17,
    fontweight="bold",
    pad=20
)

ax.set_xlabel(
    "General risk tolerance score (FL0)"
)

ax.set_ylabel(
    "Respondents with sufficient emergency savings (%)"
)

ax.set_xticks(range(11))

ax.set_ylim(0, 105)

ax.legend(loc="best")

sns.despine()

plt.tight_layout()


# ------------------------------------------------------------
# 7. Save publication-quality figures
# ------------------------------------------------------------

fig.savefig(
    "figures/risk_tolerance_emergency_savings.pdf",
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    "figures/risk_tolerance_emergency_savings.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()
plt.close(fig)

print("\nRisk tolerance and emergency savings analysis completed.")


# ============================================================
# RISK TOLERANCE AND SPENDING BEHAVIOUR (I20)
# ============================================================

# ------------------------------------------------------------
# 1. Define outcome categories
# ------------------------------------------------------------

i20_categories = {
    1: "Spending below income",
    2: "Spending equal to income",
    3: "Spending above income"
}

# Validate outcome coding

assert df_train["I20"].isin([1, 2, 3]).all()

# ------------------------------------------------------------
# 2. Calculate overall weighted probabilities
# ------------------------------------------------------------

overall_i20 = {}

for category in i20_categories:

    overall_i20[category] = np.average(
        (df_train["I20"] == category).astype(int),
        weights=df_train["weight"]
    )

print("\nOverall weighted spending probabilities:")

for category, probability in overall_i20.items():

    print(
        f"{i20_categories[category]}: "
        f"{probability * 100:.4f}%"
    )


# ------------------------------------------------------------
# 3. Conditional probabilities by risk tolerance
# ------------------------------------------------------------

i20_results = []

for score in range(11):

    group = df_train[
        df_train["FL0"] == score
    ]

    y = group["I20"].to_numpy()

    w = group["weight"].to_numpy()

    assert len(group) > 0

    # Kish effective sample size

    effective_n = (
        w.sum() ** 2 / (w ** 2).sum()
    )

    # Calculate probabilities for each outcome category

    for category, description in i20_categories.items():

        indicator = (y == category).astype(int)

        # Unweighted probability

        unweighted_probability = indicator.mean()

        # Weighted probability

        weighted_probability = np.average(
            indicator,
            weights=w
        )

        # Difference from overall weighted probability

        difference_pp = (
            weighted_probability
            - overall_i20[category]
        ) * 100

        i20_results.append({
            "Risk_score": score,
            "Outcome_category": category,
            "Outcome_description": description,
            "Observations": len(group),
            "Outcome_count": indicator.sum(),
            "Effective_sample_size": effective_n,
            "Total_weight": w.sum(),
            "Unweighted_probability": unweighted_probability,
            "Weighted_probability": weighted_probability,
            "Weighted_percentage": weighted_probability * 100,
            "Difference_from_overall_pp": difference_pp
        })


# ------------------------------------------------------------
# 4. Construct results DataFrame
# ------------------------------------------------------------

i20_results = pd.DataFrame(i20_results)

print("\nDetailed spending behaviour results:")

print(
    i20_results.round(4).to_string(index=False)
)


# ------------------------------------------------------------
# 5. Construct conditional probability matrix
# ------------------------------------------------------------

i20_matrix = i20_results.pivot(
    index="Risk_score",
    columns="Outcome_description",
    values="Weighted_percentage"
)

# Arrange columns in economic order

i20_matrix = i20_matrix[
    list(i20_categories.values())
]

print("\nWeighted Spending Distribution by Risk Tolerance:")

print(i20_matrix.round(4))


# ------------------------------------------------------------
# 6. Validate results
# ------------------------------------------------------------

# All probabilities must be between zero and one

assert i20_results["Weighted_probability"].between(
    0, 1
).all()

# Each risk score must have three outcome categories

assert len(i20_results) == 33

# Conditional probabilities must sum to one

probability_check = i20_results.groupby(
    "Risk_score"
)["Weighted_probability"].sum()

assert np.allclose(
    probability_check.to_numpy(), 1
)

# All respondents must be represented

assert i20_results["Outcome_count"].sum() == len(df_train)

# Reconstruct the overall probabilities

for category in i20_categories:

    subset = i20_results[
        i20_results["Outcome_category"] == category
    ]

    reconstructed_probability = np.average(
        subset["Weighted_probability"],
        weights=subset["Total_weight"]
    )

    assert np.isclose(
        reconstructed_probability,
        overall_i20[category]
    )

print("\nAll probability validations passed.")


# ------------------------------------------------------------
# 7. Save numerical results
# ------------------------------------------------------------

i20_results.to_csv(
    "results/risk_tolerance_spending_behaviour.csv",
    index=False
)

i20_matrix.to_csv(
    "results/risk_tolerance_spending_matrix.csv"
)


# ------------------------------------------------------------
# 8. Generate publication-quality line graph
# ------------------------------------------------------------

sns.set_theme(
    style="whitegrid",
    context="paper",
    font_scale=1.3
)

fig, ax = plt.subplots(figsize=(11, 6.5))

category_colours = {
    1: "#4477AA",
    2: "#999999",
    3: "#CC6677"
}

category_markers = {
    1: "o",
    2: "s",
    3: "^"
}

for category, description in i20_categories.items():

    subset = i20_results[
        i20_results["Outcome_category"] == category
    ]

    ax.plot(
        subset["Risk_score"],
        subset["Weighted_percentage"],
        color=category_colours[category],
        marker=category_markers[category],
        markersize=7,
        linewidth=2.5,
        label=description
    )

ax.set_title(
    "Risk Tolerance and Spending Behaviour",
    fontsize=17,
    fontweight="bold",
    pad=20
)

ax.set_xlabel(
    "General risk tolerance score (FL0)"
)

ax.set_ylabel(
    "Weighted proportion of respondents (%)"
)

ax.set_xticks(range(11))

ax.set_ylim(0, 100)

ax.legend(
    title="Spending relative to income",
    loc="best"
)

sns.despine()

plt.tight_layout()


# ------------------------------------------------------------
# 9. Save line graph
# ------------------------------------------------------------

fig.savefig(
    "figures/risk_tolerance_spending_behaviour.pdf",
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    "figures/risk_tolerance_spending_behaviour.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()
plt.close(fig)


# ------------------------------------------------------------
# 10. Generate stacked bar chart
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(12, 6.5))

i20_matrix.plot(
    kind="bar",
    stacked=True,
    color=[
        category_colours[1],
        category_colours[2],
        category_colours[3]
    ],
    width=0.75,
    edgecolor="white",
    ax=ax
)

ax.set_title(
    "Conditional Spending Distributions by Risk Tolerance",
    fontsize=17,
    fontweight="bold",
    pad=20
)

ax.set_xlabel(
    "General risk tolerance score (FL0)"
)

ax.set_ylabel(
    "Weighted proportion of respondents (%)"
)

ax.set_ylim(0, 100)

ax.tick_params(axis="x", rotation=0)

ax.legend(
    title="Spending relative to income",
    bbox_to_anchor=(0.5, -0.15),
    loc="upper center",
    ncol=3,
    frameon=False
)

# Annotate percentages within each segment

for container in ax.containers:

    labels = [
        f"{bar.get_height():.1f}%"
        if bar.get_height() >= 5
        else ""
        for bar in container
    ]

    ax.bar_label(
        container,
        labels=labels,
        label_type="center",
        fontsize=10,
        color="white",
        fontweight="bold"
    )

sns.despine()

plt.tight_layout()


# ------------------------------------------------------------
# 11. Save stacked bar chart
# ------------------------------------------------------------

fig.savefig(
    "figures/risk_tolerance_spending_stacked.pdf",
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    "figures/risk_tolerance_spending_stacked.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()
plt.close(fig)

print("\nRisk tolerance and spending analysis completed.")

# ============================================================
# RISK TOLERANCE AND INVESTMENT DECISIONS (K21_c)
# ============================================================

# ------------------------------------------------------------
# 1. Overall weighted probability
# ------------------------------------------------------------

assert df_train["K21_c"].isin([0, 1]).all()

overall_k21 = np.average(
    df_train["K21_c"],
    weights=df_train["weight"]
)

print("\nOverall weighted probability of investment ownership:")
print(round(overall_k21, 4))


# ------------------------------------------------------------
# 2. Conditional probabilities by risk tolerance
# ------------------------------------------------------------

k21_results = []

for score in range(11):

    group = df_train[
        df_train["FL0"] == score
    ]

    y = group["K21_c"].to_numpy()

    w = group["weight"].to_numpy()

    assert len(group) > 0

    # Unweighted probability

    unweighted_probability = y.mean()

    # Weighted probability

    weighted_probability = np.average(
        y,
        weights=w
    )

    # Kish effective sample size

    effective_n = (
        w.sum() ** 2 / (w ** 2).sum()
    )

    # Difference from overall weighted probability

    difference_pp = (
        weighted_probability - overall_k21
    ) * 100

    # Store results

    k21_results.append({
        "Risk_score": score,
        "Observations": len(group),
        "Investment_count": y.sum(),
        "Effective_sample_size": effective_n,
        "Total_weight": w.sum(),
        "Unweighted_probability": unweighted_probability,
        "Weighted_probability": weighted_probability,
        "Weighted_percentage": weighted_probability * 100,
        "Difference_from_overall_pp": difference_pp
    })


# ------------------------------------------------------------
# 3. Construct results DataFrame
# ------------------------------------------------------------

k21_results = pd.DataFrame(k21_results)

print("\nInvestment ownership by risk tolerance score:")

print(
    k21_results.round(4).to_string(index=False)
)


# ------------------------------------------------------------
# 4. Validate results
# ------------------------------------------------------------

# All training respondents must be represented

assert k21_results["Observations"].sum() == len(df_train)

# All probabilities must be between zero and one

assert k21_results["Weighted_probability"].between(
    0, 1
).all()

# Reconstruct overall weighted probability

reconstructed_probability = np.average(
    k21_results["Weighted_probability"],
    weights=k21_results["Total_weight"]
)

assert np.isclose(
    reconstructed_probability,
    overall_k21
)

print("\nProbability validation passed.")


# ------------------------------------------------------------
# 5. Save numerical results
# ------------------------------------------------------------

k21_results.to_csv(
    "results/risk_tolerance_investments.csv",
    index=False
)


# ------------------------------------------------------------
# 6. Generate publication-quality figure
# ------------------------------------------------------------

sns.set_theme(
    style="whitegrid",
    context="paper",
    font_scale=1.3
)

fig, ax = plt.subplots(figsize=(11, 6.5))

# Weighted conditional probability

ax.plot(
    k21_results["Risk_score"],
    k21_results["Weighted_percentage"],
    color="#4477AA",
    marker="o",
    markersize=8,
    linewidth=2.5,
    label="Weighted proportion"
)

# Unweighted conditional probability

ax.plot(
    k21_results["Risk_score"],
    k21_results["Unweighted_probability"] * 100,
    color="#999999",
    marker="s",
    markersize=5,
    linewidth=1.5,
    linestyle="--",
    label="Unweighted proportion"
)

# Overall weighted probability

ax.axhline(
    overall_k21 * 100,
    color="#CC6677",
    linestyle=":",
    linewidth=2,
    label="Overall weighted proportion"
)

# Annotate weighted percentages

for _, row in k21_results.iterrows():

    ax.annotate(
        f'{row["Weighted_percentage"]:.1f}%',
        (
            row["Risk_score"],
            row["Weighted_percentage"]
        ),
        textcoords="offset points",
        xytext=(0, 12),
        ha="center",
        fontsize=10,
        fontweight="bold",
        color="#4477AA"
    )

# Formatting

ax.set_title(
    "Risk Tolerance and Investment Ownership",
    fontsize=17,
    fontweight="bold",
    pad=20
)

ax.set_xlabel(
    "General risk tolerance score (FL0)"
)

ax.set_ylabel(
    "Respondents with non-retirement investments (%)"
)

ax.set_xticks(range(11))

ax.set_ylim(0, 105)

ax.legend(loc="best")

sns.despine()

plt.tight_layout()


# ------------------------------------------------------------
# 7. Save publication-quality figures
# ------------------------------------------------------------

fig.savefig(
    "figures/risk_tolerance_investments.pdf",
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    "figures/risk_tolerance_investments.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()
plt.close(fig)

print("\nRisk tolerance and investment analysis completed.")



# ============================================================
# RISK TOLERANCE AND BUY NOW, PAY LATER (BNPL1)
# ============================================================

# ------------------------------------------------------------
# 1. Overall weighted probability
# ------------------------------------------------------------

assert df_train["BNPL1"].isin([0, 1]).all()

overall_bnpl = np.average(
    df_train["BNPL1"],
    weights=df_train["weight"]
)

print("\nOverall weighted probability of BNPL use:")
print(round(overall_bnpl, 4))


# ------------------------------------------------------------
# 2. Conditional probabilities by risk tolerance
# ------------------------------------------------------------

bnpl_results = []

for score in range(11):

    group = df_train[
        df_train["FL0"] == score
    ]

    y = group["BNPL1"].to_numpy()

    w = group["weight"].to_numpy()

    assert len(group) > 0

    # Unweighted probability

    unweighted_probability = y.mean()

    # Weighted probability

    weighted_probability = np.average(
        y,
        weights=w
    )

    # Kish effective sample size

    effective_n = (
        w.sum() ** 2 / (w ** 2).sum()
    )

    # Difference from overall weighted probability

    difference_pp = (
        weighted_probability - overall_bnpl
    ) * 100

    # Store results

    bnpl_results.append({
        "Risk_score": score,
        "Observations": len(group),
        "BNPL_count": y.sum(),
        "Effective_sample_size": effective_n,
        "Total_weight": w.sum(),
        "Unweighted_probability": unweighted_probability,
        "Weighted_probability": weighted_probability,
        "Weighted_percentage": weighted_probability * 100,
        "Difference_from_overall_pp": difference_pp
    })


# ------------------------------------------------------------
# 3. Construct results DataFrame
# ------------------------------------------------------------

bnpl_results = pd.DataFrame(bnpl_results)

print("\nBNPL use by risk tolerance score:")

print(
    bnpl_results.round(4).to_string(index=False)
)


# ------------------------------------------------------------
# 4. Validate results
# ------------------------------------------------------------

# All training respondents must be represented

assert bnpl_results["Observations"].sum() == len(df_train)

# Validate the total number of BNPL users

assert bnpl_results["BNPL_count"].sum() == df_train["BNPL1"].sum()

# All probabilities must be between zero and one

assert bnpl_results["Weighted_probability"].between(
    0, 1
).all()

# Reconstruct the overall weighted probability

reconstructed_probability = np.average(
    bnpl_results["Weighted_probability"],
    weights=bnpl_results["Total_weight"]
)

assert np.isclose(
    reconstructed_probability,
    overall_bnpl
)

print("\nProbability validation passed.")


# ------------------------------------------------------------
# 5. Save numerical results
# ------------------------------------------------------------

bnpl_results.to_csv(
    "results/risk_tolerance_bnpl.csv",
    index=False
)


# ------------------------------------------------------------
# 6. Generate publication-quality figure
# ------------------------------------------------------------

sns.set_theme(
    style="whitegrid",
    context="paper",
    font_scale=1.3
)

fig, ax = plt.subplots(figsize=(11, 6.5))

# Weighted conditional probability

ax.plot(
    bnpl_results["Risk_score"],
    bnpl_results["Weighted_percentage"],
    color="#4477AA",
    marker="o",
    markersize=8,
    linewidth=2.5,
    label="Weighted proportion"
)

# Unweighted conditional probability

ax.plot(
    bnpl_results["Risk_score"],
    bnpl_results["Unweighted_probability"] * 100,
    color="#999999",
    marker="s",
    markersize=5,
    linewidth=1.5,
    linestyle="--",
    label="Unweighted proportion"
)

# Overall weighted probability

ax.axhline(
    overall_bnpl * 100,
    color="#CC6677",
    linestyle=":",
    linewidth=2,
    label="Overall weighted proportion"
)

# Annotate weighted percentages

for _, row in bnpl_results.iterrows():

    ax.annotate(
        f'{row["Weighted_percentage"]:.1f}%',
        (
            row["Risk_score"],
            row["Weighted_percentage"]
        ),
        textcoords="offset points",
        xytext=(0, 12),
        ha="center",
        fontsize=10,
        fontweight="bold",
        color="#4477AA"
    )

# Formatting

ax.set_title(
    "Risk Tolerance and Buy Now, Pay Later",
    fontsize=17,
    fontweight="bold",
    pad=20
)

ax.set_xlabel(
    "General risk tolerance score (FL0)"
)

ax.set_ylabel(
    "Respondents using BNPL (%)"
)

ax.set_xticks(range(11))

# Adjust vertical scale to improve readability

maximum_percentage = max(
    bnpl_results["Weighted_percentage"].max(),
    bnpl_results["Unweighted_probability"].max() * 100
)

ax.set_ylim(
    0,
    min(105, np.ceil((maximum_percentage + 5) / 5) * 5)
)

ax.legend(loc="best")

sns.despine()

plt.tight_layout()


# ------------------------------------------------------------
# 7. Save publication-quality figures
# ------------------------------------------------------------

fig.savefig(
    "figures/risk_tolerance_bnpl.pdf",
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    "figures/risk_tolerance_bnpl.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()
plt.close(fig)

print("\nRisk tolerance and BNPL analysis completed.")


# ============================================================
# COMPARATIVE ANALYSIS OF ALL FOUR ECONOMIC OUTCOMES
# ============================================================

# ------------------------------------------------------------
# 1. Combine existing results
# ------------------------------------------------------------

combined_results = pd.DataFrame({
    "Risk_score": range(11)
})

outcome_data = {
    "Emergency savings": ef1_results,
    "Spending below income": i20_results[
        i20_results["Outcome_category"] == 1
    ],
    "Investment ownership": k21_results,
    "BNPL use": bnpl_results
}

for label, results in outcome_data.items():

    subset = results[
        ["Risk_score", "Weighted_percentage"]
    ].rename(
        columns={"Weighted_percentage": label}
    )

    combined_results = combined_results.merge(
        subset,
        on="Risk_score",
        how="left",
        validate="one_to_one"
    )

# ------------------------------------------------------------
# 2. Validate combined results
# ------------------------------------------------------------

assert combined_results.shape == (11, 5)

assert combined_results.notna().all().all()

assert combined_results.iloc[:, 1:].apply(
    lambda column: column.between(0, 100).all()
).all()

print("\nCombined Economic Outcome Distributions:")

print(
    combined_results.round(4).to_string(index=False)
)

# ------------------------------------------------------------
# 3. Save numerical results
# ------------------------------------------------------------

combined_results.to_csv(
    "results/risk_tolerance_all_outcomes.csv",
    index=False
)

# ------------------------------------------------------------
# 4. Visualisation settings
# ------------------------------------------------------------

sns.set_theme(
    style="whitegrid",
    context="paper",
    font_scale=1.4
)

colours = {
    "Emergency savings": "#4477AA",
    "Spending below income": "#228833",
    "Investment ownership": "#AA3377",
    "BNPL use": "#CC6677"
}

markers = {
    "Emergency savings": "o",
    "Spending below income": "s",
    "Investment ownership": "D",
    "BNPL use": "^"
}

# ------------------------------------------------------------
# 5. Generate comparative graph
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(12, 7.5))

for outcome in outcome_data:

    ax.plot(
        combined_results["Risk_score"],
        combined_results[outcome],
        color=colours[outcome],
        marker=markers[outcome],
        markersize=8,
        linewidth=2.5,
        label=outcome
    )

ax.set_title(
    "Risk Tolerance and Economic Decisions",
    fontsize=20,
    fontweight="bold",
    pad=20
)

ax.set_xlabel(
    "General risk tolerance score (FL0)",
    fontsize=14
)

ax.set_ylabel(
    "Weighted conditional probability (%)",
    fontsize=14
)

ax.set_xticks(range(11))

ax.set_yticks(range(0, 101, 10))

ax.set_ylim(0, 100)

ax.set_xlim(-0.25, 10.25)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.13),
    ncol=2,
    frameon=False,
    fontsize=12
)

ax.grid(axis="x", alpha=0.2)

ax.grid(axis="y", alpha=0.4)

sns.despine()

plt.tight_layout()

# ------------------------------------------------------------
# 6. Save publication-quality figures
# ------------------------------------------------------------

fig.savefig(
    "figures/risk_tolerance_all_outcomes.pdf",
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    "figures/risk_tolerance_all_outcomes.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()
plt.close(fig)

print("\nComparative economic analysis completed.")


# ============================================================
# SOCIOECONOMIC COMPOSITION: RISK SCORES 9 AND 10
# ============================================================

# ------------------------------------------------------------
# 1. Select respondents
# ------------------------------------------------------------

risk_extremes = df_train[
    df_train["FL0"].isin([9, 10])
].copy()

assert len(risk_extremes) == 415

print("\nRespondents by risk tolerance score:")
print(risk_extremes["FL0"].value_counts().sort_index())


# ------------------------------------------------------------
# 2. Compare quantitative variables
# ------------------------------------------------------------

extreme_quantitative_results = []

for variable, description in quantitative_variables.items():

    for score in [9, 10]:

        group = risk_extremes[
            risk_extremes["FL0"] == score
        ]

        x = group[variable].to_numpy()
        w = group["weight"].to_numpy()

        weighted_mean = np.average(x, weights=w)

        weighted_std = np.sqrt(
            np.average(
                (x - weighted_mean) ** 2,
                weights=w
            )
        )

        extreme_quantitative_results.append({
            "Variable": variable,
            "Description": description,
            "Risk_score": score,
            "Observations": len(group),
            "Weighted_mean": weighted_mean,
            "Weighted_std": weighted_std
        })

extreme_quantitative_results = pd.DataFrame(
    extreme_quantitative_results
)

print("\nQuantitative socioeconomic comparison:")

print(
    extreme_quantitative_results.round(4)
    .to_string(index=False)
)

extreme_quantitative_results.to_csv(
    "results/risk_extremes_quantitative.csv",
    index=False
)


# ------------------------------------------------------------
# 3. Compare categorical variables
# ------------------------------------------------------------

extreme_categorical_results = []

for variable, description in categorical_variables.items():

    # Exclude risk tolerance itself

    if variable == "FL0":
        continue

    categories = sorted(df_train[variable].unique())

    for category in categories:

        row = {
            "Variable": variable,
            "Description": description,
            "Category": category,
            "Category_label": category_labels.get(
                (variable, category),
                str(category)
            )
        }

        for score in [9, 10]:

            group = risk_extremes[
                risk_extremes["FL0"] == score
            ]

            mask = group[variable] == category

            w = group["weight"]

            weighted_pct = (
                w[mask].sum() / w.sum()
            ) * 100

            row[f"Count_FL0_{score}"] = mask.sum()

            row[f"Weighted_pct_FL0_{score}"] = weighted_pct

        # Difference in percentage points

        row["Difference_pp"] = (
            row["Weighted_pct_FL0_10"]
            - row["Weighted_pct_FL0_9"]
        )

        extreme_categorical_results.append(row)

extreme_categorical_results = pd.DataFrame(
    extreme_categorical_results
)


# ------------------------------------------------------------
# 4. Validate percentages
# ------------------------------------------------------------

percentage_check = extreme_categorical_results.groupby(
    "Variable"
)[
    [
        "Weighted_pct_FL0_9",
        "Weighted_pct_FL0_10"
    ]
].sum()

assert np.allclose(
    percentage_check.to_numpy(), 100
)

print("\nPercentage validation:")
print(percentage_check.round(4))


# ------------------------------------------------------------
# 5. Display categorical results
# ------------------------------------------------------------

for variable, description in categorical_variables.items():

    if variable == "FL0":
        continue

    subset = extreme_categorical_results[
        extreme_categorical_results["Variable"] == variable
    ]

    print(f"\n{description}:")

    print(
        subset[
            [
                "Category_label",
                "Count_FL0_9",
                "Count_FL0_10",
                "Weighted_pct_FL0_9",
                "Weighted_pct_FL0_10",
                "Difference_pp"
            ]
        ].round(4).to_string(index=False)
    )


# ------------------------------------------------------------
# 6. Identify largest differences
# ------------------------------------------------------------

largest_differences = (
    extreme_categorical_results
    .assign(
        Absolute_difference=lambda x: x["Difference_pp"].abs()
    )
    .sort_values(
        "Absolute_difference",
        ascending=False
    )
)

print("\nLargest socioeconomic differences:")

print(
    largest_differences[
        [
            "Description",
            "Category_label",
            "Weighted_pct_FL0_9",
            "Weighted_pct_FL0_10",
            "Difference_pp"
        ]
    ].head(15).round(4).to_string(index=False)
)


# ------------------------------------------------------------
# 7. Save numerical results
# ------------------------------------------------------------

extreme_categorical_results.to_csv(
    "results/risk_extremes_categorical.csv",
    index=False
)

largest_differences.to_csv(
    "results/risk_extremes_ranked_differences.csv",
    index=False
)

print("\nSocioeconomic comparison completed.")


# ============================================================
# VISUALISE SOCIOECONOMIC DIFFERENCES
# ============================================================

sns.set_theme(
    style="whitegrid",
    context="paper",
    font_scale=1.3
)

selected_variables = {
    "ppinc7": "Household income",
    "ppeduc5": "Educational attainment",
    "ppemploy": "Employment status"
}

fig, axes = plt.subplots(
    3, 1,
    figsize=(12, 13),
    gridspec_kw={"height_ratios": [7, 5, 3]},
    sharex=True
)

# Common horizontal scale across all three panels

selected_data = extreme_categorical_results[
    extreme_categorical_results["Variable"].isin(
        selected_variables
    )
]

maximum = selected_data["Difference_pp"].abs().max()

limit = max(5, np.ceil((maximum + 3) / 5) * 5)

for ax, (variable, description) in zip(
    axes, selected_variables.items()
):

    subset = extreme_categorical_results[
        extreme_categorical_results["Variable"] == variable
    ].copy()

    labels = [
        str(label).replace("$", r"\$")
        for label in subset["Category_label"]
    ]

    colours = [
        "#CC6677" if value >= 0 else "#4477AA"
        for value in subset["Difference_pp"]
    ]

    bars = ax.barh(
        labels,
        subset["Difference_pp"],
        color=colours,
        height=0.65
    )

    ax.bar_label(
        bars,
        fmt="%+.1f",
        padding=5,
        fontsize=11
    )

    ax.axvline(
        0,
        color="#555555",
        linewidth=1.2
    )

    ax.set_title(
        description,
        fontsize=15,
        fontweight="bold"
    )

    ax.set_xlim(-limit, limit)

    ax.invert_yaxis()

    sns.despine(ax=ax)

axes[-1].set_xlabel(
    "Weighted difference: FL0 = 10 minus FL0 = 9 (pp)"
)

fig.suptitle(
    "Socioeconomic Composition at Extreme Risk Scores",
    fontsize=19,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.96])

fig.savefig(
    "figures/risk_extremes_socioeconomic_comparison.pdf",
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    "figures/risk_extremes_socioeconomic_comparison.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()
plt.close(fig)