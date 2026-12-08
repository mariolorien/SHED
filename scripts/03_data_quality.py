import pandas as pd

df = pd.read_csv("data/SHED_2025_numeric.csv")

print(df.head())

# Inspect dataset dimensions
print("\nDataset dimensions:")
print(df.shape)

# Display column names
print("\nColumn names:")
print(df.columns.tolist()) # Convert columns to list 

# Inspect dataset structure
print("\nDataset information:")
df.info()

"""
After insspecting the dataset, most columns have non-null count of 12,934 (the exact number of respondents in the survey). 
However, two columns, panel and panel_weight, have a non-null count of 12,933. 
This indicates that there is one missing value in each of these columns.

Lets investigate the missing values; 
"""

print("\nMissing values in each column:")
print(df.isnull().sum())

# Aside from the absolute value of missing values, 
# we want to calculate the percentage of missing values in each column.

print("\nPercentage of missing values in each column:")
print((df.isnull().sum() / len(df)) * 100)

"""
With this info, we need to ask ourselves: 
Which variables containt missing values?
What percentage of their observations is missing?
Do any of our 14 predictors or 4 dependent variables contain missing values?

Our  panel_weights are stucturally missing, and we will need NOT to impute them. 
Panel weights are the participants that have participated in both surveys 2024 and 2025 
These variables are not MCAR (missing compleyt at random), MAR (Missing at RANDOM) or MNAR (MISSING NOT AT RANDOM).

"""

# Altough both variables have the same number of missing values,, this does not neccesarily mean 
# that the values are missing for the same respondents.
# Lets verify this: 

# Check consistency between missing panel weights

missing_panel = df["panel_weight"].isnull()
missing_panel_pop = df["panel_weight_pop"].isnull()

print("\nInconsistent missing panel weights:")
print((missing_panel != missing_panel_pop).sum())

"""
We cannot conclude that our dataset never contained missing responses. 
The Federal Reserve may have imputed some values before releasing the dataset.
The original SHED dataset contains variables ending in _iflag, to indicate whether a value was imputed:
0 Original value was not imputed 
1 Original value was imputed

We need to investigate this: 
"""
# Load the original dataset
df_original = pd.read_csv("data/public2025.csv")

print("\nOriginal dataset dimensions:")
print(df_original.shape)

# Identify imputation flag columns

imputation_flags = [
    col for col in df_original.columns
    if col.endswith("_iflag")
]

print("\nNumber of imputation flags:")
print(len(imputation_flags))

print("\nImputation flag columns:")
print(imputation_flags)

# Identify imputation flags relevant to our dataset

relevant_flags = [
    col for col in imputation_flags
    if col.replace("_iflag", "") in df.columns
]

print("\nNumber of relevant imputation flags:")
print(len(relevant_flags))

print("\nRelevant imputation flags:")
print(relevant_flags)

# Inspect unique values in each imputation flag

for col in relevant_flags:
    print(col, df_original[col].unique())

    # Count imputed values for each variable
imputed_counts = df_original[relevant_flags].sum()

# Calculate percentages
imputed_percentages = df_original[relevant_flags].mean() * 100

# Create a summary table
imputation_summary = pd.DataFrame({
    "Count": imputed_counts,
    "Percentage": imputed_percentages
})

print("\nImputation summary:")
print(imputation_summary.round(3))


# Count imputed values per respondent
imputed_per_respondent = df_original[relevant_flags].sum(axis=1)

# Count respondents with at least one imputed value
affected_respondents = (imputed_per_respondent > 0).sum()

# Calculate percentage of affected respondents
affected_percentage = (
    affected_respondents / len(df_original)
) * 100

print("\nRespondents affected by imputation:")
print(affected_respondents)

print("\nPercentage of affected respondents:")
print(round(affected_percentage, 3))

# Extract respondent ID and relevant imputation flags
df_flags = df_original[["shedid"] + relevant_flags]

# Merge imputation flags with our numerical dataset
df_extended = df.merge(
    df_flags,
    on="shedid",
    how="left",
    validate="one_to_one"
)

print("\nExtended dataset dimensions:")
print(df_extended.shape)

print("\nMissing values in merged imputation flags:")
print(df_extended[relevant_flags].isnull().sum())


# Check for duplicate records

print("\nNumber of duplicate records:")
print(df.duplicated().sum())

# Check for duplicate respondent identifiers

print("\nNumber of duplicate respondent IDs:")
print(df["shedid"].duplicated().sum())

"""
Range and Validity Checks 

"""
# Inspect numerical distributions

print("\nDescriptive summary:")
print(df.describe().T) # T will transpose the summary table for better readability


# Examine minimum and maximum values

print("\nObserved variable ranges:")
print(df[["FL0", "ppage", "pphhsize", "ppkid017"]]
      .describe().T[["min", "max"]])


"""
Now we check the permisibile ranges for each variable, 
based on the SHED 2025 codebook.
"""

# Define permissible variable ranges

valid_ranges = {
    # Independent variables
    "FL0": (0, 10),
    "ppage": (18, 98),
    "ppgender": (1, 2),
    "ppeduc5": (1, 5),
    "ppinc7": (1, 7),
    "ppemploy": (1, 3),
    "D1I": (0, 1),
    "ppmarit5": (1, 5),
    "pphhsize": (1, 12),
    "ppkid017": (0, 9),
    "pprent": (1, 3),
    "I9": (1, 3),
    "I21_a": (1, 3),
    "ppethm": (1, 5),

    # Dependent variables
    "EF1": (0, 1),
    "I20": (1, 3),
    "K21_c": (0, 1),
    "BNPL1": (0, 1)
}

# Automated range validation

print("\nVariable validity checks:")

for variable, (lower, upper) in valid_ranges.items():

    invalid = (
        (df[variable] < lower) |
        (df[variable] > upper)
    )

    print(variable, "Invalid values:", invalid.sum())


"""
This is where it gets interesting. 
We now check logic and consistency between variables.
For example, if a respondent is under 18 years old, they should not be employed.
Or the number of children in the household should not exceed the total household size.
Or someone economicly inactive should not be employed.

"""

###############################
# LOGIC AND CONSISTENCY CHECKS
###############################

# Logical consistency: household composition

invalid_households = df["ppkid017"] >= df["pphhsize"]

print("\nInconsistent household composition:")
print(invalid_households.sum())

# Consistency check: retirement and employment

print("\nRetirement and employment status:")

print(pd.crosstab(df["D1I"], df["ppemploy"]))

print(pd.crosstab(
    df["D1I"],
    df["ppemploy"],
    normalize="index"
).mul(100).round(2))

# Logical consistency: age and retirement

print("\nAge distribution by retirement status:")

print(df.groupby("D1I")["ppage"].describe().round(2))

# Identify unusually young retired respondents

young_retired = df[
    (df["D1I"] == 1) &
    (df["ppage"] < 40)
]

print("\nRetired respondents under 40:")
print(len(young_retired))

print("\nAge distribution of young retired respondents:")
print(young_retired["ppage"].value_counts().sort_index())
print("\nEmployment status of young retired respondents:")
print(young_retired["ppemploy"].value_counts().sort_index())

# Check imputation among young retired respondents

young_retired_flags = df_extended.loc[
    (df_extended["D1I"] == 1) &
    (df_extended["ppage"] < 40),
    "D1I_iflag"
]

print("\nImputed retirement status among young respondents:")
print(young_retired_flags.value_counts())

# Married respondents living alone

married_alone = df[
    (df["ppmarit5"] == 1) &
    (df["pphhsize"] == 1)
]

total_married = (df["ppmarit5"] == 1).sum()

print("\nMarried respondents living alone:")
print(len(married_alone))

print("Percentage of married respondents:")
print(round(len(married_alone) / total_married * 100, 3))

"""
The United States Census Bureau divides the country into four regions and 
nine divisions. Each state belongs  to exactly one division, and each division 
belongs to exactly one region.

"""

# Expected region for each Census division

division_to_region = {
    1: 1,
    2: 1,
    3: 2,
    4: 2,
    5: 3,
    6: 3,
    7: 3,
    8: 4,
    9: 4
}

expected_region = df["ppreg9"].map(division_to_region)

invalid_regions = df["ppreg4"] != expected_region

print("\nInconsistent Census regions:")
print(invalid_regions.sum())

# Load our encoding dictionary

encoding = pd.read_csv(
    "data/SHED_2025_encoding_dictionary.csv"
)

state_encoding = encoding[
    encoding["output_variable"] == "state_id"
]

id_to_state = dict(zip(
    state_encoding["numeric_code"],
    state_encoding["original_label"]
))

state_abbreviation = df["state_id"].map(id_to_state)

# Official Census divisions

division_states = {
    1: ["ct", "me", "ma", "nh", "ri", "vt"],
    2: ["nj", "ny", "pa"],
    3: ["il", "in", "mi", "oh", "wi"],
    4: ["ia", "ks", "mn", "mo", "ne", "nd", "sd"],
    5: ["de", "dc", "fl", "ga", "md", "nc",
        "sc", "va", "wv"],
    6: ["al", "ky", "ms", "tn"],
    7: ["ar", "la", "ok", "tx"],
    8: ["az", "co", "id", "mt", "nv", "nm",
        "ut", "wy"],
    9: ["ak", "ca", "hi", "or", "wa"]
}

# Reverse the dictionary: state -> division

state_to_division = {}

for division, states in division_states.items():
    for state in states:
        state_to_division[state] = division

# Calculate the expected division

expected_division = state_abbreviation.map(
    state_to_division
)

invalid_divisions = df["ppreg9"] != expected_division

print("\nInconsistent state-to-division assignments:")
print(invalid_divisions.sum())

# Survey year consistency

print("\nSurvey years in the dataset:")
print(df["year"].value_counts())

invalid_year = df["year"] != 2025

print("\nInvalid survey years:")
print(invalid_year.sum())

# Respondent identifier consistency

print("\nMissing respondent IDs:")
print(df["shedid"].isnull().sum())

print("\nNon-positive respondent IDs:")
print((df["shedid"] <= 0).sum())

# Panel-weight consistency

inconsistent_panel = (
    df["panel_weight"].isnull() !=
    df["panel_weight_pop"].isnull()
)

print("\nInconsistent panel-weight availability:")
print(inconsistent_panel.sum())

# Respondents per geographical node

state_counts = df["state_id"].value_counts().sort_index()

print("\nRespondents per state:")
print(state_counts)

print("\nNumber of geographical nodes:")
print(len(state_counts))

print("\nState sample size distribution:")
print(state_counts.describe())

# Geographical sample size assessment

print("\nStates with fewer than 30 respondents:")
print(state_counts[state_counts < 30])

print("\nStates with fewer than 50 respondents:")
print(state_counts[state_counts < 50])

print("\nStates with fewer than 100 respondents:")
print(state_counts[state_counts < 100])

####################
# OUTLIER DETECTIONN 
####################

# Step 8: Outlier detection using IQR

numerical_variables = ["ppage", "pphhsize", "ppkid017"]

for variable in numerical_variables:

    Q1 = df[variable].quantile(0.25)
    Q3 = df[variable].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = (
        (df[variable] < lower) |
        (df[variable] > upper)
    )

    print("\nVariable:", variable)
    print("Q1:", Q1)
    print("Q3:", Q3)
    print("IQR:", IQR)
    print("Lower boundary:", lower)
    print("Upper boundary:", upper)
    print("Number of outliers:", outliers.sum())
    print("Percentage:", round(outliers.mean() * 100, 3))


#####################
# CLASS IMBALANCE ASSESSMENT
######################

# Step 9: Class imbalance assessment

dependent_variables = ["EF1", "I20", "K21_c", "BNPL1"]

for variable in dependent_variables:

    counts = df[variable].value_counts().sort_index()

    percentages = (
        df[variable]
        .value_counts(normalize=True)
        .sort_index() * 100
    )

    class_summary = pd.DataFrame({
        "Count": counts,
        "Percentage": percentages.round(3)
    })

    print("\nClass distribution:", variable)
    print(class_summary)

    # Weighted class distributions

for variable in dependent_variables:

    weighted_counts = df.groupby(variable)["weight"].sum()

    weighted_percentages = (
        weighted_counts / weighted_counts.sum()
    ) * 100

    print("\nWeighted class distribution:", variable)
    print(weighted_percentages.round(3))

    # Compare weighted and unweighted class distributions

for variable in dependent_variables:

    unweighted = (
        df[variable].value_counts(normalize=True) * 100
    )

    weighted_counts = df.groupby(variable)["weight"].sum()

    weighted = (
        weighted_counts / weighted_counts.sum()
    ) * 100

    comparison = pd.DataFrame({
        "Unweighted (%)": unweighted,
        "Weighted (%)": weighted,
        "Difference (pp)": weighted - unweighted
    })

    print("\nClass distribution comparison:", variable)
    print(comparison.sort_index().round(3))


#####################
## RARE CATEGORY ASSESSMENT
#####################

# Step 10: Rare category assessment

categorical_variables = [
    "ppgender", "ppeduc5", "ppinc7",
    "ppemploy", "D1I", "ppmarit5",
    "pprent", "I9", "I21_a",
    "ppethm", "FL0"
]

for variable in categorical_variables:

    counts = df[variable].value_counts().sort_index()

    percentages = counts / len(df) * 100

    summary = pd.DataFrame({
        "Count": counts,
        "Percentage": percentages.round(3)
    })

    print("\nCategory distribution:", variable)
    print(summary)


# Examine rare categories against dependent variables

for variable in categorical_variables:

    counts = df[variable].value_counts()
    percentages = counts / len(df) * 100

    rare_categories = counts[
        (counts < 50) | (percentages < 2)
    ].index

    if len(rare_categories) > 0:

        print("\nRare categories in:", variable)

        for outcome in dependent_variables:

            table = pd.crosstab(
                df[variable],
                df[outcome]
            )

            print("\nDependent variable:", outcome)
            print(table.loc[rare_categories])

###############
# SURVEY WEIGHT ASSESSMENT
############
weight_variables = [
    "weight",
    "weight_pop",
    "panel_weight",
    "panel_weight_pop"
]

print("\nSurvey weight summary:")
print(df[weight_variables].describe().T)


import numpy as np

# Check for invalid survey weights

for variable in weight_variables:

    weights = df[variable].dropna()

    invalid_weights = (
        (weights <= 0) |
        (~np.isfinite(weights))
    )

    print(variable, "Invalid weights:", invalid_weights.sum())


    # Kish's effective sample size

w = df["weight"]

n = len(w)

n_eff = (w.sum() ** 2) / (w ** 2).sum()

efficiency = (n_eff / n) * 100

design_effect = n / n_eff

print("\nEffective sample size assessment:")
print("Actual sample size:", n)
print("Effective sample size:", round(n_eff, 2))
print("Weighting efficiency (%):", round(efficiency, 3))
print("Weighting design effect:", round(design_effect, 4))