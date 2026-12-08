import pandas as pd
import numpy as np

# Load the validated dataset

df = pd.read_csv("data/SHED_2025_numeric.csv")

# Independent variable classification

quantitative_variables = [
    "ppage",
    "pphhsize",
    "ppkid017"
]

binary_variables = [
    "ppgender",
    "D1I"
]

ordinal_variables = [
    "ppeduc5",
    "ppinc7",
    "I9",
    "I21_a",
    "FL0"
]

nominal_variables = [
    "ppemploy",
    "ppmarit5",
    "pprent",
    "ppethm"
]

# Dependent variable classification

binary_outcomes = [
    "EF1",
    "K21_c",
    "BNPL1"
]

ordinal_outcomes = [
    "I20"
]


all_predictors = (
    quantitative_variables
    + binary_variables
    + ordinal_variables
    + nominal_variables
)

print("Quantitative:", len(quantitative_variables))
print("Binary:", len(binary_variables))
print("Ordinal:", len(ordinal_variables))
print("Nominal:", len(nominal_variables))

print("Total predictors:", len(all_predictors))
print("Unique predictors:", len(set(all_predictors)))

print("Missing predictors:",
      set(all_predictors) - set(df.columns))


# Proposed statistical encoding

numerical_predictors = [
    "ppage",
    "pphhsize",
    "ppkid017",
    "FL0"
]

binary_predictors = [
    "ppgender",
    "D1I"
]

dummy_predictors = [
    "ppeduc5",
    "ppinc7",
    "ppemploy",
    "ppmarit5",
    "pprent",
    "I9",
    "I21_a",
    "ppethm"
]


# Expected number of predictors after encoding

n_numerical = len(numerical_predictors)

n_binary = len(binary_predictors)

n_dummy = sum(
    df[var].nunique() - 1
    for var in dummy_predictors
)

print("Numerical predictors:", n_numerical)
print("Binary predictors:", n_binary)
print("Dummy predictors:", n_dummy)

print("Total predictors:",
      n_numerical + n_binary + n_dummy)


# Step 3: Reference category selection

encoding_dictionary = pd.read_csv(
    "data/SHED_2025_encoding_dictionary.csv"
)

print(encoding_dictionary.head(10))
print(encoding_dictionary.columns.tolist())



# Variables requiring reference categories

reference_variables = binary_predictors + dummy_predictors

reference_table = encoding_dictionary[
    encoding_dictionary["output_variable"].isin(
        reference_variables
    )
].copy()

# Select relevant columns

reference_table = reference_table[
    [
        "output_variable",
        "numeric_code",
        "original_label",
        "respondent_count"
    ]
]

# Calculate category percentages

reference_table["percentage"] = (
    reference_table["respondent_count"] / len(df) * 100
).round(3)

# Display categories separately for each variable

for variable in reference_variables:

    print("\nVariable:", variable)

    print(
        reference_table[
            reference_table["output_variable"] == variable
        ].to_string(index=False)
    )


    # Reference category dictionary

reference_categories = {
    "ppgender": 1,
    "D1I": 0,
    "ppeduc5": 2,
    "ppinc7": 4,
    "ppemploy": 1,
    "ppmarit5": 1,
    "pprent": 1,
    "I9": 1,
    "I21_a": 2,
    "ppethm": 1
}


# Validate reference categories

for variable, reference in reference_categories.items():

    exists = reference in df[variable].unique()

    count = (df[variable] == reference).sum()

    print(
        variable,
        "| Reference:", reference,
        "| Exists:", exists,
        "| Count:", count
    )


    # Create a new DataFrame for encoded predictors

X = df[numerical_predictors].copy()

print(X.head())
print(X.shape)


# Encode binary predictors

for variable in binary_predictors:

    reference = reference_categories[variable]

    X[variable] = (df[variable] != reference).astype(int)

# Encode categorical predictors

for variable in dummy_predictors:

    reference = reference_categories[variable]

    categories = sorted(df[variable].unique())

    for category in categories:

        if category != reference:

            column_name = f"{variable}_{category}"

            X[column_name] = (
                df[variable] == category
            ).astype(int)

# Inspect encoded predictors

print("\nEncoded predictor dataset:")
print(X.head())

print("\nDataset dimensions:")
print(X.shape)

print("\nEncoded column names:")
print(X.columns.tolist())

print("\nMissing values:")
print(X.isnull().sum().sum())


# Specification A: Socioeconomic predictors only

X_A = X.drop(columns=["FL0"]).copy()

# Specification B: Socioeconomic predictors + risk tolerance

X_B = X.copy()

print("Specification A:", X_A.shape)
print("Specification B:", X_B.shape)


# Validate binary and dummy indicators

indicator_columns = [
    column for column in X.columns
    if column not in numerical_predictors
]

for column in indicator_columns:

    valid = X[column].isin([0, 1]).all()

    print(column, "| Valid binary values:", valid)


# Check mutual exclusivity

for variable in dummy_predictors:

    columns = [
        column for column in X.columns
        if column.startswith(variable + "_")
    ]

    row_sums = X[columns].sum(axis=1)

    invalid = (~row_sums.isin([0, 1])).sum()

    print(variable, "| Invalid rows:", invalid)


# Validate reference category representation

for variable in dummy_predictors:

    columns = [
        column for column in X.columns
        if column.startswith(variable + "_")
    ]

    original_count = (
        df[variable] == reference_categories[variable]
    ).sum()

    encoded_count = (
        X[columns].sum(axis=1) == 0
    ).sum()

    print(
        variable,
        "| Original:", original_count,
        "| Encoded:", encoded_count,
        "| Match:", original_count == encoded_count
    )


    # Verify individual-level encoding accuracy

for variable in reference_categories:

    reference = reference_categories[variable]

    for category in sorted(df[variable].unique()):

        if category != reference:

            if variable in binary_predictors:
                column = variable
            else:
                column = f"{variable}_{category}"

            expected = (df[variable] == category).astype(int)

            valid = X[column].eq(expected).all()

            print(column, "| Correct encoding:", valid)


# Technical and geographical variables

technical_variables = [
    "shedid",
    "year",
    "weight",
    "weight_pop",
    "panel_weight",
    "panel_weight_pop",
    "state_id",
    "ppreg4",
    "ppreg9",
    "ppmsacat"
]

# Dependent variables

dependent_variables = [
    "EF1",
    "I20",
    "K21_c",
    "BNPL1"
]

# Construct the encoded analytical dataset

df_encoded = pd.concat(
    [
        df[technical_variables],
        X,
        df[dependent_variables]
    ],
    axis=1
)

print("\nEncoded analytical dataset:")
print(df_encoded.shape)


# Validate the final analytical dataset

print("Dimensions:", df_encoded.shape)

print("Duplicate respondent IDs:",
      df_encoded["shedid"].duplicated().sum())

print("Duplicate column names:",
      df_encoded.columns.duplicated().sum())

print("Respondent alignment:",
      df_encoded["shedid"].equals(df["shedid"]))

print("Numerical predictors unchanged:",
      X[numerical_predictors].equals(
          df[numerical_predictors]
      ))

print("\nMissing values:")
print(
    df_encoded.isnull().sum()[
        df_encoded.isnull().sum() > 0
    ]
)


# Save the encoded analytical dataset

df_encoded.to_csv(
    "data/SHED_2025_encoded.csv",
    index=False
)

print("Encoded analytical dataset saved successfully.")