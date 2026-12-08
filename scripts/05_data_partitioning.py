import pandas as pd
import numpy as np

# Load the encoded analytical dataset

df = pd.read_csv("data/SHED_2025_encoded.csv")

dependent_variables = [
    "EF1",
    "I20",
    "K21_c",
    "BNPL1"
]

# Calculate joint outcome frequencies

joint_counts = (
    df.groupby(dependent_variables)
    .size()
    .reset_index(name="Count")
)

joint_counts["Percentage"] = (
    joint_counts["Count"] / len(df) * 100
).round(3)

joint_counts = joint_counts.sort_values("Count")

print("\nJoint outcome distribution:")
print(joint_counts.to_string(index=False))

print("\nNumber of observed combinations:",
      len(joint_counts))

print("Smallest stratum:",
      joint_counts["Count"].min())

print("Largest stratum:",
      joint_counts["Count"].max())


# Create joint stratification labels

joint_strata = (
    df[dependent_variables]
    .astype(str)
    .agg("_".join, axis=1)
)

print("\nJoint stratification labels:")
print(joint_strata.head(10))

print("\nUnique strata:", joint_strata.nunique())


from sklearn.model_selection import train_test_split

# Joint stratified partitioning

train_ids, test_ids = train_test_split(
    df["shedid"],
    test_size=0.20,
    random_state=42,
    stratify=joint_strata
)

# Construct training and testing datasets

df_train = df[df["shedid"].isin(train_ids)].copy()

df_test = df[df["shedid"].isin(test_ids)].copy()

print("\nTraining dataset:", df_train.shape)
print("Testing dataset:", df_test.shape)

# Check for overlapping respondents

overlap = set(train_ids).intersection(set(test_ids))

print("Overlapping respondents:", len(overlap))

print("Total respondents retained:",
      len(df_train) + len(df_test))


      # Validate unweighted outcome distributions

for variable in dependent_variables:

    original = (
        df[variable].value_counts(normalize=True) * 100
    )

    training = (
        df_train[variable].value_counts(normalize=True) * 100
    )

    testing = (
        df_test[variable].value_counts(normalize=True) * 100
    )

    comparison = pd.DataFrame({
        "Original (%)": original,
        "Training (%)": training,
        "Testing (%)": testing,
        "Difference (pp)": testing - training
    })

    print("\nOutcome distribution:", variable)
    print(comparison.sort_index().round(3))


    # Validate survey-weighted outcome distributions

for variable in dependent_variables:

    original = df.groupby(variable)["weight"].sum()

    training = df_train.groupby(variable)["weight"].sum()

    testing = df_test.groupby(variable)["weight"].sum()

    # Convert weighted frequencies into percentages

    original = original / original.sum() * 100

    training = training / training.sum() * 100

    testing = testing / testing.sum() * 100

    comparison = pd.DataFrame({
        "Original (%)": original,
        "Training (%)": training,
        "Testing (%)": testing,
        "Difference (pp)": testing - training
    })

    print("\nWeighted outcome distribution:", variable)
    print(comparison.sort_index().round(3))


    # Validate joint stratum representation

original_joint = df.groupby(dependent_variables).size()

training_joint = df_train.groupby(dependent_variables).size()

testing_joint = df_test.groupby(dependent_variables).size()

joint_comparison = pd.DataFrame({
    "Original": original_joint,
    "Training": training_joint,
    "Testing": testing_joint
}).fillna(0).astype(int)

print("\nJoint stratum comparison:")
print(joint_comparison)

print("\nOriginal strata:", len(original_joint))
print("Training strata:", len(training_joint))
print("Testing strata:", len(testing_joint))

print("\nSmallest training stratum:", training_joint.min())
print("Smallest testing stratum:", testing_joint.min())

# Compare joint stratum proportions

joint_comparison["Original (%)"] = (
    joint_comparison["Original"] / len(df) * 100
)

joint_comparison["Training (%)"] = (
    joint_comparison["Training"] / len(df_train) * 100
)

joint_comparison["Testing (%)"] = (
    joint_comparison["Testing"] / len(df_test) * 100
)

joint_comparison["Difference (pp)"] = (
    joint_comparison["Testing (%)"]
    - joint_comparison["Training (%)"]
)

print("\nJoint distribution comparison:")
print(joint_comparison.round(3))

print("\nMaximum absolute difference (pp):",
      joint_comparison["Difference (pp)"].abs().max())



# Step 6: Five-fold cross-validation

from sklearn.model_selection import StratifiedKFold

# Joint strata within the training dataset

train_strata = (
    df_train[dependent_variables]
    .astype(str)
    .agg("_".join, axis=1)
)

# Initialise stratified cross-validation

skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Generate cross-validation folds

cv_folds = []

for fold, (train_index, val_index) in enumerate(
    skf.split(df_train, train_strata),
    start=1
):

    fold_train = df_train.iloc[train_index]

    fold_validation = df_train.iloc[val_index]

    cv_folds.append((train_index, val_index))

    print("\nFold:", fold)

    print("Training observations:", len(fold_train))

    print("Validation observations:", len(fold_validation))

    print("Overlapping respondents:",
          len(
              set(fold_train["shedid"])
              .intersection(fold_validation["shedid"])
          ))


    # Validate cross-validation folds

validation_counts = np.zeros(len(df_train), dtype=int)

test_id_set = set(df_test["shedid"])

for fold, (train_index, val_index) in enumerate(
    cv_folds, start=1
):

    validation_counts[val_index] += 1

    fold_train = df_train.iloc[train_index]
    fold_val = df_train.iloc[val_index]

    training_strata = train_strata.iloc[train_index]
    validation_strata = train_strata.iloc[val_index]

    test_overlap = test_id_set.intersection(
        set(fold_train["shedid"]) |
        set(fold_val["shedid"])
    )

    print("\nFold:", fold)
    print("Training strata:", training_strata.nunique())
    print("Validation strata:", validation_strata.nunique())
    print("Smallest validation stratum:",
          validation_strata.value_counts().min())
    print("Test dataset overlap:", len(test_overlap))

print("\nAll respondents validated exactly once:",
      np.all(validation_counts == 1))


# Create permanent partition assignments

partition_assignments = df[["shedid"]].copy()

# Assign training and testing membership

partition_assignments["partition"] = np.where(
    partition_assignments["shedid"].isin(train_ids),
    "train",
    "test"
)

# Initialise validation fold membership

partition_assignments["validation_fold"] = 0

# Assign each training respondent to a validation fold

for fold, (_, val_index) in enumerate(
    cv_folds, start=1
):

    validation_ids = df_train.iloc[val_index]["shedid"]

    partition_assignments.loc[
        partition_assignments["shedid"].isin(validation_ids),
        "validation_fold"
    ] = fold

print(partition_assignments.head(10))


# Validate permanent partition assignments

print("\nPartition dimensions:")
print(partition_assignments.shape)

print("\nPartition frequencies:")
print(partition_assignments["partition"].value_counts())

print("\nValidation fold frequencies:")
print(
    partition_assignments["validation_fold"]
    .value_counts()
    .sort_index()
)

print("\nDuplicate respondent IDs:")
print(partition_assignments["shedid"].duplicated().sum())

print("\nMissing values:")
print(partition_assignments.isnull().sum().sum())

print("\nPartition and fold consistency:")
print(
    pd.crosstab(
        partition_assignments["partition"],
        partition_assignments["validation_fold"]
    )
)


# Save permanent partition assignments

partition_assignments.to_csv(
    "data/SHED_2025_partitions.csv",
    index=False
)

print("Partition assignments saved successfully.")