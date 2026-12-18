library(survey)

# ============================================================
# LOAD DATA
# ============================================================

df <- read.csv("data/SHED_2025_encoded.csv")

partitions <- read.csv(
    "data/SHED_2025_partitions.csv"
)

train_ids <- partitions$shedid[
    partitions$partition == "train"
]

df_train <- df[df$shedid %in% train_ids, ]

stopifnot(nrow(df_train) == 10347)

# Load previously estimated Python coefficients

python_results <- read.csv(
    "results/M1_EF1_specification_A_coefficients.csv"
)

python_cov <- as.matrix(
    read.csv(
        "results/M1_EF1_specification_A_covariance.csv",
        row.names = 1,
        check.names = FALSE
    )
)

# Retrieve the exact same explanatory variables

features_A <- python_results$Variable[
    python_results$Variable != "const"
]

stopifnot(length(features_A) == 31)

cat("Training observations:", nrow(df_train), "\n")
cat("Explanatory features:", length(features_A), "\n")


# ============================================================
# SURVEY DESIGN
# ============================================================

design <- svydesign(
    ids = ~1,
    weights = ~weight,
    data = df_train
)

print(design)


# ============================================================
# WEIGHTED LOGISTIC REGRESSION
# ============================================================

formula_A <- reformulate(
    features_A,
    response = "EF1"
)

fit_R <- svyglm(
    formula_A,
    design = design,
    family = quasibinomial(link = "logit"),
    control = glm.control(
        epsilon = 1e-10,
        maxit = 200
    )
)

stopifnot(fit_R$converged)

cat("\nR model converged:", fit_R$converged, "\n")

print(summary(fit_R))


# ============================================================
# CROSS-LANGUAGE COMPARISON
# ============================================================

beta_R <- coef(fit_R)

cov_R <- vcov(fit_R)

se_R <- sqrt(diag(cov_R))

# Match the Python intercept name

names(beta_R)[names(beta_R) == "(Intercept)"] <- "const"

rownames(cov_R) <- names(beta_R)
colnames(cov_R) <- names(beta_R)

names(se_R) <- names(beta_R)

# Ensure identical parameter ordering

variables <- python_results$Variable

stopifnot(setequal(variables, names(beta_R)))

beta_R <- beta_R[variables]

cov_R <- cov_R[variables, variables]

se_R <- se_R[variables]

python_cov <- python_cov[variables, variables]

# Remove the expected finite-sample correction
# for comparison with Python's HC0 estimator

n <- nrow(df_train)

correction <- n / (n - 1)

cov_R_HC0 <- cov_R / correction

se_R_HC0 <- sqrt(diag(cov_R_HC0))

# Construct comparison table

comparison <- data.frame(
    Variable = variables,

    Coefficient_Python = python_results$Coefficient,
    Coefficient_R = as.numeric(beta_R),

    SE_Python = python_results$Robust_SE,
    SE_R = as.numeric(se_R),
    SE_R_HC0 = as.numeric(se_R_HC0)
)

comparison$Coefficient_difference <-
    comparison$Coefficient_Python -
    comparison$Coefficient_R

comparison$SE_difference <-
    comparison$SE_Python -
    comparison$SE_R_HC0

print(comparison, digits = 8, row.names = FALSE)

# ============================================================
# VALIDATION DIAGNOSTICS
# ============================================================

max_coef_difference <- max(
    abs(comparison$Coefficient_difference)
)

max_se_difference <- max(
    abs(comparison$SE_difference)
)

max_cov_difference <- max(
    abs(python_cov - cov_R_HC0)
)

relative_cov_difference <- norm(
    python_cov - cov_R_HC0,
    type = "F"
) / norm(python_cov, type = "F")

cat("\n========================================\n")
cat("CROSS-LANGUAGE VALIDATION\n")
cat("========================================\n")

cat("\nMaximum coefficient difference:\n")
print(max_coef_difference)

cat("\nMaximum standard error difference:\n")
print(max_se_difference)

cat("\nMaximum covariance matrix difference:\n")
print(max_cov_difference)

cat("\nRelative covariance matrix difference:\n")
print(relative_cov_difference)

cat("\nFinite-sample correction:\n")
print(correction)

cat("\nSurvey package version:\n")
print(packageVersion("survey"))

# ============================================================
# SAVE VALIDATION RESULTS
# ============================================================

write.csv(
    comparison,
    "results/M1_EF1_specification_A_R_validation.csv",
    row.names = FALSE
)

write.csv(
    cov_R,
    "results/M1_EF1_specification_A_R_covariance.csv"
)

validation_summary <- data.frame(
    Observations = n,

    Parameters = length(beta_R),

    Max_coefficient_difference = max_coef_difference,

    Max_SE_difference = max_se_difference,

    Max_covariance_difference = max_cov_difference,

    Relative_covariance_difference =
        relative_cov_difference,

    Finite_sample_correction = correction
)

write.csv(
    validation_summary,
    "results/M1_EF1_specification_A_validation_summary.csv",
    row.names = FALSE
)