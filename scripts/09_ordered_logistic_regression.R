# ============================================================
# M2 - SURVEY-WEIGHTED ORDERED LOGISTIC REGRESSION
# ============================================================

library(survey)

options(digits = 15)

cat("Survey package version:",
    as.character(packageVersion("survey")), "\n")

# ------------------------------------------------------------
# Import data and existing partitions
# ------------------------------------------------------------

data <- read.csv(
    "data/SHED_2025_encoded.csv"
)

partitions <- read.csv(
    "data/SHED_2025_partitions.csv"
)

# Validate respondent identifiers

stopifnot(
    !anyDuplicated(data$shedid),
    !anyDuplicated(partitions$shedid),
    setequal(data$shedid, partitions$shedid)
)

# Retrieve the original training respondents

training_ids <- partitions$shedid[
    partitions$partition == "train"
]

df_train <- data[
    match(training_ids, data$shedid),
]

rownames(df_train) <- NULL

stopifnot(
    nrow(df_train) == 10347,
    identical(df_train$shedid, training_ids)
)

cat("\nTraining dataset dimensions:\n")
print(dim(df_train))

# ============================================================
# MODEL SPECIFICATIONS
# ============================================================

features_A <- c(

    "ppage",
    "pphhsize",
    "ppkid017",
    "ppgender",
    "D1I",

    "ppeduc5_1",
    "ppeduc5_3",
    "ppeduc5_4",
    "ppeduc5_5",

    "ppinc7_1",
    "ppinc7_2",
    "ppinc7_3",
    "ppinc7_5",
    "ppinc7_6",
    "ppinc7_7",

    "ppemploy_2",
    "ppemploy_3",

    "ppmarit5_2",
    "ppmarit5_3",
    "ppmarit5_4",
    "ppmarit5_5",

    "pprent_2",
    "pprent_3",

    "I9_2",
    "I9_3",

    "I21_a_1",
    "I21_a_3",

    "ppethm_2",
    "ppethm_3",
    "ppethm_4",
    "ppethm_5"
)

features_B <- c(features_A, "FL0")

stopifnot(
    length(features_A) == 31,
    length(features_B) == 32,
    all(features_B %in% names(df_train))
)

cat("\nSpecification A:",
    length(features_A), "features\n")

cat("Specification B:",
    length(features_B), "features\n")


# ============================================================
# ORDINAL DEPENDENT VARIABLE
# ============================================================

stopifnot(
    !anyNA(df_train$I20),
    all(df_train$I20 %in% c(1, 2, 3))
)

df_train$I20 <- factor(
    df_train$I20,
    levels = c(1, 2, 3),
    labels = c("Less", "Equal", "More"),
    ordered = TRUE
)

cat("\nDependent variable distribution:\n")

print(table(df_train$I20))

cat("\nIs dependent variable ordinal?\n")

print(is.ordered(df_train$I20))

cat("\nOrdered categories:\n")

print(levels(df_train$I20))


# ============================================================
# SURVEY DESIGN
# ============================================================

stopifnot(
    all(is.finite(df_train$weight)),
    all(df_train$weight > 0),
    all(complete.cases(
        df_train[, c(features_B, "I20", "weight")]
    ))
)

# Inspect the original dataset header for potential
# additional survey-design variables

original_columns <- names(
    read.csv("data/public2025.csv", nrows = 0)
)

design_candidates <- grep(
    "psu|strat|cluster|repweight|repwt|fpc|sampling",
    original_columns,
    value = TRUE,
    ignore.case = TRUE
)

cat("\nPotential survey-design variables:\n")
print(design_candidates)

# Working assumption: independent respondents

design <- svydesign(
    ids = ~1,
    weights = ~weight,
    data = df_train
)

cat("\nSurvey design:\n")
print(design)

cat("\nWeighted outcome distribution:\n")

observed_probabilities <- prop.table(
    svytable(~I20, design)
)

print(observed_probabilities)


# ============================================================
# SPECIFICATION A - ESTIMATION
# ============================================================

formula_A <- reformulate(
    features_A,
    response = "I20"
)

cat("\nModel formula:\n")
print(formula_A)

# Check design matrix rank

X_A <- model.matrix(
    formula_A,
    data = df_train
)

stopifnot(
    qr(X_A)$rank == ncol(X_A)
)

# Estimate survey-weighted ordered logistic regression

fit_A <- svyolr(
    formula = formula_A,
    design = design,
    method = "logistic",
    na.action = na.fail,
    control = list(
        maxit = 1000,
        reltol = 1e-12
    )
)

cat("\nM2 - Specification A:\n")

print(summary(fit_A))


# ============================================================
# PARAMETER ESTIMATES AND STATISTICAL INFERENCE
# ============================================================

# Regression coefficients

beta_A <- fit_A$coefficients

# Estimated thresholds

thresholds_A <- fit_A$zeta

# Complete parameter vector

theta_A <- c(beta_A, thresholds_A)

# Survey covariance matrix

covariance_A <- vcov(fit_A)

covariance_A <- covariance_A[
    names(theta_A),
    names(theta_A),
    drop = FALSE
]

stopifnot(
    length(beta_A) == 31,
    length(thresholds_A) == 2,
    length(theta_A) == 33,
    all(dim(covariance_A) == c(33, 33)),
    all(is.finite(theta_A)),
    all(is.finite(covariance_A)),
    all(diag(covariance_A) > 0)
)

# Robust standard errors

robust_se_A <- sqrt(diag(covariance_A))

# Wald statistics

wald_z_A <- theta_A / robust_se_A

# Two-sided p-values

p_values_A <- 2 * pnorm(
    -abs(wald_z_A)
)

# 95% confidence intervals

critical_value <- qnorm(0.975)

results_A <- data.frame(

    Variable = names(theta_A),

    Parameter_type = c(
        rep("Coefficient", length(beta_A)),
        rep("Threshold", length(thresholds_A))
    ),

    Coefficient = unname(theta_A),

    Robust_SE = unname(robust_se_A),

    Wald_z = unname(wald_z_A),

    P_value = unname(p_values_A),

    CI_lower = unname(
        theta_A - critical_value * robust_se_A
    ),

    CI_upper = unname(
        theta_A + critical_value * robust_se_A
    ),

    Odds_ratio = c(
        unname(exp(beta_A)),
        rep(NA_real_, length(thresholds_A))
    )
)

cat("\nCOMPLETE PARAMETER ESTIMATES:\n")

print(
    results_A,
    row.names = FALSE,
    digits = 6
)

cat("\nESTIMATED THRESHOLDS:\n")

print(thresholds_A)


# ============================================================
# NUMERICAL VALIDATION
# ============================================================

cat("\nOptimisation convergence code:\n")
print(fit_A$convergence)

cat("\nOptimisation evaluations:\n")
print(fit_A$niter)

cat("\nThreshold ordering:\n")
print(diff(thresholds_A) > 0)

# Predicted category probabilities

probabilities_A <- as.matrix(
    predict(
        fit_A,
        newdata = df_train,
        type = "probs"
    )
)

probabilities_A <- probabilities_A[
    , levels(df_train$I20),
    drop = FALSE
]

cat("\nProbability matrix dimensions:\n")
print(dim(probabilities_A))

max_probability_error <- max(
    abs(rowSums(probabilities_A) - 1)
)

cat("\nMaximum probability summation error:\n")
print(max_probability_error)

cat("\nMinimum predicted probability:\n")
print(min(probabilities_A))

cat("\nMaximum predicted probability:\n")
print(max(probabilities_A))

# Confirm the basic numerical conditions

stopifnot(

    fit_A$convergence == 0,

    all(diff(thresholds_A) > 0),

    all(dim(probabilities_A) == c(10347, 3)),

    all(is.finite(probabilities_A)),

    all(probabilities_A >= 0),

    all(probabilities_A <= 1),

    max_probability_error < 1e-10
)

cat("\nBasic numerical validation passed.\n")


# ------------------------------------------------------------
# Weighted observed and predicted distributions
# ------------------------------------------------------------

w <- df_train$weight

predicted_probabilities <- colSums(
    probabilities_A * w
) / sum(w)

probability_comparison <- data.frame(

    Category = levels(df_train$I20),

    Observed = as.numeric(
        observed_probabilities
    ),

    Predicted = as.numeric(
        predicted_probabilities
    ),

    Difference = as.numeric(
        predicted_probabilities -
        observed_probabilities
    )
)

cat("\nOBSERVED VS PREDICTED PROBABILITIES:\n")

print(
    probability_comparison,
    row.names = FALSE
)

# ============================================================
# SAVE RESULTS
# ============================================================

dir.create(
    "results",
    showWarnings = FALSE
)

write.csv(
    results_A,
    "results/M2_I20_specification_A_coefficients.csv",
    row.names = FALSE
)

write.csv(
    covariance_A,
    "results/M2_I20_specification_A_covariance.csv",
    row.names = TRUE
)

write.csv(
    probability_comparison,
    "results/M2_I20_specification_A_probability_comparison.csv",
    row.names = FALSE
)

# Preserve respondent-level predicted probabilities

prediction_results_A <- data.frame(

    shedid = df_train$shedid,

    Observed = df_train$I20,

    P_less = probabilities_A[, "Less"],

    P_equal = probabilities_A[, "Equal"],

    P_more = probabilities_A[, "More"]
)

write.csv(
    prediction_results_A,
    "results/M2_I20_specification_A_predictions.csv",
    row.names = FALSE
)

# Preserve the fitted R model

saveRDS(
    fit_A,
    "results/M2_I20_specification_A_model.rds"
)

cat("\nSpecification A results saved successfully.\n")


# ============================================================
# SPECIFICATION B - ESTIMATION
# ============================================================

formula_B <- reformulate(
    features_B,
    response = "I20"
)

cat("\nModel formula - Specification B:\n")
print(formula_B)

# Check design matrix rank

X_B <- model.matrix(
    formula_B,
    data = df_train
)

stopifnot(
    qr(X_B)$rank == ncol(X_B)
)

# Estimate Specification B

fit_B <- svyolr(
    formula = formula_B,
    design = design,
    method = "logistic",
    na.action = na.fail,
    control = list(
        maxit = 1000,
        reltol = 1e-12
    )
)

cat("\nM2 - Specification B:\n")

print(summary(fit_B))

# ============================================================
# SPECIFICATION B - STATISTICAL INFERENCE
# ============================================================

beta_B <- fit_B$coefficients

thresholds_B <- fit_B$zeta

theta_B <- c(beta_B, thresholds_B)

covariance_B <- vcov(fit_B)

covariance_B <- covariance_B[
    names(theta_B),
    names(theta_B),
    drop = FALSE
]

stopifnot(
    length(beta_B) == 32,
    length(thresholds_B) == 2,
    length(theta_B) == 34,
    all(dim(covariance_B) == c(34, 34)),
    all(is.finite(theta_B)),
    all(is.finite(covariance_B)),
    all(diag(covariance_B) > 0)
)

# Robust standard errors

robust_se_B <- sqrt(diag(covariance_B))

# Wald statistics

wald_z_B <- theta_B / robust_se_B

# Two-sided p-values

p_values_B <- 2 * pnorm(-abs(wald_z_B))

# Construct results table

results_B <- data.frame(

    Variable = names(theta_B),

    Parameter_type = c(
        rep("Coefficient", length(beta_B)),
        rep("Threshold", length(thresholds_B))
    ),

    Coefficient = unname(theta_B),

    Robust_SE = unname(robust_se_B),

    Wald_z = unname(wald_z_B),

    P_value = unname(p_values_B),

    CI_lower = unname(
        theta_B - qnorm(0.975) * robust_se_B
    ),

    CI_upper = unname(
        theta_B + qnorm(0.975) * robust_se_B
    ),

    Odds_ratio = c(
        unname(exp(beta_B)),
        rep(NA_real_, length(thresholds_B))
    )
)

cat("\nCOMPLETE PARAMETER ESTIMATES - SPECIFICATION B:\n")

print(
    results_B,
    row.names = FALSE,
    digits = 6
)

cat("\nESTIMATED THRESHOLDS - SPECIFICATION B:\n")

print(thresholds_B)

cat("\nFINANCIAL RISK TOLERANCE - FL0:\n")

print(
    results_B[results_B$Variable == "FL0", ],
    row.names = FALSE
)


# ============================================================
# SPECIFICATION B - NUMERICAL VALIDATION
# ============================================================

cat("\nOptimisation convergence code:\n")
print(fit_B$convergence)

cat("\nOptimisation evaluations:\n")
print(fit_B$niter)

cat("\nThreshold ordering:\n")
print(diff(thresholds_B) > 0)

# Predicted category probabilities

probabilities_B <- as.matrix(
    predict(
        fit_B,
        newdata = df_train,
        type = "probs"
    )
)

probabilities_B <- probabilities_B[
    , levels(df_train$I20),
    drop = FALSE
]

max_probability_error_B <- max(
    abs(rowSums(probabilities_B) - 1)
)

cat("\nProbability matrix dimensions:\n")
print(dim(probabilities_B))

cat("\nMaximum probability summation error:\n")
print(max_probability_error_B)

cat("\nMinimum predicted probability:\n")
print(min(probabilities_B))

cat("\nMaximum predicted probability:\n")
print(max(probabilities_B))

# Covariance matrix eigenvalues

eigenvalues_B <- eigen(
    covariance_B,
    symmetric = TRUE,
    only.values = TRUE
)$values

cat("\nMinimum covariance eigenvalue:\n")
print(min(eigenvalues_B))

# Validation checks

stopifnot(

    fit_B$convergence == 0,

    all(diff(thresholds_B) > 0),

    all(dim(probabilities_B) == c(10347, 3)),

    all(is.finite(probabilities_B)),

    all(probabilities_B >= 0),

    all(probabilities_B <= 1),

    max_probability_error_B < 1e-10,

    isSymmetric(covariance_B),

    all(eigenvalues_B > 0)
)

cat("\nSpecification B numerical validation passed.\n")


# ============================================================
# SPECIFICATION B - PROBABILITY COMPARISON
# ============================================================

predicted_probabilities_B <- colSums(
    probabilities_B * df_train$weight
) / sum(df_train$weight)

probability_comparison_B <- data.frame(

    Category = levels(df_train$I20),

    Observed = as.numeric(
        observed_probabilities
    ),

    Predicted = as.numeric(
        predicted_probabilities_B
    ),

    Difference = as.numeric(
        predicted_probabilities_B -
        observed_probabilities
    )
)

cat("\nOBSERVED VS PREDICTED - SPECIFICATION B:\n")

print(
    probability_comparison_B,
    row.names = FALSE
)

# ============================================================
# SAVE SPECIFICATION B RESULTS
# ============================================================

write.csv(
    results_B,
    "results/M2_I20_specification_B_coefficients.csv",
    row.names = FALSE
)

write.csv(
    covariance_B,
    "results/M2_I20_specification_B_covariance.csv",
    row.names = TRUE
)

write.csv(
    probability_comparison_B,
    "results/M2_I20_specification_B_probability_comparison.csv",
    row.names = FALSE
)

prediction_results_B <- data.frame(

    shedid = df_train$shedid,

    Observed = df_train$I20,

    P_less = probabilities_B[, "Less"],

    P_equal = probabilities_B[, "Equal"],

    P_more = probabilities_B[, "More"]
)

write.csv(
    prediction_results_B,
    "results/M2_I20_specification_B_predictions.csv",
    row.names = FALSE
)

saveRDS(
    fit_B,
    "results/M2_I20_specification_B_model.rds"
)

cat("\nSpecification B results saved successfully.\n")


# ============================================================
# PROPORTIONAL ODDS DIAGNOSTICS
# ============================================================

# Recover the original ordinal codes

ordinal_codes <- as.integer(df_train$I20)

# First cumulative comparison:
# Equal or More versus Less

stack_1 <- df_train

stack_1$cut2 <- 0L

stack_1$higher <- as.integer(
    ordinal_codes > 1
)

# Second cumulative comparison:
# More versus Less or Equal

stack_2 <- df_train

stack_2$cut2 <- 1L

stack_2$higher <- as.integer(
    ordinal_codes > 2
)

# Combine the two cumulative comparisons

stacked_data <- rbind(
    stack_1,
    stack_2
)

rownames(stacked_data) <- NULL

# Validate stacked dataset

stopifnot(
    nrow(stacked_data) == 20694,
    length(unique(stacked_data$shedid)) == 10347,
    all(table(stacked_data$shedid) == 2),
    all(stacked_data$higher %in% c(0, 1))
)

cat("\nSTACKED DATASET:\n")

print(dim(stacked_data))

cat("\nCumulative binary outcomes:\n")

print(
    table(
        stacked_data$cut2,
        stacked_data$higher
    )
)

# Survey design accounting for within-respondent
# dependence between cumulative outcomes

stacked_design <- svydesign(
    ids = ~shedid,
    weights = ~weight,
    data = stacked_data
)

cat("\nStacked survey design:\n")

print(stacked_design)


# ============================================================
# PROPORTIONAL ODDS WALD TEST FUNCTION
# ============================================================

test_proportional_odds <- function(
    features,
    specification
) {

    # Construct model with threshold-specific slopes

    formula_PO <- as.formula(
        paste0(
            "higher ~ cut2 * (",
            paste(features, collapse = " + "),
            ")"
        )
    )

    # Estimate survey-weighted binary logistic model

    fit_PO <- svyglm(
        formula_PO,
        design = stacked_design,
        family = quasibinomial(
            link = "logit"
        ),
        na.action = na.fail,
        control = glm.control(
            maxit = 200,
            epsilon = 1e-10
        )
    )

    # Extract parameters and robust covariance

    coefficients <- coef(fit_PO)

    covariance <- vcov(fit_PO)

    stopifnot(
        isTRUE(fit_PO$converged),
        length(coefficients) ==
            2 * length(features) + 2,
        all(is.finite(coefficients)),
        all(is.finite(covariance))
    )

    # Identify interaction coefficients

    interaction_names <- paste0(
        "cut2:",
        features
    )

    stopifnot(
        all(features %in% names(coefficients)),
        all(interaction_names %in%
            names(coefficients))
    )

    # First cumulative comparison

    beta_1 <- coefficients[features]

    # Difference between cumulative slopes

    lambda <- coefficients[
        interaction_names
    ]

    # Second cumulative comparison

    beta_2 <- unname(beta_1) +
              unname(lambda)

    # Covariance of the slope differences

    V_lambda <- covariance[
        interaction_names,
        interaction_names,
        drop = FALSE
    ]

    stopifnot(
        all(diag(V_lambda) > 0),
        isSymmetric(V_lambda)
    )

    # --------------------------------------------------------
    # Global Wald test
    # --------------------------------------------------------

    W <- as.numeric(
        crossprod(
            lambda,
            solve(V_lambda, lambda)
        )
    )

    df <- length(lambda)

    global_p <- pchisq(
        W,
        df = df,
        lower.tail = FALSE
    )

    global_results <- data.frame(

        Specification = specification,

        Wald_statistic = W,

        Degrees_of_freedom = df,

        P_value = global_p
    )

    # --------------------------------------------------------
    # Individual coefficient tests
    # --------------------------------------------------------

    robust_se <- sqrt(
        diag(V_lambda)
    )

    z <- lambda / robust_se

    p_values <- 2 * pnorm(-abs(z))

    individual_results <- data.frame(

        Specification = specification,

        Variable = features,

        Beta_comparison_1 = unname(beta_1),

        Beta_comparison_2 = unname(beta_2),

        Difference = unname(lambda),

        Robust_SE_difference = unname(
            robust_se
        ),

        Wald_z = unname(z),

        P_value = unname(p_values),

        P_value_Holm = unname(
            p.adjust(
                p_values,
                method = "holm"
            )
        ),

        CI_lower = unname(
            lambda - qnorm(0.975) * robust_se
        ),

        CI_upper = unname(
            lambda + qnorm(0.975) * robust_se
        )
    )

    return(
        list(
            model = fit_PO,
            global = global_results,
            individual = individual_results
        )
    )
}


# ============================================================
# EXECUTE PROPORTIONAL ODDS DIAGNOSTICS
# ============================================================

PO_A <- test_proportional_odds(
    features_A,
    "A"
)

PO_B <- test_proportional_odds(
    features_B,
    "B"
)

# Combine global test results

PO_global <- rbind(
    PO_A$global,
    PO_B$global
)

# Combine individual test results

PO_individual <- rbind(
    PO_A$individual,
    PO_B$individual
)

cat("\nGLOBAL PROPORTIONAL ODDS TESTS:\n")

print(
    PO_global,
    row.names = FALSE
)

cat("\nINDIVIDUAL TESTS - SPECIFICATION A:\n")

print(
    PO_A$individual,
    row.names = FALSE,
    digits = 6
)

cat("\nINDIVIDUAL TESTS - SPECIFICATION B:\n")

print(
    PO_B$individual,
    row.names = FALSE,
    digits = 6
)

cat("\nPROPORTIONAL ODDS TEST FOR FL0:\n")

print(
    subset(
        PO_B$individual,
        Variable == "FL0"
    ),
    row.names = FALSE
)


# ============================================================
# SAVE PROPORTIONAL ODDS DIAGNOSTICS
# ============================================================

write.csv(
    PO_global,
    "results/M2_I20_PO_global_tests.csv",
    row.names = FALSE
)

write.csv(
    PO_individual,
    "results/M2_I20_PO_individual_tests.csv",
    row.names = FALSE
)

saveRDS(
    PO_A$model,
    "results/M2_I20_PO_specification_A_model.rds"
)

saveRDS(
    PO_B$model,
    "results/M2_I20_PO_specification_B_model.rds"
)

cat("\nProportional odds diagnostics saved successfully.\n")