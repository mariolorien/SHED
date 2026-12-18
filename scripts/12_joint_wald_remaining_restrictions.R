# ============================================================
# M2 - JOINT WALD TESTS OF REMAINING PROPORTIONAL ODDS RESTRICTIONS
# Run from SHED_Research in the shed-r environment.
# Reuse the saved unrestricted stacked survey-weighted logit fits.
# No model refitting, test-data access or changes to previous outputs.
# ============================================================
options(digits = 15, warn = 1)
suppressPackageStartupMessages(library(survey))
cat("Working directory:", getwd(), "\n")
cat("survey version:", as.character(packageVersion("survey")), "\n")

# 1. Input models and groups ----------------------------------
model_paths <- c(
    A = "results/M2_I20_PO_specification_A_model.rds",
    B = "results/M2_I20_PO_specification_B_model.rds"
)
if (!all(file.exists(model_paths))) {
    stop("Missing saved unrestricted diagnostic model(s): ",
         paste(model_paths[!file.exists(model_paths)], collapse = ", "),
         ". Run the original proportional odds diagnostic section first.")
}

# Ten socioeconomic constructs retaining common slopes in PPO.
groups <- list(
    ppage    = "ppage",
    pphhsize = "pphhsize",
    ppkid017 = "ppkid017",
    ppgender = "ppgender",
    D1I      = "D1I",
    ppeduc5  = c("ppeduc5_1", "ppeduc5_3", "ppeduc5_4", "ppeduc5_5"),
    ppemploy = c("ppemploy_2", "ppemploy_3"),
    ppmarit5 = c("ppmarit5_2", "ppmarit5_3", "ppmarit5_4", "ppmarit5_5"),
    pprent   = c("pprent_2", "pprent_3"),
    ppethm   = c("ppethm_2", "ppethm_3", "ppethm_4", "ppethm_5")
)
labels <- c(ppage = "Age", pphhsize = "Household size",
            ppkid017 = "Number of children", ppgender = "Gender",
            D1I = "Retirement", ppeduc5 = "Education",
            ppemploy = "Employment status", ppmarit5 = "Marital status",
            pprent = "Housing tenure", ppethm = "Ethnicity")
remaining <- unlist(groups, use.names = FALSE)
relaxed <- c("ppinc7_1", "ppinc7_2", "ppinc7_3", "ppinc7_5",
             "ppinc7_6", "ppinc7_7", "I9_2", "I9_3", "I21_a_1", "I21_a_3")
stopifnot(length(groups) == 10L, length(remaining) == 21L,
          length(relaxed) == 10L, !anyDuplicated(c(remaining, relaxed)))

# 2. Wald function -------------------------------------------
# Interactions cut2:feature measure slope 2 minus slope 1.
# Use the full survey covariance submatrix, not just its diagonal.
wald_test <- function(b, V, features, group, spec) {
    terms <- paste0("cut2:", features)
    stopifnot(all(terms %in% names(b)), !anyDuplicated(terms))
    d <- b[terms]
    S <- V[terms, terms, drop = FALSE]
    stopifnot(all(is.finite(S)), isSymmetric(S, tol = 1e-10))
    S <- (S + t(S)) / 2
    # Cholesky factorisation verifies positive definiteness.
    R <- chol(S)
    z <- forwardsolve(t(R), unname(d))
    W <- sum(z^2)
    data.frame(Specification = spec, Group = group,
               DF = length(d), Wald_statistic = W,
               P_value = pchisq(W, df = length(d), lower.tail = FALSE),
               Max_abs_slope_difference = max(abs(d)),
               stringsAsFactors = FALSE)
}

# 3. Run all tests for one saved model ------------------------
run_tests <- function(spec) {
    fit <- readRDS(model_paths[[spec]])
    features <- c(remaining, relaxed, if (spec == "B") "FL0")
    b <- coef(fit)
    V <- vcov(fit)
    expected <- c("(Intercept)", "cut2", features, paste0("cut2:", features))
    stopifnot(inherits(fit, "svyglm"), isTRUE(fit$converged),
              length(fitted(fit)) == 20694L,
              length(b) == 2L * length(features) + 2L,
              setequal(names(b), expected), all(is.finite(b)),
              all(names(b) %in% rownames(V)), all(names(b) %in% colnames(V)))
    V <- V[names(b), names(b), drop = FALSE]
    stopifnot(all(is.finite(V)), isSymmetric(V, tol = 1e-10))
    cat("\nSpecification", spec, ":", length(fitted(fit)),
        "stacked rows;", length(b), "diagnostic parameters\n")

    # Family of ten socioeconomic tests; FL0 is a separate planned check.
    tab <- do.call(rbind, lapply(names(groups), function(g)
        wald_test(b, V, groups[[g]], g, spec)))
    tab$Construct <- unname(labels[tab$Group])
    tab$P_value_Holm <- p.adjust(tab$P_value, method = "holm")
    tab$Reject_Holm_5pct <- tab$P_value_Holm < 0.05
    tab <- tab[, c("Specification", "Group", "Construct", "DF", "Wald_statistic",
                   "P_value", "P_value_Holm", "Reject_Holm_5pct",
                   "Max_abs_slope_difference")]

    # Omnibus checks, for comparison with earlier diagnostics.
    omnibus <- rbind(
        wald_test(b, V, features, "All slopes (original PO)", spec),
        wald_test(b, V, relaxed, "Income-related slopes", spec),
        wald_test(b, V, remaining, "Remaining socioeconomic slopes", spec)
    )
    if (spec == "B") {
        omnibus <- rbind(omnibus,
            wald_test(b, V, c(remaining, "FL0"), "All remaining slopes incl. FL0", spec),
            wald_test(b, V, "FL0", "FL0 (planned separate check)", spec))
    }
    omnibus$Reject_nominal_5pct <- omnibus$P_value < 0.05

    # Individual slope differences provide context for group-level results.
    # Individual p-values and confidence intervals below are nominal.
    detail_features <- c(remaining, if (spec == "B") "FL0")
    group_names <- c(rep(names(groups), lengths(groups)), if (spec == "B") "FL0")
    t <- paste0("cut2:", detail_features)
    d <- unname(b[t])
    se <- sqrt(unname(diag(V[t, t, drop = FALSE])))
    stopifnot(all(is.finite(se)), all(se > 0))
    beta1 <- unname(b[detail_features])
    detail <- data.frame(Specification = spec, Group = group_names,
                         Variable = detail_features,
                         Beta_comparison_1 = beta1,
                         Beta_comparison_2 = beta1 + d,
                         Difference = d, Robust_SE_difference = se,
                         P_value_nominal = 2 * pnorm(-abs(d / se)),
                         CI_lower_nominal = d - qnorm(.975) * se,
                         CI_upper_nominal = d + qnorm(.975) * se,
                         Ratio_of_cumulative_ORs = exp(d))
    list(groups = tab, omnibus = omnibus, details = detail)
}

A <- run_tests("A")
B <- run_tests("B")
joint <- rbind(A$groups, B$groups)
omnibus <- rbind(A$omnibus, B$omnibus)
details <- rbind(A$details, B$details)
stopifnot(nrow(joint) == 20L, nrow(details) == 43L)

# 4. Compare A and B without selecting a model automatically --
comparison <- merge(A$groups, B$groups, by = c("Group", "Construct", "DF"),
                    suffixes = c("_A", "_B"), sort = FALSE)
comparison <- comparison[match(names(groups), comparison$Group), ]
comparison <- comparison[, c("Group", "Construct", "DF",
    "Wald_statistic_A", "Wald_statistic_B", "P_value_A", "P_value_B",
    "P_value_Holm_A", "P_value_Holm_B", "Reject_Holm_5pct_A",
    "Reject_Holm_5pct_B", "Max_abs_slope_difference_A", "Max_abs_slope_difference_B")]
comparison$Reject_in_both <- comparison$Reject_Holm_5pct_A & comparison$Reject_Holm_5pct_B
comparison$Reject_in_either <- comparison$Reject_Holm_5pct_A | comparison$Reject_Holm_5pct_B

cat("\nJOINT TESTS BY SOCIOECONOMIC CONSTRUCT\n")
print(joint, row.names = FALSE)
cat("\nOMNIBUS TESTS AND SEPARATE FL0 CHECK\n")
print(omnibus, row.names = FALSE)
cat("\nA/B COMPARISON\n")
print(comparison[, c("Group", "DF", "P_value_Holm_A", "P_value_Holm_B",
                     "Reject_in_both", "Reject_in_either")], row.names = FALSE)
cat("\nIndividual differences for groups rejected in either specification\n")
print(details[details$Group %in% comparison$Group[comparison$Reject_in_either] |
                  details$Group == "FL0", ], row.names = FALSE)

# 5. Save separate outputs; earlier PO and PPO results unchanged.
out <- "results/M2_I20_PPO_remaining_"
write.csv(joint, paste0(out, "joint_tests.csv"), row.names = FALSE)
write.csv(omnibus, paste0(out, "omnibus_tests.csv"), row.names = FALSE)
write.csv(details, paste0(out, "individual_slopes.csv"), row.names = FALSE)
write.csv(comparison, paste0(out, "AB_comparison.csv"), row.names = FALSE)
cat("\nJoint Wald diagnostics saved successfully.\n")
cat("No new models fitted. No reserved test observations accessed.\n")
cat("Review the group results before choosing additional restrictions to relax.\n")
