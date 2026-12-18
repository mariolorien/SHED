# ============================================================
# M2 - PARTIAL PROPORTIONAL ODDS (PPO), SPECIFICATIONS A AND B
# Revision 2: coefficient-based initialisation and error call stack.
# Run from the root of SHED_Research in the shed-r environment.
# Existing PO scripts and outputs are not modified.
# ============================================================

options(digits = 15, warn = 1)
required <- c("survey", "VGAM", "svyVGAM")
missing <- required[!vapply(required, requireNamespace,
                            logical(1), quietly = TRUE)]
if (length(missing)) stop("Install missing R packages: ",
                          paste(missing, collapse = ", "))
suppressPackageStartupMessages({
    library(survey)
    library(VGAM)
    library(svyVGAM)
})
cat("Working directory:", getwd(), "\n")
print(sapply(required, function(p) as.character(packageVersion(p))))

# 1. Reconstruct the existing training sample -----------------
input <- c("data/SHED_2025_encoded.csv",
           "data/SHED_2025_partitions.csv")
stopifnot(all(file.exists(input)))
dir.create("results", showWarnings = FALSE)
output <- "results/M2_I20_PPO_"
data <- read.csv(input[1])
partitions <- read.csv(input[2])
stopifnot(!anyDuplicated(data$shedid),
          !anyDuplicated(partitions$shedid),
          setequal(data$shedid, partitions$shedid))
ids <- partitions$shedid[partitions$partition == "train"]
df <- data[match(ids, data$shedid), , drop = FALSE]
rownames(df) <- NULL
stopifnot(nrow(df) == 10347L, identical(df$shedid, ids),
          all(df$I20 %in% 1:3), !anyNA(df$I20))
df$I20 <- ordered(df$I20, levels = 1:3,
                  labels = c("Less", "Equal", "More"))
features_A <- c("ppage", "pphhsize", "ppkid017", "ppgender", "D1I",
                "ppeduc5_1", "ppeduc5_3", "ppeduc5_4", "ppeduc5_5",
                "ppinc7_1", "ppinc7_2", "ppinc7_3", "ppinc7_5",
                "ppinc7_6", "ppinc7_7", "ppemploy_2", "ppemploy_3",
                "ppmarit5_2", "ppmarit5_3", "ppmarit5_4", "ppmarit5_5",
                "pprent_2", "pprent_3", "I9_2", "I9_3", "I21_a_1",
                "I21_a_3", "ppethm_2", "ppethm_3", "ppethm_4", "ppethm_5")
features_B <- c(features_A, "FL0")
stopifnot(length(features_A) == 31L, length(features_B) == 32L,
          all(c(features_B, "weight") %in% names(df)),
          all(complete.cases(df[, c(features_B, "weight")])),
          all(vapply(df[, features_B], function(x) is.numeric(x) &&
                        all(is.finite(x)), logical(1))),
          all(is.finite(df$weight)), all(df$weight > 0))
w <- df$weight
n <- nrow(df)
y <- as.integer(df$I20)
design <- survey::svydesign(ids = ~1, weights = ~weight, data = df)
cat("Training observations:", n, "\n")
print(table(df$I20))

# Predefined candidate groups: relax all dummy slopes within each
# of the three income-related categorical constructs in BOTH models.
groups <- list(
    ppinc7 = c("ppinc7_1", "ppinc7_2", "ppinc7_3", "ppinc7_5",
               "ppinc7_6", "ppinc7_7"),
    I9 = c("I9_2", "I9_3"),
    I21_a = c("I21_a_1", "I21_a_3")
)
np <- unlist(groups, use.names = FALSE)
stopifnot(length(np) == 10L)
for (g in groups) {
    Z <- as.matrix(df[, g, drop = FALSE])
    stopifnot(all(Z %in% 0:1), all(rowSums(Z) <= 1))
}

# 2. Joint Wald diagnostics using the full stacked binary models --
# Refit here so this script is independent of the earlier RDS files.
s1 <- df; s1$cut2 <- 0L; s1$higher <- as.integer(y > 1L)
s2 <- df; s2$cut2 <- 1L; s2$higher <- as.integer(y > 2L)
stacked <- rbind(s1, s2)
stack_design <- survey::svydesign(ids = ~shedid, weights = ~weight,
                                   data = stacked)
wald <- function(b, V, terms, label, spec) {
    stopifnot(all(terms %in% names(b)), !anyDuplicated(terms))
    d <- b[terms]
    S <- V[terms, terms, drop = FALSE]
    S <- (S + t(S))/2
    stopifnot(all(is.finite(S)), all(eigen(S, symmetric = TRUE,
                     only.values = TRUE)$values > 0))
    W <- as.numeric(crossprod(d, solve(S, d)))
    data.frame(Specification = spec, Group = label,
               Wald_statistic = W, DF = length(d),
               P_value = pchisq(W, length(d), lower.tail = FALSE))
}
interaction_terms <- function(f) paste0("cut2:", f)
run_joint <- function(features, spec) {
    f <- as.formula(paste0("higher ~ cut2 * (",
                           paste(features, collapse = " + "), ")"))
    m <- survey::svyglm(f, design = stack_design,
                         family = quasibinomial("logit"),
                         na.action = na.fail,
                         control = glm.control(maxit = 200, epsilon = 1e-10))
    b <- coef(m); V <- vcov(m)
    stopifnot(isTRUE(m$converged), length(b) == 2L * length(features) + 2L,
              all(is.finite(b)), all(is.finite(V)))
    tab <- do.call(rbind, lapply(names(groups), function(g)
        wald(b, V, interaction_terms(groups[[g]]), g, spec)))
    tab$P_value_Holm <- p.adjust(tab$P_value, method = "holm")
    common <- setdiff(features, np)
    residual <- wald(b, V, interaction_terms(common),
                     "Remaining common slopes (joint)", spec)
    residual$P_value_Holm <- NA_real_
    all_relaxed <- wald(b, V, interaction_terms(np),
                        "All income-related slopes (joint)", spec)
    all_relaxed$P_value_Holm <- NA_real_
    result <- rbind(tab, all_relaxed, residual)
    if ("FL0" %in% features) {
        fl <- wald(b, V, "cut2:FL0", "FL0 (planned individual check)", spec)
        fl$P_value_Holm <- NA_real_
        result <- rbind(result, fl)
    }
    result
}
joint <- rbind(run_joint(features_A, "A"), run_joint(features_B, "B"))
write.csv(joint, paste0(output, "joint_tests.csv"), row.names = FALSE)
cat("\nJOINT WALD DIAGNOSTICS\n"); print(joint, row.names = FALSE)
if (any(joint$P_value_Holm[!is.na(joint$P_value_Holm)] >= .05))
    warning("One or more candidate groups are not Holm-significant. Retaining the prespecified common A/B candidate for review.")
if (any(joint$P_value[joint$Group == "Remaining common slopes (joint)"] < .05))
    warning("Remaining common-slope restrictions are rejected in at least one specification. PPO candidate requires further review.")

# 3. Fit survey-weighted ordinal likelihoods (not stacked logits) --
# reverse=TRUE ensures positive slopes mean higher spending categories.
# Create a grid of ALL valid one-hot combinations of the relaxed terms.
# Common slopes cancel out of the difference of the two logits.
choices <- expand.grid(lapply(groups, function(g) 0:length(g)),
                       KEEP.OUT.ATTRS = FALSE)
Zgrid <- matrix(0, nrow(choices), length(np), dimnames = list(NULL, np))
for (g in names(groups)) {
    for (k in seq_along(groups[[g]]))
        Zgrid[, groups[[g]][k]] <- as.integer(choices[[g]] == k)
}
stopifnot(nrow(Zgrid) == 63L)

# Helper: evaluate log likelihood and probability diagnostics on training only.
# We compare weighted training log loss descriptively, not with a naive LR test.
loss <- function(P) {
    stopifnot(all(dim(P) == c(n, 3)), all(is.finite(P)),
              all(P >= 0), all(P <= 1), max(abs(rowSums(P)-1)) < 1e-8)
    p_obs <- P[cbind(seq_len(n), y)]
    stopifnot(all(p_obs > 0))
    -sum(w * log(p_obs))/sum(w)
}

run_ppo <- function(features, spec) {
    cat("\n============ PPO SPECIFICATION", spec, "============\n")
    prefix <- paste0(output, "specification_", spec, "_")
    common <- setdiff(features, np)
    f <- reformulate(features, response = "I20")
    X <- model.matrix(f, data = df)
    stopifnot(qr(X)$rank == ncol(X))
    # VGAM formula explicitly declares common slopes; intercepts are separate.
    par_formula <- as.formula(paste("TRUE ~ -1 +", paste(common, collapse = " + ")))
    fam <- VGAM::cumulative(link = "logitlink", reverse = TRUE,
                            parallel = par_formula)
    # Initialize the two cumulative logits at the already fitted PO solution.
    prior <- read.csv(paste0("results/M2_I20_specification_", spec,
                             "_coefficients.csv"), stringsAsFactors = FALSE)
    stopifnot(all(features %in% prior$Variable),
              sum(prior$Parameter_type == "Threshold") == 2L)
    initial_beta <- prior$Coefficient[match(features, prior$Variable)]
    initial_tau <- prior$Coefficient[match(c("Less|Equal", "Equal|More"),
                                          prior$Variable)]
    stopifnot(all(is.finite(initial_beta)), all(is.finite(initial_tau)),
              diff(initial_tau) > 0)
    # svy_vglm forwards ... to vglm. etastart is evaluated through
    # model.frame, which can fail when passed via ... ("..1" error).
    # Use coefstart instead: same initial PO coefficients and logits.
    # VGAM's free parameters follow model.matrix column order; common
    # terms have one coefficient and unconstrained terms have two.
    names(initial_beta) <- features
    initial_B <- rbind(-initial_tau,
                       cbind(initial_beta, initial_beta))
    rownames(initial_B) <- c("(Intercept)", features)
    initial_B <- initial_B[colnames(X), , drop = FALSE]
    start_list <- lapply(rownames(initial_B), function(nm) {
        if (nm %in% common) {
            setNames(initial_B[nm, 1], nm)
        } else {
            setNames(as.numeric(initial_B[nm, ]),
                     paste0(nm, ":", 1:2))
        }
    })
    coef_start <- do.call(c, start_list)
    stopifnot(length(coef_start) == length(features) + length(np) + 2L,
              all(is.finite(coef_start)))
    # Confirm the initial logits reproduce the PO solution.
    eta <- as.vector(as.matrix(df[, features]) %*% initial_beta)
    eta_start <- cbind(eta - initial_tau[1], eta - initial_tau[2])
    stopifnot(max(abs(X %*% initial_B - eta_start)) < 1e-8)
    cat("Initial coefficient vector length:", length(coef_start), "\n")
    maxit <- 250L
    fit_warnings <- character()
    fit <- withCallingHandlers(
        svyVGAM::svy_vglm(f, family = fam, design = design,
            coefstart = coef_start, maxit = maxit, epsilon = 1e-9,
            criterion = "coef", trace = FALSE),
        warning = function(e) {
            fit_warnings <<- c(fit_warnings, conditionMessage(e))
            message("PPO warning: ", conditionMessage(e))
            invokeRestart("muffleWarning")
        })
    raw <- fit$fit
    b <- coef(fit)
    V <- vcov(fit)[names(b), names(b), drop = FALSE]
    k <- length(features) + length(np) + 2L
    stopifnot(length(b) == k, all(is.finite(b)), all(is.finite(V)))
    V <- (V + t(V))/2
    # Explicitly verify the actual constraints and coefficient orientation.
    cm <- VGAM::constraints(raw)
    stopifnot(all(c("(Intercept)", features) %in% names(cm)))
    for (nm in common) stopifnot(all(dim(cm[[nm]]) == c(2,1)),
                                 max(abs(cm[[nm]] - 1)) < 1e-12)
    for (nm in c("(Intercept)", np))
        stopifnot(all(dim(cm[[nm]]) == c(2,2)),
                  max(abs(cm[[nm]] - diag(2))) < 1e-12)
    B <- coef(raw, matrix = TRUE)
    B <- B[colnames(X), , drop = FALSE]
    stopifnot(ncol(B) == 2L, all(is.finite(B)))
    # Map coefficient names to cumulative slopes, and verify against VGAM.
    # For each slope, L1/L2 transform the full robust covariance correctly.
    L1 <- L2 <- matrix(0, nrow(B), k, dimnames = list(rownames(B), names(b)))
    for (nm in rownames(B)) {
        if (nm %in% common) {
            stopifnot(nm %in% names(b))
            L1[nm,nm] <- L2[nm,nm] <- 1
        } else {
            a <- paste0(nm, ":1"); c2 <- paste0(nm, ":2")
            stopifnot(all(c(a,c2) %in% names(b)))
            L1[nm,a] <- 1; L2[nm,c2] <- 1
        }
    }
    stopifnot(max(abs(as.vector(L1 %*% b) - B[,1])) < 1e-8,
              max(abs(as.vector(L2 %*% b) - B[,2])) < 1e-8)
    eta_fit <- X %*% B
    Q <- plogis(eta_fit)
    P <- cbind(Less = 1-Q[,1], Equal = Q[,1]-Q[,2], More = Q[,2])
    # Cross-check with fitted VGAM probabilities, in original factor order.
    P_pkg <- as.matrix(fitted(raw))
    stopifnot(all(dim(P_pkg) == c(n,3)))
    package_error <- max(abs(P - P_pkg))
    gap <- eta_fit[,1] - eta_fit[,2]
    grid_gap <- B["(Intercept)",1] - B["(Intercept)",2] +
        as.vector(Zgrid %*% (B[np,1] - B[np,2]))
    grid <- cbind(choices, as.data.frame(Zgrid), Logit_gap = grid_gap,
                  Crossing = grid_gap <= 0)
    write.csv(grid, paste0(prefix,"support_check.csv"), row.names = FALSE)
    eig_min <- min(eigen(V, symmetric = TRUE, only.values = TRUE)$values)
    iterations <- raw@iter
    row_error <- max(abs(rowSums(P)-1))
    valid <- all(is.finite(P)) && all(P >= 0) && all(P <= 1) &&
             row_error < 1e-10 && is.finite(package_error) && package_error < 1e-8 &&
             min(gap) > 0 && min(grid_gap) > 0 && eig_min > 0 &&
             length(iterations) == 1L && iterations < maxit &&
             length(fit_warnings) == 0L
    checks <- data.frame(Specification = spec, N = n, Parameters = k,
        IRLS_iterations = iterations, Max_iterations = maxit,
        Warnings = length(fit_warnings), Minimum_covariance_eigenvalue = eig_min,
        Minimum_probability = min(P), Maximum_probability = max(P),
        Max_probability_sum_error = row_error, Max_VGAM_probability_error = package_error,
        Minimum_training_logit_gap = min(gap), Training_crossings = sum(gap <= 0),
        Support_combinations = nrow(Zgrid), Minimum_support_logit_gap = min(grid_gap),
        Support_crossings = sum(grid_gap <= 0), Validation_passed = valid)
    write.csv(checks, paste0(prefix,"validation.csv"), row.names = FALSE)
    writeLines(c("Captured fitting warnings:", fit_warnings), paste0(prefix,"warnings.txt"))
    cat("\nVALIDATION\n"); print(checks, row.names = FALSE)
    if (!valid) {
        warning("PPO ", spec, " failed strict validation. Do not interpret estimates; review diagnostics.")
        saveRDS(fit, paste0(prefix,"UNVALIDATED_model.rds"))
        return(list(validation = checks, comparison = NULL, slopes = NULL))
    }
    # Robust inference on the free parameters and both cumulative slopes.
    se <- sqrt(diag(V)); z <- b/se; q <- qnorm(.975)
    co <- data.frame(Variable = names(b), Coefficient = unname(b),
                     Robust_SE = unname(se), Wald_z = unname(z),
                     P_value = unname(2*pnorm(-abs(z))),
                     CI_lower = unname(b-q*se), CI_upper = unname(b+q*se))
    slope_se <- function(L) sqrt(pmax(0, rowSums((L %*% V) * L)))
    s1 <- slope_se(L1); s2 <- slope_se(L2)
    slopes <- data.frame(Variable = rownames(B),
        Parallel = rownames(B) %in% common,
        Beta_comparison_1 = B[,1], Robust_SE_1 = s1,
        P_value_1 = 2*pnorm(-abs(B[,1]/s1)), Odds_ratio_1 = exp(B[,1]),
        CI_lower_1 = B[,1]-q*s1, CI_upper_1 = B[,1]+q*s1,
        Beta_comparison_2 = B[,2], Robust_SE_2 = s2,
        P_value_2 = 2*pnorm(-abs(B[,2]/s2)), Odds_ratio_2 = exp(B[,2]),
        CI_lower_2 = B[,2]-q*s2, CI_upper_2 = B[,2]+q*s2,
        Difference = B[,2]-B[,1], Robust_SE_difference = slope_se(L2-L1),
        row.names = NULL)
    # Intercepts are minus thresholds at zero covariates, not slope odds ratios.
    slopes[slopes$Variable == "(Intercept)", c("Odds_ratio_1","Odds_ratio_2")] <- NA_real_
    observed <- as.vector(tapply(w, df$I20, sum))/sum(w)
    predicted <- colSums(P*w)/sum(w)
    prob <- data.frame(Category = levels(df$I20), Observed = observed,
                       Predicted = unname(predicted), Difference = unname(predicted)-observed)
    # Use same respondents/order when comparing with the PO model.
    old <- read.csv(paste0("results/M2_I20_specification_",spec,"_predictions.csv"))
    stopifnot(!anyDuplicated(old$shedid), setequal(old$shedid, df$shedid))
    old <- old[match(df$shedid, old$shedid),,drop=FALSE]
    stopifnot(identical(as.character(old$Observed), as.character(df$I20)))
    P_old <- as.matrix(old[,c("P_less","P_equal","P_more")])
    comparison <- data.frame(Specification = spec, PO_parameters = length(features)+2L,
        PPO_parameters = k, PO_training_log_loss = loss(P_old),
        PPO_training_log_loss = loss(P))
    comparison$Improvement <- comparison$PO_training_log_loss - comparison$PPO_training_log_loss
    if (comparison$Improvement < -1e-7) warning("PPO training objective worse than nested PO; investigate optimisation.")
    # All output names distinct from original PO estimates.
    write.csv(co, paste0(prefix,"coefficients.csv"), row.names = FALSE)
    write.csv(V, paste0(prefix,"covariance.csv"), row.names = TRUE)
    write.csv(slopes, paste0(prefix,"cumulative_slopes.csv"), row.names = FALSE)
    write.csv(prob, paste0(prefix,"probability_comparison.csv"), row.names = FALSE)
    write.csv(data.frame(shedid = df$shedid, Observed = df$I20,
                         P_less = P[,1], P_equal = P[,2], P_more = P[,3]),
              paste0(prefix,"predictions.csv"), row.names = FALSE)
    saveRDS(fit, paste0(prefix,"model.rds"))
    cat("\nCUMULATIVE SLOPES (including FL0 in B)\n")
    print(slopes[,c("Variable","Parallel","Beta_comparison_1","Robust_SE_1",
                    "Beta_comparison_2","Robust_SE_2")], row.names = FALSE)
    cat("\nOBSERVED VS PREDICTED\n"); print(prob, row.names = FALSE)
    cat("\nTRAINING LOG LOSS COMPARISON\n"); print(comparison, row.names = FALSE)
    list(validation = checks, comparison = comparison, slopes = slopes)
}

# 4. Estimate both candidates, capturing errors separately --------
# A failure in A does not prevent B from being attempted.
safe_fit <- function(features, spec) {
    trace_lines <- character()
    tryCatch(withCallingHandlers(run_ppo(features, spec),
        error = function(e) {
            trace_lines <<- vapply(sys.calls(), function(cl)
                substr(deparse(cl, width.cutoff = 100L)[1], 1, 200),
                character(1))
        }), error = function(e) {
        msg <- conditionMessage(e)
        writeLines(c(msg, "Call stack:", trace_lines),
                   paste0(output,"specification_",spec,"_ERROR.txt"))
        message("PPO ",spec," error: ",msg)
        NULL
    })
}
A <- safe_fit(features_A, "A")
B <- safe_fit(features_B, "B")
validations <- do.call(rbind, lapply(list(A,B), function(r) r$validation))
if (!is.null(validations))
    write.csv(validations, paste0(output,"validation.csv"), row.names = FALSE)
comparisons <- do.call(rbind, lapply(list(A,B), function(r) r$comparison))
if (!is.null(comparisons))
    write.csv(comparisons, paste0(output,"model_comparison.csv"), row.names = FALSE)
if (!is.null(A$slopes) && !is.null(B$slopes)) {
    ab <- merge(A$slopes, B$slopes, by = "Variable", all = TRUE,
                suffixes = c("_A","_B"), sort = FALSE)
    write.csv(ab, paste0(output,"AB_cumulative_slopes.csv"), row.names = FALSE)
    cat("\nFL0 - PARTIAL PROPORTIONAL ODDS\n")
    print(subset(B$slopes, Variable == "FL0"), row.names = FALSE)
}
cat("\nSESSION INFORMATION\n"); print(sessionInfo())
cat("\nOutput directory: ", normalizePath("results"), "\n", sep = "")
if (is.null(A) || is.null(B) || !isTRUE(A$validation$Validation_passed) ||
    !isTRUE(B$validation$Validation_passed))
    stop("At least one candidate did not pass validation. Review the execution log and diagnostic files.")
cat("\nBoth PPO candidate models passed numerical validation.\n")
cat("Review joint tests before treating either candidate as the final specification.\n")
