# ============================================================
# M2 - survey-weighted multinomial logit robustness, A and B
# Run from SHED_Research (shed-r). Base R only.
# Reference outcome: Less. Training sample only. No PPO refits.
# Weighted maximum pseudo-likelihood; independent-PSU sandwich
# with n/(n-1) correction (working design ids=~1, no strata/FPC).
# ============================================================
options(digits=15,warn=1)
cat('Working directory:',getwd(),'\n')
dir.create('results',showWarnings=FALSE)
dir.create('figures',showWarnings=FALSE)
out <- 'results/M2_I20_MNL_'
fig <- 'figures/M2_I20_MNL_'
# 1. Reconstruct original training partition ------------------
part <- read.csv('data/SHED_2025_partitions.csv')
data <- read.csv('data/SHED_2025_encoded.csv')
stopifnot(!anyDuplicated(data$shedid), !anyDuplicated(part$shedid),
          setequal(data$shedid, part$shedid))
ids <- part$shedid[part$partition == 'train']
df <- data[match(ids, data$shedid), , drop = FALSE]
rm(data)
rownames(df) <- NULL
n <- nrow(df)
w <- df$weight
cats <- c('Less', 'Equal', 'More')
stopifnot(n == 10347L, identical(df$shedid, ids),
          all(is.finite(w)), all(w > 0), all(df$I20 %in% 1:3),
          identical(as.integer(table(factor(df$I20, levels = 1:3))),
                    c(5346L, 3111L, 1890L)))

# Explicit group definitions, including the omitted reference level.
groups <- list(
    ppeduc5 = c('ppeduc5_1','ppeduc5_3','ppeduc5_4','ppeduc5_5'),
    ppinc7 = c('ppinc7_1','ppinc7_2','ppinc7_3','ppinc7_5','ppinc7_6','ppinc7_7'),
    ppemploy = c('ppemploy_2','ppemploy_3'),
    ppmarit5 = c('ppmarit5_2','ppmarit5_3','ppmarit5_4','ppmarit5_5'),
    pprent = c('pprent_2','pprent_3'),
    I9 = c('I9_2','I9_3'),
    I21_a = c('I21_a_1','I21_a_3'),
    ppethm = c('ppethm_2','ppethm_3','ppethm_4','ppethm_5'))
features_A <- c('ppage','pphhsize','ppkid017','ppgender','D1I',
                unlist(groups, use.names = FALSE))
features_B <- c(features_A,'FL0')
stopifnot(length(features_A) == 31L, length(features_B) == 32L,
          all(features_B %in% names(df)),
          all(vapply(df[,features_B], function(x) is.numeric(x) &&
                      all(is.finite(x)), logical(1))),
          all(df$ppgender %in% 0:1), all(df$D1I %in% 0:1),
          all(df$ppkid017 < df$pphhsize), all(df$FL0 %in% 0:10))
for (g in groups) {
    Z <- as.matrix(df[,g,drop=FALSE])
    stopifnot(all(Z %in% 0:1), all(rowSums(Z) <= 1))
}
cat('Training observations:', n, '\n')


# 2. Weighted multinomial likelihood and derivatives -----------------
# Parameter order: all Equal vs Less slopes/intercept, then More vs Less.
# Optimise on centered/scaled columns for numerical stability only.
# Transform the fitted coefficients and covariance back to original units.
make_X <- function(d,features) cbind('(Intercept)'=1,as.matrix(d[,features,drop=FALSE]))
Y <- outer(df$I20,1:3,'==')*1
colnames(Y) <- cats
softmax <- function(X,b) {
    p <- ncol(X)
    E <- cbind(0,X%*%matrix(b,nrow=p,ncol=2))
    mx <- pmax(E[,1],E[,2],E[,3])
    E <- E-mx
    L <- E-log(rowSums(exp(E)))
    P <- exp(L)
    colnames(P) <- colnames(L) <- cats
    list(P=P,logP=L)
}
# Negative average weighted log likelihood. Score and information
# use the same normalization. No regularisation or frequency-weight SEs.
objective <- function(b,X,Y,w,derivatives=TRUE) {
    a <- softmax(X,b); P <- a$P
    v <- -sum(w*rowSums(Y*a$logP))/sum(w)
    if (!derivatives) return(v)
    wn <- w/sum(w)
    R <- P[,2:3,drop=FALSE]-Y[,2:3,drop=FALSE]
    g <- as.vector(crossprod(X,R*wn))
    H22 <- crossprod(X,X*(wn*P[,2]*(1-P[,2])))
    H33 <- crossprod(X,X*(wn*P[,3]*(1-P[,3])))
    H23 <- crossprod(X,X*(-wn*P[,2]*P[,3]))
    H <- rbind(cbind(H22,H23),cbind(t(H23),H33))
    list(value=v,g=g,H=(H+t(H))/2,P=P,logP=a$logP)
}
check_derivatives <- function(b,X,Y,w) {
    a <- objective(b,X,Y,w)
    gn <- a$g*0; Hn <- a$H*0
    for (j in seq_along(b)) {
        h <- 1e-5*max(1,abs(b[j])); bp <- bm <- b
        bp[j] <- bp[j]+h; bm[j] <- bm[j]-h
        up <- objective(bp,X,Y,w); dn <- objective(bm,X,Y,w)
        gn[j] <- (up$value-dn$value)/(2*h)
        Hn[,j] <- (up$g-dn$g)/(2*h)
    }
    c(Score_derivative_error=max(abs(gn-a$g)),
      Hessian_derivative_error=max(abs(Hn-a$H)))
}
fit_mnl <- function(spec,features) {
    X <- make_X(df,features); p <- ncol(X)
    stopifnot(qr(X)$rank==p)
    mu <- colMeans(X[,-1,drop=FALSE]); sig <- apply(X[,-1,drop=FALSE],2,sd)
    stopifnot(all(is.finite(sig)),all(sig>0))
    T <- diag(c(1,1/sig)); T[1,-1] <- -mu/sig
    Z <- X%*%T
    q <- colSums(Y*w)/sum(w)
    b <- numeric(2*p); b[c(1,p+1)] <- log(q[2:3]/q[1])
    # Damped Newton with backtracking. Strictly convex negative log
    # likelihood at finite parameters when X has full column rank.
    converged <- FALSE; maxit <- 100L; tol <- 1e-10
    for (it in seq_len(maxit)) {
        a <- objective(b,Z,Y,w)
        if (max(abs(a$g))<tol) {converged <- TRUE; break}
        step <- as.vector(solve(a$H,a$g)); descent <- sum(a$g*step)
        stopifnot(is.finite(descent),descent>0)
        tstep <- 1; accepted <- FALSE
        for (ls in 0:40) {
            candidate <- b-tstep*step
            v <- objective(candidate,Z,Y,w,FALSE)
            if (is.finite(v) && v<=a$value-1e-4*tstep*descent+1e-15) {
                b <- candidate; accepted <- TRUE; break
            }
            tstep <- tstep/2
        }
        if (!accepted) stop('Newton line search failed for ',spec)
    }
    a <- objective(b,Z,Y,w)
    converged <- converged || max(abs(a$g))<tol
    stopifnot(converged,all(is.finite(b)),min(eigen(a$H,symmetric=TRUE,only.values=TRUE)$values)>0)
    # Independent observation scores; use normalized weights to match
    # the average information matrix, giving scale-invariant covariance.
    wn <- w/sum(w)
    S <- cbind(Z*(wn*(Y[,2]-a$P[,2])),Z*(wn*(Y[,3]-a$P[,3])))
    bread <- solve(a$H)
    Vz <- (n/(n-1))*bread%*%crossprod(S)%*%bread
    Vz <- (Vz+t(Vz))/2
    # Original-scale mapping, block diagonal for the two logits.
    M <- matrix(0,2*p,2*p); M[1:p,1:p] <- T; M[p+seq_len(p),p+seq_len(p)] <- T
    nm <- c(paste0('Equal:',colnames(X)),paste0('More:',colnames(X)))
    beta <- setNames(as.vector(M%*%b),nm)
    V <- M%*%Vz%*%t(M); V <- (V+t(V))/2; dimnames(V) <- list(nm,nm)
    raw <- softmax(X,beta)
    err <- max(abs(raw$P-a$P)); sumerr <- max(abs(rowSums(raw$P)-1))
    mineig <- min(eigen(V,symmetric=TRUE,only.values=TRUE)$values)
    stopifnot(err<1e-10,sumerr<1e-12,all(raw$P>0),all(raw$P<1),
              all(is.finite(V)),mineig>0)
    # Validate both score and Hessian numerically on a fixed training subset.
    ii <- seq_len(min(n,200L))
    dcheck <- check_derivatives(b,Z[ii,,drop=FALSE],Y[ii,,drop=FALSE],w[ii])
    stopifnot(max(dcheck)<1e-6)
    observed <- q; predicted <- colSums(raw$P*w)/sum(w)
    calibration_error <- max(abs(observed-predicted))
    stopifnot(calibration_error<1e-8)
    validation <- data.frame(Specification=spec,N=n,Parameters=length(beta),
        Newton_iterations=it,Converged=converged,Max_scaled_score=max(abs(a$g)),
        Min_information_eigenvalue=min(eigen(a$H,symmetric=TRUE,only.values=TRUE)$values),
        Min_covariance_eigenvalue=mineig,Min_probability=min(raw$P),Max_probability=max(raw$P),
        Max_probability_sum_error=sumerr,Max_parameter_mapping_error=err,
        Score_derivative_error=unname(dcheck[1]),Hessian_derivative_error=unname(dcheck[2]),
        Max_aggregate_probability_error=calibration_error,Training_log_loss=a$value)
    se <- sqrt(diag(V)); z <- beta/se; crit <- qnorm(.975)
    co <- data.frame(Specification=spec,Outcome=rep(c('Equal','More'),each=p),
        Variable=rep(colnames(X),2),Parameter=nm,Coefficient=unname(beta),
        Robust_SE=unname(se),Wald_z=unname(z),P_value=unname(2*pnorm(-abs(z))),
        CI_lower=unname(beta-crit*se),CI_upper=unname(beta+crit*se),
        Relative_risk_ratio=unname(exp(beta)),row.names=NULL)
    prefix <- paste0(out,'specification_',spec,'_')
    write.csv(co,paste0(prefix,'coefficients.csv'),row.names=FALSE)
    write.csv(V,paste0(prefix,'covariance.csv'))
    write.csv(data.frame(shedid=df$shedid,Observed=cats[df$I20],
        P_less=raw$P[,1],P_equal=raw$P[,2],P_more=raw$P[,3]),
        paste0(prefix,'predictions.csv'),row.names=FALSE)
    prob <- data.frame(Specification=spec,Category=cats,Observed=unname(observed),
        Predicted=unname(predicted),Difference=unname(predicted-observed))
    write.csv(prob,paste0(prefix,'probability_comparison.csv'),row.names=FALSE)
    m <- list(spec=spec,features=features,b=beta,V=V,validation=validation)
    saveRDS(m,paste0(prefix,'model.rds'))
    cat('\nMULTINOMIAL SPECIFICATION',spec,'\n'); print(validation,row.names=FALSE)
    m
}

# 3. Standardised probabilities and their analytic gradients ---------
# dP_k/db_j = P_k (1[k=j]-P_j) X, j=Equal,More.
calculate <- function(m,d,weights,b=m$b) {
    X <- make_X(d,m$features); P <- softmax(X,b)$P
    a <- weights/sum(weights)
    G <- do.call(rbind,lapply(1:3,function(k) {
        c(as.vector(crossprod(X,a*P[,k]*(as.numeric(k==2)-P[,2]))),
          as.vector(crossprod(X,a*P[,k]*(as.numeric(k==3)-P[,3]))))
    }))
    dimnames(G) <- list(cats,names(b))
    stopifnot(all(is.finite(P)),all(P>0),all(P<1),
              max(abs(rowSums(P)-1))<1e-12,max(abs(colSums(G)))<1e-10)
    list(mean=colSums(P*a),G=G,P=P,minprob=min(P))
}
check_gradient <- function(m,d,weights) {
    a <- calculate(m,d,weights); Gnum <- a$G*0
    for (j in seq_along(m$b)) {
        h <- 1e-6*max(1,abs(m$b[j])); bp <- bm <- m$b
        bp[j] <- bp[j]+h; bm[j] <- bm[j]-h
        Gnum[,j] <- (calculate(m,d,weights,bp)$mean-
                     calculate(m,d,weights,bm)$mean)/(2*h)
    }
    err <- max(abs(Gnum-a$G)); stopifnot(err<1e-5); err
}
se_delta <- function(G,V) {
    var <- rowSums((G%*%V)*G)
    stopifnot(all(is.finite(var)),all(var>=-1e-12)); sqrt(pmax(var,0))
}
# 4. Define contrasts for every encoded predictor --------------
# Categorical: reference to selected category, reset entire dummy group.
# Binary: 0 to 1. Numerical: each person's observed value to value+1,
# restricted to people below the established upper support bound.
# Children: also keep at least one adult when holding household size fixed.
labels <- c(ppage='Age: +1 year',pphhsize='Household size: +1 member',
    ppkid017='Children: +1 (household size fixed)',ppgender='Female vs male',
    D1I='Retired vs not retired',ppeduc5_1='No high school diploma vs high school',
    ppeduc5_3='Some college/associate vs high school',
    ppeduc5_4='Bachelor vs high school',ppeduc5_5='Master+ vs high school',
    ppinc7_1='Income <$10k vs $50-75k',ppinc7_2='Income $10-25k vs $50-75k',
    ppinc7_3='Income $25-50k vs $50-75k',ppinc7_5='Income $75-100k vs $50-75k',
    ppinc7_6='Income $100-150k vs $50-75k',ppinc7_7='Income $150k+ vs $50-75k',
    ppemploy_2='Part-time vs full-time',ppemploy_3='Not working vs full-time',
    ppmarit5_2='Widowed vs married',ppmarit5_3='Divorced vs married',
    ppmarit5_4='Separated vs married',ppmarit5_5='Never married vs married',
    pprent_2='Renting vs ownership',pprent_3='Rent-free vs ownership',
    I9_2='Occasionally varying income vs stable',I9_3='Often varying income vs stable',
    I21_a_1='Income decreased vs unchanged',I21_a_3='Income increased vs unchanged',
    ppethm_2='Black non-Hispanic vs White non-Hispanic',
    ppethm_3='Other non-Hispanic vs White non-Hispanic',
    ppethm_4='Hispanic vs White non-Hispanic',
    ppethm_5='Multiracial non-Hispanic vs White non-Hispanic',
    FL0='Financial risk tolerance: +1 point')
upper <- c(ppage=98,pphhsize=12,ppkid017=9,FL0=10)
stopifnot(setequal(names(labels),features_B))
construct <- function(v) {
    eligible <- rep(TRUE,n)
    if (v %in% names(upper)) {
        eligible <- df[[v]]<upper[[v]]
        if (v=='ppkid017') eligible <- eligible & (df$ppkid017+1<df$pphhsize)
    }
    d0 <- d1 <- df[eligible,,drop=FALSE]
    if (v %in% names(upper)) {
        d1[[v]] <- d0[[v]]+1
        type <- 'Average one-unit increase'
    } else if (v %in% c('ppgender','D1I')) {
        d0[[v]] <- 0; d1[[v]] <- 1
        type <- 'Binary 0 to 1'
    } else {
        hit <- names(groups)[vapply(groups,function(g) v %in% g,logical(1))]
        stopifnot(length(hit)==1L)
        g <- groups[[hit]]
        d0[,g] <- 0; d1[,g] <- 0; d1[[v]] <- 1
        type <- 'Category versus reference'
    }
    stopifnot(sum(eligible)>0)
    list(d0=d0,d1=d1,w=w[eligible],type=type)
}

contrast <- function(m,v) {
    x <- construct(v); a <- calculate(m,x$d0,x$w); b <- calculate(m,x$d1,x$w)
    delta <- b$mean-a$mean; G <- b$G-a$G; se <- se_delta(G,m$V)
    C <- G%*%m$V%*%t(G)
    stopifnot(abs(sum(delta))<1e-10,max(abs(colSums(G)))<1e-10,
              all(se>0),max(abs(rowSums(C)))<1e-10)
    z <- delta/se; crit <- qnorm(.975)
    data.frame(Specification=m$spec,Variable=v,Comparison=unname(labels[v]),
        Contrast_type=x$type,Category=cats,N_eligible=nrow(x$d0),
        Eligible_weight_share=sum(x$w)/sum(w),P0=unname(a$mean),P1=unname(b$mean),
        Effect_pp=100*unname(delta),Robust_SE_pp=100*unname(se),Wald_z=unname(z),
        P_value=unname(2*pnorm(-abs(z))),CI_lower_pp=100*unname(delta-crit*se),
        CI_upper_pp=100*unname(delta+crit*se),Min_probability=min(a$minprob,b$minprob),row.names=NULL)
}

# 5. Fit, validate and compare with the saved ordinal results ---------
A <- fit_mnl('A',features_A); B <- fit_mnl('B',features_B)
validation <- rbind(A$validation,B$validation)
stopifnot(identical(as.integer(validation$Parameters),c(64L,66L)))
ii <- seq_len(min(n,100L))
validation$Max_APC_gradient_error <- c(check_gradient(A,df[ii,,drop=FALSE],w[ii]),
                                       check_gradient(B,df[ii,,drop=FALSE],w[ii]))
results_A <- do.call(rbind,lapply(features_A,function(v) contrast(A,v)))
results_B <- do.call(rbind,lapply(features_B,function(v) contrast(B,v)))
stopifnot(nrow(results_A)==93L,nrow(results_B)==96L)
all_results <- rbind(results_A,results_B)
checks <- aggregate(Effect_pp~Specification+Variable,all_results,sum)
stopifnot(max(abs(checks$Effect_pp))<1e-8)
validation$Max_contrast_sum_error_pp <- vapply(c('A','B'),function(s)
    max(abs(checks$Effect_pp[checks$Specification==s])),numeric(1))
validation$Min_counterfactual_probability <- vapply(c('A','B'),function(s)
    min(all_results$Min_probability[all_results$Specification==s]),numeric(1))
write.csv(validation,paste0(out,'validation.csv'),row.names=FALSE)
write.csv(results_A,paste0(out,'APC_specification_A.csv'),row.names=FALSE)
write.csv(results_B,paste0(out,'APC_specification_B.csv'),row.names=FALSE)
compact <- function(a,b) {
    z <- merge(a[,c('Variable','Comparison','Category','Effect_pp','Robust_SE_pp',
                     'CI_lower_pp','CI_upper_pp','N_eligible')],
               b[,c('Variable','Comparison','Category','Effect_pp','Robust_SE_pp',
                     'CI_lower_pp','CI_upper_pp','N_eligible')],
               by=c('Variable','Comparison','Category'),all=TRUE,sort=FALSE,
               suffixes=c('_A','_B'))
    z <- z[order(match(z$Variable,features_B),match(z$Category,cats)),]
    z$Difference_B_minus_A_pp <- z$Effect_pp_B-z$Effect_pp_A
    z
}

write.csv(compact(results_A,results_B),paste0(out,'APC_AB_comparison.csv'),row.names=FALSE)
# Joint Wald test of FL0 in the two baseline-category logits.
nms <- c('Equal:FL0','More:FL0'); bb <- B$b[nms]; VV <- B$V[nms,nms,drop=FALSE]
W <- as.numeric(crossprod(bb,solve(VV,bb)))
wald <- data.frame(Specification='B',Variable='FL0',Wald_statistic=W,DF=2,
                   P_value=pchisq(W,2,lower.tail=FALSE))
write.csv(wald,paste0(out,'FL0_joint_Wald.csv'),row.names=FALSE)
# Compare the exact same counterfactual definitions with PPO, not logit slopes.
compare_ppo <- function(mnl,spec) {
    ppo <- read.csv(paste0('results/M2_I20_PPO_APC_specification_',spec,'.csv'))
    keys <- c('Specification','Variable','Comparison','Category')
    cols <- c(keys,'N_eligible','Eligible_weight_share','Effect_pp','Robust_SE_pp',
              'CI_lower_pp','CI_upper_pp','P_value')
    stopifnot(!anyDuplicated(ppo[keys]),!anyDuplicated(mnl[keys]))
    z <- merge(ppo[,cols],mnl[,cols],by=keys,sort=FALSE,suffixes=c('_PPO','_MNL'))
    stopifnot(nrow(z)==nrow(mnl),nrow(z)==nrow(ppo),
        all(z$N_eligible_PPO==z$N_eligible_MNL),
        max(abs(z$Eligible_weight_share_PPO-z$Eligible_weight_share_MNL))<1e-10)
    z$Difference_MNL_minus_PPO_pp <- z$Effect_pp_MNL-z$Effect_pp_PPO
    z[order(match(z$Variable,features_B),match(z$Category,cats)),]
}
robustness <- rbind(compare_ppo(results_A,'A'),compare_ppo(results_B,'B'))
write.csv(robustness,paste0(out,'PPO_APC_comparison.csv'),row.names=FALSE)
fl <- subset(robustness,Variable=='FL0')
write.csv(fl,paste0(out,'FL0_robustness.csv'),row.names=FALSE)
fitcomp <- read.csv('results/M2_I20_PPO_model_comparison.csv')
fitcomp <- fitcomp[match(c('A','B'),fitcomp$Specification),]
stopifnot(identical(as.character(fitcomp$Specification),c('A','B')))
fitcomp$MNL_parameters <- validation$Parameters
fitcomp$MNL_training_log_loss <- validation$Training_log_loss
fitcomp$PPO_minus_MNL_log_loss <- fitcomp$PPO_training_log_loss-fitcomp$MNL_training_log_loss
# PO/PPO and MNL are different families; this is descriptive training fit,
# not a likelihood-ratio test or evidence of out-of-sample performance.
write.csv(fitcomp,paste0(out,'model_comparison.csv'),row.names=FALSE)
# Standardised FL0 probabilities over the full training population.
risk_curve <- do.call(rbind,lapply(0:10,function(r) {
    d <- df; d$FL0 <- r; a <- calculate(B,d,w); se <- se_delta(a$G,B$V)
    p <- a$mean; se_logit <- se/(p*(1-p)); crit <- qnorm(.975)
    data.frame(FL0=r,Category=cats,N=n,Probability=unname(p),Robust_SE=unname(se),
        CI_lower=unname(plogis(qlogis(p)-crit*se_logit)),
        CI_upper=unname(plogis(qlogis(p)+crit*se_logit)),row.names=NULL)
}))
stopifnot(max(abs(tapply(risk_curve$Probability,risk_curve$FL0,sum)-1))<1e-10)
write.csv(risk_curve,paste0(out,'FL0_adjusted_probabilities.csv'),row.names=FALSE)
ppo_curve <- read.csv('results/M2_I20_PPO_APC_FL0_adjusted_probabilities.csv')
curvecomp <- merge(ppo_curve[,c('FL0','Category','N','Probability','CI_lower','CI_upper')],
    risk_curve,by=c('FL0','Category'),suffixes=c('_PPO','_MNL'))
stopifnot(nrow(curvecomp)==33L,all(curvecomp$N_PPO==n),all(curvecomp$N_MNL==n))
curvecomp$Difference_MNL_minus_PPO_pp <- 100*(curvecomp$Probability_MNL-curvecomp$Probability_PPO)
write.csv(curvecomp,paste0(out,'FL0_curve_comparison.csv'),row.names=FALSE)
cat('\nVALIDATION\n'); print(validation,row.names=FALSE)
cat('\nWEIGHTED TRAINING LOG LOSS\n'); print(fitcomp,row.names=FALSE)
cat('\nJOINT WALD TEST OF FL0\n'); print(wald,row.names=FALSE)
cat('\nFL0 PROBABILITY CONTRASTS (pp)\n')
print(fl[,c('Category','N_eligible_MNL','Effect_pp_PPO','Effect_pp_MNL',
            'CI_lower_pp_MNL','CI_upper_pp_MNL','P_value_MNL','Difference_MNL_minus_PPO_pp')],row.names=FALSE)
cat('\nSTANDARDISED PROBABILITIES AT FL0 = 0, 5, 10\n')
print(subset(curvecomp,FL0 %in% c(0,5,10))[,c('FL0','Category','Probability_PPO','Probability_MNL','Difference_MNL_minus_PPO_pp')],row.names=FALSE)
# 6. Robustness plot, pointwise intervals, no test of between-model difference.
plot_robustness <- function() {
    par(mar=c(4.5,8.5,1.2,1),las=1,bty='l')
    a <- fl[match(cats,fl$Category),]; yy <- 3:1
    lim <- range(c(0,a$CI_lower_pp_PPO,a$CI_upper_pp_PPO,a$CI_lower_pp_MNL,a$CI_upper_pp_MNL))
    pad <- max(diff(lim)*.08,.03)
    plot(NA,xlim=lim+c(-pad,pad),ylim=c(.35,3.55),yaxt='n',ylab='',
         xlab='Average probability contrast (percentage points)')
    axis(2,at=yy,labels=c('Less than income','Equal to income','More than income'),tick=FALSE)
    abline(v=0,col='grey60',lty=2)
    segments(a$CI_lower_pp_PPO,yy+.13,a$CI_upper_pp_PPO,yy+.13,col='#4477AA',lwd=2)
    points(a$Effect_pp_PPO,yy+.13,pch=16,col='#4477AA')
    segments(a$CI_lower_pp_MNL,yy-.13,a$CI_upper_pp_MNL,yy-.13,col='#CC6677',lwd=2)
    points(a$Effect_pp_MNL,yy-.13,pch=17,col='#CC6677')
    legend('bottomright',legend=c('PPO','Multinomial'),col=c('#4477AA','#CC6677'),
           pch=c(16,17),bty='n',cex=.85)
}
save_plot <- function(name,fun,width=7,height=4.6) {
    grDevices::pdf(paste0(fig,name,'.pdf'),width=width,height=height,
                   useDingbats=FALSE)
    tryCatch(fun(),finally=grDevices::dev.off())
    # Select a supported raster device (Mac quartz or cairo, if available).
    if (capabilities('cairo')) {
        grDevices::png(paste0(fig,name,'.png'),width=width,height=height,
                       units='in',res=300,type='cairo')
    } else if (capabilities('aqua')) {
        grDevices::png(paste0(fig,name,'.png'),width=width,height=height,
                       units='in',res=300,type='quartz')
    } else {
        grDevices::png(paste0(fig,name,'.png'),width=width,height=height,
                       units='in',res=300)
    }
    tryCatch(fun(),finally=grDevices::dev.off())
}

tryCatch(save_plot('FL0_robustness',plot_robustness,height=4),
         error=function(e) warning('Robustness plot: ',conditionMessage(e)))
cat('\nSESSION INFORMATION\n'); print(sessionInfo())
cat('\nNumerical outputs saved to:',normalizePath('results'),'\n')
cat('Only multinomial models fitted; previous PPO files unchanged. No held-out evaluation.\n')
