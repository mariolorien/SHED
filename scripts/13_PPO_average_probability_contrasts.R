# ============================================================
# M2 - PPO: AVERAGE PROBABILITY CONTRASTS, SPECIFICATIONS A/B
# Run from SHED_Research in shed-r. No new packages or refitting.
# Uses saved, validated PPO coefficients and survey covariances.
# All calculations use the established training sample only.
# ============================================================
options(digits = 15, warn = 1)
cat('Working directory:', getwd(), '\n')
stopifnot(file.exists('data/SHED_2025_encoded.csv'),
          file.exists('data/SHED_2025_partitions.csv'))
dir.create('results', showWarnings = FALSE)
dir.create('figures', showWarnings = FALSE)
out <- 'results/M2_I20_PPO_APC_'
fig <- 'figures/M2_I20_PPO_APC_'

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
np <- unlist(groups[c('ppinc7','I9','I21_a')], use.names = FALSE)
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

# 2. Load exact saved free parameters and covariance ------------
# In the previous script, reverse=TRUE gives logits of P(Y > j).
# Shared coefficients have a single name; nonparallel coefficients
# and intercepts have suffixes :1 and :2. Construct design matrices
# for each cumulative logit directly in this free-parameter space.
make_X <- function(d, features) {
    cbind('(Intercept)' = 1, as.matrix(d[,features,drop=FALSE]))
}
load_ppo <- function(spec, features) {
    prefix <- paste0('results/M2_I20_PPO_specification_',spec,'_')
    val <- read.csv(paste0(prefix,'validation.csv'))
    stopifnot(nrow(val)==1L, as.character(val$Specification)==spec,
              isTRUE(val$Validation_passed), val$N==n,
              val$Parameters==length(features)+12L,
              val$Training_crossings==0, val$Support_crossings==0)
    co <- read.csv(paste0(prefix,'coefficients.csv'), stringsAsFactors=FALSE)
    b <- setNames(co$Coefficient, co$Variable)
    V <- as.matrix(read.csv(paste0(prefix,'covariance.csv'), row.names=1,
                            check.names=FALSE))
    stopifnot(!anyDuplicated(names(b)), length(b)==val$Parameters,
              setequal(rownames(V), names(b)), setequal(colnames(V), names(b)),
              all(is.finite(b)), all(is.finite(V)))
    V <- V[names(b),names(b),drop=FALSE]
    stopifnot(max(abs(V-t(V))) < 1e-10,
              max(abs(sqrt(diag(V))-co$Robust_SE)) < 1e-9)
    V <- (V+t(V))/2
    stopifnot(min(eigen(V,symmetric=TRUE,only.values=TRUE)$values)>0)
    X <- make_X(df,features)
    L1 <- L2 <- matrix(0,ncol(X),length(b),
                       dimnames=list(colnames(X),names(b)))
    for (nm in colnames(X)) {
        if (nm %in% c('(Intercept)',np)) {
            nm1 <- paste0(nm,':1'); nm2 <- paste0(nm,':2')
            stopifnot(all(c(nm1,nm2) %in% names(b)))
            L1[nm,nm1] <- 1; L2[nm,nm2] <- 1
        } else {
            stopifnot(nm %in% names(b))
            L1[nm,nm] <- 1; L2[nm,nm] <- 1
        }
    }
    stopifnot(all(colSums(L1+L2)>0))
    # Independently verify coefficient mapping using saved cumulative slopes.
    sl <- read.csv(paste0(prefix,'cumulative_slopes.csv'))
    stopifnot(!anyDuplicated(sl$Variable),setequal(sl$Variable,rownames(L1)))
    sl <- sl[match(rownames(L1),sl$Variable),,drop=FALSE]
    stopifnot(max(abs(as.vector(L1%*%b)-sl$Beta_comparison_1))<1e-9,
              max(abs(as.vector(L2%*%b)-sl$Beta_comparison_2))<1e-9)
    list(spec=spec, features=features,b=b,V=V,L1=L1,L2=L2,prefix=prefix)
}

# 3. Probabilities and analytic gradients ----------------------
# q1 = P(Y>1), q2 = P(Y>2)
# p = (1-q1, q1-q2, q2)
# dq_j/db = q_j(1-q_j) Z_j, where Z_j maps the free parameters.
# Return weighted means and a 3 x k gradient matrix.
calculate <- function(m,d,weights, b=m$b) {
    X <- make_X(d,m$features)
    Z1 <- X %*% m$L1; Z2 <- X %*% m$L2
    eta1 <- as.vector(Z1%*%b); eta2 <- as.vector(Z2%*%b)
    q1 <- plogis(eta1); q2 <- plogis(eta2)
    P <- cbind(Less=1-q1,Equal=q1-q2,More=q2)
    stopifnot(length(weights)==nrow(P),all(is.finite(weights)),
              all(weights>0),all(is.finite(P)),all(eta1>eta2),
              all(P>=0),all(P<=1),max(abs(rowSums(P)-1))<1e-10)
    a <- weights/sum(weights)
    mu <- colSums(P*a)
    d1 <- as.vector(crossprod(Z1,a*q1*(1-q1)))
    d2 <- as.vector(crossprod(Z2,a*q2*(1-q2)))
    G <- rbind(Less=-d1,Equal=d1-d2,More=d2)
    colnames(G) <- names(b)
    stopifnot(abs(sum(mu)-1)<1e-10, max(abs(colSums(G)))<1e-10)
    list(mean=mu,G=G,P=P,gap=min(eta1-eta2))
}
# Check analytic gradients using central finite differences, independently
# of the delta method. Uses a fixed subset of the training rows only.
check_gradient <- function(m,d,weights) {
    a <- calculate(m,d,weights)
    Gnum <- a$G*0
    for (j in seq_along(m$b)) {
        h <- 1e-6*max(1,abs(m$b[j]))
        bp <- bm <- m$b; bp[j] <- bp[j]+h; bm[j] <- bm[j]-h
        Gnum[,j] <- (calculate(m,d,weights,bp)$mean-
                     calculate(m,d,weights,bm)$mean)/(2*h)
    }
    err <- max(abs(Gnum-a$G))
    stopifnot(err<1e-5)
    err
}
validate_baseline <- function(m) {
    a <- calculate(m,df,w)
    saved <- read.csv(paste0(m$prefix,'predictions.csv'))
    stopifnot(!anyDuplicated(saved$shedid),setequal(saved$shedid,df$shedid))
    saved <- saved[match(df$shedid,saved$shedid),,drop=FALSE]
    stopifnot(identical(as.character(saved$Observed),cats[df$I20]))
    error <- max(abs(a$P-as.matrix(saved[,c('P_less','P_equal','P_more')])))
    stopifnot(error<1e-8)
    ii <- seq_len(min(n,100L))
    grad_error <- check_gradient(m,df[ii,,drop=FALSE],w[ii])
    cat('Spec',m$spec,': saved probability error =',error,
        '; finite difference gradient error =',grad_error,'\n')
    data.frame(Specification=m$spec,N=n,Parameters=length(m$b),
               Max_saved_probability_error=error,Max_gradient_error=grad_error,
               Minimum_baseline_logit_gap=a$gap)
}
se_delta <- function(G,V) {
    var <- rowSums((G%*%V)*G)
    stopifnot(all(is.finite(var)),all(var>=-1e-12))
    sqrt(pmax(var,0))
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
    x <- construct(v)
    a <- calculate(m,x$d0,x$w); b <- calculate(m,x$d1,x$w)
    delta <- b$mean-a$mean
    G <- b$G-a$G
    se <- se_delta(G,m$V)
    stopifnot(abs(sum(delta))<1e-10,max(abs(colSums(G)))<1e-10,all(se>0))
    # Full joint covariance of category contrasts (singular by adding up).
    C <- G%*%m$V%*%t(G)
    stopifnot(max(abs(rowSums(C)))<1e-10)
    z <- delta/se; crit <- qnorm(.975)
    data.frame(Specification=m$spec,Variable=v,Comparison=unname(labels[v]),
        Contrast_type=x$type,Category=cats,N_eligible=nrow(x$d0),
        Eligible_weight_share=sum(x$w)/sum(w),
        P0=unname(a$mean),P1=unname(b$mean),Effect_pp=100*unname(delta),
        Robust_SE_pp=100*unname(se),Wald_z=unname(z),
        P_value=unname(2*pnorm(-abs(z))),
        CI_lower_pp=100*unname(delta-crit*se),
        CI_upper_pp=100*unname(delta+crit*se),
        Min_logit_gap=min(a$gap,b$gap),row.names=NULL)
}

# 5. Run A and B; save all contrasts and a compact comparison ---
A <- load_ppo('A',features_A); B <- load_ppo('B',features_B)
validation <- rbind(validate_baseline(A),validate_baseline(B))
results_A <- do.call(rbind,lapply(features_A,function(v) contrast(A,v)))
results_B <- do.call(rbind,lapply(features_B,function(v) contrast(B,v)))
stopifnot(nrow(results_A)==93L,nrow(results_B)==96L)
all_results <- rbind(results_A,results_B)
checks <- aggregate(Effect_pp~Specification+Variable,all_results,sum)
stopifnot(max(abs(checks$Effect_pp))<1e-8)
validation$Max_contrast_sum_error_pp <- vapply(c('A','B'),function(s)
    max(abs(checks$Effect_pp[checks$Specification==s])),numeric(1))
validation$Minimum_counterfactual_logit_gap <- vapply(c('A','B'),function(s)
    min(all_results$Min_logit_gap[all_results$Specification==s]),numeric(1))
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
comparison <- compact(results_A,results_B)
# B-A differences descriptive: no independent-model SE is calculated.
write.csv(validation,paste0(out,'validation.csv'),row.names=FALSE)
write.csv(results_A,paste0(out,'specification_A.csv'),row.names=FALSE)
write.csv(results_B,paste0(out,'specification_B.csv'),row.names=FALSE)
write.csv(comparison,paste0(out,'AB_comparison.csv'),row.names=FALSE)
fl <- subset(results_B,Variable=='FL0')
write.csv(fl,paste0(out,'FL0_contrasts.csv'),row.names=FALSE)
cat('\nFL0 AVERAGE ONE-POINT CONTRASTS (percentage points)\n')
print(fl[,c('Category','N_eligible','P0','P1','Effect_pp','Robust_SE_pp',
            'CI_lower_pp','CI_upper_pp','P_value')],row.names=FALSE)
cat('\nVALIDATION\n'); print(validation,row.names=FALSE)

# 6. Standardised probabilities at each FL0 score, 0 through 10 --
# All training respondents, regardless of observed FL0. This differs
# from the one-point contrast, which uses the eligible FL0<10 subset.
# Pointwise 95% delta-method bands; no simultaneous coverage claim.
risk_curve <- do.call(rbind,lapply(0:10,function(r) {
    d <- df; d$FL0 <- r
    a <- calculate(B,d,w)
    se <- se_delta(a$G,B$V)
    # Logit-scale delta intervals stay in [0,1].
    p <- a$mean
    stopifnot(all(p>0),all(p<1))
    se_logit <- se/(p*(1-p))
    data.frame(FL0=r,Category=cats,N=n,Probability=unname(p),
        Robust_SE=unname(se),CI_lower=unname(plogis(qlogis(p)-qnorm(.975)*se_logit)),
        CI_upper=unname(plogis(qlogis(p)+qnorm(.975)*se_logit)),
        Min_logit_gap=a$gap,row.names=NULL)
}))
stopifnot(max(abs(tapply(risk_curve$Probability,risk_curve$FL0,sum)-1))<1e-10)
write.csv(risk_curve,paste0(out,'FL0_adjusted_probabilities.csv'),row.names=FALSE)
cat('\nADJUSTED PROBABILITIES AT FL0 = 0, 5, 10\n')
print(subset(risk_curve,FL0 %in% c(0,5,10)),row.names=FALSE)

# 7. Figures (base R, vector PDF and 300-DPI PNG) ----------------
# All CSV files are saved before plotting. No additional packages.
colors <- c(Less='#4477AA',Equal='#666666',More='#CC6677')
plot_risk <- function() {
    par(mar=c(4.5,4.6,1.3,1),las=1,bty='l')
    plot(NA,xlim=c(0,10),ylim=range(100*c(risk_curve$CI_lower,risk_curve$CI_upper)),
         xlab='Financial risk tolerance (FL0)',ylab='Adjusted probability (%)',xaxt='n')
    axis(1,at=0:10)
    for (k in cats) {
        a <- risk_curve[risk_curve$Category==k,]
        polygon(c(a$FL0,rev(a$FL0)),100*c(a$CI_lower,rev(a$CI_upper)),
                col=adjustcolor(colors[k],alpha.f=.16),border=NA)
        lines(a$FL0,100*a$Probability,col=colors[k],lwd=2.2,type='b',pch=16,cex=.65)
    }
    legend('right',legend=c('Less than income','Equal to income','More than income'),
           col=colors[cats],lty=1,lwd=2,pch=16,bty='n',cex=.85)
}
plot_fl <- function() {
    par(mar=c(4.6,8.8,1.2,1),las=1,bty='l')
    a <- fl[match(cats,fl$Category),]
    yy <- 3:1
    lim <- range(c(0,a$CI_lower_pp,a$CI_upper_pp))
    pad <- max(diff(lim)*.07,.03)
    plot(a$Effect_pp,yy,xlim=lim+c(-pad,pad),ylim=c(.6,3.4),yaxt='n',
         xlab='Average probability contrast (percentage points)',ylab='',type='n')
    axis(2,at=yy,labels=c('Less than income','Equal to income','More than income'),tick=FALSE)
    abline(v=0,col='grey60',lty=2)
    segments(a$CI_lower_pp,yy,a$CI_upper_pp,yy,col=colors[cats],lwd=2)
    points(a$Effect_pp,yy,pch=19,col=colors[cats],cex=1.2)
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
tryCatch(save_plot('FL0_adjusted_probabilities',plot_risk),
         error=function(e) warning('Probability plot: ',conditionMessage(e)))
tryCatch(save_plot('FL0_contrasts',plot_fl,height=3.5),
         error=function(e) warning('Contrast plot: ',conditionMessage(e)))
cat('\nAll numerical contrast results saved to:',normalizePath('results'),'\n')
cat('Figures (if devices succeeded):',normalizePath('figures'),'\n')
cat('No models refitted; reserved test sample not evaluated.\n')
