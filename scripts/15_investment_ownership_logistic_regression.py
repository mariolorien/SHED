"""M3: survey-weighted binary logit (K21_c), specifications A and B.
Run from SHED_Research using the existing Python environment (shed).
Unpenalised weighted Bernoulli likelihood; independent-observation HC0
sandwich as in M1. Training partition only; no test predictions or tuning.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm
import statsmodels.api as sm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path('results'); FIG = Path('figures')
OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
PREFIX = 'M3_K21_c_'
GROUPS = {
    'ppeduc5': ['ppeduc5_1','ppeduc5_3','ppeduc5_4','ppeduc5_5'],
    'ppinc7': ['ppinc7_1','ppinc7_2','ppinc7_3','ppinc7_5','ppinc7_6','ppinc7_7'],
    'ppemploy': ['ppemploy_2','ppemploy_3'],
    'ppmarit5': ['ppmarit5_2','ppmarit5_3','ppmarit5_4','ppmarit5_5'],
    'pprent': ['pprent_2','pprent_3'], 'I9': ['I9_2','I9_3'],
    'I21_a': ['I21_a_1','I21_a_3'],
    'ppethm': ['ppethm_2','ppethm_3','ppethm_4','ppethm_5']}
A = ['ppage','pphhsize','ppkid017','ppgender','D1I'] + [v for g in GROUPS.values() for v in g]
B = A + ['FL0']
LABELS = dict(zip(B, [
    'Age: +1 year','Household size: +1 member','Children: +1 (household size fixed)',
    'Female vs male','Retired vs not retired','No high school diploma vs high school',
    'Some college/associate vs high school','Bachelor vs high school','Master+ vs high school',
    'Income <$10k vs $50-75k','Income $10-25k vs $50-75k','Income $25-50k vs $50-75k',
    'Income $75-100k vs $50-75k','Income $100-150k vs $50-75k','Income $150k+ vs $50-75k',
    'Part-time vs full-time','Not working vs full-time','Widowed vs married','Divorced vs married',
    'Separated vs married','Never married vs married','Renting vs ownership','Rent-free vs ownership',
    'Occasionally varying income vs stable','Often varying income vs stable',
    'Income decreased vs unchanged','Income increased vs unchanged',
    'Black non-Hispanic vs White non-Hispanic','Other non-Hispanic vs White non-Hispanic',
    'Hispanic vs White non-Hispanic','Multiracial non-Hispanic vs White non-Hispanic',
    'Financial risk tolerance: +1 point']))
UPPER = {'ppage':98,'pphhsize':12,'ppkid017':9,'FL0':10}
Z95 = norm.ppf(.975)

def save(frame, name, **kwargs):
    frame.to_csv(OUT / (PREFIX + name + '.csv'), index=False, **kwargs)

def matrix(d, features):
    return np.column_stack((np.ones(len(d)), d[features].to_numpy(dtype=float)))

def standardise(X, w, beta):
    p = expit(X @ beta)
    wn = w / w.sum()
    return float(wn @ p), X.T @ (wn * p * (1-p))

def check_gradient(X0, X1, w, beta, gradient):
    # Check every coefficient of the actual contrast function, not just FL0.
    # Scale perturbations to avoid excessively changing age/size logits.
    errs = []
    for j in range(len(beta)):
        h = 1e-5 / max(1., np.max(np.abs(X0[:,j])), np.max(np.abs(X1[:,j])))
        bp = beta.copy(); bm = beta.copy(); bp[j] += h; bm[j] -= h
        def value(b):
            return float((w/w.sum()) @ (expit(X1 @ b) - expit(X0 @ b)))
        numeric = (value(bp) - value(bm))/(2*h)
        errs.append(abs(numeric - gradient[j]))
    return max(errs)

def infer(value, grad, cov):
    variance = float(grad @ cov @ grad)
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError('Nonpositive or invalid delta-method variance')
    se = np.sqrt(variance)
    return se, value/se, 2*norm.sf(abs(value/se)), value-Z95*se, value+Z95*se

def make_contrast(df, v):
    eligible = np.ones(len(df), dtype=bool)
    if v in UPPER:
        eligible = df[v].to_numpy() < UPPER[v]
        if v == 'ppkid017':
            eligible &= (df[v].to_numpy()+1 < df.pphhsize.to_numpy())
    d0 = df.loc[eligible].copy(); d1 = d0.copy()
    if v in UPPER:
        d1[v] = d0[v]+1; kind = 'Average one-unit increase'
    elif v in ('ppgender','D1I'):
        d0[v] = 0; d1[v] = 1; kind = 'Binary 0 to 1'
    else:
        group = next(g for g in GROUPS.values() if v in g)
        d0[group] = 0; d1[group] = 0; d1[v] = 1; kind = 'Category versus reference'
    assert len(d0)>0
    return d0,d1,kind

def fit(df, features, spec):
    y = df.K21_c.to_numpy(dtype=float); w = df.weight.to_numpy(dtype=float)
    X = matrix(df, features); n,k = X.shape
    names = ['const']+features
    assert np.linalg.matrix_rank(X)==k
    # Frequency-weight argument is used ONLY to solve the weighted score.
    # Do not use the model's frequency-weight inference.
    model = sm.GLM(y, X, family=sm.families.Binomial(), freq_weights=w)
    res = model.fit(maxiter=200, tol=1e-10)
    beta = np.asarray(res.params); p = expit(X@beta)
    score = X.T @ (w*(y-p))
    H = X.T @ (X*(w*p*(1-p))[:,None])
    bread = np.linalg.solve(H, np.eye(k))
    S = X*(w*(y-p))[:,None]
    V = bread @ (S.T@S) @ bread.T; V=(V+V.T)/2
    # Cross-check the covariance under a change in weight normalization.
    wn=w/w.sum(); Hn=X.T@(X*(wn*p*(1-p))[:,None]); Bn=np.linalg.solve(Hn,np.eye(k))
    Sn=X*(wn*(y-p))[:,None]; Vn=Bn@(Sn.T@Sn)@Bn.T
    eig=float(np.linalg.eigvalsh(V).min()); heig=float(np.linalg.eigvalsh(H).min())
    obs=float(np.average(y,weights=w)); pred=float(np.average(p,weights=w))
    loss=float(np.average(np.logaddexp(0,X@beta)-y*(X@beta),weights=w))
    checks=dict(Specification=spec,N=n,Parameters=k,Converged=bool(res.converged),
        IRLS_iterations=res.fit_history['iteration'],Max_abs_score=float(np.max(np.abs(score))),
        Minimum_information_eigenvalue=heig,Minimum_covariance_eigenvalue=eig,
        Covariance_weight_scale_error=float(np.max(np.abs(V-Vn))),
        Minimum_probability=float(p.min()),Maximum_probability=float(p.max()),
        Observed_weighted_probability=obs,Predicted_weighted_probability=pred,
        Aggregate_probability_error=abs(obs-pred),Training_log_loss=loss,
        Training_Brier=float(np.average((y-p)**2,weights=w)))
    assert res.converged and np.isfinite(beta).all() and np.isfinite(V).all()
    assert checks['Max_abs_score']<1e-6 and eig>0 and heig>0
    assert checks['Covariance_weight_scale_error']<1e-8 and abs(obs-pred)<1e-9
    assert (p>0).all() and (p<1).all()
    se=np.sqrt(np.diag(V)); z=beta/se; lo=beta-Z95*se; hi=beta+Z95*se
    coef=pd.DataFrame(dict(Variable=names,Coefficient=beta,Robust_SE=se,Wald_z=z,
        P_value=2*norm.sf(np.abs(z)),CI_lower=lo,CI_upper=hi,Odds_ratio=np.exp(beta),
        OR_CI_lower=np.exp(lo),OR_CI_upper=np.exp(hi)))
    apc=[]; grad_error=0.
    for v in features:
        d0,d1,kind=make_contrast(df,v); wc=d0.weight.to_numpy(float)
        X0=matrix(d0,features); X1=matrix(d1,features)
        p0,g0=standardise(X0,wc,beta); p1,g1=standardise(X1,wc,beta)
        d=p1-p0; g=g1-g0; s,zv,pv,l,h=infer(d,g,V)
        # Numerical check on a fixed eligible subset of up to 200 rows.
        ii=slice(0,200); _,ga=standardise(X0[ii],wc[ii],beta); _,gb=standardise(X1[ii],wc[ii],beta)
        grad_error=max(grad_error,check_gradient(X0[ii],X1[ii],wc[ii],beta,gb-ga))
        apc.append(dict(Specification=spec,Variable=v,Comparison=LABELS[v],Contrast_type=kind,
            N_eligible=len(d0),Eligible_weight_share=wc.sum()/w.sum(),P0=p0,P1=p1,
            Effect_pp=100*d,Robust_SE_pp=100*s,Wald_z=zv,P_value=pv,CI_lower_pp=100*l,CI_upper_pp=100*h))
    checks['Max_APC_gradient_error']=grad_error
    assert grad_error<1e-6
    checks['Validation_passed']=True
    save(coef,f'specification_{spec}_coefficients')
    pd.DataFrame(V,index=names,columns=names).rename_axis('Variable').to_csv(OUT/(PREFIX+f'specification_{spec}_covariance.csv'))
    save(pd.DataFrame(dict(shedid=df.shedid,Observed=y.astype(int),Probability=p)),f'specification_{spec}_predictions')
    # Portable fitted parameters for later inference/prediction; no pickle needed.
    np.savez_compressed(OUT/(PREFIX+f'specification_{spec}_model.npz'),beta=beta,covariance=V,features=np.array(features))
    print(f'Specification {spec}: {k} parameters, {checks["IRLS_iterations"]} iterations; max score={checks["Max_abs_score"]:.3g}; log loss={loss:.9f}')
    return coef,pd.DataFrame(apc),checks,beta,V

def figures(coef, apc, curve):
    # Coefficients in original log-odds units; reference lines at zero.
    fig, ax=plt.subplots(figsize=(9,12))
    order=B; pos=np.arange(len(order))
    for spec,offset in [('A',-.13),('B',.13)]:
        t=coef[spec].set_index('Variable').reindex(order)
        ok=t.Coefficient.notna(); q=t.loc[ok]
        ax.errorbar(q.Coefficient,pos[ok]+offset,xerr=[q.Coefficient-q.CI_lower,q.CI_upper-q.Coefficient],fmt='o',capsize=2,label=f'Specification {spec}',ms=3.5)
    ax.axvline(0,color='0.5',ls='--',lw=.8); ax.set_yticks(pos,[LABELS[v] for v in order]); ax.invert_yaxis()
    ax.set_xlabel('Log-odds coefficient (95% robust CI)'); ax.legend(); fig.tight_layout()
    for ext in ('pdf','png'): fig.savefig(FIG/(PREFIX+'coefficient_comparison.'+ext),dpi=300,bbox_inches='tight')
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.4)); x=curve.FL0.to_numpy(); p=100*curve.Probability.to_numpy()
    ax.plot(x,p,marker='o'); ax.fill_between(x,100*curve.CI_lower.to_numpy(),100*curve.CI_upper.to_numpy(),alpha=.18)
    ax.set(xlabel='Financial risk tolerance (FL0)',ylabel='Adjusted investment ownership probability (%)',xticks=range(11)); fig.tight_layout()
    for ext in ('pdf','png'): fig.savefig(FIG/(PREFIX+'FL0_adjusted_probabilities.'+ext),dpi=300,bbox_inches='tight')
    plt.close(fig)

def main():
    print('Working directory:',Path.cwd())
    print('statsmodels:',sm.__version__)
    data=pd.read_csv('data/SHED_2025_encoded.csv'); part=pd.read_csv('data/SHED_2025_partitions.csv')
    assert data.shedid.is_unique and part.shedid.is_unique and set(data.shedid)==set(part.shedid)
    ids=part.loc[part.partition.eq('train'),'shedid']; df=data.set_index('shedid').loc[ids].reset_index()
    assert len(df)==10347 and np.array_equal(df.shedid.to_numpy(),ids.to_numpy())
    assert len(A)==31 and len(B)==32 and df[B+['K21_c','weight']].notna().all().all()
    assert np.isfinite(df[B+['K21_c','weight']].to_numpy(float)).all() and (df.weight>0).all()
    assert set(df.K21_c)=={0,1} and df.K21_c.value_counts().to_dict()=={0:6373,1:3974}
    assert df.FL0.between(0,10).all() and df.ppgender.isin([0,1]).all() and df.D1I.isin([0,1]).all()
    assert (df.ppkid017<df.pphhsize).all()
    for g in GROUPS.values(): assert df[g].isin([0,1]).all().all() and (df[g].sum(axis=1)<=1).all()
    print('Training observations:',len(df),'Outcome counts:',df.K21_c.value_counts().sort_index().to_dict())
    coefs={}; apcs={}; validation=[]
    for s,f in [('A',A),('B',B)]:
        coefs[s],apcs[s],v,beta,V=fit(df,f,s); validation.append(v)
    val=pd.DataFrame(validation); save(val,'validation')
    ca=coefs['A'].merge(coefs['B'],on='Variable',how='outer',suffixes=('_A','_B'),sort=False)
    ca['Difference_B_minus_A']=ca.Coefficient_B-ca.Coefficient_A
    save(ca,'specification_comparison')
    all_apc=pd.concat(apcs.values(),ignore_index=True); save(all_apc,'average_marginal_effects')
    ac=apcs['A'].drop(columns='Specification').merge(apcs['B'].drop(columns='Specification'),on=['Variable','Comparison','Contrast_type'],how='outer',suffixes=('_A','_B'),sort=False)
    ac['Difference_B_minus_A_pp']=ac.Effect_pp_B-ac.Effect_pp_A; save(ac,'marginal_effects_comparison')
    # FL0 adjusted predictions standardised over the full training sample.
    curve=[]; w=df.weight.to_numpy(float)
    for r in range(11):
        d=df.copy(); d['FL0']=r; p,g=standardise(matrix(d,B),w,beta)
        se,_,_,_,_=infer(p,g,V)
        # Pointwise intervals on logit scale for bounded probability intervals.
        logit=np.log(p/(1-p)); se_logit=se/(p*(1-p))
        curve.append(dict(FL0=r,N=len(d),Probability=p,Robust_SE=se,CI_lower=expit(logit-Z95*se_logit),CI_upper=expit(logit+Z95*se_logit)))
    curve=pd.DataFrame(curve); save(curve,'FL0_adjusted_probabilities')
    print('\nVALIDATION\n',val.to_string(index=False))
    print('\nFL0 COEFFICIENT\n',coefs['B'].query('Variable == "FL0"').to_string(index=False))
    print('\nFL0 AVERAGE PROBABILITY CONTRAST\n',apcs['B'].query('Variable == "FL0"').to_string(index=False))
    print('\nADJUSTED PROBABILITIES AT 0, 5, 10\n',curve[curve.FL0.isin([0,5,10])].to_string(index=False))
    figures(coefs,apcs,curve)
    print('Results:',OUT.resolve(),'Figures:',FIG.resolve())
    print('Training only; no test predictions or test evaluation.')

if __name__=='__main__': main()
