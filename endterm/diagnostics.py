"""Supplementary diagnostics; core five-method rubric experiment remains unchanged."""
import time
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.stats import spearmanr
from methodology import solve, loss, metrics, output_difference, test_gaps

def sampling_diagnostics(idx, weights, m, d):
    """Draw-level and aggregate unique-row ESS; retained array bytes, not peak RSS."""
    if idx is None:
        return dict(unique_rows=np.nan, ess_draws=np.nan, ess_unique=np.nan,
                    max_weight=np.nan, weight_p95=np.nan, summary_bytes=8*m*(d+1))
    idx, weights = np.asarray(idx), np.asarray(weights)
    assert len(idx) == len(weights) == m and np.all(weights > 0)
    _, inverse = np.unique(idx, return_inverse=True)
    aggregate = np.bincount(inverse, weights=weights)
    ess_draws = weights.sum()**2 / np.dot(weights, weights)
    ess_unique = aggregate.sum()**2 / np.dot(aggregate, aggregate)
    return dict(unique_rows=len(aggregate), ess_draws=ess_draws, ess_unique=ess_unique,
                max_weight=float(weights.max()), weight_p95=float(np.quantile(weights,.95)),
                summary_bytes=8*m*(d+2))

def uniform_replacement(A,b,A_te,b_te,x_star,opt,sizes,reps):
    """Supplementary matched replacement mechanism, not an additional required method."""
    n,d=A.shape
    rows=[]
    for m in sizes:
        for r in range(reps):
            rng=np.random.default_rng(np.random.SeedSequence([42, m, r, 812]))
            t0=time.perf_counter()
            idx=rng.choice(n,m,replace=True)
            As,bs,w=A[idx],b[idx],np.full(m,n/m)
            t_build=time.perf_counter()-t0
            t0=time.perf_counter()
            y=solve(As,bs,w)
            t_train=time.perf_counter()-t0
            rmse,r2=metrics(A_te,b_te,y)
            gm,gr,gs=test_gaps(A_te,b_te,y,opt,n,x_star)
            rows.append(dict(method="uniform with replacement",m=m,rep=r,t_build=t_build,
                             t_train=t_train,t_total=t_build+t_train,test_rmse=rmse,test_r2=r2,
                             gap_train=max(loss(A,b,y)/opt-1,0.0),gap_test=gm,gap_test_raw=gr,
                             gap_test_same_split=gs,param_diff=output_difference(A_te,x_star,y),
                             **sampling_diagnostics(idx,w,m,d)))
    return pd.DataFrame(rows)

def pareto_table(frame):
    """Descriptive test frontier only; never use it to tune a setting."""
    frame=frame[["method","m","test_rmse","t_total"]].copy().reset_index(drop=True)
    values=frame[["test_rmse","t_total"]].to_numpy()
    assert np.isfinite(values).all()
    weak=(values[:,None,:]<=values[None,:,:]).all(axis=2)
    strict=(values[:,None,:]<values[None,:,:]).any(axis=2)
    frame["dominated"]=(weak&strict).any(axis=0)
    return frame.sort_values(["t_total","test_rmse"]).reset_index(drop=True)

def sensitivity_leverage(A,b,s):
    """Compare empirical scores to exact augmented leverage; no change to sampling."""
    D=np.c_[A,b]
    U,singular,_=np.linalg.svd(D,full_matrices=False)
    rank=int(np.sum(singular > np.finfo(float).eps*max(D.shape)*singular[0]))
    lev=np.sum(U[:,:rank]**2,axis=1)
    assert np.isclose(lev.sum(),rank,rtol=1e-8)
    q=s/s.sum()
    normalized=lev/lev.sum()
    k=max(1,len(s)//100)
    # Stable index tie-break for reproducible diagnostic.
    top_s=set(np.argsort(-q,kind="stable")[:k])
    top_l=set(np.argsort(-normalized,kind="stable")[:k])
    rho=spearmanr(q,normalized).statistic
    stats=pd.DataFrame([{"augmented_rank":rank,"sum_leverage":lev.sum(),
                         "empirical_S":s.sum(),"spearman_rho":rho,
                         "top_1pct_overlap_fraction":len(top_s&top_l)/k,
                         "rows_empirical_below_leverage":int(np.sum(s+1e-12<lev)),
                         "max_leverage":lev.max(),"max_empirical":s.max()}])
    return stats,pd.DataFrame({"empirical_probability":q,"leverage_probability":normalized,
                               "empirical_score":s,"augmented_leverage":lev})

def sufficient_statistics(A,b):
    """Compact exact quadratic objective; normal equations can lose precision."""
    G=A.T@A
    h=A.T@b
    c=float(b@b)
    eigen,V=eigh(G,check_finite=True)
    # Gram formation squares condition number; discard unstable directions explicitly.
    tol=np.finfo(float).eps*max(A.shape)*max(eigen[-1],0.)
    keep=eigen>tol
    if not keep.any():
        raise ValueError("Degenerate Gram matrix")
    x=V[:,keep]@((V[:,keep].T@h)/eigen[keep])
    return x,G,h,c,int(keep.sum())

def nonlinear_year(A,b,A_te,b_te,names):
    """Predeclared cubic-year OLS comparator, not used for sketching/size selection."""
    if "year" not in names:
        return None
    i=names.index("year")+1
    def expand(X):
        yr=X[:,i]
        return np.c_[X,yr**2,yr**3]
    return metrics(expand(A_te),b_te,solve(expand(A),b))
