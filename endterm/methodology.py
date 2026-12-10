"""Train-only preprocessing and validation for the end-term experiments.

All learned transforms are fitted on the supplied fit indices. Test rows are
transformed but never used to select categories, thresholds, or settings.
"""
import numpy as np
import pandas as pd
from scipy.linalg import qr

CATS = ("shape_group", "country_group", "month", "weekday", "us_state")
FLAGS = ("date_precise", "shape_missing", "nuforc_hoax")  # duplicate missingness/weekend flags omitted
QUALITY = ("date_precise", "time_ok", "duration_ok", "shape_missing", "nuforc_hoax",
           "hour_missing", "log10_duration_s_missing")
RARE_MIN = 1000
ROUGH_SIZE = 1000

def design(use, fit_mask, excluded=(), only=None):
    """Fit preprocessing on fit_mask, transform all rows in their original order."""
    fit_mask = np.asarray(fit_mask, dtype=bool)
    assert len(fit_mask) == len(use) and fit_mask.any()
    num = pd.DataFrame({
        "year": use["year"].astype(float),
        "day": use["day"].astype(float),
        "hour": use["hour"].astype(float),
        "log10_duration_s": np.log10(use["duration_seconds"].astype(float)),
    }, index=use.index)
    for c in ("hour", "log10_duration_s"):
        num[c + "_missing"] = num[c].isna().astype(float)
        median = num.loc[fit_mask, c].median()
        num[c] = num[c].fillna(float(median) if pd.notna(median) else 0.0)
    flags = use[list(FLAGS)].astype(float)
    cats = use[list(CATS[1:])].copy()
    counts = use.loc[fit_mask, "shape_clean"].value_counts()
    frequent = counts[counts >= RARE_MIN].index
    cats["shape_group"] = use["shape_clean"].where(use["shape_clean"].isin(frequent), "other")
    encoded = []
    for c in CATS:
        values = cats[c].astype("string").fillna("__missing__")
        frequencies = values.loc[fit_mask].value_counts()
        levels = sorted(frequencies.index.tolist())
        reference = sorted(frequencies[frequencies == frequencies.max()].index.tolist())[0]
        # Unknown levels map to the explicit training modal reference.
        values = values.where(values.isin(levels), reference)
        categorical = pd.Series(pd.Categorical(values, categories=[reference] + [v for v in levels if v != reference]), index=use.index)
        encoded.append(pd.get_dummies(categorical, prefix=c, dtype=float, drop_first=True))
    X = pd.concat([num, flags, *encoded], axis=1)
    if only is not None:
        X = X.loc[:, X.columns.isin(only)]
    if excluded:
        X = X.loc[:, ~X.columns.isin(excluded)]
    keep = X.loc[fit_mask].std(ddof=0) > 0
    X = X.loc[:, keep]
    arr = X.to_numpy(dtype=float)
    mu, sd = arr[fit_mask].mean(axis=0), arr[fit_mask].std(axis=0)
    Z = (arr - mu) / sd
    # Centering makes the intercept independent of the remaining columns.
    # A training-only pivoted QR removes residual dependencies (e.g. country/state).
    # Preserve original feature names/order for the ablation.
    if Z.shape[1]:
        _, R, piv = qr(Z[fit_mask], mode="economic", pivoting=True, check_finite=True)
        diag = np.abs(np.diag(R))
        tol = np.finfo(float).eps * max(Z[fit_mask].shape) * diag.max()
        selected = np.sort(piv[:int(np.sum(diag > tol))])
    else:
        selected = np.array([], dtype=int)
    A = np.c_[np.ones(len(X)), Z[:, selected]]
    assert np.isfinite(A).all(), "Non-finite features"
    assert np.linalg.matrix_rank(A[fit_mask]) == A.shape[1], "Non-identifiable training design"
    return A, X.columns[selected].tolist()

def solve(A, b, w=None):
    if w is not None:
        assert np.all(np.isfinite(w)) and np.all(w > 0)
        r = np.sqrt(w)
        A, b = A * r[:, None], b * r
    return np.linalg.lstsq(A, b, rcond=None)[0]

def loss(A, b, x):
    return float(np.sum((A @ x - b) ** 2))

def metrics(A, b, x):
    err = loss(A, b, x)
    denom = float(np.sum((b - b.mean()) ** 2))
    return float(np.sqrt(err / len(b))), float(1 - err / denom) if denom else float("nan")

def empirical_sensitivities(A, b, rng, opt):
    """Exactly the five-rough-fit empirical score from the assignment; not a proof of true sensitivity."""
    n = len(A)
    assert opt > 0
    s = np.zeros(n)
    alphas = []
    for _ in range(5):
        idx = rng.choice(n, min(ROUGH_SIZE, n), replace=False)
        xt = solve(A[idx], b[idx])
        f = (A @ xt - b) ** 2
        Ft = float(f.sum())
        assert Ft > 0
        alphas.append(Ft / opt)
        s = np.maximum(s, f / Ft + 1.0 / n)
    assert 2 - 1e-9 <= s.sum() <= 6 + 1e-9
    assert np.all(s > 0) and min(alphas) >= 1 - 1e-8
    return s, alphas

def coreset_sample(A, b, m, rng, s, return_indices=False):
    p = s / s.sum()
    idx = rng.choice(len(A), m, replace=True, p=p)
    result = (A[idx], b[idx], 1.0 / (m * p[idx]))
    return (*result, idx) if return_indices else result

def validation_size(A_fit, b_fit, A_val, b_val, sizes, reps=5, tolerance=0.01):
    """Choose smallest coreset size on internal validation, before test evaluation.
    If none meets the target, choose largest and disclose that the target was unmet.
    """
    x = solve(A_fit, b_fit)
    opt = loss(A_fit, b_fit, x)
    base, _ = metrics(A_val, b_val, x)
    assert base > 0, "Relative validation tolerance undefined at zero baseline RMSE"
    rows = []
    for m in sizes:
        for rep in range(reps):
            seeds = np.random.SeedSequence([42, 911, m, rep]).spawn(2)
            s, _ = empirical_sensitivities(A_fit, b_fit, np.random.default_rng(seeds[0]), opt)
            As, bs, w = coreset_sample(A_fit, b_fit, m, np.random.default_rng(seeds[1]), s)
            rmse, r2 = metrics(A_val, b_val, solve(As, bs, w))
            rows.append(dict(m=m, rep=rep, validation_rmse=rmse, validation_r2=r2,
                             full_validation_rmse=base, relative_change=rmse/base-1))
    frame = pd.DataFrame(rows)
    median = frame.groupby("m")["relative_change"].median()
    eligible = median[median <= tolerance]
    return int(eligible.index.min() if len(eligible) else max(sizes)), bool(len(eligible)), frame

def output_difference(A_test, x, y):
    pred = A_test @ x
    denom = np.linalg.norm(pred)
    assert denom > 0
    return float(np.linalg.norm(A_test @ (y - x)) / denom)

def test_gaps(A_test, b_test, y, opt, n_train, x_star):
    sse = loss(A_test, b_test, y)
    base_test = loss(A_test, b_test, x_star)
    # Primary F is mean squared loss so train and test sizes are comparable.
    # Raw SSE ratio follows the literal sum-loss interpretation, also retained.
    return (abs((sse / len(b_test)) / (opt / n_train) - 1),
            abs(sse / opt - 1), abs(sse / base_test - 1))

def ablation_table(A, b, A_eval, b_eval, names):
    cols = {name: i + 1 for i, name in enumerate(names)}
    groups = {
        "mean only": [0],
        "year only": [0] + ([cols["year"]] if "year" in cols else []),
        "without year": [0] + [i for name,i in cols.items() if name != "year"],
        "without year or quality flags": [0] + [i for name,i in cols.items() if name != "year" and name not in QUALITY],
        "all features": list(range(A.shape[1])),
    }
    rows = []
    for name, ids in groups.items():
        rmse, r2 = metrics(A_eval[:, ids], b_eval, solve(A[:, ids], b))
        rows.append({"model": name, "test RMSE": rmse, "test R2": r2})
    return pd.DataFrame(rows)

def ablation_from_raw(use, fit_mask, eval_mask, target):
    """Refit the independent feature basis for each predeclared ablation."""
    fit_mask, eval_mask = np.asarray(fit_mask,bool), np.asarray(eval_mask,bool)
    assert not (fit_mask & eval_mask).any()
    specs = [
        ("mean only", {"only":[]}),
        ("year only", {"only":["year"]}),
        ("without year", {"excluded":["year"]}),
        ("without year or quality flags", {"excluded":["year",*QUALITY]}),
        ("all features", {}),
    ]
    rows=[]
    for label,kwargs in specs:
        A, names = design(use,fit_mask,**kwargs)
        rmse,r2=metrics(A[eval_mask],target[eval_mask],solve(A[fit_mask],target[fit_mask]))
        rows.append({"model":label,"test RMSE":rmse,"test R2":r2,"design_columns":A.shape[1]})
    return pd.DataFrame(rows)
