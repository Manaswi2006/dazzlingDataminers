# Scalable Least-Squares Regression on NUFORC Reporting Delays
## CSE558 Data Science — End-Term Project Report
**Monsoon 2026 · IIIT-Delhi · Team dazzlingDataminers**

> **Version and evidence status.** This report follows the two-page CSE558 End-Term Project Presentation handout. Sections 1–6 explain the corrected methodology now implemented on branch `endterm-methodology-fixes`. Sections 7–12 present and critically interpret the 150 recorded runs from the original main commit `13e7a11f481fd6822961de33c9093d093f771d57`. These are real historical results, but not results of the revised protocol: the original preprocessing, test-based size selection, coefficient comparison and timing details differed. The revised raw-data experiments have not been executed in this repository; do not present any historical numbers or figures as corrected results. The original dataset is required to generate `RESULTS.md`, the new tables and figures and the revised nine-slide presentation. This report is an explanatory companion to the required presentation; the handout requires slides, not a separate written report.

## Abstract

The project investigates how to train a linear regression model efficiently on a large tabular dataset of reported unidentified aerial phenomena. The target is the natural logarithm of one plus the number of days between a recorded sighting and its report. The objective is not to establish the authenticity of sightings or infer causes of reporting delay, but to evaluate the computational trade-offs in approximating the least-squares objective. A full-data model is compared with uniform row sampling, augmented-row length-squared sampling, dense Gaussian sketching, sparse signed hashing and the five-rough-fit empirical sensitivity coreset prescribed by the course. Six summary sizes and five repetitions are used; accuracy is measured by test RMSE and R², objective preservation by relative loss gaps, and efficiency by construction and training time. The original run suggests that the empirical coreset can preserve accuracy at a smaller row budget, yet simpler summaries may achieve a better accuracy–runtime trade-off. In the revised experiment, the dataset split is fixed, learned transformations are training-only, size is selected by internal validation and model identifiability is addressed. Additional matched replacement, rank, leverage, memory and compact exact-objective diagnostics are designed to explain observed differences rather than assume an algorithm is superior.

## 1. Research problem and motivation — required slide 1

### 1.1 Problem definition

Given a filed NUFORC sighting report with recorded sighting date and characteristics, estimate the reported delay in log units. Denote the occurrence date by t_occ and the reporting date by t_rep. Define d_i = (t_rep − t_occ) in calendar days and b_i = ln(1 + max(0,d_i)). The log transformation reduces the influence of unusually long delays and accommodates the mass of same-day reports. Days are not directly predicted by the evaluation metric; a difference of one RMSE unit is not equivalent to one day.

The central scalability problem is to replace the full training rows with a smaller representation without losing too much predictive accuracy or objective fidelity. The project deliberately separates the statistical task (retrospective regression) from the algorithmic task (efficient approximation of a fixed optimization problem). Even if the regression has only moderate predictive performance, its well-defined loss makes it useful for the latter.

### 1.2 Research questions

- **RQ1 — fixed representation budget:** at the same summary size m, which method best preserves test RMSE, R² and training objective?
- **RQ2 — fixed compute budget:** does the accuracy advantage of an advanced summary justify the additional construction cost relative to simpler sampling or an efficient full-data solver?
- **RQ3 — explanatory diagnostics:** how do score concentration, leverage, duplicate draws, effective sample size and sampled matrix rank relate to approximation quality?
- **RQ4 — predictive validity:** how much of the regression signal is associated with sighting year or retrospective quality indicators, and how does it change under chronological validation?

These are not questions with predetermined outcomes. Increasing m generally reduces sampling noise, but it need not improve every run, and the most accurate method need not be the fastest. The assignment requires comparative empirical evidence, not a hypothesis-test p-value. This study uses effect sizes and repeated-run variability rather than significance tests with artificial independence assumptions.

### 1.3 Data source and original dataset dimensions

Source: NUFORC sighting reports distributed through the [Kaggle UFO Sightings dataset](https://www.kaggle.com/datasets/joebeachcapital/ufo-sightings), with historical scraping by Timothy Renner. The repository uses the same original JSON as the midterm, with saved exploration/confirmation IDs. See [README.md](README.md) for placement and fingerprint.

| Stage | Rows | Columns | Cells |
|---|---:|---:|---:|
| Cleaned reports | 141,247 | 38 | 5,367,386 |
| Eligible, originally encoded | 138,601 | 107 | 14,830,307 |
| Original training design, intercept included | 110,920 | 108 | 11,979,360 |
| Original test design, intercept included | 27,681 | 108 | 2,989,548 |

The 107-feature count and 108-column design are historical. The revised reference coding and rank filtering can change these counts; quote the actual revised `size.csv` and `key_numbers.json` rather than assuming the old dimensions. The saved pre-filter partitions contain 112,998 and 28,249 distinct IDs respectively, with no overlap; eligibility filtering gives the original counts above.

### 1.4 Cleaning and feature engineering

Deterministic cleaning normalizes blank and null-like strings, deduplicates the inherited report records, parses occurrence/reporting dates, converts reported durations to seconds, and uses fixed country/state normalization rules. Exclude invalid occurrence dates, missing reporting delays, delays below −1 day, machine reports and empty reports. A delay of −1 day is clipped to zero as an explicit convention, not proof of a time-zone error.

| Feature family | Treatment |
|---|---|
| Sighting year, day, hour | Numerical; median-impute missing hour on fit rows |
| Reported sighting duration | log10 of positive duration in seconds; fit-only median imputation |
| Missingness and quality | Hour/duration missingness, date precision, shape missingness and NUFORC hoax flag; redundant flags omitted in revised design |
| Shape | Frequent levels learned from fit rows; rare levels pooled as other |
| Country, month, weekday, US state | Training-derived categorical vocabulary, modal reference level; unknown levels map to that reference |
| Reporting/posted dates and delays | Excluded from predictors; reporting date used only for target and chronological ordering |

Train-only standardization centers and scales nonconstant features. A training-only pivoted QR removes remaining exact or numerically negligible linear dependencies. This corrects the redundant full dummy-variable representation, preserves an identifiable full training design and avoids arbitrary held-out predictions caused by unseen categorical levels. Record rank and condition number; small sampled designs can still lose rank.

Quality variables may be determined at reporting or subsequent review. Consequently, the full specification is a **retrospective** model of already recorded reports, not an operational prediction at the time of sighting.

### 1.5 Fixed split and leakage prevention

The required single outer split is the saved midterm 80/20 split by report_link, originally seed 42. Verify disjoint ID sets and exactly one membership for each eligible row. No test point is sampled, sketched, used for rough fitting, feature-statistic estimation, tuning or choosing m. The test set has been examined in the midterm and original experiment, so it is held out of revised fitting and selection, not a genuinely never-inspected dataset.

The primary benchmark regards each filed report as a retrospective tabular observation, not an ordered forecast sequence. The handout explicitly requires chronological splitting for time-ordered tasks; the random split is therefore defensible only for the stated same-distribution retrospective problem. A supplementary chronological validation trains on earlier filed reports and evaluates later filed reports within the outer training set, preserving the primary split. If the instructor regards the dataset itself as time-ordered irrespective of problem framing, the primary random split remains a rubric ambiguity to resolve explicitly, not a claim of unconditional compliance.

The inner validation split uses 20% of the outer training partition, with its own fit-only transformations. Ridge λ, PCR k and the recommended summary size are selected here. Refit the reference design on all outer training rows after the settings are frozen. The required test curves evaluate the predeclared grid rather than choose hyperparameters.

## 2. Model and loss — required slide 2

Let A ∈ R^(n×d) be the encoded design matrix including an intercept, and b ∈ R^n the log-delay target. A model is a coefficient vector x. For original unit weights ω_i = 1, the per-point loss is

f_i(x) = (a_iᵀ x − b_i)².

The training loss is the sum of squared residuals, SSE(P,x) = Σ_i f_i(x) = ||Ax−b||₂². The full-data solution is x* = argmin_x SSE(P,x), and opt = SSE(P,x*). The revised implementation computes it with NumPy lstsq. If F is instead defined as the mean squared loss, F(P,x) = SSE(P,x)/n, the optimizer is unchanged and the same-training-set relative gap is unchanged. We distinguish the two definitions when train and test sizes differ.

Why least squares? The target is continuous; OLS has a well-defined quadratic objective, supports positive observation weights and is compatible with sketch-and-solve methods taught in the course. OLS is also maximum likelihood under independent Gaussian errors of constant variance, but the project does not establish those distributional assumptions and does not need them to compute its empirical objective.

### 2.1 Test metrics

- **RMSE** = sqrt(Σ_test (a_iᵀx−b_i)² / n_test). Lower is better, in natural-log delay units.
- **R²** = 1 − SSE_test(x)/Σ_test(b_i−mean(b_test))². Higher is better; negative values can occur. R² is descriptive variance explanation on the log scale, not proof of causality or forecasting ability.
- A relative RMSE change is (RMSE_summary/RMSE_full − 1) × 100%. Report R² changes as absolute differences; multiplying the difference by 100 gives percentage points.

### 2.2 Model comparisons

| Model | Explanation |
|---|---|
| Mean only | Intercept equal to mean training target; essential trivial baseline |
| Full least squares | Common optimization reference for all summaries |
| Ridge | Penalize slope coefficients by λ||x_nonintercept||²; intercept unpenalized; λ tuned on inner validation |
| PCR | Project centered standardized non-intercept features onto top k right singular vectors; select k on inner validation |
| Full pivoted QR | Alternative full-data least-squares numerical method; contextual runtime comparison |
| Gram eigensolve | Compact quadratic sufficient-statistics diagnostic; numerical conditioning must be checked |
| Cubic-year OLS | Predeclared nonlinear year diagnostic, not a replacement for the fixed OLS scaling objective |

Do not change model family or settings between the full model and its summaries. Ridge and PCR are separate full-model comparators, not alternative models trained on the coreset in the main experiment.

### 2.3 Structural shortcut and ablations

Older sightings have had more time to be reported before the collection cutoff; observed delay distributions are therefore right-truncated. Year may encode the finite observation window rather than a behavioral relationship. The revised ablations independently fit training-only designs for mean-only, year-only, no-year, no-year/no-quality and all-feature models. The cubic-year diagnostic checks simple nonlinear dependence; chronological validation tests temporal shift. Results must be interpreted once executed, and they must not be used to retroactively modify the test-evaluated specification.

## 3. Summary algorithms — required slide 3

All main methods reduce rows only, holding the same d columns and OLS loss fixed. Let D = [A b], an augmented matrix. Sketching or weighted sampling D jointly preserves the relationship between predictors and target. Six sizes are fixed: 500, 1,000, 2,000, 5,000, 10,000 and 20,000. Each method/size is independently repeated five times with unique seeds derived from the base seed, m and repetition index; execution order is randomized within the revised run. The required experiment produces 6 × 5 × 5 = 150 runs. A separate uniform-with-replacement control contributes 30 additional runs and does not replace the mandated uniform baseline.

### 3.1 Uniform sampling — required baseline

Choose m distinct training indices uniformly without replacement. Each original row has inclusion probability m/n. Assign each selected row weight n/m; multiplying every weight by a common positive constant does not change the OLS optimizer, but this scaling makes the expected weighted objective equal to full SSE. This baseline is cheap and may perform very well on data with moderate influence concentration. It cannot be counted as the proposed non-uniform scaling method.

### 3.2 Length-squared sampling

Assign p_i = ||D_i||₂² / ||D||_F². Sample m indices independently with replacement and give each draw weight w_i = 1/(m p_i). Construct the weighted design by multiplying the row and target by sqrt(w_i). For fixed x, the expected sampled objective equals the full objective. Likewise, the expected weighted augmented Gram matrix equals DᵀD. The probabilities minimize a standard variance expression for the independent importance-sampled Gram estimator; this does not imply optimal prediction accuracy.

Why suitable? Standardization and rare one-hot categories can yield rows with heterogeneous norms. The original row-norm diagnostic shows a maximum squared norm approximately 13.57 times the median, suggesting that uniform and length-based probabilities differ substantially. Revised timings include calculating those norms.

### 3.3 Dense Gaussian sketch

Generate S ∈ R^(m×n) with independent N(0,1/m) entries. Solve min_x ||SAx−Sb||₂². E[SᵀS] = I, hence the expected sketched objective equals the full objective for fixed x. The sketch forms synthetic rows, not a subset of reports. Dense multiplication costs O(mnd), so a small output matrix does not imply cheap construction. The revised code processes Gaussian random entries in blocks bounded to 64 MiB; this is a bound on that temporary random array, not on total memory.

### 3.4 Sparse signed hash sketch

Each training row i receives a random bucket h(i) in {1,…,m} and an independent sign σ_i ∈ {−1,+1}. Define S_{h(i),i} = σ_i, with all other entries zero. Then SD aggregates signed rows into buckets. Off-diagonal terms cancel in expectation and E[SᵀS] = I. Construction has roughly linear cost in the input entries; collisions can distort the objective at small m. Unlike dense Gaussian sketching, each input row contributes to one bucket.

### 3.5 Empirical sensitivity coreset

The fifth method is the exact course-prescribed procedure explained in Section 5. Its weights correct non-uniform sampling probabilities. It is a weighted subset with possible repeated draws, rather than a synthetic sketch.

### 3.6 Comparison of computational work

| Method | Principal build work | Retained representation |
|---|---|---|
| Uniform | Sample indices and gather rows | m weighted rows |
| Length-squared | Full row-norm pass, probabilities, sample/gather | m weighted draws |
| Gaussian | O(mnd) dense random multiplication | m synthetic rows |
| Sparse hash | Hash/sign each input row, accumulate | m synthetic rows |
| Empirical coreset | Five small OLS fits plus five full residual passes, sample/gather | m weighted draws |

All main summaries use the same weighted least-squares solver. For weights, solve with sqrt(w_i) times each row and target; multiplying only the squared loss or the row by w_i rather than sqrt(w_i) would implement the wrong objective. For sketch rows use unweighted OLS on the transformed matrix.

## 4. Experimental protocol and runtime — required slides 3–4

- Fixed training/test split and predeclared six sizes.
- Five repetitions at every method/size; repeat sampling, sketching, rough approximations and training.
- Report median RMSE, R², gaps and timing; show min–max RMSE error bars. They describe variation over summary seeds, not confidence intervals for independent populations.
- Record T_build and T_train separately. T_total = T_build + T_train for each run; use median(T_total), not median(T_build) + median(T_train).
- T_full is the median wall-clock training time of the common full NumPy least-squares reference. Common ingestion and preprocessing are excluded symmetrically. Cold-start method-specific construction is included.
- Speed ratio = T_full/median(T_total). A ratio below 1 indicates a slowdown; absolute time saved = T_full − median(T_total). Compare full-data alternative solvers separately.
- The revised supplementary memory profile uses separate traced allocation measurements (not peak RSS), so instrumentation does not contaminate the main timings. Record software, BLAS, platform and thread settings.

For the revised conclusion, use the smallest m where the median validation RMSE is at most 1% higher than the corresponding full inner-fit baseline; if no size meets this criterion, use the largest and disclose the failure. No test-driven recommendation. The original selection at 5,000 rows was based on test results and is only a historical descriptive example.

## 5. Coreset algorithm — prescribed steps and required slide 5

### 5.1 Five cheap rough approximations

For each size/repetition, fit five OLS models on independent uniform training samples of 1,000 rows (or all available rows in tiny synthetic fixtures). Denote the rough models by x̃_1,…,x̃_5. Let α_t = SSE(P,x̃_t)/opt. Because x* is the full training minimizer, α_t ≥ 1 up to numerical precision. Report max_t α_t, then its median across repetitions and overall maximum. A value of 1.19 means the worst rough model's full training SSE is 19% higher than optimum, not a 19% higher test RMSE.

### 5.2 Sensitivity scores

For regression there are no clusters, so |G_i,t| = n. The course-prescribed empirical score is

s_i = max_(t=1,…,5) [ f_i(x̃_t) / SSE(P,x̃_t) + 1/n ].

The residual term prioritizes observations poorly explained by a rough fit; the additive 1/n gives all observations positive probability. Sum S_total = Σ_i s_i and normalize p_i = s_i/S_total. Report S_total, score quantiles or spread, and histogram of p_i on a log-scaled horizontal axis.

A useful algebraic check: each normalized residual vector sums to one and the 1/n terms sum to one. The maximum of the five score vectors is at least any one vector and at most the sum of the five residual vectors plus the common uniform term. Thus 2 ≤ S_total ≤ 6, provided all rough objectives are positive. This explains the magnitude of S_total; a small empirical S is not proof of a small theoretical coreset size.

### 5.3 Weighted coreset and unbiased objective

Independently sample m indices I_j with replacement using p_i. Each draw has weight v_j = 1/(m p_{I_j}). For a fixed candidate model x,

E[Σ_(j=1)^m v_j f_{I_j}(x)] = Σ_i f_i(x).

This follows because the expected contribution of one draw is Σ_i p_i f_i(x)/(m p_i) = SSE(P,x)/m. Sum across m draws. The trained summary model y* minimizes the weighted objective. Repeated draws may be retained separately or combined by adding weights.

The empirical maximum over five rough models is not the supremum over all possible x. Therefore this implementation follows the assignment but does not prove a uniform (1±ε) coreset guarantee. Augmented leverage supplies an optional geometric comparison: if D = UΣVᵀ has numerical rank r, the leverage ℓ_i = Σ_(j=1)^r U_ij² and Σ_i ℓ_i = r. Compare normalized leverage and empirical scores without changing the prescribed sampling algorithm. This tests a plausible explanation for differences in accuracy.

## 6. The five required plots — definitions and interpretation

### Plot 1 — test accuracy versus summary size

X: m at six sizes; Y: test RMSE. Plot median with min–max bars, all proposed methods, uniform baseline and horizontal full OLS RMSE. Test R² is additionally tabulated. Lower RMSE is preferable. Do not infer statistical significance from overlapping or non-overlapping min–max bars.

### Plot 2 — time versus summary size

X: m; Y: seconds, preferably log-scaled. Horizontal line T_full; training-only and build-plus-train curves for each non-uniform method; uniform total time curve. Report speed ratios at representative sizes including the recommended m. Dense Gaussian construction may dominate its fitting time. A smaller summary need not imply a shorter total runtime.

### Plot 3 — training objective gap

g_train(m) = SSE(P,y*)/opt − 1.

The same ratio is obtained using mean loss on P, since n cancels. Evaluate using all training rows, not the summary objective. Compare median for coreset and uniform. This nonnegative gap measures objective preservation and is the quantity a valid uniform coreset guarantee would control.

### Plot 4 — test gap (explicitly resolve the unequal-size issue)

The handout specifies |F(P_test,ω,y*) / F(P,ω,x*) − 1|. For summed squared loss, the literal implementation is

g_test,SSE = |SSE(P_test,y*) / SSE(P,x*) − 1|.

Because n_test is about one-quarter of n, this ratio can be near 0.75 even when the per-point losses are almost identical, and it is not necessarily smaller for a better model. The revised notebook also defines the loss per observation, F(Q,x) = SSE(Q,x)/|Q|, giving

g_test,MSE = |(SSE(P_test,y*)/n_test) / (SSE(P,x*)/n) − 1|.

Report both versions: the normalized main diagnostic and the literal summed-SSE supplement, so the instructor can see the exact formula under either convention. The same-test-set comparison |SSE(P_test,y*)/SSE(P_test,x*)−1| is a further supplement, not a substitute for the handout. The full OLS train-to-test gap is a reference, not a lower bound; OLS minimizes training loss, not test loss.

### Plot 5 — model difference

The handout requests ||y*−x*||₂ / ||x*||₂, or relative output differences where parameters are not meaningfully comparable. The original all-dummy design had redundant coefficients; the revised full design is rank-filtered, but small summaries may still omit levels or lose rank. Use the common test prediction vector metric

g_model(m) = ||A_test y* − A_test x*||₂ / ||A_test x*||₂.

This makes the comparison independent of arbitrary equivalent coefficients. Report the median for coreset and uniform and log–log slopes fitted across the six sizes. If the instructor requires coefficient differences once full design rank is restored, also report them as a supplement for sampled full-rank fits rather than substituting them silently.

OLS orthogonality Aᵀ(Ax*−b)=0 gives

SSE(P,y*)−SSE(P,x*) = ||A(y*−x*)||₂².

This is squared **training prediction** error, not squared Euclidean coefficient error or squared test prediction error. A −1 training-gap exponent and approximately −1/2 model-difference exponent can be consistent with quadratic loss, but the precise relationship depends on design conditioning and train/test geometry. Report observed slopes; do not force them to match a theory.

---

## 7. Original measured results — slide 1 and slide 2 evidence (legacy only)

The original saved run used 110,920 training records and 27,681 test records. Full OLS test RMSE = 2.113526, test R² = 0.477524, training optimum SSE = 492166.590, median full-fit runtime = 1.033053 s.

| Model | Test RMSE | Test R² | Fit time (s) |
| --- | --- | --- | --- |
| least squares (MLE) | 2.1135 | 0.4775 | 1.027 |
| ridge / MAP (lambda=1) | 2.1135 | 0.4775 | 0.085 |
| PCR (k=107) | 2.1135 | 0.4775 | 3.0255 |
| PCR (k=10) | 2.4141 | 0.3183 | 1.9558 |
| mean only | 2.9241 | -0.0001 | 0.0004 |

The original mean baseline was substantially worse than OLS (RMSE 2.9241 versus 2.1135). Ridge at λ=1 and PCR with k=107 were similar in test performance to OLS, while PCR at k=10 lost considerable predictive information. The ridge fit was faster than the original OLS fit; it is not the same solver or exactly the same objective. This motivates full-data QR and Gram diagnostics in the revised experiment. These legacy model metrics do not establish that the revised feature representation has identical performance.

## 8. Original Plot 1 — accuracy across six sizes (legacy only)

Each entry below is median test RMSE [min, max] across five actual recorded runs, recomputed from `outputs/runs.csv`.

| m | Uniform | Length-squared | Gaussian | Sparse hash | Coreset |
| --- | --- | --- | --- | --- | --- |
| 500 | 2.3968 [2.3057, 2.6749] | 2.3419 [2.2991, 2.3888] | 2.3520 [2.3069, 2.3922] | 2.3600 [2.3252, 2.4120] | 2.3521 [2.2828, 2.4092] |
| 1,000 | 2.2280 [2.2154, 2.2591] | 2.2060 [2.1971, 2.2523] | 2.2366 [2.2134, 2.2391] | 2.2314 [2.2285, 2.2586] | 2.2035 [2.1951, 2.2180] |
| 2,000 | 2.1685 [2.1640, 2.1719] | 2.1590 [2.1575, 2.1650] | 2.1666 [2.1599, 2.1847] | 2.1732 [2.1576, 2.1881] | 2.1559 [2.1476, 2.1816] |
| 5,000 | 2.1345 [2.1307, 2.1389] | 2.1332 [2.1277, 2.1391] | 2.1362 [2.1318, 2.1421] | 2.1374 [2.1332, 2.1413] | 2.1260 [2.1250, 2.1297] |
| 10,000 | 2.1242 [2.1203, 2.1274] | 2.1227 [2.1204, 2.1263] | 2.1250 [2.1230, 2.1288] | 2.1233 [2.1213, 2.1246] | 2.1202 [2.1191, 2.1235] |
| 20,000 | 2.1181 [2.1174, 2.1184] | 2.1184 [2.1174, 2.1210] | 2.1202 [2.1171, 2.1213] | 2.1192 [2.1176, 2.1207] | 2.1174 [2.1169, 2.1188] |

![Plot 1: original test RMSE versus summary size](figures/plot1_rmse_vs_m.png)

*Plot 1: original test RMSE versus summary size. Original run only; the revised notebook produces the corresponding figure in `figures_v2/`.*

Interpretation: median error generally approaches the full-model reference as m increases. Coreset median RMSE was better than uniform at all six sizes, but length-squared achieved lower median RMSE at m=500. Thus the coreset did not win against every competitor at every size. At m=5,000 its absolute RMSE improvement over uniform was 0.008515 log units (0.399% of uniform RMSE). This is much smaller than the relative reduction in excess error over the full-model baseline.

## 9. Original Plot 2 — construction, training and speed-up (legacy only)

Medians below are independently computed from the original 150 runs. Total time is the median of the per-run totals. Original length-squared construction excluded the shared precomputed row norms, so this table is not a corrected cold-start benchmark.

| m | Method | Median build (s) | Median train (s) | Median total (s) | Full/total |
| --- | --- | --- | --- | --- | --- |
| 500 | uniform | 0.00026 | 0.00595 | 0.00635 | 162.57× |
| 500 | length-squared | 0.00171 | 0.00559 | 0.00718 | 143.83× |
| 500 | gaussian sketch | 0.87780 | 0.00643 | 0.88598 | 1.17× |
| 500 | sparse sketch | 0.03018 | 0.00610 | 0.03600 | 28.69× |
| 500 | coreset | 0.07669 | 0.00560 | 0.08114 | 12.73× |
| 1,000 | uniform | 0.00042 | 0.00800 | 0.00840 | 123.05× |
| 1,000 | length-squared | 0.00198 | 0.00794 | 0.00998 | 103.51× |
| 1,000 | gaussian sketch | 1.74561 | 0.00860 | 1.75445 | 0.59× |
| 1,000 | sparse sketch | 0.02999 | 0.01061 | 0.03981 | 25.95× |
| 1,000 | coreset | 0.07256 | 0.00831 | 0.08078 | 12.79× |
| 2,000 | uniform | 0.00123 | 0.01429 | 0.01554 | 66.48× |
| 2,000 | length-squared | 0.00310 | 0.01364 | 0.01670 | 61.84× |
| 2,000 | gaussian sketch | 3.51311 | 0.01333 | 3.52621 | 0.29× |
| 2,000 | sparse sketch | 0.03191 | 0.01350 | 0.04505 | 22.93× |
| 2,000 | coreset | 0.07478 | 0.01404 | 0.08928 | 11.57× |
| 5,000 | uniform | 0.00280 | 0.02461 | 0.02766 | 37.35× |
| 5,000 | length-squared | 0.00490 | 0.02601 | 0.03086 | 33.47× |
| 5,000 | gaussian sketch | 8.36697 | 0.02396 | 8.39092 | 0.12× |
| 5,000 | sparse sketch | 0.03225 | 0.02343 | 0.05575 | 18.53× |
| 5,000 | coreset | 0.07840 | 0.02575 | 0.10382 | 9.95× |
| 10,000 | uniform | 0.00475 | 0.03418 | 0.03898 | 26.50× |
| 10,000 | length-squared | 0.00702 | 0.03729 | 0.04431 | 23.31× |
| 10,000 | gaussian sketch | 15.73654 | 0.03670 | 15.77662 | 0.07× |
| 10,000 | sparse sketch | 0.03303 | 0.03722 | 0.07079 | 14.59× |
| 10,000 | coreset | 0.08422 | 0.04065 | 0.12487 | 8.27× |
| 20,000 | uniform | 0.00899 | 0.09512 | 0.10429 | 9.91× |
| 20,000 | length-squared | 0.01426 | 0.09098 | 0.10558 | 9.78× |
| 20,000 | gaussian sketch | 34.10844 | 0.09106 | 34.20649 | 0.03× |
| 20,000 | sparse sketch | 0.03686 | 0.09477 | 0.12921 | 8.00× |
| 20,000 | coreset | 0.09408 | 0.09832 | 0.19156 | 5.39× |

![Plot 2: original runtime versus summary size](figures/plot2_time_vs_m.png)

*Plot 2: original runtime versus summary size. Original run only; the revised notebook produces the corresponding figure in `figures_v2/`.*

Dense Gaussian sketching was often slower than the full least-squares fit because applying a dense m×n sketch is expensive. At 5,000 rows, the coreset was 3.75 times slower than uniform, despite slightly better accuracy. Uniform and length-squared offered high speed ratios relative to the particular full NumPy solver. The absolute times were small; do not extrapolate these ratios to arbitrary hardware, input sizes or optimized full-data solvers.

## 10. Original sensitivity distribution and Plots 3–5 (legacy only)

| Sensitivity diagnostic | Recorded result |
|---|---:|
| S_total (one representative run) | 2.674245 |
| Minimum p_i | 3.3754 × 10⁻⁶ |
| Median p_i | 6.7915 × 10⁻⁶ |
| Maximum p_i | 8.2688 × 10⁻⁵ |
| Maximum/median | 12.175 |
| Score mass in top 1% of rows | 4.473% |
| Median of worst α per run | 1.14194 |
| Maximum of worst α across runs | 1.19041 |

![Original histogram of normalized empirical sensitivity](figures/sensitivity_hist.png)

*Original histogram of normalized empirical sensitivity. Original run only; the revised notebook produces the corresponding figure in `figures_v2/`.*

The observed S_total falls within the algebraic [2,6] range. The worst rough fit was about 19.04% above full training optimum. The top one percent did not hold a majority of score mass, although scores varied by more than an order of magnitude. This motivates testing, rather than assuming, that preferential sampling is worthwhile.

| m | Uniform train gap | Coreset train gap | Uniform mean test gap | Coreset mean test gap | Uniform coefficient diff. | Coreset coefficient diff. |
| --- | --- | --- | --- | --- | --- | --- |
| 500 | 28.55% | 24.17% | 29.47% | 24.68% | 0.4774 | 0.4522 |
| 1,000 | 11.68% | 8.23% | 11.88% | 9.43% | 0.6461 | 0.3157 |
| 2,000 | 5.51% | 3.56% | 5.98% | 4.75% | 0.4153 | 0.2530 |
| 5,000 | 1.92% | 1.22% | 2.68% | 1.87% | 0.1175 | 0.1142 |
| 10,000 | 0.90% | 0.75% | 1.70% | 1.31% | 0.0741 | 0.0801 |
| 20,000 | 0.40% | 0.32% | 1.11% | 1.04% | 0.0629 | 0.0481 |

![Plot 3: original full-training objective gap](figures/plot3_gap_train.png)

*Plot 3: original full-training objective gap. Original run only; the revised notebook produces the corresponding figure in `figures_v2/`.*

The coreset median training gap at m=5,000 was 1.22% versus 1.92% for uniform. The signed difference is 0.700 percentage points; the relative reduction is 36.43%. This supports better objective preservation at that fixed row budget in the original run, not a universal guarantee.

![Plot 4: original normalized train-to-test loss gap](figures/plot4_gap_test.png)

*Plot 4: original normalized train-to-test loss gap. Original run only; the revised notebook produces the corresponding figure in `figures_v2/`.*

Original full-model normalized test gap = 0.673%. The literal summed-SSE interpretation can be recomputed from individual original test RMSE values, using SSE_test = n_test × RMSE² and the original opt:

| m | Uniform literal SSE gap | Coreset literal SSE gap |
| --- | --- | --- |
| 500 | 67.69% | 68.88% |
| 1,000 | 72.08% | 72.69% |
| 2,000 | 73.55% | 73.86% |
| 5,000 | 74.37% | 74.58% |
| 10,000 | 74.62% | 74.72% |
| 20,000 | 74.77% | 74.78% |

The literal ratio remains near 0.75 due to different split sizes. This table is an independent calculation from recorded individual runs, not a revised experiment. The revised notebook generates both curves directly.

![Plot 5: original coefficient-distance plot (not the revised prediction-distance metric)](figures/plot5_param_diff.png)

*Plot 5: original coefficient-distance plot (not the revised prediction-distance metric). Original run only; the revised notebook produces the corresponding figure in `figures_v2/`.*

| Original log–log slope | Coreset | Uniform |
|---|---:|---:|
| Plot 3 training gap | −1.136 | −1.147 |
| Plot 5 coefficient difference | −0.615 | −0.690 |

The approximate slope relationship is compatible with quadratic loss, but the original coefficient-distance metric is affected by non-identifiability. The revised Plot 5 uses test predictions; new slopes must be calculated. No corrected slope has been established.

## 11. Original cross-method trade-off analysis and conclusion (legacy only)

### 11.1 Descriptive example at m = 5,000

This size was chosen using original test performance, which is not allowed for revised model selection. It is included solely to explain the original experiment. 5,000 rows are 4.51% of the historical training set.

| Method | RMSE | Δ RMSE vs full | R² | Δ R² vs full | Total (s) | Seconds saved | Full/total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| uniform | 2.13453 | 0.994% | 0.46709 | -0.01044 | 0.02766 | 1.00540 | 37.35× |
| length-squared | 2.13319 | 0.930% | 0.46776 | -0.00977 | 0.03086 | 1.00219 | 33.47× |
| gaussian sketch | 2.13617 | 1.071% | 0.46627 | -0.01125 | 8.39092 | -7.35787 | 0.12× |
| sparse sketch | 2.13744 | 1.131% | 0.46563 | -0.01189 | 0.05575 | 0.97730 | 18.53× |
| coreset | 2.12602 | 0.591% | 0.47133 | -0.00619 | 0.10382 | 0.92923 | 9.95× |

At this size the coreset's test RMSE was 2.12602, an increase of 0.591% over the full reference, and R² changed by -0.00619. The original speed ratio was 9.95×; the absolute measured time saved was 0.92923 s. The length-squared comparison has a 0.063% absolute-relative RMSE improvement over uniform at the same m, and the coreset has a 0.399% improvement. The reduction in excess RMSE for the coreset is 40.54%; this denominator is the small excess over the full baseline, so it must not be described as the overall RMSE reduction.

### 11.2 Paired-repetition descriptive evidence

| m | Coreset lower-RMSE runs out of 5 | Median signed RMSE improvement (uniform − coreset) |
| --- | --- | --- |
| 500 | 4 | 0.032846 |
| 1,000 | 5 | 0.024266 |
| 2,000 | 4 | 0.012970 |
| 5,000 | 5 | 0.008744 |
| 10,000 | 5 | 0.002852 |
| 20,000 | 4 | 0.000691 |

These matched-index comparisons are descriptive. Original seeds collided across some sizes, all runs share the same test observations, and the different methods do not necessarily share identical draws. Do not treat the 30 comparisons as independent hypothesis tests or report a p-value on that basis.

### 11.3 Pareto dominance: the most important non-obvious finding

A configuration is dominated if another achieves no higher RMSE and no longer runtime, with at least one strict improvement. Recomputed from the original 30 method/size medians:

| Coreset m | RMSE | Total (s) | Dominated? | Example dominating configuration |
| --- | --- | --- | --- | --- |
| 500 | 2.35208 | 0.08114 | Yes | length-squared, 500 rows: RMSE 2.34193, 0.00718 s |
| 1,000 | 2.20352 | 0.08078 | Yes | uniform, 2,000 rows: RMSE 2.16847, 0.01554 s |
| 2,000 | 2.15592 | 0.08928 | Yes | uniform, 5,000 rows: RMSE 2.13453, 0.02766 s |
| 5,000 | 2.12602 | 0.10382 | Yes | uniform, 10,000 rows: RMSE 2.12424, 0.03898 s |
| 10,000 | 2.12017 | 0.12487 | Yes | uniform, 20,000 rows: RMSE 2.11812, 0.10429 s |
| 20,000 | 2.11743 | 0.19156 | No | None among tested summaries |

Five of six original coreset configurations were dominated by other tested summary configurations. For example, original uniform at m=10,000 had RMSE 2.12424 in 0.03898 s, versus coreset m=5,000 RMSE 2.12602 in 0.10382 s. Uniform was about 2.66× faster while slightly more accurate. This is a better research result than claiming an advanced algorithm must win. A fixed storage constraint can still favor the coreset. Since timing and preprocessing have changed in the revised protocol, this is an observation to reassess, not a final recommendation.

## 12. Revised experiments and how to interpret them — pending execution

The prescribed coreset is unchanged. The following diagnostics are implemented in the revised notebook, but their numerical values are not yet available.

| Diagnostic | What it measures | How to interpret |
|---|---|---|
| Year and quality ablations | Full, year only, no year, no year/no quality, mean | High year-only performance could indicate observation-window effects; no causal inference |
| Chronological training-only validation | Train early filed records, validate later | Lower performance suggests temporal distribution shift; not a new outer test |
| Uniform with replacement | Match sampling mechanism to coreset | Distinguish replacement from importance probabilities |
| Unique rows and ESS | Repeated indices and concentrated weights | Smaller ESS indicates concentration, not directly regression information |
| Design and summary rank | Identifiability and omitted directions | Smaller samples can lose rank despite full design identifiability |
| Empirical score vs leverage | Score correlation/top-1% overlap | Tests whether empirical residual scores emphasize geometrically influential rows |
| Gram sufficient statistics | AᵀA, Aᵀb, bᵀb | Exact quadratic in real arithmetic, but normal equations square condition number |
| Memory profile | Retained array bytes and separately traced allocations | Does not capture all native memory; not peak RSS |
| Pareto frontier | Median test RMSE and total time | Descriptive evaluation only; do not tune on test |
| Validation-only size selection | Smallest m within 1% of full inner-fit RMSE | Use selected m for revised conclusion; disclose if criterion unmet |

Draw-level effective sample size = (Σ_j w_j)² / Σ_j w_j². For aggregate-row ESS, first add weights for repeated indices, then apply the same formula. For sketches there is no subset of distinct original rows, so source-row ESS is inapplicable. The retained summary bytes compare stored data arrays; they exclude transient buffers and other process memory.

For the compact objective, expand ||Ax−b||² = xᵀ(AᵀA)x − 2(Aᵀb)ᵀx + bᵀb. A dense d×d matrix, d-vector and scalar suffice to represent the exact objective. This is a strong competing computational approach when d is modest. Gram formation costs O(nd²) and the normal equations can be unstable for ill-conditioned designs; rank-aware eigensolving and objective verification are necessary. It does not provide the same reusable original-row subset as a coreset.

### Final conclusion format after revised execution

The generated `RESULTS.md` will populate the following required reporting fields from the completed run, not from this report's legacy data:

| Required conclusion field | Revised result source |
|---|---|
| Recommended size and percent of training | key_numbers.json; validation_medians.csv |
| Full and summary RMSE, absolute and relative changes | summary_m{m}.csv |
| Full and summary R², absolute change | summary_m{m}.csv |
| Total construction + training time | medians.csv |
| Speed ratio and seconds saved | summary_m{m}.csv |
| Non-uniform method vs uniform at same m | summary_m{m}.csv |
| Coreset vs uniform at same m | summary_m{m}.csv |
| Whether a simpler configuration dominates | pareto.csv |
| Largest rough-fit alpha, S and score spread | sensitivity_stats.csv |
| Plot 3 and 5 slopes | slopes.csv |

A negative accuracy improvement or time saving must be reported as such. Do not claim the 1% tolerance was satisfied on test simply because it was met on internal validation; independently report the actual test metrics.

## 13. Exact mapping to CSE558 end-term presentation handout

The handout specifies **7 minutes plus 3 minutes of questions, six to nine slides** in the prescribed order. The revised deck has nine slides; slide 8 is an additional interpretation of the coreset/scaling results before the conclusion. This is the intended presentation order and the speaking budget below is a suggested allocation, not an additional course requirement.

| Slide | Time | Required content and report reference |
|---|---:|---|
| 1. Data and problem | 45 s | Dataset source, encoded size, fixed split, retrospective problem and research questions (§1) |
| 2. Model | 45 s | OLS loss and justification, full test RMSE/R² versus at least one model (§2, §7) |
| 3. Sampling/sketching | 60 s | Rows only, methods and suitability; Plot 1 with six sizes, median/min–max, full line and uniform (§3, §8) |
| 4. Time | 50 s | Plot 2, full training line, training-only and total time, uniform total, speed table (§4, §9) |
| 5. Coreset construction | 65 s | Five rough fits, largest alpha, empirical score, total S, log-x histogram and weighted training (§5, §10) |
| 6. Training/test gaps | 50 s | Plots 3 and 4 with matched uniform curves; explain literal vs normalized loss (§6, §10) |
| 7. Model difference | 40 s | Plot 5 with matched uniform; compare slope with Plot 3, justify prediction vectors (§6, §10) |
| 8. Trade-off | 35 s | Pareto dominance, year ablation and efficient full solver; supplementary interpretation (§11–12) |
| 9. Conclusion | 30 s | Validation-selected m, both test metric changes, seconds saved, speed-up and same-size differences versus uniform (§12) |
| **Total** | **420 s** | **7 minutes** |

### Guideline compliance and evidence checklist

| Guideline from handout | Implementation / evidence | Status |
|---|---|---|
| Split once; same split every run | Saved IDs, disjointness assertions | Implemented; revised execution pending |
| Chronological split for time-ordered data | Retrospective primary problem; chronological inner robustness | Conditional on instructor's interpretation |
| Regression RMSE and R² | Recorded per run | Implemented |
| Five repeats with new seeds | Six sizes × five repetitions × five core methods | Implemented |
| Uniform baseline in every required plot | Uniform without replacement | Implemented |
| Plot 1 median with min–max, full reference, ≥5 sizes | plot1_rmse_vs_m | Implemented |
| Plot 2 full reference, training-only and build+train, uniform total | plot2_time_vs_m, speedup.csv | Implemented |
| Five rough approximations, largest α | sensitivity_stats.csv | Implemented |
| Total S and log-x normalized sensitivity histogram | sensitivity_hist | Implemented |
| Sample proportional to s_i and weighted fit | methodology.py | Implemented; formula unchanged |
| Plot 3 training gap | plot3_gap_train | Implemented |
| Plot 4 test gap | mean-loss primary and literal summed-SSE supplementary | Implemented with explicit convention |
| Plot 5 relative L2 and slope comparison | prediction-vector metric; slope table | Implemented; justify because summaries may lose rank |
| Test exclusively for scoring | validation-only settings; previous test exposure disclosed | Implemented in revised protocol |
| Same model/settings across summaries | Weighted OLS | Implemented |
| Vary only one axis of reduction | Row size only | Implemented |
| Six to nine slides, 7+3 min | Nine-slide generator; suggested timing | Render and rehearse after run |

## 14. Limitations and threats to validity

The data consist of self-selected reports and do not represent all sightings or their causes. The date and duration fields involve parsing, recall and measurement errors, and records may correspond to related events. Historical deduplication is based on inherited report metadata, not verified event identity. The collection window right-truncates observed delays; temporal generalization is not guaranteed. The test set was previously examined. Five randomized repetitions characterize summary variability conditional on one fixed dataset, not the uncertainty across independent samples or collection sites. Hardware and BLAS affect time; memory instrumentation is limited. The course-prescribed empirical scores need not upper-bound all model sensitivities. No p-value or causal effect is claimed. Finally, the revised numerical run and slide rendering are essential outstanding verification steps; this report cannot certify that the revised experiments reproduce the historical results.

## 15. Viva preparation

| Question | Answer to defend |
|---|---|
| Why not use uniform sampling alone? | It is the required baseline and can win on runtime; non-uniform and sketching methods test accuracy/compute trade-offs. |
| Why log delay? | Reduce long-tail influence; metrics are evaluated in log units, not days. |
| Why not classify immediate/late? | Continuous target retains more information and provides the tractable squared-error objective. |
| How is leakage prevented? | Fit preprocessing and hyperparameters on training/inner validation only; never sample or tune on test. |
| Why random split? | Retrospective same-distribution benchmark; chronological validation probes shift. Acknowledge the handout's time-ordered condition. |
| Why use sqrt(weight)? | Squared residual then receives exactly weight w. |
| Why include the target in D? | Joint approximation of A and b preserves the augmented least-squares objective. |
| What is α? | Rough-model full-training SSE divided by full optimum SSE. |
| Is S small enough to guarantee a coreset? | No. It is the prescribed finite-model empirical score, with total constrained to [2,6]. |
| Why can uniform beat coreset? | Coreset construction has overhead; uniform can afford more rows for the same time. |
| Why is Gaussian slow? | Dense random matrix multiplication costs O(mnd). |
| Why two Plot 4 variants? | The summed-loss literal ratio depends on unequal set sizes; mean loss is comparable per observation. Both are disclosed. |
| Why compare predictions in Plot 5? | Small summaries may be rank deficient; predictions avoid arbitrary coefficient representations. |
| Does slope −1/2 follow exactly? | No. The exact identity is squared training-prediction error; test prediction slopes are empirical. |
| Why not solve with Gram statistics? | It may be efficient for small d, but conditioning matters and it does not retain a row subset; include the measured comparison. |
| Why no p-values? | The rubric asks comparative scaling curves and medians. Shared-data repetitions do not support naive independent hypothesis tests. |

## 16. Reproduction and final submission

From the repository root with the original raw JSON in the documented location:

```bash
git fetch origin
git switch endterm-methodology-fixes
git pull
python -m pip install -r requirements.txt
cd endterm
python -m unittest -v test_methodology test_diagnostics
python smoke_test.py
python build_notebook.py
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 endterm.ipynb
python build_report.py
cd slides
npm install pptxgenjs
python collect_numbers.py
node build_deck.js
```

Verify completion marker schema_version 3, 150 core and 30 supplementary runs, five repetitions per method/size, recorded validation choice, finite metrics, rank checks and all required figures. Inspect the rendered revised presentation, check labels and numeric consistency, and rehearse seven minutes. The revised outputs are `outputs_v2/`, `figures_v2/`, `RESULTS.md` and `slides/endterm_presentation_v2.pptx`. The original `outputs/`, `figures/` and `slides/endterm_presentation.pptx` are historical only.

## References and evidence

1. CSE558 Data Science, Monsoon 2026, IIIT-Delhi. *End-Term Project Presentation* (two-page course handout supplied by the student). Primary rubric.
2. Course lecture topics as identified in the original project: L9–10 (least squares and ridge), L20 (PCR), L21 (length-squared sampling), L18–19/L22 (Gaussian sketching), L13/L15–16/L22 (sparse hashing and sketches). Lecture numbering is inherited from the repository; the lecture slides themselves were not independently supplied for this report.
3. [NUFORC](https://nuforc.org/); [Kaggle UFO Sightings](https://www.kaggle.com/datasets/joebeachcapital/ufo-sightings); [Timothy Renner NUFORC data](https://github.com/timothyrenner/nuforc_sightings_data). Dataset provenance as documented by the project.
4. [Original recorded runs](https://github.com/Manaswi2006/dazzlingDataminers/blob/13e7a11f481fd6822961de33c9093d093f771d57/endterm/outputs/runs.csv), [original model comparison](https://github.com/Manaswi2006/dazzlingDataminers/blob/13e7a11f481fd6822961de33c9093d093f771d57/endterm/outputs/model_comparison.csv), [original sensitivity statistics](https://github.com/Manaswi2006/dazzlingDataminers/blob/13e7a11f481fd6822961de33c9093d093f771d57/endterm/outputs/sensitivity_stats.csv), and [original slopes](https://github.com/Manaswi2006/dazzlingDataminers/blob/13e7a11f481fd6822961de33c9093d093f771d57/endterm/outputs/slopes.csv). All historical numeric tables are based on these committed files and the original key_numbers.json.
5. [Revised methodology](REPORT.md), [corrected notebook](endterm.ipynb), [diagnostics](diagnostics.py) and [reproduction instructions](README.md). Revised numeric findings remain pending original-data execution.
