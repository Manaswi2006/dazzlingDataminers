# CSE558 End-Term Project — Methodological Report

## Abstract

The study evaluates the accuracy–runtime trade-off in scalable least-squares regression on recorded NUFORC sighting reports. Uniform sampling is compared with augmented-row length-squared sampling, dense Gaussian sketching, sparse signed hashing and the empirical sensitivity-based coreset specified in the end-term guidelines. We do not assume that sophisticated summaries outperform uniform sampling. The principal question is how much accuracy is preserved at a matched summary size and whether improvement justifies construction overhead. This is a retrospective benchmark on submitted reports, not a prospective reporting forecast or a causal study of sightings.

**Result status:** Revised methodology is implemented; corrected real-data results are pending execution on the original JSON file. No revised numerical claims are made in this report. Run the commands in README.md to generate RESULTS.md and the corrected slides. Earlier files are legacy results, not evidence of the revised run.

## 1. Data and split

The raw source is the same NUFORC JSON used in the midterm (Kaggle UFO Sightings; SHA-256 in README). Deterministic parsing, deduplication and eligibility rules are inherited. Only human, nonempty reports with valid sighting dates and a recorded delay of at least -1 day are eligible. The -1 day case is clipped to zero as a convention, not established as a time-zone error. Duration parsing and date precision are imperfect proxies. The outcome is b_i = ln(1 + max(0, reported_date - occurred_date in days)). All metrics are on that log scale.

Use the saved fixed midterm 80/20 partition by report_link. Verify membership and disjointness. The historical confirmation set has been examined in midterm hypothesis tests, so the correct statement is that it is held out of end-term fitting and model/size selection, not that it has never been observed. A random split is appropriate for the specified retrospective same-distribution benchmark; a chronological validation within training is reported separately to probe generalization under time shift. It does not replace or redraw the outer split.

Fit frequent shape categories, dummy vocabulary, modal reference levels, missing-value medians, removal of fit-constant columns, standardization and pivoted-QR rank selection on the designated fit rows only. Unknown levels map to the training modal reference. Duplicate time/duration missingness and weekend flags are omitted; training-only pivoted QR removes remaining linear dependencies. Unknown held-out categories are not learned from those rows. The outer fit preprocessing is trained on outer training, and the inner preprocessing is independently fitted on inner fit rows. Reporting/posting dates and both delays are excluded. Reported date is used only for temporal validation ordering.

## 2. Model and research design

The design matrix A includes an intercept. For model x, squared residual f_i(x) = (a_i^T x - b_i)^2; the summed objective is SSE(P,x) = sum_i f_i(x). The reference x* is the minimum-norm solution returned by NumPy lstsq and opt = SSE(P,x*). Under independent homoskedastic Gaussian errors, OLS is a maximum-likelihood estimator; the computational objective itself does not require that assumption. Ridge (unpenalized intercept), PCR and the mean-only model provide comparative regression baselines. Lambda and k are chosen by internal validation only. The alternative full-data pivoted-QR and Gram eigensolve diagnostics test whether the apparent speed-up is solver-specific. The Gram representation retains A^T A, A^T b and b^T b, exactly representing the quadratic objective in real arithmetic; solving the normal equations squares the condition number.

The natural-log target helps accommodate skew but R² refers to variance in log delay, not variance in raw days. Sighting year may encode observation-window truncation: older sightings have had longer to be reported. Retrospective quality/hoax flags may be known only at filing or review. To quantify these issues, compare mean-only, year-only, no-year, no-year/no-quality and full-feature models, refitting the design independently for each specification; add a predeclared cubic-year comparator as a separate diagnostic; temporal validation orders training records by reported date and keeps whole cutoff dates on one side. No results from these diagnostics change the primary feature set or chosen size.

Predeclare the six summary sizes and five repetitions. Select the smallest coreset size whose median internal validation RMSE is within 1% of the full inner-fit model (relative increase at most 0.01). If none meets this, select the largest and disclose failure. Final test plots evaluate all predefined sizes for the course requirement, but test scores do not drive selection.

## 3. Sampling and sketching

For each size m and repetition, use a unique seed derived from (42,m,rep), and independent child streams for coreset rough fits and draws. All methods retain the same columns and use the same weighted OLS solver. The augmented row matrix D = [A b] allows the sketch to preserve both A and b jointly.

- Uniform baseline: sample m rows without replacement, each weight n/m.
- Length-squared: p_i proportional to ||D_i||², draw with replacement, weight 1/(m p_i). This gives an unbiased estimator of D^T D, not a guarantee of better prediction.
- Gaussian: S has iid N(0,1/m) entries; solve min ||SAx-Sb||². Dense sketch construction costs O(mnd), potentially more than a full fit.
- Sparse signed hash: one ±1 per column in S; independently hash each row into one of m buckets. E[S^T S] = I.
- Empirical sensitivity: obtain five rough least-squares models from independent random samples of 1,000 training rows. Compute alpha_t = SSE(P,x_tilde)/opt and s_i = max_t [f_i(x_tilde)/SSE(P,x_tilde)+1/n]. Let S_total = sum_i s_i and p_i = s_i/S_total. Draw m rows with replacement and assign 1/(m p_i).

For weighted fitting, multiply each sampled row and target by sqrt(weight). For independent with-replacement draws, the expected weighted sample objective equals the full objective for each fixed x. This does not establish a uniform approximation guarantee over all x. The prescribed score is an empirical proxy, not necessarily an upper bound on the true supremum sensitivity. Since each rough fit contributes normalized residual weights summing to 1, plus 1/n per row, the max-score total necessarily lies between 2 and 6. Report the maximum alpha, median S across runs and a histogram of one identified run's normalized scores.

## 4. Required plots and timing

| Guideline | Revised implementation |
|---|---|
| Plot 1 | Test RMSE, median and min–max bars at six sizes, all methods and full model line. |
| Plot 2 | Full training median, summary training-only and build+train medians for non-uniform methods, uniform total; speed-up table. |
| Plot 3 | SSE(P,y*)/opt - 1 on training; compare coreset and uniform. |
| Plot 4 | Use F(Q,x) = SSE(Q,x)/|Q|, so the specified ratio is comparable across unequal sample sizes. Also export literal sum-loss interpretation and same-test-set loss ratio. |
| Plot 5 | Relative L2 difference of test prediction vectors, coreset and uniform; compare fitted log–log slopes. |
| Sensitivity | Log-x histogram and total score/worst alpha. |

Plot 4: normalization is an explicitly declared interpretation of the assignment because raw test SSE is roughly proportional to test-set size. Both interpretations are reported rather than silently changing the denominator. The full model's normalized train-to-test gap is a reference, not a lower bound. A summary model can occasionally score better on test.

Plot 5: the corrected full training design is identifiable, but small summaries may lose rank. Two different sampled coefficient vectors can induce the same sampled predictions. Compare ||A_test(y*-x*)||₂ / ||A_test x*||₂, as permitted for parameters that cannot be directly compared. The exact training identity is SSE(P,y*)-opt = ||A(y*-x*)||². It does not imply the Euclidean coefficient difference, or the test prediction difference, has exactly half the training loss-gap slope. Observed slopes are empirical.

All times are wall-clock from the shared prepared design. Summary build includes method-specific preparation, including row norms, augmentation, rough fits and residual passes. Train time includes weighted scaling and solve. Report median of each run's build+train, not median(build)+median(train). Full-model ingestion and common preprocessing are excluded symmetrically. Compare full NumPy lstsq against each summary using the same solver; alternative ridge and QR timings are contextual comparisons, not the same objective/solver. Report ratios below one as slowdowns rather than speed-ups, and absolute seconds saved (possibly negative).

## 5. Interpretation and limitations

A practically meaningful conclusion compares absolute test RMSE differences, R² changes, actual runtime and median training/test gaps. A percentage reduction in the *excess* RMSE above the full model may be mathematically correct but can exaggerate a tiny absolute difference; report absolute and relative RMSE differences together. If uniform is faster, or a full-data solver is faster than a coreset, state it. A non-superiority result is scientifically informative. Do not claim all individual runs win merely because all medians do; paired win counts are descriptive, not independent hypothesis tests.

The same fixed outer test set and repetitions measure randomness of summaries, not sampling uncertainty across independent populations. No significance test is necessary under the course rubric. The data are self-selected reports, may contain duplicate events, are right-truncated by the collection window, and are subject to parsing and recall errors. Temporal validation and ablations diagnose but cannot eliminate these limitations. Timing is hardware/software specific. The empirical score is course-prescribed, not a demonstrated theoretical epsilon-coreset.

## 6. Reproducibility and completion gate

Execute the synthetic tests, run the notebook from the raw file, inspect every output and regenerate the report and slides from schema-version-3 results. A source-code correction alone is not an executed result. The previous output folders and PowerPoint are retained for provenance and must not be used for submission of the corrected method.

**Submission criteria:** 150 run records, correct fixed split, five repetitions per size/method, no test-driven selection, finite metrics, weights positive, empirical S in [2,6], near-nonnegative training gap, least-squares identity within numerical tolerance, six sizes, required plots and histogram, generated results report and revised nine-slide deck. Inspect the actual presentation visually before submitting.

Reference: CSE558 Data Science, Monsoon 2026, IIIT-Delhi, *End-Term Project Presentation Guidelines*, two-page course handout (user-provided). Source data: [NUFORC](https://nuforc.org/), [Kaggle UFO Sightings](https://www.kaggle.com/datasets/joebeachcapital/ufo-sightings), [Timothy Renner scraper](https://github.com/timothyrenner/nuforc_sightings_data).

## 7. Extended diagnostics and competing explanations

The prescribed empirical coreset algorithm is unchanged. In addition to matched summary size, compare median total runtime and median test RMSE across the entire predeclared grid. A configuration is Pareto-dominated if another has no greater runtime or RMSE and is strictly better on at least one. This is descriptive evaluation, not model selection. A coreset can be worthwhile under a storage constraint yet dominated under a compute constraint. Validation-only size selection remains the sole recommendation rule for the coreset.

The original uniform baseline uses sampling without replacement. The supplementary uniform-with-replacement comparison controls for replacement without replacing the required baseline. Report distinct rows, maximum and 95th-percentile weights, draw-level ESS = (sum w)^2 / sum w^2, and aggregate-row ESS computed after adding weights of duplicate indices. These are weight concentration diagnostics, not direct measures of regression information. Sketch rows are synthetic, so unique source rows and ESS are not applicable.

Compare the normalized empirical score with the augmented leverage diag(D D^+), computed from the retained left singular vectors of D=[A b]. Report rank, Spearman correlation and overlap of the highest-scoring 1% of observations. The comparison diagnoses whether high-leverage observations receive attention without changing the course-prescribed coreset. No additional coreset algorithm or rough-fit-size tuning is introduced.

Memory is assessed using retained summary-array bytes, a bounded dense random block (64 MiB) and separate tracemalloc peak allocation runs at the validation-selected size. Traced peaks exclude some native library allocations and are not peak process RSS. Measurement runs are separate from timed benchmarks; method order is randomized to mitigate order effects. Timing includes method-specific construction but excludes common preprocessing and diagnostics.

The additional experiments are predeclared before revised data execution. No observed result is used to retroactively choose features, alter the coreset formula, or tune the summary size. The final presentation should explicitly acknowledge trade-offs and any non-superiority rather than manufacture a favorable outcome.
