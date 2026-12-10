# End-term: scalable least squares on recorded NUFORC reporting delays

CSE558 Data Science · Monsoon 2026 · IIIT-Delhi · dazzlingDataminers.

**Research question:** At matched summary sizes, which row-sampling/sketching method preserves retrospective reporting-delay regression accuracy best, after including the construction cost? Does the accuracy gain of a sensitivity coreset justify its overhead relative to uniform sampling?

**Status of revised analysis:** The corrected source and verification tests are in this branch. The original 224 MB raw JSON is not committed. The revised real-data notebook has not yet been executed here; do not quote old numerical results as revised results. The earlier `outputs/`, `figures/`, `slides/numbers.json` and `slides/endterm_presentation.pptx` are historical artifacts. The corrected run writes to `outputs_v2/`, `figures_v2/`, `slides/numbers_v2.json` and `slides/endterm_presentation_v2.pptx`. The corrected deck builder refuses legacy numbers. Twelve synthetic unit tests (six original and six additional diagnostics) passed on source copies verified against Git blob hashes. The saved pre-filter train and test ID lists contain 112,998 and 28,249 unique IDs respectively, with zero overlap. The full real-data run remains mandatory.

## Full end-term report

Read [ENDTERM_REPORT.md](ENDTERM_REPORT.md) for the extensive mathematical explanation, guideline-by-guideline mapping, all original measured tables and plots (clearly labelled legacy), interpretation, viva questions and final execution requirements. The shorter [REPORT.md](REPORT.md) documents the revised methodology; generated RESULTS.md will contain corrected real-data findings after execution.

## Data and setup

Download the raw `nuforc_reports.json` from the [Kaggle UFO Sightings dataset](https://www.kaggle.com/datasets/joebeachcapital/ufo-sightings), originally from NUFORC and scraped by Timothy Renner. Place it at `data/nuforc_reports.json` in the repository root. Use the same original raw file as the midterm, not the preprocessed CSV.

Expected SHA-256: `F9406EF4E239829B275C1AD8687F423EC5D7F09D9CF030E177938EDDAD326750`.

Use Python 3.12 and install the root requirements. Node.js and pptxgenjs are needed only for slides.

```bash
cd dazzlingDataminers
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

On Windows use the same commands from PowerShell. Optional custom theme: set APPLY_THEME to a valid helper module; otherwise the deck is built without that helper. No raw file is uploaded by these commands.

After a successful run check:
- `outputs_v2/key_numbers.json` exists and reports schema_version 3; its presence means the full notebook reached the final cell.
- `outputs_v2/runs.csv` contains 150 required records (6 sizes × 5 repetitions × 5 methods); each method/size has five runs. The additional uniform-with-replacement baseline has 30 separate records.
- `outputs_v2/validation_medians.csv` supports the selected size; inspect validation_met before claiming the tolerance was met.
- Check `ablation.csv`, `temporal_validation.csv`, `solver_comparison.csv`, `paired_comparison.csv` and the generated `RESULTS.md`.
- Review the five plots, the supplementary literal-SSE plot and sensitivity histogram, then open the revised slide deck and check readability. Do not present the legacy deck.

## Experimental protocol

- Preserve the saved outer 80/20 split by report_link; verify no overlap. It was previously examined in the midterm, so it is held out of end-term fitting, not a globally fresh independent sample.
- Retrospective target: natural log(1 + recorded delay in days); negative one-day delays clipped by convention. No report/posting date or delay is a feature. Model performance is in log units, not calendar days.
- Fit category frequency grouping, modal reference categories, one-hot vocabulary, imputation, standardization and rank selection exclusively on fit rows. Remove redundant missingness and weekend flags; unknown categories map to the training reference. Inner validation refits preprocessing independently.
- Use least squares with the same weighted solver across all summaries. Compare full OLS with validation-tuned ridge and PCR, mean baseline, and alternative pivoted-QR full fit. Add a compact Gram objective and cubic-year diagnostic, plus independently refitted ablations.
- Six sizes: 500, 1,000, 2,000, 5,000, 10,000, 20,000; five distinct repetitions each; uniform, length-squared, Gaussian sketch, sparse signed sketch, empirical sensitivity coreset.
- Choose the smallest coreset size meeting a predeclared 1% median validation RMSE tolerance; use the largest and report failure if no size meets it. Never choose size using test RMSE.
- Cold-start build + train time includes row norms and five rough fits/residual passes where applicable. Timing begins after shared data preparation. Report median of each run's total time, not the sum of separate medians.
- Plot 4 uses mean squared loss in its ratio to compare unequal split sizes; the literal summed-SSE version and same-test-set comparison are also exported. Plot 5 compares test predictions, avoiding non-identifiable coefficients.
- No hypothesis-test p-values are required or manufactured. Report absolute accuracy, descriptive paired wins, effect sizes, min–max bars and computational costs.

## Files

| File | Purpose |
|---|---|
| [REPORT.md](REPORT.md) | Methodology, rubric mapping, assumptions, limitations and interpretation |
| methodology.py | Training-only feature design, validation selection, empirical coreset utilities |
| test_methodology.py / test_diagnostics.py | Data-independent synthetic unit tests |
| diagnostics.py | Supplementary uniform replacement, Pareto, ESS, leverage and sufficient-statistics functions |
| smoke_test.py | Isolated synthetic notebook/report integration check |
| prepare.py | Deterministic cleaning |
| build_notebook.py / endterm.ipynb | Canonical notebook generator / notebook |
| build_report.py | Generates RESULTS.md from completed revised results |
| outputs_v2/ | Revised run tables, created locally by executing notebook |
| figures_v2/ | Revised plots, created locally |
| slides/ | Revised deck generator; legacy PPTX retained for provenance |

## Additional examiner-facing diagnostics

The prescribed five rough fits, empirical sensitivity formula, sampling probabilities and weights have not changed. The five required methods still produce 150 primary records. Supplemental uniform-with-replacement is kept separate so the course rubric remains intact.

| Output | Interpretation |
|---|---|
| pareto.csv / pareto_runtime.png | Descriptive median accuracy–runtime frontier; not a test-set tuning rule |
| uniform_replacement_runs.csv | Controls for replacement mechanism |
| sampling_diagnostics.csv | Distinct drawn rows, draw-level and aggregate-row ESS, weight percentiles, retained summary bytes |
| summary_ranks.csv | Min/median/max sampled matrix rank |
| leverage_diagnostics.csv / leverage_vs_sensitivity.png | Comparison of empirical scores with augmented leverage; no change to coreset |
| sufficient_statistics.csv | Exact quadratic representation size and measured Gram solver accuracy/time |
| memory_profile.csv | Separate Python/NumPy traced peak allocation profile at validation-selected size (not total RSS) |
| nonlinear_year.csv | Cubic-year diagnostic, if the identifiable year feature is retained |
| environment.json | Runtime environment, BLAS configuration and thread settings |

The dense Gaussian sketch uses a temporary random block bounded at 64 MiB. Timed method order is randomized within each size/repetition. The final deck has nine slides, including a separate Pareto discussion instead of a decorative cover slide. Do not claim a coreset wins at equal time until the revised real-data results establish that. Optional changes to the professor-prescribed rough-fit count/size or coreset algorithm are intentionally deferred.
