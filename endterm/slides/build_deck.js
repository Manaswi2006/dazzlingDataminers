// Builds endterm_presentation.pptx from numbers.json and ../figures/*.png.
// Run: python collect_numbers.py && node build_deck.js   (needs the pptxgenjs npm package)
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");

const HERE = __dirname;
const FIG = path.join(HERE, "..", "figures_v2");
const N = JSON.parse(fs.readFileSync(path.join(HERE, "numbers_v2.json"), "utf8"));
if (N.schema_version !== 3) throw new Error("Run corrected notebook and collect_numbers.py first");
const currentKey = JSON.parse(fs.readFileSync(path.join(HERE,"..","outputs_v2","key_numbers.json"),"utf8"));
if (N.run_utc !== currentKey.run_utc || currentKey.schema_version !== 3) throw new Error("Stale slide numbers: rerun collect_numbers.py");
const OUTFILE = path.join(HERE, "endterm_presentation_v2.pptx");

const THEME = {
  name: "Night Sky",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B1E28", lt1: "FFFFFF", dk2: "0B132B", lt2: "EEF1F6",
    accent1: "F2A541", accent2: "3A506B", accent3: "D62728", accent4: "1F77B4",
    accent5: "2CA02C", accent6: "7F7F7F", hlink: "1F77B4", folHlink: "3A506B",
  },
};
const HEX = THEME.colors;

// ---------- formatting helpers ----------
const f = (x, d = 2) => Number(x).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const i0 = (x) => Number(x).toLocaleString("en-US", { maximumFractionDigits: 0 });
const pct = (x, d = 1) => `${f(100 * x, d)}%`;
const m0 = N.m_chosen;
const C0 = N.at_chosen;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "End-term: scalable least squares on NUFORC reporting delays";
pres.author = "dazzlingDataminers";
const C = pres.SchemeColor;
const W = 13.333;

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.9, fontFace: THEME.headFontFace, fontSize: 40, bold: true, color: C.background1, valign: "bottom", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.15, w: 11.7, h: 1.6, fontFace: THEME.bodyFontFace, fontSize: 18, color: C.background2, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONCLUSION_DARK",
  background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 0.45, w: 11.7, h: 1.2, fontFace: THEME.headFontFace, fontSize: 34, bold: true, color: C.background1, valign: "middle", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontFace: THEME.bodyFontFace, fontSize: 10, color: HEX.lt2, align: "right" },
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.lt1 },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontFace: THEME.headFontFace, fontSize: 32, bold: true, color: C.text2, valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "CSE558 Data Science  ·  End-term  ·  dazzlingDataminers", options: { x: 0.6, y: 7.0, w: 8, h: 0.3, fontFace: THEME.bodyFontFace, fontSize: 10, color: C.accent6, margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontFace: THEME.bodyFontFace, fontSize: 10, color: HEX.accent6, align: "right" },
});

// ---------- building blocks ----------
function title(slide, t) { slide.addText(t, { placeholder: "title" }); }

function text(slide, runs, o) {
  slide.addText(runs, { isTextBox: true, fontFace: THEME.bodyFontFace, fontSize: 15, color: C.text1, valign: "top", margin: 0, paraSpaceAfter: 6, ...o });
}

function bullets(slide, items, o) {
  const runs = items.map((it, k) => {
    const parts = Array.isArray(it) ? it : [{ text: it }];
    return parts.map((p, j) => ({
      text: p.text,
      options: { bold: !!p.bold, color: p.color, bullet: j === 0 ? { indent: 15 } : undefined, breakLine: j === parts.length - 1 && k < items.length - 1 },
    }));
  }).flat();
  text(slide, runs, { paraSpaceAfter: 8, ...o });
}

function card(slide, x, y, w, h, fill, name) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: fill }, objectName: name });
}

function stat(slide, x, y, w, big, label, o = {}) {
  card(slide, x, y, w, 1.35, o.fill || C.background2, `stat ${label}`);
  text(slide, big, { x: x + 0.2, y: y + 0.12, w: w - 0.4, h: 0.65, fontFace: THEME.headFontFace, fontSize: o.size || 28, bold: true, color: o.color || C.accent2, valign: "middle" });
  text(slide, label, { x: x + 0.2, y: y + 0.8, w: w - 0.4, h: 0.45, fontSize: 12, color: o.labelColor || C.text1, valign: "top" });
}

function figure(slide, file, x, y, w, h, alt) {
  slide.addImage({ path: path.join(FIG, file), x, y, w, h, sizing: { type: "contain", w, h }, altText: alt, objectName: alt });
}

function table(slide, header, rows, o) {
  const hdr = header.map((h) => ({ text: h, options: { bold: true, color: HEX.lt1, fill: { color: HEX.dk2 }, fontSize: o.fontSize || 13 } }));
  const body = rows.map((r, k) => r.map((c) => {
    const cell = typeof c === "object" ? c : { text: String(c) };
    return { text: cell.text, options: { fontSize: o.fontSize || 13, color: HEX.dk1, bold: !!cell.bold, fill: { color: cell.fill || (k % 2 ? HEX.lt1 : HEX.lt2) } } };
  }));
  slide.addTable([hdr, ...body], { x: o.x, y: o.y, w: o.w, colW: o.colW, fontFace: THEME.bodyFontFace, border: { type: "solid", pt: 0.5, color: "D5DAE3" }, rowH: o.rowH || 0.38, valign: "middle", margin: 0.06 });
}

// ======================= slides =======================

// 0. Title
pres.addSection({ title: "Opening" });
let s;

// 1. Data and problem
pres.addSection({ title: "Data and model" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data and model" });
title(s, "1 · Data and problem");
card(s, 0.6, 1.35, 12.1, 1.1, C.background2, "problem statement");
text(s, [
  { text: "Problem: ", options: { bold: true, color: C.accent2 } },
  { text: "Retrospectively model log(1 + recorded reporting delay). Which summary best preserves accuracy at matched size, including build cost?" },
], { x: 0.85, y: 1.5, w: 11.6, h: 0.85, fontSize: 16, valign: "middle" });
const sz = N.size;
stat(s, 0.6, 2.75, 2.85, i0(sz["usable, encoded"].rows), "usable reports (of 141,247 cleaned)");
stat(s, 3.68, 2.75, 2.85, i0(sz["usable, encoded"].columns), "features after one-hot encoding");
stat(s, 6.76, 2.75, 2.85, `${f(sz["usable, encoded"].cells / 1e6, 1)}M`, `cells = rows × features (floor: 3M)`);
stat(s, 9.84, 2.75, 2.86, i0(N.n), `training rows; ${i0(N.n_test)} test rows (seed 42)`);
bullets(s, [
  [{ text: "Source: ", bold: true }, { text: "raw NUFORC reports (Kaggle, 141,261 records), deterministically cleaned; learned transforms fit on training only." }],
  [{ text: "Features: ", bold: true }, { text: "year, day, hour, log10 duration (+ missing flags), 3 quality flags, one-hot shape, country, month, weekday and US state; reference-coded, standardized and rank-filtered using training only." }],
  [{ text: "Left out: ", bold: true }, { text: "reported and posted dates and both delay columns, because they are the answer." }],
  [{ text: "Split: ", bold: true }, { text: "the midterm's 80/20 random split (seed 42), made once and reused by every run. Retrospective filed-report modelling; chronological validation within training probes temporal shift." }],
], { x: 0.6, y: 4.35, w: 12.1, h: 2.5, fontSize: 15 });
s.addNotes(`Rows: people's reports with a valid date and a delay of at least -1 day (-1 clipped to zero by convention). Sighting year may reflect the finite observation window. Quality flags may be retrospective. Encoded size ${i0(sz["usable, encoded"].rows)} x ${sz["usable, encoded"].columns} = ${i0(sz["usable, encoded"].cells)} cells.`);

// 2. Model
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data and model" });
title(s, "2 · Model: least squares");
bullets(s, [
  [{ text: "Least squares = MLE ", bold: true }, { text: "when the noise is Gaussian (L9). Training SSE = Σ (aᵢᵀx − bᵢ)²; Plot 4 uses mean loss." }],
  [{ text: "Why it fits: ", bold: true }, { text: "a continuous target; a numerical optimum x*, so opt and the gaps are measurable; prediction vectors can be compared (Plot 5); and the sketching results of L21–L22 are about this loss." }],
  [{ text: "Tuned on a 20% slice of the training set, ", bold: true }, { text: "never on test." }],
  [{ text: "Ridge (MAP, L10) ", bold: true }, { text: `picks λ = ${N.lam_best}: chosen by inner validation.` }],
  [{ text: "PCR (top-k singular vectors, L20) ", bold: true }, { text: `selects k = ${N.k_best} directions; k = 10 changes test RMSE by ${f(N.pcr10_loss, 2)}.` }],
], { x: 0.6, y: 1.45, w: 5.6, h: 5.3, fontSize: 15 });
const mrows = N.models.map((r) => [
  { text: r.model, bold: r.model.startsWith("least") },
  { text: f(r["test RMSE"], 4), bold: r.model.startsWith("least") },
  { text: f(Math.abs(r["test R2"]) < 5e-4 ? 0 : r["test R2"], 3), bold: r.model.startsWith("least") },
  { text: f(r["fit time (s)"], 2) },
]);
table(s, ["Model (fit on full training set)", "Test RMSE", "Test R²", "Fit (s)"], mrows, { x: 6.6, y: 1.55, w: 6.1, colW: [2.95, 1.1, 1.0, 1.05], rowH: 0.45, fontSize: 13 });
card(s, 6.6, 4.6, 6.1, 1.4, C.background2, "model takeaway");
text(s, [
  { text: `Least squares explains ${pct(N.full_r2, 0)} of the variance in log delay`, options: { bold: true, breakLine: true } },
  { text: `Test RMSE ${f(N.full_rmse, 3)} vs ${f(N.models.find((r) => r.model === "mean only")["test RMSE"], 3)} for the mean. We scale OLS as a fixed reference objective; ridge and PCR are validation-tuned comparators.` },
], { x: 6.85, y: 4.75, w: 5.6, h: 1.15, fontSize: 14 });
s.addNotes(`Fit times are medians. Year-only RMSE ${f(N.ablation.find(r=>r.model==="year only")["test RMSE"],4)}; no-year RMSE ${f(N.ablation.find(r=>r.model==="without year")["test RMSE"],4)}. OLS summaries share NumPy lstsq; ridge uses a different solver. See full-data QR and Gram diagnostics. Do not generalize speed-ups to all solvers.`);

// 3. Sampling or sketching
pres.addSection({ title: "Scaling" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Scaling" });
title(s, "3 · Fewer rows: sampling and sketching");
text(s, [{ text: `Rows only: n = ${i0(N.n)}, d = ${N.d}, rank = ${N.rank}, κ(A) = ${f(N.condition_number,1)}. D = [A b].`, options: {} }],
  { x: 0.6, y: 1.35, w: 5.3, h: 0.85, fontSize: 14 });
const methods = [
  ["Length-squared sampling (L21)", `pᵢ proportional to ‖[aᵢ bᵢ]‖², weight 1/(m pᵢ): the best AMM probabilities for DᵀD. Rows are uneven: the largest has ${i0(N.row_norms["max / median"])}× the median ‖row‖² (rare states and shapes).`, C.accent4],
  ["Gaussian sketch (L18, L22)", "S is m × n with N(0, 1/m) entries; solve min ‖SAx − Sb‖. Works for any data, but costs m·n·d to apply.", "9467BD"],
  ["Sparse hashed sketch (L15–16, L22)", "Each row is added with a random sign into one hashed bucket, like Count-Min. One pass over D.", C.accent5],
];
methods.forEach(([h, b, col], k) => {
  const y = 2.3 + k * 1.45;
  card(s, 0.6, y, 5.3, 1.3, C.background2, h);
  text(s, h, { x: 0.8, y: y + 0.1, w: 4.9, h: 0.35, fontSize: 15, bold: true, color: col });
  text(s, b, { x: 0.8, y: y + 0.45, w: 4.9, h: 0.8, fontSize: 12.5 });
});
figure(s, "plot1_rmse_vs_m.png", 6.15, 1.3, 6.6, 4.4, "Plot 1: test RMSE vs rows kept");
text(s, [
  { text: "Takeaway: ", options: { bold: true } },
  { text: `at m = ${i0(N.small_m)} length-squared and the coreset change full-model RMSE by ${f(N.excess_small['length-squared'], 3)} and ${f(N.excess_small.coreset, 3)}; uniform changes it by ${f(N.excess_small.uniform, 3)}. Selected m = ${i0(m0)} by validation (${N.validation_met ? "1% tolerance met" : "tolerance unmet; largest size"}).` },
], { x: 6.25, y: 5.8, w: 6.45, h: 0.95, fontSize: 13 });
s.addNotes("Each point is the median of 5 runs with new seeds; bars are min to max. Uniform draws m rows without replacement. The coreset curve is explained on slides 5 to 7. Sizes: 500, 1,000, 2,000, 5,000, 10,000, 20,000 rows.");

// 4. Time
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Scaling" });
title(s, "4 · Time: build + train against T_full");
figure(s, "plot2_time_vs_m.png", 0.5, 1.3, 6.9, 4.6, "Plot 2: time vs rows kept");
const sp = N.speedup;
const representativeSizes = [N.sizes[1],N.sizes[3],N.sizes[N.sizes.length-1]];
const srow = (name, key) => [name, ...representativeSizes.map((m) => ({ text: sp[key][m] >= 1 ? `${f(sp[key][m], 1)}×` : `${f(sp[key][m], 2)}×`, bold: key === "coreset" }))];
text(s, [{ text: "Speed-up = T_full ÷ (T_build + T_train), median of 5 runs", options: { bold: true } }], { x: 7.7, y: 1.35, w: 5.0, h: 0.35, fontSize: 13 });
table(s, ["Method", ...representativeSizes.map(m=>`m=${i0(m)}`)], [
  srow("uniform", "uniform"), srow("length-squared", "length-squared"), srow("sparse sketch", "sparse sketch"),
  srow("coreset", "coreset"), srow("Gaussian sketch", "gaussian sketch"),
], { x: 7.7, y: 1.8, w: 5.0, colW: [2.45, 0.85, 0.85, 0.85], rowH: 0.4, fontSize: 13 });
bullets(s, [
  [{ text: `T_full = ${f(N.T_full, 2)} s `, bold: true }, { text: "(median of 5 full lstsq fits)." }],
  [{ text: "Sampling construction: ", bold: true }, { text: "compare solid total-time and dotted training-only curves." }],
  [{ text: "The coreset pays for 5 rough fits ", bold: true }, { text: `and five full residual passes: ${f(N.build_ratio_coreset_uniform, 1)}× the time of uniform at m = ${i0(m0)}.` }],
  [{ text: "Dense Gaussian construction: ", bold: true }, { text: "may dominate total time; check the measured speed ratio." }],
], { x: 7.7, y: 4.4, w: 5.0, h: 2.5, fontSize: 13.5 });
s.addNotes("Wall-clock medians of build + train, including row norms. Speed-up is relative to full NumPy lstsq, not an optimized solver or ingestion. Compare ridge and pivoted QR as practical alternatives.");

// 5. Coreset: sensitivities
pres.addSection({ title: "Coreset" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Coreset" });
title(s, "5 · Coreset: rough models and sensitivities");
const steps = [
  ["1", "Five rough models", `Least squares on 5 uniform samples of 1,000 rows. Worst α = F(P, x̃ₜ)/opt = ${f(N.sens["worst alpha (max over runs)"], 2)} (median run ${f(N.sens["worst alpha (median over runs)"], 2)}).`],
  ["2", "Sensitivity of each row", "sᵢ = maxₜ [ fᵢ(x̃ₜ)/F(P, x̃ₜ) + 1/n ], fᵢ = squared residual; no clusters, so |G| = n."],
  ["3", "Sample and reweight", "m rows with pᵢ = sᵢ/S, weight 1/(m pᵢ); weighted least squares gives y*."],
];
steps.forEach(([k, h, b], j) => {
  const y = 1.4 + j * 1.2;
  s.addShape(pres.shapes.OVAL, { x: 0.6, y: y + 0.05, w: 0.5, h: 0.5, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: `step ${k}` });
  text(s, k, { x: 0.6, y: y + 0.05, w: 0.5, h: 0.5, align: "center", valign: "middle", bold: true, fontSize: 16, color: C.text2 });
  text(s, h, { x: 1.3, y, w: 4.6, h: 0.35, bold: true, fontSize: 15, color: C.accent2 });
  text(s, b, { x: 1.3, y: y + 0.38, w: 4.6, h: 0.75, fontSize: 13 });
});
stat(s, 0.6, 5.15, 1.7, f(N.sens["total sensitivity S"], 2), "total sensitivity S", { size: 24 });
stat(s, 2.42, 5.15, 1.7, `${f(N.sens["max / median"], 0)}×`, "max sᵢ / median sᵢ", { size: 24 });
stat(s, 4.24, 5.15, 1.7, pct(N.sens["share of S in top 1% of rows"], 1), "of S in the top 1% of rows", { size: 24 });
figure(s, "sensitivity_hist.png", 6.2, 1.3, 6.55, 4.3, "Histogram of s_i / S on log axes");
text(s, [
  { text: "Takeaway: ", options: { bold: true } },
  { text: `The top 1% of rows hold ${pct(N.sens['share of S in top 1% of rows'], 1)} of S. These are empirical scores, not a certified uniform sensitivity bound.` },
], { x: 6.3, y: 5.75, w: 6.4, h: 1.05, fontSize: 13 });
s.addNotes(`The prescribed score total lies in [2,6]. The histogram is one run; rough models are refit at each size and repetition. Spearman correlation with normalized augmented leverage: ${f(N.leverage[0].spearman_rho,3)}. No universal sensitivity guarantee is claimed.`);

// 6. Coreset: gaps
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Coreset" });
title(s, "6 · Coreset vs uniform: loss gaps");
figure(s, "plot3_gap_train.png", 0.5, 1.3, 6.1, 4.0, "Plot 3: training gap vs coreset size");
figure(s, "plot4_gap_test.png", 6.75, 1.3, 6.1, 4.0, "Plot 4: test gap vs coreset size");
const gr = N.gap_ratio;
const grVals = Object.values(gr);
stat(s, 0.6, 5.45, 3.9, `${f(Math.min(...grVals), 1)}–${f(Math.max(...grVals), 1)}×`, "uniform / coreset training-gap ratio across sizes", { size: 26 });
stat(s, 4.72, 5.45, 3.9, `${pct(C0.coreset.gap_train)} vs ${pct(C0.uniform.gap_train)}`, `training gap at m = ${i0(m0)}, coreset vs uniform`, { size: 26 });
stat(s, 8.84, 5.45, 3.86, `${pct(C0.coreset.gap_test)} vs ${pct(C0.uniform.gap_test)}`, `test gap at m = ${i0(m0)} (full model: ${pct(N.base_test_gap, 2)})`, { size: 26 });
s.addNotes("Plot 3 measures training approximation, not a proved universal guarantee. Plot 4 defines F as mean loss to compare unequal split sizes; the raw summed-SSE interpretation is in figures_v2/plot4_literal_sse. The dashed line is a reference, not a lower bound.");

// 7. Coreset: parameters
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Coreset" });
title(s, "7 · Coreset vs uniform: model difference");
figure(s, "plot5_param_diff.png", 0.5, 1.3, 7.0, 4.6, "Plot 5: relative prediction difference vs coreset size");
const sl = N.slopes;
stat(s, 7.85, 1.45, 2.35, f(sl.coreset["plot 3 gap_train"], 2), "slope of Plot 3 (coreset, log–log)", { size: 28 });
stat(s, 10.35, 1.45, 2.35, f(sl.coreset["plot 5 param_diff"], 2), "slope of Plot 5 (coreset, log–log)", { size: 28 });
bullets(s, [
  [{ text: "Compare the observed slopes. ", bold: true }, { text: "For OLS, F(P,y) − opt = ‖A(y − x*)‖². Plot 5 measures test prediction distance; the slope relationship is empirical, not exact." }],
  [{ text: `At m = ${i0(m0)}: `, bold: true }, { text: `‖A_test(y* − x*)‖/‖A_test x*‖ = ${f(C0.coreset.param_diff, 3)} (coreset) and ${f(C0.uniform.param_diff, 3)} (uniform).` }],
  [{ text: "Why compare predictions: ", bold: true }, { text: "one-hot columns and quality flags can be linearly dependent; individual coefficients need not be identifiable." }],
], { x: 7.85, y: 3.05, w: 4.85, h: 3.8, fontSize: 14 });
s.addNotes(`Uniform slopes: Plot 3 ${f(sl.uniform["plot 3 gap_train"], 2)}, Plot 5 ${f(sl.uniform["plot 5 param_diff"], 2)}. The design may be rank deficient, so compare predictions rather than coefficient vectors.`);

// 8. Accuracy/runtime trade-off (supplementary; not a test-driven selection rule)
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Trade-off" });
title(s, "8 · Accuracy versus total runtime");
figure(s, "pareto_runtime.png", 0.5, 1.3, 7.2, 4.8, "Observed accuracy–runtime Pareto frontier");
const coresetFront = N.pareto.filter(r=>r.method==="coreset");
const dominated = coresetFront.filter(r=>r.dominated).length;
const yearOnly = N.ablation.find(r=>r.model==="year only");
const noYear = N.ablation.find(r=>r.model==="without year");
const gram = N.gram[0];
bullets(s, [
  [{text: "Dominated coreset settings: ", bold:true}, {text: `${dominated}/${coresetFront.length} are beaten on both objectives (weakly on each, strictly on at least one).`}],
  [{text: "Year ablation: ", bold:true}, {text: `RMSE year only ${f(yearOnly["test RMSE"],3)}, without year ${f(noYear["test RMSE"],3)}. Interpret retrospective R² cautiously.`}],
  [{text: "Compact exact objective: ", bold:true}, {text: `Gram solver RMSE ${f(gram["test RMSE"],3)}, time ${f(gram["median time"],3)} s; numerical conditioning matters.`}],
  [{text: "Controls: ", bold:true}, {text: "Uniform with replacement, ESS, leverage and memory diagnostics in RESULTS.md."}],
], {x:7.95,y:1.55,w:4.75,h:5.2,fontSize:14});
s.addNotes("The Pareto plot is descriptive, not used to choose the summary size. The primary comparison is at fixed m, and the coreset rule is unchanged.");

// 9. Conclusion
pres.addSection({ title: "Conclusion" });
s = pres.addSlide({ masterName: "CONCLUSION_DARK", sectionTitle: "Conclusion" });
s.addText(`Validation-selected coreset: ${i0(m0)} rows (${pct(m0 / N.n, 1)} of training)`, { placeholder: "title" });
const cs = C0.coreset, un = C0.uniform, ls = C0["length-squared"];
const dstat = (x, big, label) => {
  card(s, x, 2.0, 2.85, 1.85, "1C2541", `conclusion ${label}`);
  text(s, big, { x: x + 0.2, y: 2.15, w: 2.45, h: 0.8, fontFace: THEME.headFontFace, fontSize: 30, bold: true, color: C.accent1, valign: "middle" });
  text(s, label, { x: x + 0.2, y: 2.95, w: 2.45, h: 0.85, fontSize: 13, color: C.background1 });
};
dstat(0.8, `${pct(cs.rmse / N.full_rmse - 1, 2)}`, `test RMSE ${f(cs.rmse, 4)} vs ${f(N.full_rmse, 4)} (full)`);
dstat(3.83, `${f(cs.r2 - N.full_r2, 3)}`, `test R² ${f(cs.r2, 3)} vs ${f(N.full_r2, 3)} (full)`);
dstat(6.86, `${f(N.speedup.coreset[m0], 2)}×`, `full ${f(N.T_full,3)} s; summary ${f(cs.t_total,3)} s; save ${f(N.T_full-cs.t_total,3)} s`);
dstat(9.89, `${pct((un.rmse - cs.rmse) / un.rmse, 2)}`, `RMSE reduction vs uniform (${f(un.rmse, 4)} to ${f(cs.rmse, 4)})`);
bullets(s, [
  [{ text: "Coreset vs uniform: ", bold: true, color: HEX.accent1 }, { text: `Training gaps ${pct(cs.gap_train,2)} vs ${pct(un.gap_train,2)}; total time ${f(cs.t_total,3)} vs ${f(un.t_total,3)} s. ${N.paired.reduce((a,b)=>a+b.coreset_rmse_wins,0)}/${N.paired.reduce((a,b)=>a+b.repetitions,0)} matched RMSE wins (descriptive).` }],
  [{ text: "Length-squared vs uniform: ", bold: true, color: HEX.accent1 }, { text: `RMSE ${f(ls.rmse,4)} vs uniform ${f(un.rmse,4)}; ${f(N.speedup["length-squared"][m0],2)}× full-OLS speed ratio, including row norms.` }],
  [{ text: "Caveats: ", bold: true, color: HEX.accent1 }, { text: "Retrospective data; finite time window; empirical scores; speed ratios relative to full NumPy lstsq. Check ablation and alternative solver." }],
], { x: 0.8, y: 4.3, w: 11.8, h: 2.6, fontSize: 15, color: C.background1 });
s.addNotes("The size was chosen using inner validation only, not test RMSE. See REPORT.md and outputs_v2 for ablations, timing and limitations.");

pres.writeFile({ fileName: OUTFILE }).then(async () => {
  if (process.env.APPLY_THEME) {
    const { applyTheme } = require(process.env.APPLY_THEME);
    await applyTheme(OUTFILE, THEME);
  }
  console.log("wrote", OUTFILE);
});
