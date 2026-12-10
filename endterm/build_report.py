"""Generate endterm/RESULTS.md only after a complete corrected real-data run."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs_v2"
KEY = OUT / "key_numbers.json"

def table(df, digits=5):
    """Markdown table without an extra tabulate dependency."""
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return f"{v:.{digits}g}"
        return str(v).replace("|", "\\|").replace("\n", " ")
    header = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"]*len(header)) + " |"]
    lines.extend("| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False, name=None))
    return "\n".join(lines)

def main():
    if not KEY.exists():
        raise SystemExit("No complete corrected run. Execute endterm.ipynb first.")
    k = json.loads(KEY.read_text())
    assert k["schema_version"] == 2
    sizes, reps, m = k["sizes"], k["reps"], k["m_chosen"]
    assert len(sizes) >= 5 and reps == 5 and m in sizes
    runs = pd.read_csv(OUT / "runs.csv")
    assert len(runs) == len(sizes)*reps*5
    assert not runs.duplicated(["method","m","rep"]).any()
    assert (runs.groupby(["method","m"]).size() == reps).all()
    assert np.allclose(runs.t_total, runs.t_build + runs.t_train)
    med = pd.read_csv(OUT / "medians.csv")
    full = pd.read_csv(OUT / "model_comparison.csv")
    summary = pd.read_csv(OUT / f"summary_m{m}.csv")
    c = summary.set_index("method").loc["coreset"]
    u = summary.set_index("method").loc["uniform"]
    l = summary.set_index("method").loc["length-squared"]
    paired = pd.read_csv(OUT / "paired_comparison.csv")
    val = pd.read_csv(OUT / "validation_medians.csv")
    elig = val.loc[val.relative_change <= k["validation_tolerance"], "m"]
    assert bool(len(elig)) == k["validation_met"]
    assert int(elig.min() if len(elig) else max(sizes)) == m
    absolute = u.test_rmse-c.test_rmse
    relative = 100*absolute/u.test_rmse
    excess_u, excess_c = u.test_rmse-k["full_rmse"], c.test_rmse-k["full_rmse"]
    excess = (f"Relative reduction in excess RMSE above full OLS: {100*(excess_u-excess_c)/excess_u:.3f}%."
              if excess_u > 0 and excess_c >= 0 else "Excess-RMSE percentage is not reported because the reference excess is nonpositive or the summary beats full OLS.")
    qr = pd.read_csv(OUT / "solver_comparison.csv")
    sensitivity = pd.read_csv(OUT / "sensitivity_stats.csv").rename(columns={"Unnamed: 0":"statistic"})
    slopes = pd.read_csv(OUT / "slopes.csv").rename(columns={"Unnamed: 0":"method"})
    ablation = pd.read_csv(OUT / "ablation.csv")
    temporal = pd.read_csv(OUT / "temporal_validation.csv")
    text = [
        "# CSE558 End-Term — Corrected experimental results",
        "Generated from schema-version-2 real-data outputs. Methodological definitions and limitations: [REPORT.md](REPORT.md).",
        "## Fixed dataset and model",
        f"Training rows: {k['n']:,}; test rows: {k['n_test']:,}; design columns (including intercept): {k['d']}; numerical rank: {k['rank']}. Full OLS test RMSE: {k['full_rmse']:.6f}; test R²: {k['full_r2']:.6f}; median full fit: {k['T_full']:.6f} s. RMSE is in natural-log delay units.",
        table(full),
        "## Validation-only size selection",
        f"Selected {m:,} rows ({100*m/k['n']:.3f}% of training), with tolerance {100*k['validation_tolerance']:.1f}%. " + ("The tolerance was met on inner validation." if k["validation_met"] else "No size met the tolerance; the largest was selected and the tolerance is not claimed."),
        table(val[["m","validation_rmse","full_validation_rmse","relative_change"]]),
        "## Summary results at the selected size",
        table(summary),
        f"Coreset versus uniform: signed RMSE improvement {absolute:.6f} log units ({relative:.3f}% of uniform RMSE); {excess} Coreset time is {c.t_total:.6f} s versus uniform {u.t_total:.6f} s (ratio {c.t_total/u.t_total:.3f}). Coreset saves {k['T_full']-c.t_total:.6f} s versus full NumPy OLS (negative means slower). Length-squared RMSE {l.test_rmse:.6f}, total time {l.t_total:.6f} s. These are measured trade-offs, not a universal superiority claim.",
        "## Descriptive paired comparison",
        table(paired),
        f"Coreset lower-RMSE comparisons: {int(paired.coreset_rmse_wins.sum())}/{int(paired.repetitions.sum())}. These are repeated summaries on a common dataset, not independent inferential experiments.",
        "## Sensitivity and slopes",
        table(sensitivity), table(slopes),
        "Plot 5 uses test prediction vectors; its slope need not be exactly half the training-gap slope.",
        "## Year and retrospective quality ablation",
        table(ablation),
        "Compare year-only and no-year performance before interpreting the full-model R². A high year-only score may reflect the finite observation window rather than reporting behaviour.",
        "## Temporal robustness within training",
        table(temporal),
        "The chronological validation uses only outer training data; it is a supplementary check, not a replacement for the required fixed split.",
        "## Alternative full-data solver",
        table(qr),
        "Speed-up figures refer to the fixed NumPy least-squares solver. Do not claim all full-data solvers are slower.",
        "## Required figures",
    ]
    for filename, label in [
        ("plot1_rmse_vs_m","Plot 1 — test RMSE"),("plot2_time_vs_m","Plot 2 — time"),
        ("sensitivity_hist","Sensitivity distribution"),("plot3_gap_train","Plot 3 — training gap"),
        ("plot4_gap_test","Plot 4 — mean-loss test gap"),("plot4_literal_sse","Supplement — literal summed-SSE test gap"),
        ("plot5_param_diff","Plot 5 — prediction-vector difference")]:
        fig = ROOT / "figures_v2" / (filename+".png")
        assert fig.exists(), f"Missing {fig}"
        text.append(f"![{label}](figures_v2/{filename}.png)")
    text.extend(["## Limitations", "Retrospective self-selected reports; finite collection window; previously examined midterm confirmation set; no causal or prospective claim; empirical sensitivity does not prove a universal coreset guarantee. Timing excludes common ingestion/preprocessing and depends on hardware. See REPORT.md."])
    target = ROOT / "RESULTS.md"
    target.write_text("\n\n".join(text)+"\n",encoding="utf-8")
    print("Wrote",target)

if __name__ == "__main__":
    main()
