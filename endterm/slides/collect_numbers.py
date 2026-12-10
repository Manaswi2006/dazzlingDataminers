"""Collects the numbers the slides quote from ../outputs into numbers.json. Run after the notebook."""
import json
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "outputs_v2"
key = json.load(open(OUT / "key_numbers.json"))
assert key.get("schema_version") == 3, "Run the corrected notebook first"
med = pd.read_csv(OUT / "medians.csv").set_index(["method", "m"])
models = pd.read_csv(OUT / "model_comparison.csv")
sens = pd.read_csv(OUT / "sensitivity_stats.csv", index_col=0)["value"]
slopes = pd.read_csv(OUT / "slopes.csv", index_col=0)
size = pd.read_csv(OUT / "size.csv", index_col=0)
rows = pd.read_csv(OUT / "row_norms.csv", index_col=0)["value"]

m0 = key["m_chosen"]
full_rmse, full_r2, T_full = key["full_rmse"], key["full_r2"], key["T_full"]
methods = ["uniform", "length-squared", "gaussian sketch", "sparse sketch", "coreset"]


def at(meth, m, col):
    return float(med.loc[(meth, m), col])


speed = {meth: {int(m): T_full / (at(meth, m, "t_total")) for m in key["sizes"]}
         for meth in methods}
excess = {meth: at(meth, m0, "test_rmse") - full_rmse for meth in methods}

nums = {
    **key,
    "size": size.to_dict(orient="index"),
    "models": models.to_dict(orient="records"),
    "speedup": speed,
    "at_chosen": {meth: {"rmse": at(meth, m0, "test_rmse"), "r2": at(meth, m0, "test_r2"),
                         "t_total": at(meth, m0, "t_total"),
                         "gap_train": at(meth, m0, "gap_train"), "gap_test": at(meth, m0, "gap_test"),
                         "param_diff": at(meth, m0, "param_diff"), "excess_rmse": excess[meth]}
                  for meth in methods},
    "gap_ratio": {int(m): at("uniform", m, "gap_train") / at("coreset", m, "gap_train")
                  for m in sorted({m for _, m in med.index})},
    "sens": sens.to_dict(),
    "slopes": slopes.to_dict(),
    "row_norms": rows.to_dict(),
    "small_m": key["sizes"][1],
    "excess_small": {meth: at(meth, key["sizes"][1], "test_rmse") - full_rmse for meth in methods},
    "build_ratio_coreset_uniform": at("coreset", m0, "t_total")
                                   / at("uniform", m0, "t_total"),
    "ablation": pd.read_csv(OUT / "ablation.csv").to_dict(orient="records"),
    "solvers": pd.read_csv(OUT / "solver_comparison.csv").to_dict(orient="records"),
    "paired": pd.read_csv(OUT / "paired_comparison.csv").to_dict(orient="records"),
    "pareto": pd.read_csv(OUT / "pareto.csv").to_dict(orient="records"),
    "gram": pd.read_csv(OUT / "sufficient_statistics.csv").to_dict(orient="records"),
    "memory": pd.read_csv(OUT / "memory_profile.csv").to_dict(orient="records"),
    "leverage": pd.read_csv(OUT / "leverage_diagnostics.csv").to_dict(orient="records"),
    "pcr10_loss": float(models.loc[models.model == "PCR (k=10)", "test RMSE"].iloc[0] - full_rmse),
}
json.dump(nums, open(Path(__file__).with_name("numbers_v2.json"), "w"), indent=2, allow_nan=False)
print(json.dumps({k: nums[k] for k in ["at_chosen", "speedup", "gap_ratio", "row_norms"]}, indent=1))
