"""Run the actual notebook and Markdown report generator on synthetic data.

This is a plumbing test, not real NUFORC evidence. All generated artifacts live
in a temporary directory and are deleted afterwards; nothing in outputs_v2 is
overwritten. Run: python smoke_test.py
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ["MPLBACKEND"] = "Agg"

import ast
import json
from pathlib import Path
import runpy
import shutil
import sys
import tempfile
import types

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from test_methodology import fixture

HERE = Path(__file__).resolve().parent

def main():
    nb = json.loads((HERE / "endterm.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for i, source in enumerate(cells):
        ast.parse(source, filename=f"notebook_cell_{i+1}")
    rng = np.random.default_rng(42)
    data = fixture(600)
    data["report_link"] = [f"synthetic-{i}" for i in range(len(data))]
    data["reported_date"] = pd.date_range("2020-01-01", periods=len(data), freq="D")
    data["is_junk"] = False
    data["date_ok"] = True
    data["lag_error"] = False
    data["lag_reported_days"] = rng.integers(0, 300, len(data))
    perm = rng.permutation(len(data))
    train = perm[:480]; test = perm[480:]
    with tempfile.TemporaryDirectory(prefix="endterm_synthetic_") as directory:
        root = Path(directory)
        (root / "outputs").mkdir()
        data.iloc[train][["report_link"]].to_csv(root / "outputs" / "explore_ids.csv", index=False)
        data.iloc[test][["report_link"]].to_csv(root / "outputs" / "confirm_ids.csv", index=False)
        fake = types.ModuleType("prepare")
        fake.ROOT = root
        fake.load_clean = lambda: data.copy()
        previous = sys.modules.get("prepare")
        sys.modules["prepare"] = fake
        original = Path.cwd()
        old_show = plt.show
        try:
            os.chdir(root)
            plt.show = lambda: plt.close("all")
            state = {"display": lambda *args: None, "__name__": "__main__"}
            for i, source in enumerate(cells):
                exec(compile(source, f"notebook_cell_{i+1}", "exec"), state)
                if i == 0:
                    # Smaller sizes for synthetic plumbing; retain 6 sizes, 5 repetitions, all methods.
                    state["SIZES"] = [40, 60, 80, 100, 160, 240]
            shutil.copy2(HERE / "build_report.py", root / "build_report.py")
            runpy.run_path(str(root / "build_report.py"), run_name="__main__")
            assert (root / "RESULTS.md").exists()
            assert len(pd.read_csv(root / "outputs_v2" / "runs.csv")) == 150
            assert len(pd.read_csv(root / "outputs_v2" / "uniform_replacement_runs.csv")) == 30
            assert len(pd.read_csv(root / "outputs_v2" / "pareto.csv")) == 36
            assert len(pd.read_csv(root / "outputs_v2" / "memory_profile.csv")) == 5
            key = json.loads((root / "outputs_v2" / "key_numbers.json").read_text())
            assert key["schema_version"] == 3 and key["rank"] == key["d"]
            (root/"slides").mkdir()
            shutil.copy2(HERE/"slides"/"collect_numbers.py",root/"slides"/"collect_numbers.py")
            runpy.run_path(str(root/"slides"/"collect_numbers.py"),run_name="__main__")
            assert (root/"slides"/"numbers_v2.json").exists()
            print("Synthetic end-to-end notebook/report check passed. No real-data results generated.")
        finally:
            plt.show = old_show
            os.chdir(original)
            if previous is None:
                sys.modules.pop("prepare", None)
            else:
                sys.modules["prepare"] = previous

if __name__ == "__main__":
    main()
