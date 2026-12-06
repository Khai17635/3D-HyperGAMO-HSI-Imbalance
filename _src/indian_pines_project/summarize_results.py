from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


METRICS = ["oa", "aa", "macro_f1", "g_mean", "kappa", "nll", "brier"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Gộp kết quả nhiều model/seed thành CSV")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--output-dir", default="summary")
    args = parser.parse_args()

    rows = []
    for metrics_path in sorted(Path(args.runs_dir).rglob("test_metrics.json")):
        config_path = metrics_path.with_name("config.json")
        if not config_path.exists():
            continue
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        config = json.loads(config_path.read_text(encoding="utf-8"))
        method = config.get("method", config.get("variant", metrics_path.parent.name))
        row = {"method": method, "seed": int(config["seed"]), "run_dir": str(metrics_path.parent)}
        row.update({metric: metrics[metric] for metric in METRICS})
        rows.append(row)
    if not rows:
        raise SystemExit(f"Không tìm thấy test_metrics.json hợp lệ bên dưới {args.runs_dir}")

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    raw = pd.DataFrame(rows).sort_values(["method", "seed"])
    raw.to_csv(output / "all_seeds.csv", index=False)
    summary = raw.groupby("method")[METRICS].agg(["mean", "std"])
    summary.to_csv(output / "mean_std.csv")
    print(summary)


if __name__ == "__main__":
    main()

