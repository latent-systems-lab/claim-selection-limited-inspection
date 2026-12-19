from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis.cohort_exports import paired_pool_bootstrap, _write_latex
from src.utils import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create paired pool-bootstrap study effects.")
    parser.add_argument("--config", default="configs/feverous_primary.yaml")
    parser.add_argument("--metrics", default=None)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = load_config(args.config)
    run_id = config.get("run_id", config.get("experiment_name", "study_primary"))
    metrics_path = Path(args.metrics or f"data/processed/{run_id}/pilot_metrics_by_artifact.parquet")
    output_dir = Path(args.output_dir or f"outputs/{run_id}/tables")
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(metrics_path)
    frame = frame[frame["primary_eligible"].astype(bool)]
    bootstrap = config.get("bootstrap", {})
    paired = paired_pool_bootstrap(
        frame,
        samples=int(bootstrap.get("samples", 5000)),
        seed=int(bootstrap.get("seed", 47)),
        ci_level=float(config.get("ci_level", 0.95)),
    )
    paired.to_csv(output_dir / "paired_effects.csv", index=False)
    paired.to_json(output_dir / "paired_effects.json", orient="records", indent=2)
    _write_latex(paired, output_dir / "paired_effects.tex")
    print(json.dumps({"rows": len(paired), "output_dir": str(output_dir)}, indent=2))
