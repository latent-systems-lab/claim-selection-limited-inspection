"""Compute deterministic top-value audit composition frontiers."""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import pandas as pd

SUPPORTED_LABELS = {"SUPPORT", "SUPPORTED", "SUPPORTS"}


def claims_list(value: object) -> list[dict]:
    return list(json.loads(value)) if isinstance(value, str) else list(value)


def unsupported(claim: dict) -> bool:
    return str(claim["label"]).upper() not in SUPPORTED_LABELS


def pool_frontier(row: pd.Series, target_n: int, max_t: int) -> dict[int, float]:
    claims = claims_list(row["claims"])
    threshold = float(row["threshold_R"])
    best = {t: math.inf for t in range(max_t + 1)}
    for indices in itertools.combinations(range(len(claims)), target_n):
        selected = [claims[index] for index in indices]
        if sum(float(claim["value"]) for claim in selected) < threshold:
            continue
        count = sum(unsupported(claim) for claim in selected)
        ranked = sorted(
            selected,
            key=lambda claim: (-float(claim["value"]), str(claim.get("claim_id", ""))),
        )
        for t in range(max_t + 1):
            if all(not unsupported(claim) for claim in ranked[:t]):
                best[t] = min(best[t], count)
    return best


def analyze(label: str, path: Path, target_n: int, max_t: int) -> list[dict]:
    pools = pd.read_parquet(path)
    frontiers = [pool_frontier(row, target_n, max_t) for _, row in pools.iterrows()]
    rows = []
    for t in range(max_t + 1):
        feasible = sum(not math.isinf(frontier[t]) for frontier in frontiers)
        rows.append(
            {
                "study": label,
                "pools": len(frontiers),
                "targeted_slots_t": t,
                "evasion_feasible_pools": feasible,
                "evasion_feasible_rate": feasible / len(frontiers),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", action="append", required=True, metavar="LABEL:PARQUET")
    parser.add_argument("--target-n", type=int, default=6)
    parser.add_argument("--max-t", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = []
    for specification in args.study:
        label, raw_path = specification.split(":", 1)
        rows.extend(analyze(label, Path(raw_path), args.target_n, args.max_t))
    result = pd.DataFrame(rows)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.output, index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
