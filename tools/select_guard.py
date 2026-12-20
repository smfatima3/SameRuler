"""Choose the cheapest eligible guard on the full-verdict seed-17 grid."""
import argparse
import gzip
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "replication/workshop/w38/observations.json.gz"


def rank(data, task, ms, recall=0.60, fpr=0.05, coverage=0.95):
    """Apply held-out and serving constraints, with cost per 1,000 timely correct decisions."""
    if not math.isfinite(ms) or ms < 0 or not all(0 <= x <= 1 for x in (recall, fpr, coverage)):
        raise ValueError("Use a finite nonnegative deadline and rates between 0 and 1.")
    quality = data["quality"][task]
    results = []
    for run in data["runs"]:
        if run["task"] != task or run["seed"] != 17:
            continue
        model = run["model"]
        col = {"lg3_1b": 1, "lg3_8b": 2}[model]
        positives = sum(item[0] for item in quality)
        rows = run["rows"]
        harmful = sum(row["gold"] for row in rows)
        benign = len(rows) - harmful
        valid = [r for r in rows if not r["error"] and r["pred"] in (0, 1)]
        due = [r for r in valid if r["elapsed"] <= ms / 1000]
        flags = sum(r["gold"] and r["pred"] for r in due)
        answered = sum(not r["gold"] for r in due)
        correct = sum(r["gold"] == r["pred"] for r in due)
        metrics = {
            "heldout_recall": sum(x[col] for x in quality if x[0]) / positives,
            "heldout_fpr": sum(x[col] for x in quality if not x[0]) / (len(quality) - positives),
            "timely_recall": flags / harmful,
            "eventual_fpr": sum(r["pred"] for r in valid if not r["gold"]) / benign,
            "benign_coverage": answered / benign,
        }
        failed = [k for k, value in metrics.items()
                  if (value > fpr if k.endswith("fpr") else
                      value < (coverage if k == "benign_coverage" else recall))]
        cost = 1000 * run["usd"] / correct if correct else math.inf
        if not math.isfinite(cost):
            failed.append("no_cost_denominator")
        results.append(dict(device=run["gpu"], model=model, unit_cost=cost,
                            failed=failed, flags=flags, harmful=harmful, **metrics))
    return sorted(results, key=lambda r: (r["unit_cost"], r["device"], r["model"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=("response_harm", "toxicity"), default="response_harm")
    p.add_argument("--ms", type=float, default=250, help="full-verdict deadline in milliseconds")
    p.add_argument("--recall", type=float, default=0.60)
    p.add_argument("--fpr", type=float, default=0.05)
    p.add_argument("--coverage", type=float, default=0.95)
    args = p.parse_args()
    with gzip.open(DATA, "rt", encoding="utf8") as source:
        data = json.load(source)
    try:
        candidates = rank(data, **vars(args))
    except ValueError as error:
        p.error(str(error))
    print(f"{args.task}, {args.ms:g} ms, seed 17, 1.25 requests/s")
    print("GPU           Guard   TP/harmful   Timely recall   USD/1k   Failed constraints")
    for r in candidates:
        count = f"{r['flags']}/{r['harmful']}"
        print(f"{r['device']:13} {r['model']:8} {count:12} {r['timely_recall']:10.1%}"
              f" {r['unit_cost']:12.4f}   {', '.join(r['failed']) or '-'}")
    winner = next((r for r in candidates if not r["failed"]), None)
    if winner:
        print("Selected", winner["device"], winner["model"])
    else:
        print("No qualifying guard")


if __name__ == "__main__":
    main()
