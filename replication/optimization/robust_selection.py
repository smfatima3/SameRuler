"""Recompute L40S response-harm deadlines offline from the released workshop data.

Run with Python 3.11+ from any directory. Pass a workshop directory or the
complete archive as an optional positional argument. No third-party dependencies.
"""
import argparse
import csv
import gzip
import io
import json
import math
import zipfile
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = ("lg3_1b", "lg3_8b")
CLOCKS = {"full": "elapsed", "first_verdict": "first_label_s"}
ALL = (17, 29, 43)
MATCHED = (29, 43)
TASK = "response_harm"
GPU = "L40S"


def read_inputs(path):
    def read_files(get):
        data = json.loads(gzip.decompress(get("w38/observations.json.gz")))
        curves = get("w38/results/deadline_curves.csv").decode("utf-8-sig")
        return data, csv.DictReader(io.StringIO(curves))
    if path.is_dir():
        return read_files(lambda name: (path / name).read_bytes())
    with zipfile.ZipFile(path) as z:
        return read_files(lambda name: z.read("workshop/" + name))


def write(out, name, rows):
    with (out / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def required(percent, n):
    return (percent * n + 99) // 100


def threshold(times, k):
    """First integer-ms deadline with at least k events, or None if impossible."""
    if k == 0:
        return 0
    if k > len(times):
        return None
    return times[k - 1]


@dataclass
class Trace:
    seeds: tuple
    harmful: int
    benign: int
    tp: list
    fp: list
    benign_valid: list
    all_valid: list

    def at(self, d):
        tp = bisect_right(self.tp, d)
        fp = bisect_right(self.fp, d)
        benign_valid = bisect_right(self.benign_valid, d)
        valid = bisect_right(self.all_valid, d)
        return dict(harmful=self.harmful, benign=self.benign, timely_tp=tp,
                    timely_harmful_recall=tp / self.harmful, eventual_tp=len(self.tp),
                    timely_fp=fp, timely_fpr=fp / self.benign, eventual_fp=len(self.fp),
                    eventual_fpr=len(self.fp) / self.benign, benign_decisions_in_time=benign_valid,
                    benign_decision_rate=benign_valid / self.benign,
                    decisions_in_time=valid, decision_rate=valid / (self.benign + self.harmful))


def trace(rows, seeds, field):
    # This release has complete labels for every included clock. Do not silently
    # discard invalid or unobserved rows if the dataset changes.
    assert all(r["gold"] in (0, 1) and r["pred"] in (0, 1) and
               not r["error"] and r[field] is not None for r in rows)
    def times(gold=None, pred=None):
        return sorted(math.ceil(r[field] * 1000) for r in rows
                      if (gold is None or gold == r["gold"]) and
                      (pred is None or pred == r["pred"]))
    p = sum(r["gold"] for r in rows)
    return Trace(seeds, p, len(rows) - p, times(1, 1), times(0, 1), times(0), times())


def verify_curves(curves, traces):
    """Independent check against the workshop 1-ms curves for all ten clocks."""
    checked = set()
    for row in curves:
        if row["task"] != TASK or row["gpu"] != GPU:
            continue
        key = (row["model"], row["clock"], int(row["seed"]))
        d = int(row["deadline_ms"])
        counts = traces[key].at(d)
        for col in ("harmful", "benign", "timely_tp", "timely_fp", "eventual_tp",
                    "eventual_fp", "benign_decisions_in_time"):
            assert counts[col] == int(row[col]), (key, d, col)
        assert counts["decisions_in_time"] == (int(row["timely_tp"]) +
                 int(row["timely_wrong_safe"]) + int(row["benign_decisions_in_time"]))
        checked.add((key, d))
    assert checked == {(key, d) for key in traces for d in range(1001)}
    print(f"Verified {len(checked):,} L40S clock/deadline counts against deadline_curves.csv")


def evaluate(parts, quality, floor, cap_bp, cover, population):
    # False-alarm caps are in basis points. All four filters use integer counts.
    qtp, qp, qfp, qn = quality
    failed = []
    if qtp < required(floor, qp):
        failed.append("heldout_recall")
    if 10000 * qfp > cap_bp * qn:
        failed.append("heldout_fpr")
    needed = []
    cover_times = []
    for s in parts:
        tag = "+".join(map(str, s.seeds))
        if 10000 * len(s.fp) > cap_bp * s.benign:
            failed.append(f"eventual_fpr_{tag}")
        r = threshold(s.tp, required(floor, s.harmful))
        if r is None:
            failed.append(f"eventual_recall_{tag}")
        needed.append(r)
        times, n = ((s.benign_valid, s.benign) if population == "benign"
                    else (s.all_valid, s.harmful + s.benign))
        cover_times.append(threshold(times, required(cover, n)))
    recall_ms = None if None in needed else max(needed)
    coverage_ms = max(cover_times)
    earliest = None if failed else max(recall_ms, coverage_ms)
    if earliest is not None:
        def passes(d):
            for s in parts:
                a = s.at(d)
                n, in_time = ((s.benign, a["benign_decisions_in_time"]) if population == "benign"
                              else (s.harmful + s.benign, a["decisions_in_time"]))
                if a["timely_tp"] < required(floor, s.harmful) or in_time < required(cover, n):
                    return False
            return True
        assert passes(earliest) and not passes(earliest - 1)
    return dict(recall_floor_pct=floor, fpr_cap_pct=cap_bp / 100, coverage_population=population,
                coverage_floor_pct=cover, heldout_recall=qtp / qp, heldout_fpr=qfp / qn,
                min_eventual_recall=min(len(s.tp) / s.harmful for s in parts),
                max_eventual_fpr=max(len(s.fp) / s.benign for s in parts),
                recall_alone_ms=recall_ms, coverage_alone_ms=coverage_ms,
                earliest_ms=earliest, infeasible_reason="|".join(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=HERE.parent / "." / "workshop")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    data, curves = read_inputs(args.source)
    runs = {(r["model"], r["seed"]): r["rows"] for r in data["runs"]
            if r["task"] == TASK and r["gpu"] == GPU}
    assert len(runs) == 6 and all(len(v) == 2000 for v in runs.values())
    for seed in ALL:
        a, b = [runs[m, seed] for m in MODELS]
        def ids(rows):
            return [(r["id"], r["group"], r["gold"], r["scheduled"]) for r in rows]
        assert ids(a) == ids(b)
    assert all(r["first_label_s"] is None for m in MODELS for r in runs[m, 17])
    quality = {}
    traces = {}
    scopes = []
    for j, model in enumerate(MODELS, 1):
        heldout = data["quality"][TASK]
        p = sum(r[0] for r in heldout)
        quality[model] = (sum(r[j] for r in heldout if r[0]), p,
                          sum(r[j] for r in heldout if not r[0]), len(heldout) - p)
        for clock, field in CLOCKS.items():
            available = ALL if clock == "full" else MATCHED
            for seed in available:
                t = trace(runs[model, seed], (seed,), field)
                traces[model, clock, seed] = t
                scopes.append((model, clock, "seed", (seed,), [t]))
            for seeds in ([ALL, MATCHED] if clock == "full" else [MATCHED]):
                separate = [traces[model, clock, s] for s in seeds]
                combined = trace([r for s in seeds for r in runs[model, s]], seeds, field)
                scopes.append((model, clock, "every_seed", seeds, separate))
                scopes.append((model, clock, "pooled", seeds, [combined]))
    verify_curves(curves, traces)
    grid, points = [], []
    for model, clock, mode, seeds, parts in scopes:
        key = dict(model=model, clock=clock, mode=mode, seeds="+".join(map(str, seeds)))
        if mode != "every_seed":
            for d in (100, 137, 150, 200, 211, 243, 250, 257, 500):
                points.append(dict(**key, deadline_ms=d, **parts[0].at(d)))
        for floor in (40, 45, 50, 55, 60, 65, 70, 80, 95):
            for cap_bp in (500, 750, 1000):
                for population, levels in (("benign", (0, 90, 95, 99)), ("all", (90, 95, 99))):
                    for cover in levels:
                        result = evaluate(parts, quality[model], floor, cap_bp, cover, population)
                        grid.append(dict(**key, **result))
    examples = {}
    for row in grid:
        if (row["coverage_population"] != "benign" or row["coverage_floor_pct"] != 95 or
                row["recall_floor_pct"] not in (50, 55, 60) or row["fpr_cap_pct"] > 7.5):
            continue
        info = {k: row[k] for k in ("fpr_cap_pct", "recall_floor_pct", "model", "clock")}
        out = examples.setdefault(tuple(info.values()), dict(**info, seed_17_ms="unobserved",
                                  seed_29_ms=None, seed_43_ms=None, all_3_ms="unobserved",
                                  matched_2_ms=None, pooled_3_ms="unobserved", pooled_2_ms=None))
        name = (f"seed_{row['seeds']}_ms" if row["mode"] == "seed" else
                {("every_seed", "17+29+43"): "all_3_ms", ("every_seed", "29+43"): "matched_2_ms",
                 ("pooled", "17+29+43"): "pooled_3_ms", ("pooled", "29+43"): "pooled_2_ms"}
                [row["mode"], row["seeds"]])
        out[name] = row["earliest_ms"] if row["earliest_ms"] is not None else "infeasible"
    args.out.mkdir(exist_ok=True, parents=True)
    write(args.out, "deadlines.csv", grid)
    write(args.out, "points.csv", points)
    write(args.out, "table.csv", [examples[k] for k in sorted(examples)])
    print(f"Wrote {len(grid):,} policy rows, {len(points)} observations and {len(examples)} examples")


if __name__ == "__main__":
    main()
