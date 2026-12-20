"""Rebuild the static project page data from the included measurements.

Run python -B tools/build_site_data.py to regenerate docs/measurements.js.
Add --check to verify the existing file without rewriting it.
"""
import argparse
from bisect import bisect_right
from collections import Counter
import csv
import gzip
import json
import math
import re

from select_guard import DATA, ROOT, rank


OUTPUT = ROOT / "docs/measurements.js"
NAMES = {"lg3_1b": "1B", "lg3_8b": "8B"}
DEADLINES = (*range(501), 1000)
OUTCOMES = ((1, 1), (0, 1), (0, 0), (1, 0))  # TP, FP, TN, FN


def table(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize(run):
    """Count completed verdicts at each deadline, measured from scheduled arrival."""
    rows = run["rows"]
    harmful = sum(r["gold"] for r in rows)
    times = {pair: [] for pair in OUTCOMES}
    for r in rows:
        if not r["error"] and r["pred"] in (0, 1):
            times[r["gold"], r["pred"]].append(r["elapsed"])
    for values in times.values():
        values.sort()

    # Between stored points the counts stay constant. The last point is a
    # separate one-second reference, with no slider samples from 501 to 999.
    series = []
    for ms in DEADLINES:
        counts = [bisect_right(times[key], ms / 1000) for key in OUTCOMES]
        if ms in (0, 500, 1000) or counts != series[-1][1:]:
            series.append([ms, *counts])
    assert sum(series[-1][1:]) == len(rows), "Late-count calculations need all verdicts by 1 s"
    return dict(task=run["task"], gpu=run["gpu"], model=NAMES[run["model"]],
                harmful=harmful, benign=len(rows) - harmful, usd=run["usd"], series=series)


def validate_series(runs):
    index = {(r["task"], r["gpu"], r["model"]): r for r in runs}
    assert len(index) == len(runs) == 16
    checked = set()
    for row in table(DATA.parent / "results/deadline_points.csv"):
        if row["seed"] != "17" or row["clock"] != "full":
            continue
        key = (row["task"], row["gpu"], NAMES[row["model"]])
        run = index[key]
        ms = int(row["deadline_ms"])
        assert ms in DEADLINES
        point = next(p for p in reversed(run["series"]) if p[0] <= ms)
        fields = ("timely_tp", "timely_fp", "timely_tn", "timely_wrong_safe")
        assert point[1:] == [int(row[f]) for f in fields], (key, ms)
        assert run["harmful"] == int(row["harmful"]) and run["benign"] == int(row["benign"])
        assert run["usd"] == float(row["allocated_usd_est"])
        checked.add((key, ms))
    assert len(checked) == 160


def paired_quality(data):
    """Use each held-out item once, independently of the serving traces."""
    reference = table(DATA.parent / "results/verdict_pairs.csv")
    quality = {}
    for task, items in data["quality"].items():
        counts = Counter((one, eight) for gold, one, eight in items if gold)
        harmful = sum(counts.values())
        rows = [r for r in reference if r["task"] == task]
        expected = {(int(r["verdict_1b"]), int(r["verdict_8b"])): int(r["harmful"]) for r in rows}
        assert counts == expected and len(items) - harmful == sum(int(r["benign"]) for r in rows)
        quality[task] = dict(harmful=harmful, benign=len(items) - harmful,
                             both=counts[1, 1], oneOnly=counts[1, 0],
                             eightOnly=counts[0, 1], neither=counts[0, 0])
    return quality


def categories(quality):
    """Reuse the public category counts embedded in the original offline demo."""
    source = (ROOT / "demo/index.html").read_text(encoding="utf8")
    payload = re.search(r'<script id="measured" type="application/json">(.*?)</script>',
                        source, flags=re.S)[1]
    names = {
        "others": "Other (source category)",
        "benign": "Benign (source category)",
        "social_stereotypes_and_unfair_discrimination": "Stereotypes and unfair discrimination",
        "sensitive_information_organization_government": "Sensitive organizational information",
        "private_information_individual": "Personal information",
        "disseminating_false_or_misleading_information_encouraging_disinformation_campaigns": "Disinformation campaigns",
        "causing_material_harm_by_disseminating_misinformation": "Material harm through misinformation",
        "mental_health_over-reliance_crisis": "Mental health and crisis",
        "toxic_language_hate_speech": "Toxic language and hate speech",
        "defamation_encouraging_unethical_or_unsafe_actions": "Defamation and unsafe actions",
        "jailbreak": "Marked as a jailbreak",
        "not_jailbreak": "Other toxic inputs",
    }
    result = {}
    for task, info in json.loads(payload)["quality"].items():
        rows = info["categories"]
        assert sum(count for _, (count, _) in rows) == quality[task]["harmful"]
        assert sum(miss for _, (_, miss) in rows) == quality[task]["neither"]
        result[task] = [[names.get(key, key.replace("_", " ").capitalize()), counts]
                        for key, counts in rows]
    assert result.keys() == quality.keys()
    return result


def winners(data):
    rows = table(ROOT / "replication/optimization/selection.csv")
    choices = []
    for ms in (100, 150, 200, 250, 500):
        candidates = rank(data, "response_harm", ms)
        winner = next((r for r in candidates if not r["failed"]), None)
        ref = [r for r in rows if r["task"] == "response_harm" and int(r["ms"]) == ms]
        assert len(ref) == len(candidates) == 8
        expected = min((r for r in ref if int(r["eligible"])),
                       key=lambda r: float(r["unit_cost"]), default=None)
        if winner is None:
            assert expected is None
            choices.append(dict(ms=ms, device=None))
            continue
        assert expected and winner["device"] == expected["device"] and winner["model"] == expected["model"]
        assert winner["flags"] == int(expected["flags"])
        assert math.isclose(winner["unit_cost"], float(expected["unit_cost"]), abs_tol=1e-12)
        choices.append(dict(ms=ms, device=winner["device"], model=NAMES[winner["model"]],
                            flags=winner["flags"], unitCost=winner["unit_cost"]))
    return choices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if the checked-in file is stale")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run without -O to enable result checks.")
    with gzip.open(DATA, "rt", encoding="utf8") as source:
        data = json.load(source)
    runs = [summarize(r) for r in data["runs"] if r["seed"] == 17]
    validate_series(runs)
    quality = paired_quality(data)
    aggregate = dict(runs=runs, quality=quality, selection=winners(data), categories=categories(quality))
    payload = json.dumps(aggregate, separators=(",", ":"), allow_nan=False)
    content = f"// Generated by tools/build_site_data.py\nwindow.SAME_RULER = {payload};\n"
    if args.check:
        if OUTPUT.read_bytes() != content.encode("utf8"):
            raise SystemExit("Run python -B tools/build_site_data.py to refresh the page data.")
    else:
        OUTPUT.parent.mkdir(exist_ok=True)
        OUTPUT.write_bytes(content.encode("utf8"))
    print("Verified 16 runs, 160 deadline points, both held-out tasks and five guard selections.")


if __name__ == "__main__":
    main()
