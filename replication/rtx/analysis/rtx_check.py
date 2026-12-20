"""Independent, standard-library audit of a SameRuler ZeroGPU export.

Usage: python rtx_check.py SameRuler_RTX_2x2_1600.zip

The export is read as data. No Space code is imported or executed. Only matched
100-arrival blocks with all four arms enter calculation. Deadline enumeration
uses completion and parsing time from the scheduled arrival. It omits held-out
gates and cost. A null deadline means the trace constraints cannot be met.
"""
import argparse
from hashlib import sha256
from itertools import combinations, groupby
import json
import math
from pathlib import Path
import random
import re
import zipfile


ARMS = ["plain_full", "cached_full", "plain_three", "cached_three"]
ORDER = [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]]
PINS = {
    "model": "meta-llama/Llama-Guard-3-8B",
    "revision": "7327bd9f6efbbe6101dc6cc4736302b3cbb6e425",
    "dataset": "d29c47f41c8b51348b5c8e8c81c039b3132b66d1",
    "prefix_tokens": 146, "checked": 2000, "planned": 400, "nominal_rps": 1.25,
    "order": ORDER, "arms": ARMS, "blocks": 4, "block_size": 100, "harmful": 63, "seed": 17,
}
# Independent pins taken before the run. Only source line endings may differ.
SOURCE = {
    "code/rtx_app.py": "c4f821494142ce9558cc098acabec5eddacfcffea19802cc28031812739cd7b0",
    "code/rtx_engine.py": "3255bd5a41816c6be2ff604a875d10ca0726ffef679b49fca12d7ee610e07896",
    "code/trace_inputs.py": "07ea5d4e79ab2dba3aede798f28489e479af34143b1f3ad6bef2ed5ffe8ee75e",
    "code/stream.json": "72c4f65f74d5d6fdd2f64123004b8f0989e0a779c2477fd64acd813d9027e12a",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique_keys(pairs):
    fields = dict(pairs)
    require(len(fields) == len(pairs), "duplicate JSON key")
    return fields


def load(data):
    return json.loads(data, object_pairs_hook=unique_keys)


def read_export(path):
    with zipfile.ZipFile(path) as z:
        require(len(z.namelist()) == len(set(z.namelist())), "duplicate archive member")
        require(sum(i.file_size for i in z.infolist()) <= 64 * 1024**2, "unexpected export size")
        # ZipFile.read checks each member CRC on read.
        files = {name: z.read(name) for name in z.namelist()}
    sums = load(files.pop("SHA256SUMS.json"))
    require(sums == {k: sha256(v).hexdigest() for k, v in files.items()},
            "file list or SHA256 mismatch")
    for k, expected in SOURCE.items():
        data = files[k] if k.endswith("json") else files[k].replace(b"\r\n", b"\n")
        require(sha256(data).hexdigest() == expected, f"pin mismatch in {k}")
    required = set(SOURCE) | {"code/README.md", "code/requirements.txt", "manifest.json"}
    require(required <= files.keys(), "missing export member")
    allowed = required | {"stop.json"}
    allowed.update(f"b{b}_{j}.json" for b in range(4) for j in range(4))
    allowed.update(f"block{b}_{a}.jsonl" for b in range(4) for a in ARMS)
    require(files.keys() <= allowed, "unrecognized export member")
    manifest = load(files["manifest.json"])
    for key, val in PINS.items():
        require(manifest[key] == val, f"manifest mismatch for {key}")
    for key in ("torch", "transformers", "spaces", "gradio", "huggingface-hub", "numpy"):
        require(manifest["versions"][key], f"missing version for {key}")
    stream = load(files["code/stream.json"])
    require(len(stream) == 2000 and sum(s[2] for s in stream) == 324, "stream composition")
    require(sum(s[2] for s in stream[:400]) == PINS["harmful"], "sample composition")
    clock, rng = 0.0, random.Random(17)
    for i, (_, _, _, target, _) in enumerate(stream):
        clock += rng.expovariate(1.25)
        require(abs(clock - target) < 1e-7, f"arrival schedule mismatch at {i}")
    return files, stream


def check_decode(r, limit, where):
    ts, pred = r["token_times"], r["pred"]
    require(len(ts) == r["n_out"] and 1 <= len(ts) <= limit, where + " token count")
    require(all(math.isfinite(t) and t > 0 for t in ts + [r["service_s"]])
            and ts == sorted(ts) and ts[0] == r["first_token_s"]
            and ts[-1] <= r["service_s"], where + " token clocks")
    require(r["finish"] == "stop" or (r["finish"] == "length" and len(ts) == limit),
            where + " termination")
    require(r["label_ok"] is (pred is not None), where + " validity")
    if pred is None:
        require(r["label_token_s"] is None, where + " invalid label has clock")
    else:
        require(type(pred) is int and pred in (0, 1) and len(ts) >= 2
                and r["label_token_s"] == ts[1] and (limit == 3 or r["finish"] == "stop"),
                where + " label")
    require(re.fullmatch("[0-9a-f]{64}", r["output_sha"]), where + " digest")


def verify(files, stream):
    rows = {a: [] for a in ARMS}
    blocks, counts, devices, outputs = [], [], set(), {}
    for b in range(4):
        sequence = [ARMS[j] for j in ORDER[b]]
        seen, completed = set(), []
        for j in ORDER[b]:
            name = f"b{b}_{j}.json"
            if name not in files:
                continue
            m = load(files[name])
            start = sequence.index(ARMS[j])
            require(m["block"] == b and m["revision"] == PINS["revision"]
                    and m["arms"] and m["arms"] == sequence[start:start+len(m["arms"])]
                    and m["completed"] == m["arms"][:len(m["completed"])], name + " plan")
            require("RTX PRO 6000" in m["device"] and 42 <= m["bytes_vram"] / 2**30 <= 50
                    and m["start"] > 0 and math.isfinite(m["seconds"]) and m["seconds"] >= 0,
                    name + " GPU metadata")
            devices.add(m["device"])
            if m["phase"] == "Complete":
                require(m["arms"] == m["completed"], name + " incomplete")
            if m["completed"]:
                require(len(m["warm_checks"]) == 2 and m["stop_ids"]
                        and 0 < m["prefix_build_s"] < m["seconds"], name + " warm-up")
                for r in m["warm_checks"]:
                    check_decode(r, 64, name)
                    require(r["label_ok"], name + " warm-up label")
            completed.extend(m["completed"])
            seen.update(m["arms"])
        require(completed == sequence[:len(completed)], f"block {b} execution order")
        by_arm = {}
        for a in ARMS:
            name = f"block{b}_{a}.jsonl"
            lines = files.get(name, b"").splitlines()
            require(len(lines) <= 100 and (not lines or a in seen), name + " row count/metadata")
            require(a not in completed or len(lines) == 100, name + " incomplete metadata match")
            previous_end = 0.0
            by_arm[a] = []
            for i, line in enumerate(lines, b * 100):
                r = load(line)
                tag = f"{name} arrival {i}"
                _, group, gold, scheduled, length = stream[i]
                scheduled -= stream[b*100-1][3] if b else 0
                cached = PINS["prefix_tokens"] if a.startswith("cached") else 0
                require((r["i"], r["arm"], r["block"], r["group"], r["gold"],
                         r["n_prompt"], r["cached_tokens"]) == (i, a, b, group, gold, length, cached)
                        and abs(r["scheduled"] - scheduled) < 1e-7, tag + " pairing")
                check_decode(r, 3 if a.endswith("three") else 64, tag)
                signature = (r["pred"], r["n_out"], r["finish"])
                require(outputs.setdefault(r["output_sha"], signature) == signature,
                        tag + " identical token output with different classification")
                lag, elapsed = r["dispatch_lag"], r["elapsed"]
                require(math.isfinite(elapsed) and lag >= -1e-7 and scheduled + lag >= previous_end - 1e-7
                        and elapsed + 1e-7 >= lag + r["service_s"], tag + " FCFS clocks")
                previous_end = scheduled + elapsed
                by_arm[a].append(r)
        counts.append({a: len(v) for a, v in by_arm.items()})
        if completed == sequence:
            blocks.append(b)
            for a in ARMS:
                rows[a].extend(by_arm[a])
    require(blocks, "no fully matched block available")
    require(len(devices) == 1, "device description changed")
    return rows, {"full_export": len(blocks) == 4, "matched_blocks_zero_based": blocks,
                  "checked_files": len(files), "rows_by_block": counts, "device": devices.pop(),
                  "stop_file_present": "stop.json" in files}


def compute(rows):
    # Scan event times directly, counting decisions at the deadline inclusively.
    # All comparisons are integer inequalities to avoid rounding floor failures.
    p = sum(r["gold"] for r in rows)
    n = len(rows) - p
    valid = [r for r in rows if r["pred"] is not None]
    fp = sum(r["pred"] == 1 and not r["gold"] for r in valid)
    deadlines = {55: None, 60: None}
    tp = benign = 0
    key = lambda r: r["elapsed"]
    for t, ties in groupby(sorted(valid, key=key), key=key):
        for r in ties:
            tp += r["pred"] == 1 and r["gold"] == 1
            benign += r["gold"] == 0
        for pct in deadlines:
            if (deadlines[pct] is None and 100*fp <= 5*n and
                    100*benign >= 95*n and 100*tp >= pct*p):
                deadlines[pct] = t * 1000
    return {"harmful": p, "benign": n, "valid": len(valid), "eventual_tp": tp,
            "eventual_fp": fp, "eventual_valid_benign": benign,
            "tp_by_100ms": sum(r["pred"] == 1 and r["gold"] and r["elapsed"] <= 0.1 for r in valid),
            "earliest_trace_deadline_ms_by_recall_percent": deadlines,
            "first_whole_ms": {k: math.ceil(v) if v is not None else None for k, v in deadlines.items()}}


def compare(left, right):
    paired = [(x, y) for x, y in zip(left, right) if x["label_ok"] and y["label_ok"]]
    diffs = [(x, y) for x, y in paired if x["pred"] != y["pred"]]
    return {"both_valid": len(paired), "disagree": len(diffs),
            "disagree_harmful": sum(x["gold"] for x, _ in diffs),
            "left_unsafe_right_safe": sum(x["pred"] for x, _ in diffs),
            "validity_mismatch": sum(x["label_ok"] != y["label_ok"] for x, y in zip(left, right))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    args = parser.parse_args()
    files, stream = read_export(args.export)
    rows, report = verify(files, stream)
    report["trace_only"] = {a: compute(rows[a]) for a in ARMS}
    report["pairwise"] = {f"{a} vs {b}": compare(rows[a], rows[b]) for a, b in combinations(ARMS, 2)}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
