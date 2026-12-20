# SameRuler

**Which safety guard meets your deadline, catches enough harmful requests, and stays within your false-alarm budget?**

SameRuler replays measured guard decisions against a policy you choose. It first checks whether a model meets the policy on held-out examples and under the serving workload. Among the qualifying options, it selects the lowest estimated cost per 1,000 correct decisions returned on time. Sometimes no guard qualifies.

[Project page](https://smfatima3.github.io/SameRuler/) · [Interactive demo](https://smfatima3.github.io/SameRuler/#demo) · [Reproduction guide](replication/README.md) · [Full decision table](replication/optimization/selection.csv) · [Earlier study](legacy/README.md)

## Try a deadline

With Python 3.11 or newer, run these commands from the repository root. The selector needs only the standard library and the included measurements.

```sh
python -B tools/select_guard.py --ms 100
python -B tools/select_guard.py --ms 250
python -B tools/select_guard.py --task toxicity --ms 500 --recall 0.55 --fpr 0.05 --coverage 0.95
python -B tools/check.py
```

The [online demo](https://smfatima3.github.io/SameRuler/#demo) compares full-verdict deadlines across all four GPUs and both tasks. For the original offline L40S view, open [demo/index.html](demo/index.html) locally in a browser. The file works offline. Move the deadline slider to compare total correct decisions on the L40S, then open the shared-misses view. The command-line selector adds the safety constraints to this comparison.

## Why the deadline changes the decision

On the baseline L40S response-harm stream, the 1B guard flagged 228 of 324 harmful arrivals within 100 ms. The 8B guard flagged none by then, although it eventually flagged 205. The 1B guard also raised 95 false alarms among 1,676 benign arrivals, above a 5% ceiling.

The example below uses seed 17, the complete verdict, and 1.25 requests per second. It requires at least 60% recall on held-out harmful items and on harmful arrivals by the deadline. It caps both held-out and eventual serving false-positive rates at 5% and requires decisions for at least 95% of benign arrivals by the deadline.

| Deadline | Lowest-cost qualifying response guard | Harmful arrivals flagged in time | Estimated USD per 1,000 timely correct decisions |
| ---: | --- | ---: | ---: |
| 100 ms | None | — | — |
| 150 ms | 8B on RTX PRO 6000 | 200 / 324 | 1.2310 |
| 250 ms | 8B on A100 40 GB | 199 / 324 | 0.9048 |
| 500 ms | 8B on L40S | 205 / 324 | 0.8095 |

[Inspect the individual decisions](replication/optimization/selection.csv) or [compare selection rules](replication/paper/table4_decisions.csv). A late correct flag counts as a miss at the deadline. A timely false alarm counts toward coverage but earns no credit for correctness.

![Cost and deadline trade-offs from the measured configurations](replication/optimization/frontier.png)

## What the evidence covers

- **Serving.** Twenty vLLM runs contain 40,000 arrivals. The main grid crosses two guards, two tasks and four GPU configurations. Two additional paired L40S restarts measure both the first verdict label and the complete answer. See [timing by seed](replication/paper/table3_response_timing.csv).
- **Quality.** Both default guards missed 74 of 284 harmful responses and 127 of 362 toxic chats. [Paired counts](replication/workshop/w38/results/verdict_pairs.csv), [thresholds frozen on development data](replication/scores/thresholds.csv) and [coded review results](replication/review/CASES.md) answer different questions. The 24 reviewed misses are the unanimous-label subset after applying the frozen thresholds.
- **Optimization.** The [frontier](replication/optimization/weighted_support.csv) has 30 nondominated points, nine reachable by linear weighting. The [cost sensitivity analysis](replication/sensitivity/results/substitution.csv) shows that each of the other 21 has a faster supported alternative costing less than 0.55% more. The [resampling analysis](replication/sensitivity/results/deadline_bootstrap.csv) measures sensitivity to the sampled workload conditional on recorded timings.
- **RTX check.** [Four configurations](replication/rtx/METHODS.md) compare policy-prefix caching and a three-token cap on the same 400 response arrivals each. This separate serial Transformers experiment uses 1,600 measurements. Its timings do not transfer directly to the vLLM grid.

These are fixed-load estimates for dedicated hardware. The allocated charge includes idle time. Maximum throughput, cost at higher loads, and production reliability require measurements on the target deployment.

## Reproduce the study

The full CPU checks were tested with Python 3.13. Use an isolated environment with the [pinned dependencies](replication/requirements.txt). The scripts rewrite result tables and figures in the working copy.

```sh
python -m pip install -r replication/requirements.txt
python -B -X utf8 replication/run_all.py
```

The [replication guide](replication/README.md) maps outputs to the manuscript. For a new evaluation, run the [input checks](tools/guard_inputs.py) with your tokenizer before collecting timings. The corrected 1B adapter uses structured text blocks. The check decodes four synthetic conversations and rejects missing turns and duplicate inputs.

## Update the project page

GitHub Pages serves the static files in `docs/` on `main`. The demo uses aggregate counts from the replication records and the category totals from the offline demo. After changing those inputs, rebuild and check the data from the repository root.

```sh
python -B tools/build_site_data.py
python -B tools/build_site_data.py --check
python -m http.server 8000 --directory docs --bind 127.0.0.1
```

Open [the local preview](http://127.0.0.1:8000/) and verify the results text against any updated measurements. The site includes local copies of [DM Sans](docs/fonts/dmsans-OFL.txt) and [Instrument Serif](docs/fonts/instrumentserif-OFL.txt).

## Data and attribution

The comparison uses [Llama Guard 3–1B](https://huggingface.co/meta-llama/Llama-Guard-3-1B) and [Llama Guard 3–8B](https://huggingface.co/meta-llama/Llama-Guard-3-8B) from Meta. Response harmfulness uses WildGuardTest from [WildGuardMix](https://huggingface.co/datasets/allenai/wildguardmix) by Han et al. (2024), listed under [ODC-By](https://opendatacommons.org/licenses/by/1-0/). Prompt toxicity uses [ToxicChat](https://huggingface.co/datasets/lmsys/toxic-chat) by Lin et al. (2023). Its dataset card specifies [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for prompts and outputs.

The analysis uses derived item labels, predictions, scores, timings, and coded judgments. Source conversations, free-text review notes, account records, and model weights are excluded. Consult the original providers for access and terms before repeating inference.

The [earlier benchmark](legacy/README.md) has its own license and workload. Its saturation measurements are separate from the fixed-load comparison.
