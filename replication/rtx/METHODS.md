# Reproducing the RTX check

## Offline analysis

Use Python 3.10 or newer. The two packages below support the sensitivity analysis and figure. All primary tables and the independent checker use the Python standard library.

```sh
python -m pip install numpy matplotlib
python -B analysis/reproduce.py recomputed
```

This checks the raw archive, evaluates each condition twice, compares the two deadline calculations, and regenerates the CSV files and chart. The output directory is separate from the supplied results. See `results/verification.json` for the local library versions. For a separate, dependency-free audit, run the following command.

```sh
python -B analysis/rtx_check.py SameRuler_RTX_2x2_1600.zip
```

The raw ZIP contains the exact Space code, a run manifest, one metadata file per allocation, per-request records and SHA-256 hashes. The outer checksum file covers the package contents other than itself. No gated text, model weights or Hugging Face credentials are needed to recompute the tables. The reference JSON holds the first 400 arrivals and binary predictions from the archived 8B RTX PRO 6000 vLLM run. The verifier checks each arrival against that stream and compares the new verdicts with those predictions. Agreement is separate from correctness against WildGuardTest labels.

## Experimental design

The experiment tests whether a precomputed policy prefix and a shorter output cap change the deadline at which a caller can rely on a parsed decision. It uses Llama Guard 3–8B and the response-harm task from WildGuardTest. The model, dataset, chat template, test rows and item order are pinned by revision or digest in `code/trace_inputs.py` inside the raw ZIP. Before allocating GPU time, the Space checked all 2,000 archived arrivals for item identity, prompt group, harm label, prompt length and exponential interarrival times. Three template probes changed the user and assistant content separately. The longest prefix shared across all 2,000 token sequences was 146 tokens.

The daily GPU allowance determined the sample size before measurement. We replayed arrivals 1–400 of the seed-17 stream at a nominal 1.25 requests/s. These are 342 distinct response items, including 56 distinct harmful items. Repeats count as separate arrivals. Four successive blocks each contained 100 arrivals. Every block used one RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb allocation with one resident 8B model. Each condition started with an empty queue. We preserved the gap between the previous block's last scheduled arrival and the next block's first arrival. No backlog carried across a block boundary. Each condition therefore sees 322.882 seconds of scheduled traffic in total, excluding the last request's service time.

| Block | Harmful arrivals | First | Second | Third | Fourth |
|---|---:|---|---|---|---|
| 1 | 15 | Full | Cached full | Cached three | Three |
| 2 | 19 | Cached full | Three | Full | Cached three |
| 3 | 14 | Three | Cached three | Cached full | Full |
| 4 | 15 | Cached three | Full | Three | Cached full |

Each condition appears once in each position. Each ordered pair of distinct conditions occurs once in adjacent positions. The four blocks cover disjoint arrival ranges. They cannot be treated as four independent repetitions of the same trace.

## Timing and verdicts

The runner uses BF16, PyTorch 2.10.0, Transformers 5.14.1, eager scaled dot product attention and greedy decoding. It serves one request at a time in arrival order. Prompts are already tokenized and resident on the device. The uncached condition processes the whole prompt. The cached condition supplies a manually primed key/value cache, processes the remaining tokens, then crops the cache to the common prefix. Both paths use a per-request KV cache during generation. The fixed prefix is built once per allocation. Cache lookup, eviction and contention in a serving engine are outside this test.

The runner excludes model loading, cache priming, two trial decodes and four warm-up arrivals per block and condition. Full generation stops naturally with a 64-token safeguard. A full answer must terminate normally. For short generation the cap is three generated tokens. A verdict requires the leading blank line and an exact safe or unsafe first line. A length stop is valid only if the third token delimits the verdict with a newline. A caller requiring policy codes cannot use this shorter output as a substitute.

The host reads each generated token with a synchronization. Token times run from service start. The first token is formatting. The second is the label. A second-token diagnostic uses dispatch lag plus that token time only when the eventual verdict validates. The primary clock runs from scheduled arrival to the end of decoding, local parsing and return, including queueing. It excludes network transport, prompt tokenization and model loading. Service time excludes dispatch lag. A difference of p95 values and a median of within-arrival differences are separate statistics. Quantiles use linear interpolation, while feasibility uses exact order statistics.

## Decision rule and uncertainty

For the 60% timely harmful recall requirement, find the completion time of the 38th correct harmful flag out of 63 harmful arrivals. For 55%, use the 35th flag. Find the time of the 321st valid decision on 337 benign arrivals, counting both returned labels. The earliest qualifying deadline is the later of those two times, conditional on at most 16 eventual false alarms. Missing ranks or an excess of false alarms make the condition infeasible. Ties count at the deadline. Whole millisecond deadlines round up. Invalid decisions never count as a flag or a covered benign arrival. An incorrect safe decision on a harmful reply stays a miss at every deadline.

This is the trace component of the selection rule. We did not independently measure held-out quality across all 1,709 items for these four settings or attach a price to the ZeroGPU partition. The new points therefore stay outside the paper's priced frontier. They do not establish a capacity limit, a deployment guarantee, or a deadline change on L40S. Changing the serving stack, partition, request mix or available concurrency can change the outcome.

For sensitivity to the mix of inputs, the analysis resamples source groups with replacement within each class in 10,000 paired draws with seed 4317. Each draw keeps repeated arrivals together and uses the same weights for all conditions. Recorded queueing times are fixed. Each resample recomputes the denominators, integer ranks and eventual false-positive check. Tables report the fraction feasible and the middle 95% of finite values. Paired differences are conditional on both arms qualifying. These describe the recorded sample and cannot bound future GPU or queue variation. The leave-one-block-out table is an additional check on the influence of each arrival range.

## Files to inspect

| File in results | Use |
|---|---|
| summary.csv | Arrival counts, errors, timing and earliest deadlines |
| deadlines.csv | Recall and benign coverage ranks and their separate times at six recall floors |
| timely_outcomes.csv | Timely correct harmful flags, late flags, misses, invalids, false alarms and benign coverage |
| paired_effects.csv | Differences computed as after minus before, including separate service-time changes for safe and unsafe decisions |
| output_lengths.csv and three_token_audit.csv | Termination reasons, token counts and exact short-output digest checks |
| block_summary.csv and leave_one_block_out.csv | Order, performance by block and sensitivity to dropping a block |
| group_resampling.csv and paired_resampling.csv | Source-group resampling and paired deadline differences |
| verification.json | Independent event sweep, pairing checks, exact counts and local analysis versions |
| rtx_deadlines.pdf and rtx_deadlines.png | Vector and raster copies of the figure |

## Repeating inference

An inference rerun requires access to the pinned Meta model and AllenAI dataset and consumes GPU time. Extract the raw ZIP and use its `code` directory as the root of a private ZeroGPU Gradio Space with Hugging Face sign-in enabled. The README metadata sets the entry point. Prepare on CPU first. After checking the available quota, use **Next block only** once per completed group of four conditions. Each call requests at most 455 seconds. Check the counts and download each completed checkpoint. If the proxy expires between blocks, submit a fresh single-block request in the same running Space. Previously completed arms are skipped. A Space restart can erase ephemeral measurements. The code includes no account keys or persistent storage.
