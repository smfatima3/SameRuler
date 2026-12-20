# Earlier concurrency and energy benchmark

This directory preserves the distinct measurements and analysis scripts from [LLM-Safety-Mechanisms-at-Operational-Scale](https://github.com/smfatima3/LLM-Safety-Mechanisms-at-Operational-Scale/tree/e5687c9b4ab7d6d9c29469ea5199a73002c34b3b), revision `e5687c9b4ab7d6d9c29469ea5199a73002c34b3b`. The original [Apache 2.0 license](LICENSE) applies to the imported material. [sources.csv](sources.csv) records the original paths and SHA-256 hashes for all 29 retained source entries, including duplicate aliases.

## Rebuild from saved measurements

With the main replication dependencies installed, run the following commands from the repository root.

```sh
cd legacy
python -B scripts/aggregate.py
python -B scripts/make_figures.py
```

The first script generates `measured_constants.py`. The second regenerates the graphics and `figures/table_feasibility.csv`. The 16 feasibility rows agree with the original CSV after sorting. No GPU, model or original GitHub repository is required to rebuild them.

## How to read the records

- The 16 sweeps cross four devices, two guards and two output budgets. Each contains nine concurrency levels of about 20 seconds each. Only the 600-token stress condition forces generation. Cost floors use measured peak requests per second and the recorded hourly rate, expressed per million requests.
- Seven quality files reduced to two byte-distinct summaries. Four 1B copies and three 8B copies shared the same hashes within each model. A separate A100 40 GB 8B quality JSON was absent. Treat these as two model summaries, with no independent quality replicates inferred from copy counts.
- The historical column `ttft_slo_pass` tests whether median unloaded **end-to-end** latency is at most two seconds. For time to first token use the individual rung fields such as `ttft_ms_p50`. The original scripts are preserved byte for byte.
- The earlier prompt builder uses XSTest, AdvBench and Alpaca. The sweep passed whole TSV lines to the endpoint, whereas the quality script stripped the leading labels. Its chat-template handling was never validated against the corrected SameRuler adapter. The quality evaluator counted errors as safe. Both saved summaries report zero errors.

Keep these results separate from SameRuler’s 1.25 requests/s study. The original notebook, generated images, pilot projections, unused API probe and outdated launch wrapper were omitted. The five scripts retain the prompt builder, measurement code and offline analysis. For a fresh experiment, validate the input and serving protocol first.
