# SameRuler replication files

This companion rebuilds the numerical results in *Too Slow to Be Safe? Optimizing Cost and Delay for LLM Guards under Recall and False-Alarm Constraints*. Start from the numeric files supplied here and run the commands below in the extracted directory. The checks were run with Python 3.13.

```sh
python -m pip install -r requirements.txt
python -B run_all.py
```

The script checks the original trace hashes, regenerates the figures and tables, checks the cost frontier and score thresholds, runs the paired workload resampling, and verifies the four RTX settings against the raw export. It also replays seeds 29 and 43 with archived item predictions and checks the encoder test counts. All analyses after package installation run offline on CPU.

| Manuscript result | Supporting files |
|---|---|
| Figure 1, Figure 2 and Table 1, including the two L40S clocks | `workshop/w38/observations.json.gz`, `paper/`, `sensitivity/results/timing.csv` |
| Table 2, 1,600 matched RTX measurements | `rtx/SameRuler_RTX_2x2_1600.zip`, `rtx/METHODS.md`, `rtx/results/` |
| Figure 3 and Table 3, frontier and cost reserve | `optimization/`, `sensitivity/results/substitution.csv`, `charge_support.csv`, `cost_cap.csv` in that results directory |
| Equation (10) and Table 4, device choice under resampling | `sensitivity/analyze.py`, `sensitivity/results/deadline_bootstrap.csv` |
| Tables 5 and 6, frozen and hindsight score thresholds | `scores/` |
| Encoder quality and failed stability checks | `encoder.json.gz`, `stability_counts.csv` |
| Masked review and recoverability of the 24 replies | `review/reader_A.csv`, `review/reader_B.csv`, `review/threshold_frontier.csv` |

The original 40,000-request study used vLLM. Table 2 uses a matched sample and a serial Transformers worker. Table 4 resamples the original vLLM records, conditioning on their observed queue times. For the two masked policy reviews, the recorded identifier was `gpt-6.3-astra` with effort `xhigh`. Both used the published policies and the same four primary categories. The included code recomputes agreement and threshold bounds from the saved judgments. The underlying model snapshot and complete verbatim prompts were unavailable.

The replication data preserve the coded review decisions. Free-text descriptions, reviewer notes and original conversations are excluded. The checksums in inputs.json reflect this edition. See the repository README for dataset attribution and scope.
