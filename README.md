# Data and code for Language models differ in how listing order affects choices between nearly identical track records

**Author:** Eric Gladstone (ORCID 0000-0003-4393-050X)

The study examines how language models use records of past performance or reputation when choosing which of two agents should have authority to make a group's final decision.

In the replication, each request presented two 11-block records with the same values and the same final result. The records were either identical or differed in the arrangement of earlier values. Distinguishable pairs appeared in both display orders. The exploratory experiments included additional decisions, record configurations, and forecasting tasks.

| Experiment | System | Requests | Status |
|---|---|---|---|
| C2 | gpt-4.1-mini-2025-04-14, temperature 0 | 7,344 | exploratory |
| C2F | gpt-4.1-mini-2025-04-14, temperature 0 | 720 | exploratory, follow-up separating temporal cues |
| C2X | eight configurations (see below) | 1,008 each | replication with prospective analysis commitments and additional post hoc analyses |

Each C2X configuration received 1,008 requests: 912 selected from C2 and C2F, and 96 unchanged repeats of those requests, interspersed in the execution order to measure response stability. The selected requests preserved the original prompts, agent labels, and display orders, permitting comparisons with gpt-4.1-mini on the same stimuli. The eight configurations are qwen2.5:7b (local, temperature 0, seed 0), gpt-6-luna at reasoning effort none and medium, gpt-6.2-sol and gpt-6.2-astra at reasoning effort medium, claude-haiku-5-5 and claude-sonnet-5-5 with thinking off, and gemini-3.8-flash at thinking level medium. The prospective commitments, including an amendment made after the pilots and before any main-run request, are in `docs/C2X_prospective_commitments_2026-12-12.md` exactly as recorded.

## Layout

| Path | Contents |
|---|---|
| `design/` | Request manifests (`*_manifest.jsonl`, one JSON object per request with the full messages, role map, and display order), execution orders, the C2 power calculation, and offline validation reports |
| `data/` | Raw response logs, one JSON line per event: request, provider response, parsed choice, tokens, and cost. C2 is split into eight shards. C2X has one log per configuration. |
| `code/` | Stimulus construction (`c2design.py`, `c2histories.py`, `c2f_stimuli.py`, `c2f_design.py`, `c2x_design.py`), request execution (`c2exec.py`, `c2runner.py`, `c2f_runner.py`, `c2x_exec.py`, `c2x_transports.py`), parsing (`c2parse.py`, `smparse.py`), analysis (`c2analysis.py`, `c2f_analysis.py`, `c2_joint_models.py`, `c2x_analysis.py`, `c2x_bound.py`, `c2x_reconcile.py`), and validation scripts (`validate_c2*.py`) |
| `analysis/` | Analysis outputs for each experiment. `analysis/c2x_independent/` holds a separate implementation that re-derives choices from the raw responses and record roles from the displayed tables. |
| `paper/` | Code that produces the paper's supplementary tables and figures from `analysis/` and `design/`, with its outputs. `check_figures.py` re-derives every plotted value. |

## Reproducing the results

The commands below regenerate the exploratory and replication estimates, model fits, supplementary tables, and figures from the archived manifests and response logs. They do not resend model requests. Use Python 3.9 in a Unix-compatible environment, such as Linux or macOS. Run the following commands from the repository root.

```
python3 -m pip install -r requirements.txt
python3 code/c2analysis.py --stage c2    # first exploratory experiment
python3 code/c2f_analysis.py             # second exploratory experiment
python3 code/c2_joint_models.py          # joint probit models for the exploratory data
python3 code/c2x_analysis.py --fits      # replication estimates, contrasts, joint fits, benchmark predictions
python3 code/c2x_bound.py                # composition of paired outcomes and the gpt-6-luna accounting
python3 code/c2x_reconcile.py            # observed minus predicted for the prospective benchmark outcomes
cd paper/code
python3 agreement_near_identical.py
python3 majority_verdict.py
python3 majority_verdict_independent.py
python3 replication_summary.py
python3 placement_core_bootstrap.py   # post hoc sensitivity: cores resampled with all four placements
python3 joint_record_bootstrap.py
python3 make_tables.py
python3 make_figures.py
python3 check_figures.py
```

Generated table files keep their original identifiers, which do not always match the table numbers in the published SI. The correspondence is as follows: S1_systems, Table S1b. S13_c2_cells, Table S2. S13b_c2_contrasts, Table S3. S10_placement, Table S4. S11_joint_fits, Table S5. S7_benchmark_slope and S7_benchmark_slope_B, Table S6A and S6B. S7b_benchmark_rw, Table S7. S2_mirror, Table S8. S3_cue_rates, Table S9. S4_cue_contrasts, Table S10. S12_tw_contrasts, Table S11. S5_position, Table S12. S9_stability, Table S13. S6_composition, Table S14. S8b_luna_contrasts, Table S15. S8_luna_gamma, Table S16. S17_agreement, Table S17. S18_replication_central, Table S18. S17b_majority, Table S17b. S19_replication_secondary, Table S19.

Re-sending requests requires provider keys, which the execution code reads from environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`) or from an optional `.env` file at the repository root. A local Ollama server is required for qwen2.5:7b. Hosted models change and retire, so re-sent requests may not reproduce the logged responses. The logs are the record of what each system returned.

## Rebuilding Tables S1b and S17b

Run these commands at the root of an extracted copy. This regenerates the replication request summaries from the raw logs, recomputes both majority tallies, and rebuilds the tables. The other tables can use the archived model fits. No provider credentials or model calls are needed.

```sh
python3 code/c2x_analysis.py
python3 paper/code/majority_verdict.py
python3 paper/code/majority_verdict_independent.py
python3 paper/code/make_tables.py
```

- Table S1b is regenerated as `paper/si/tables/S1_systems.md`. Its maximum token counts and finish statuses are read from every archived replication attempt, including re-asks.
- Table S17b is regenerated as `paper/si/tables/S17b_majority.md`. The primary and independent majority scripts write the results used to check the eight-, seven-, and nine-system panel tallies.

## Notes

- Each run log begins with SHA-256 hashes of the source files used. Three files differ from the hashed versions only in the path to the local key file (`c2x_transports.py`, `smrunner.py`) and in a docstring reference to a private file (`smparse.py`). No logic was changed.
- The principal replication estimates use comparisons as the unit of analysis. A comparison comprises a pair of records, its record type, and its wording. The code calls a comparison a history (identifier `hid`). Distinguishable records were presented in both orders. Identical pairs were presented once. The principal bootstrap resamples comparisons within component, record type, and cell. The agreement analysis resamples numerical pairs jointly across record types and display orders.
- Five of 8,064 replication requests lacked a valid choice after one retry. Comparisons with a missing choice were excluded from the affected system's comparison-level estimates. Request-level model fits retained valid responses.

## License

CC0 1.0 Universal. See `LICENSE`. Model outputs in `data/` were generated by the listed providers' models in response to the requests in `design/`.
