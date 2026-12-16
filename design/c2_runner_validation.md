# C2 runner validation (r4, 2026-12-11)

30 of 30 checks pass. Offline only, mock transports, temporary directory.

| Check | Result | Detail |
|---|---|---|
| clean run: 74 requests sent, 74 responses, all parsed | pass | 74 sent |
| clean run: raw body, response ID, fingerprint, and exact model kept on every response | pass |  |
| clean run: run_start records manifest digest and harness source hashes | pass |  |
| clean run: returned spend equals the spend reconstructed from the log | pass | $0.0569 |
| pilot scorer: comprehension counts on mock answers match hand-derived counts | pass | {'last': 2, 'mean': 0, 'recent': 0, 'role': 2, 'process': 3, 'stationary': 0} |
| pilot scorer: main-study cost projection computed from observed tokens | pass | $5.76 at mock token counts |
| resume of a complete log sends nothing | pass |  |
| malformed: exactly the two failed items are re-asked once, with the identical payload | pass |  |
| malformed: one re-ask recovers, the other stays failed with no third attempt | pass | K|last|REP|0 -> no_final |
| interrupt: the unanswered attempt is logged and charged at its worst case | pass | $0.00368 |
| interrupt: resume completes the run without repeating answered requests | pass | 54 sent on resume |
| partial last line: kept in a sidecar file, log stays readable, nothing resent | pass |  |
| transport: timeout and HTTP 500 charged at worst case, HTTP 429 charged nothing | pass |  |
| transport: the item succeeds on its fourth attempt and the run completes | pass |  |
| unreadable 200 body: logged as a transport error, charged at worst case, raw text kept | pass |  |
| 200 without usage: response kept and charged at worst case | pass |  |
| HTTP 401: run stops after one call with no charge | pass |  |
| wrong model (suffixed snapshot name): stops after logging usage, cost, and raw body | pass |  |
| wrong model: resume re-sends that item and completes | pass |  |
| budget: a transport retry that could cross the ceiling is not sent | pass | 1 sent under $0.0054 |
| budget: exhaustion stops the run with charged spend at or below the ceiling | pass | $0.0169 of $0.02 in 23 requests |
| budget: per-log ceilings enforced ($0.25 smoke, $1.50 per main shard) | pass |  |
| five consecutive failed items stop the run | pass |  |
| lock: a second run on a log in use is refused before sending | pass |  |
| overlap: a run whose IDs already sit in another log of the stage is refused | pass |  |
| provenance: a record whose payload hash does not match its ID blocks the run | pass |  |
| shards: the 8 shards partition all 7,344 requests | pass |  |
| shards: main study refuses unsharded or non-8 sharding | pass |  |
| shards: a main-study shard runs end to end through the C2 parser | pass |  |
| live log directory untouched | pass |  |
