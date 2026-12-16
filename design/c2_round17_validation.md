# C2 Round 17 corrections: offline validation

21/21 checks passed.

- PASS A: the comprehension item failed on both attempts in the log
- PASS A: pilot report runs with an unparsed comprehension response
- PASS A: the report shows the failed item with its status and raw text
- PASS A: the report states that log verification passed
- PASS D: the cost projection uses the coverage responses only (44), comprehension kept apart
- PASS B: a clean mock log verifies
- PASS B: a recorded answer that the raw text does not support is rejected
- PASS B: a recorded status that the raw text does not support is rejected
- PASS B: a duplicate analyzed response for the same request and attempt is rejected
- PASS B: a response for a request outside the manifest is rejected
- PASS B: a payload hash that does not match the request is rejected
- PASS B: a different manifest digest is rejected
- PASS B: an analyzed response from another model is rejected
- PASS B: a transport_failed record does not count as a duplicate
- PASS B: build_table no longer lets a later duplicate replace an earlier one
- PASS B: an unreadable line before the end of a log is rejected
- PASS B: only a partial final line is tolerated, and it is dropped
- PASS C: with no finite bootstrap interval the level-equivalent value is withheld
- PASS C: the coefficient rows report the separated bootstrap replicates
- PASS C: a separated full fit withholds the level-equivalent value and marks every coefficient as not interpreted
- PASS live log directory untouched
