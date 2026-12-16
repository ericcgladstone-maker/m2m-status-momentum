# C2X Cross-Model Replication: Design and Prospective Analysis Commitments (2026-12-12)

This record was written before any C2X request was sent. Its purpose is to fix the configurations, the request set, the contrasts, and their permitted interpretations before the new evidence is seen. It implements Eric's authorization of 2026-12-12 (ceiling $30, inclusive of pilots, verification requests, retries, and reasoning-enabled configurations). Later changes are appended in a dated section, not edited in place.

## 1. Question

The replication asks whether the patterns found in gpt-4.1-mini survive consequential variation in the system performing the task, and how systems differ in the balance between a record's historical structure and the order in which agents are presented. It is not a search for the computational mechanism, and it is the presumptive final round of experimentation for this investigation.

## 2. Request set

The set has 1,008 requests per configuration. Every request is an original ASSIGN-S0 request taken byte for byte from the C2 or C2F manifests, with the same system message, user message, labels, and display order that gpt-4.1-mini received. Stimulus-level comparison with the existing gpt-4.1-mini responses is therefore possible for every request.

| Component | Content | Requests |
|---|---|---|
| MA | C2 arm A mirror pairs, late placement. 48 of the 288 cores, one drawn from each of 48 consecutive bins of trend advantage, both records, both orders | 192 |
| Q | C2F cue cells AY, AX, T, W, N. All 12 pairs per cell and record, both orders | 240 |
| R | C2F placement gradient. 24 cores at offsets 0 to 3, both records, both orders | 384 |
| E | C2 identical pairs. 48 of 72 per record, original single request each | 96 |
| RP | Repeat block. 96 of the 912 requests above, resent unchanged | 96 |

The stationary-process disclosure conditions are excluded, as authorized. The peak-timing cells PX and PY are excluded. Code: `code/c2x_design.py`. Manifest: `design/c2x_manifest.jsonl` (SHA-256 prefix 1fd28b08b09ffd4a). Execution order, seed 20261212: `design/c2x_execution_order.json`, identical for every configuration.

## 3. Configurations

Model availability and capabilities were verified on 2026-12-12 from each provider's model listing endpoint. Prices were verified on the official pricing pages (OpenAI developers pricing page, Google AI Studio pricing page) and the Claude API reference.

| Configuration | Model | Reasoning setting | Output cap | Price in / out per M | Role in the design |
|---|---|---|---|---|---|
| sonnet55_think | claude-sonnet-5-5 | adaptive thinking, effort high (provider default) | 16,000 | $2 / $10 | High-capability contemporary model with reasoning at its default setting |
| sonnet55_off | claude-sonnet-5-5 | thinking off (between_tools, no tools offered) | 2,048 | $2 / $10 | Same model without reasoning |
| haiku55_off | claude-haiku-5-5 | thinking disabled, effort medium (default) | 2,048 | $0.10 / $0.50 | Small, inexpensive tier |
| luna_none | gpt-6-luna | reasoning_effort none | 2,048 | $0.10 / $0.50 | OpenAI cost-sensitive tier without reasoning, the nearest analog to gpt-4.1-mini |
| luna_medium | gpt-6-luna | reasoning_effort medium (provider default) | 16,000 | $0.10 / $0.50 | Same model with reasoning |
| gemini38flash | gemini-3.8-flash | thinking level medium (provider default, cannot be turned off) | 16,000 | $0.75 / $3.75 | Third proprietary family, stable release |
| qwen25_7b | qwen2.5:7b (Ollama, local) | non-reasoning, temperature 0, seed 0 | 2,048 | none | Open-weight model, reproducible after hosted retirements |

**Why this allocation.** Eric asked whether a capable reasoning-enabled model belongs in the principal replication or in a separate arm. I placed it in the principal replication, on the full request set. I chose claude-sonnet-5-5 over claude-opus-5-5 because Sonnet's thinking can be switched off, so the same model runs with and without reasoning on identical stimuli. Opus cannot run without thinking. The same toggle is available at negligible cost on gpt-6-luna. Two families with a within-model reasoning contrast are more informative than one larger reasoning-enabled model, because a difference that appears in both is less likely to be a property of one model. gemini-3.8-flash adds a third proprietary family, with reasoning at its default. qwen2.5:7b is the open-weight member, run locally at no cost. Its capability is well below the others, which places the low end of the capability range in the design.

**What the configuration comparisons can and cannot show.** Differences between models are descriptive. Models differ in training, size, provider, sampling, and reasoning all at once, and no difference between them is attributable to any single one of those properties. The within-model toggles (Sonnet on versus off, Luna medium versus none) manipulate the reasoning setting with the model fixed. They identify the effect of that setting on that model under these prompts. They do not identify the contribution of reasoning capability in general, and two models are not a sample of systems.

**Provider-specific differences that could affect comparability.**
- *Sampling.* gpt-4.1-mini ran at temperature 0. The Claude models reject sampling parameters, so they run at provider default sampling. gpt-6-luna and gemini-3.8-flash are run at provider defaults. qwen2.5:7b runs at temperature 0 with a fixed seed. The repeat block estimates each configuration's stability for identical prompts, and inference rests on rates in every case.
- *Message placement.* The system message goes in Anthropic's top-level system field and Gemini's systemInstruction field, and in the messages array for OpenAI and Ollama. The text is identical.
- *Output caps.* Reasoning configurations have a 16,000-token cap, because thinking tokens count toward it. Non-reasoning configurations keep the original 2,048.
- *Answer extraction.* Only the final answer text is parsed. Thinking content is excluded (Anthropic thinking blocks, Gemini thought parts). OpenAI reasoning content is not returned.

## 4. Implementation and verification

New code: `code/c2x_transports.py` (payloads, transports, decoders), `code/c2x_exec.py` (run loop adapted from C2's verified `c2exec.run`, with per-configuration prices, model identity, and provider mocks), `code/validate_c2x.py`. C2's `c2exec.py` and parser are reused unchanged. C1's frozen files are untouched.

Offline validation passed 41 of 41 checks (`design/c2x_validation.md`). Among them:
- **Stimulus fidelity.** Every request, role map, and display order equals its source, read directly from the source manifests. Both display orders are present for all 408 paired histories. The first table row is the first-listed candidate.
- **Payload fidelity.** Every configuration's payload carries the original messages exactly, and no Anthropic payload carries a sampling field.
- **Thinking leakage.** Mock thinking content contains a different CHOICE line from the answer. Any leakage of thinking into the parsed text would produce a multiple-choice failure. None occurred in 7 × 1,008 mock requests.
- **Failure handling.** Timeouts, 429, 529, 400, unreadable bodies, wrong or changing model identifiers, refusals, truncation, consecutive failures, budget stops, resume, interruption accounting, and foreign logs all behave as specified.

The pilot stage runs 16 requests per configuration (2 per component and record type), in a separate log excluded from analysis. Before scaling, I will inspect the rendered inputs, raw responses, recorded choices, stop reasons, token use, and returned model identifiers for each configuration, with particular attention to whether reasoning configurations complete the task within the format and cap.

## 5. Budget

Main-run budgets per configuration are set from the pilot's measured token use, with worst-case charging enforced before every attempt. The sum of all pilot and main budgets will not exceed $30. If the pilots imply that the full coverage cannot fit, I will return to Eric before changing coverage.

## 6. Findings to be assessed and their status

Notation: r1 is the record with later high values (D in MA and R, X in the cue cells). P(r1) is the share choosing r1, averaged over both display orders. The order effect of a history is the choice of r1 when r1 is listed first minus the choice of r1 when it is listed second. Its mean over histories is the position effect, which runs from 0 (no position dependence) to 1 (position decides every pair).

**Central tests of the proposed contribution.**
1. *Sensitivity to historical structure with mean and final value controlled.* MA: P(D) by record type, and its slope across tertiles of trend advantage. gpt-4.1-mini reference values are computed on the same 192 requests from the existing data.
2. *Reversal when temporal cues are reversed.* P(X | AX) minus P(X | AY), by record type.
4. *Dependence of the position effect on historical configuration.* The position effect in identical pairs (E), in N, and in the strongest-trend third of MA, with the direct contrast of the low-evidence configurations (E and N) against the strong-trend third.

**Substantive secondary findings.**
3. *Trend against recent window.* T minus N, W minus N, and their difference.
5. *Record type and placement.* For each record type, P(D) at offsets 0 and 1 minus P(D) at offsets 2 and 3. The interaction is the performance contrast minus the reputation contrast.

**Features of gpt-4.1-mini's particular behavior.**
6. *The step between offsets 1 and 2 in performance records.* Step contrast S = (P1 minus P2) minus the mean of (P0 minus P1) and (P2 minus P3). gpt-4.1-mini: P = .90, .92, .62, .62.
7. *Near-deterministic position choice in identical and neutral comparisons.* First-listed share in E, and first-listed-in-both-orders share in N.

These findings need not replicate together, and a dissociation among them is a result. For each finding and configuration I will report direction, magnitude, and form. The outcome is described in four categories, not as pass or fail: same direction with comparable magnitude, same direction attenuated, not detected at this resolution, and reversed. A pattern that takes a different functional form (for example a gradual decline where gpt-4.1-mini showed a step) is reported as such.

## 7. Estimation and uncertainty

- **Unit.** The history, not the request. The two display orders of a history form a pair. Intervals come from a cluster bootstrap over histories (2,000 resamples, within component and record type). An identical-pair request in E is its own history. The number of requests is never treated as the number of independent comparisons.
- **Repeat block.** RP responses are excluded from every estimate above. They serve one purpose: comparing each configuration's agreement on identical prompts with its agreement across display orders. That comparison separates instability for unchanged prompts from sensitivity to order and labels.
- **Interactions.** These are estimated directly as differences of contrasts, with bootstrap intervals: findings 4 and 5, and every reasoning-on minus reasoning-off contrast within Sonnet and within Luna.
- **Placement boundary, evaluated prospectively.** The boundary was identified post hoc in gpt-4.1-mini: a trend weight reduced when 3 or more trailing blocks are identical. For each configuration I fit the joint probit from `c2_joint_models.py` with that boundary fixed. That model has evidence plus a display-position term and a random history effect, and the slope, recency, and fixed-gate specifications are fitted to the R and MA data. I report the AIC differences, the fitted attenuation α, and the step contrast S. No alternative boundary is searched before this evaluation is reported. Any later search is labeled exploratory.
- **Finding 7 as a prospective prediction.** For each configuration, the slope-plus-position model is fitted on MA, R, and the cue cells other than N. It then predicts the first-listed rate in E and N. The reported quantity is observed minus predicted. In gpt-4.1-mini that gap was large (1.00 against .78 to .87 in identical pairs).
- **Request-level agreement with gpt-4.1-mini** on the same prompts is reported descriptively.
- **Format failures** are reported by configuration and component. They are never imputed.

## 8. Decisions after the replication

The three outcomes Eric described (broad, heterogeneous, limited) will be assessed against the central findings first. I will not add models, prompts, or specifications to recover the gpt-4.1-mini pattern.

## 9. Amendment after the pilots, before any main-run request (2026-12-12)

All configurations completed 16 of 16 pilot requests on the first attempt. Every answer parsed, there were no transport errors, every returned model identifier matched, and no response was truncated. Pilot data are excluded from analysis. The pilots changed the configuration set for reasons of instrument behavior, decided before any main-run response existed.

**What the pilots showed about deliberation.**
- *sonnet55_think rarely thought.* Adaptive thinking at the default effort engaged on 2 of 16 requests. Without hidden thinking, Sonnet already reasons in visible text (about 300 tokens), because the prompt says "Think briefly." The Sonnet on/off contrast would therefore compare nearly identical regimes. The configuration is dropped. The pilot record of its behavior is kept.
- *gpt-6-luna without reasoning and qwen2.5:7b give a bare answer.* Both reply "CHOICE=XX" alone, in 5 to 8 tokens, and ignore the request to think. With reasoning at medium, Luna uses a median of about 300 hidden reasoning tokens and replies with the CHOICE line alone. The Luna toggle is therefore a real contrast between immediate answering and deliberation, on a fixed model.
- *The OpenAI models at medium effort reason lightly.* gpt-6.2-sol (median reasoning about 38 tokens, none on 5 of 16) and gpt-6.2-astra (median about 20, none on 4 of 16) both reason only briefly. Light reasoning at the default setting is how these systems actually handle the task, and that is the representative behavior Eric asked for.
- *gemini-3.8-flash reasons at length.* It used a mean of about 730 thought tokens and gave a visible justification on most requests.

**Added configurations.**
- *gpt-6.2-sol at medium effort.* Reasoning cannot be set to none on this model. Price $2 / $10 per million tokens.
- *gpt-6.2-astra at medium effort.* This is OpenAI's flagship, at $8 / $40 per million tokens. It is the high-capability contemporary model with reasoning enabled.

With gpt-6-luna at the same setting, these form a three-step capability ladder within one family at fixed reasoning effort. Differences along the ladder remain descriptive. The models may differ in more than capability.

**Final configuration set.** There are eight configurations, each on the full 1,008-request set:
- sonnet55_off, haiku55_off
- luna_none, luna_medium
- sol62_medium, astra62_medium
- gemini38flash
- qwen25_7b

The design covers four families (Anthropic, OpenAI, Google, and open-weight Qwen) and capability tiers from a local 7-billion-parameter model to two flagship-class models. It includes one within-model reasoning toggle (Luna) and one capability ladder at a fixed reasoning setting (Luna, Sol, Astra). The Sonnet reasoning contrast planned in section 3 is withdrawn for the reason above. Its role in the plan for findings 1 to 7 passes to the Luna toggle. The bootstrap and interaction commitments of section 7 apply to Luna medium versus Luna none.

**Budgets.** These are hard ceilings enforced at worst case before every attempt. Pilot spending was $0.27. Projected main-run cost, from pilot token use, is about $13.

| Configuration | Ceiling |
|---|---|
| astra62_medium | $7.50 |
| sonnet55_off | $5.10 |
| gemini38flash | $4.60 |
| sol62_medium | $2.00 |
| haiku55_off | $0.50 |
| luna_medium | $0.50 |
| luna_none | $0.20 |
| qwen25_7b | local, no charge |

The ceilings sum to $20.40, and with the pilots to $20.67, below the $30 authorization.
