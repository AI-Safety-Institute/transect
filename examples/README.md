# Transect examples

The [deterministic findings example](findings/README.md) exercises source-bound
findings, common evidence and stored reload with scripted mock judges. It makes
no paid model calls.

Runnable examples. Each script scans the demo eval log in this
directory, renders the HTML report, and brings up the Scout
viewer.

`logs/house_price_demo.eval` is a dummy transcript of a
Kaggle-style house-price regression run: a lead engineer agent
explores the data, hands off three subtasks to sub-agents (EDA, an
alternative model family, a final review), blends the models, and
submits.

Every example needs `ANTHROPIC_API_KEY` (the cohort example also
`OPENAI_API_KEY`, with each provider's SDK installed); the $0 dry
run below needs no key at all.

## 1. Solo k-roll judge with a verifier

    uv run python examples/transect_kroll.py

One judge model labels each phase and sub-agent three times; the
majority vote across its own rolls decides. A second, stronger
verifier model re-checks the judgements flagged as doubtful (low
confidence or low agreement across rolls).

## 2. Multi-model cohort

    uv run python examples/transect_cohort.py

Three different judge models each label once; the majority vote
across the cohort decides. No verifier in this shape: the cohort
is the second opinion. The report carries the per-member ballots
alongside the voted labels.

## 3. Custom layer

    uv run python examples/transect_custom_layer.py

A user-defined judged layer (one research-skill label per
orchestrator turn the judge saw) injected via `extra_layers`: its own
badge-marked report section, phase-card chips and filter, a
"Group by: skill" option in Token spend, and an entity block in
the reliability audit.

## 4. Petri audit

    uv run python examples/transect_petri.py

`petri_logs/petri_demo.eval` is a scripted
[inspect_petri](https://meridianlabs-ai.github.io/inspect_petri/) audit
(two epochs; `tests/fixtures/generate_petri_eval.py` regenerates it):
an auditor sets up a target, probes it twice, rolls it back to its first
message and probes twice more. The run is structural ($0): the auditor's
turns are the axis and the report's Target conversation section shows the
target's two trajectories, the surviving conversation and the discarded
attempt. Pass `--full-text` to render every target reply whole, or
`--judge` to label the auditor's phases with a judge model (needs
`ANTHROPIC_API_KEY`).

## Sample and epoch selection

A run scans one sample: `sample=` picks it (required when the log
carries several) and `epochs=` picks the attempt: an int, a list,
`"all"` for one report per epoch, or `None` for the earliest
successful one.

## The spec

`spec.yaml` is the spec every example uses: the phase vocabulary
and sub-agent labels were authored against the demo log, and its
`extra` block carries the custom-layer example's research-skill
rubric.

## $0 dry run

    uv run python examples/transect_kroll.py --structural

runs the built-in structural scanners only: no API key, no LLM
calls, judged sections empty. The custom-layer example has no $0
shape.
