# AGENTS.md

Guidance for coding agents working in this repository. Read this
end-to-end before your first substantive change; [README.md](README.md)
is the user-facing overview, this file is the working knowledge that
does not fit there. Design history lives in a private development
repository - this repo is self-contained, so a design decision you
need to understand is either stated here, in a docstring, or up for
re-derivation; there is no external doc to hunt for.

## Pull requests

- Title PRs as Conventional Commits (`<type>: <description>`), and use
  the same convention for commit messages on PR branches. We
  squash-merge, so the PR title becomes the commit message on `main`.
- `feat:` / `fix:` are for user-facing changes; `docs:`, `refactor:`,
  `chore:`, `test:`, `ci:` for the rest.
- Versioning is manual semver (no PyPI): see
  [CONTRIBUTING.md](CONTRIBUTING.md) for the bump -> tag -> release
  ritual and how users pin a version.

## What this package is

`transect` triages long agent-eval transcripts into one HTML
report plus tidy pandas frames (see README.md for the full pitch). Two
kinds of extraction, deliberately separated: **structural** ($0, no API
key - token timeline, context flushes, human interventions, sub-agent
activity, transcript info, eval setup) and **judged** (LLM - decision
phases and sub-agent classification, run solo, k-roll, or cohort,
with an optional second-round verifier). Code and docs both say
"structural" - grep for `structural`.

## Architecture

Data flow: `transect()` -> ingest + select -> Scout scan -> results
store -> frames -> report.

| Layer | Where | Owns |
|---|---|---|
| API | `src/transect/api.py` | `transect()` / `load()` / `render()`, viewer spawn, epoch loop, the OpenClaw import driver (`_openclaw_files` / `_import_openclaw`) and the swarm team-view import (`_import_team_views`) |
| Spec | `src/transect/spec.py` | `Spec` / `Phase` / `load_spec` - the user's eval vocabulary |
| Selection | `src/transect/selection.py` | sample + epoch selection before any judge spend |
| Ingestion | `src/transect/ingestion/` | the vendored OpenClaw telemetry parser only - the import logic that drives it lives in `api.py` (`.eval` logs are read natively by Scout) |
| Scanners | `src/transect/scanners/` | Scout scanners; each scanner's `value` dict is the store schema, documented in that scanner's docstring |
| Diagnostics | `src/transect/diagnostics.py` | scrambled-vocabulary helpers for the reliability iteration loop (see the transect-diagnostics skill) |
| Skills | `src/transect/skills.py` + `.claude/skills/` | the shipped Claude Code skills; the wheel carries them as `transect/_skills` (pyproject force-include) and `python -m transect.skills install` copies them into a project's `.claude/skills/` |
| Frames | `src/transect/frames/` | one module per frame; pandas projections of stored scan results. Each frame module's docstring is the column contract - one entry per column; adding a column means updating it |
| Reliability | `src/transect/reliability.py` | the reliability statistics (agreement coefficients, intervals, verifier rates, per-label/per-member stats) - the public analysis surface, consumed by the report |
| Report | `src/transect/report/` | charts (inspect-viz), text sections (Jinja), render orchestrator, reliability audit (report-only copy layer in `report/reliability.py`: flags, tiers, display formatting) |

`load()` + `render()` rebuild a report from a stored scan without
re-scanning - keep everything the report needs inside the scan value.
`transect()` starts a new scan; identical judge requests can reuse inspect-ai's
response cache. OpenClaw JSONL inputs are reparsed into a separate retained
`scans_dir/transcript_snapshots/` database on each invocation. Preserve these
databases for source viewing. To reclaim disk, delete only snapshot
directories no kept scan references (`load(scan_location).transcripts_location`
names the one a scan reads); a scan whose snapshot is gone still loads, but
renders without transcript excerpts and viewer links. After moving the source,
pass `transcripts_location=` to `load()` as described in its docstring.
Duplicate transcript identities within one invocation are rejected before
scanning, and so is more than one input
(a second run, a copied log) for a selected sample and epoch: auto epoch
selection never picks among them. Never delete old stores to make a
scanner change take effect; run a new scan and retain both results for comparison.

## Load-bearing contracts

- **Frames are this repo's own contract.** Builders read columns
  directly, never behind an `in frame.columns` test; a missing column
  is a contract breach and should raise loudly. Empty frames still
  carry the full documented column set. Every frame has the identity
  prefix (`sample_id`, `task_set`, `epoch`, `transcript_id`, `agent`)
  plus `schema_version` - bump `SCHEMA_VERSION` in `frames/common.py`
  on any breaking column change (rename, removal, semantics change;
  a purely additive column does not need one).
- **Scanners decide, frames project.** Final answer facts
  (`label_source`, vote agreement, verifier outcome) are stamped by the
  scanner into the stored value; a frame never re-derives a decision.
  The scan value also records the resolved `label_vocab` - the
  vocabulary contract the frames' categoricals are built from. A store
  missing expected fields needs a re-scan, not a fallback.
- **One vocabulary source.** Enum-like frame columns derive from the
  scanners' own `Literal` types via `typing.get_args` - never restate
  a value list.
- **Vendored tree.** `src/transect/ingestion/openclaw_telemetry_hal/` is a
  mirror of inspect_scout's worked example
  (`examples/sources/openclaw_telemetry_hal/` in
  [meridianlabs-ai/inspect_scout](https://github.com/meridianlabs-ai/inspect_scout))
  and is ruff-excluded. Never edit it here; fix upstream and re-vendor.
  The vendored `__init__.py` docstring records the pinned upstream
  commit and the only permitted local deltas (its own provenance
  docstring and `populate_db.py`'s usage docstring).
- **Honest absence.** A value the source never recorded renders as "no
  data" / an explicit note - never a fabricated zero, never a silently
  missing section. Unclassified spans are listed as unclassified;
  a classifier that joined zero spans warns loudly.
- **Compaction text is Inspect-only.** Inspect records neither the
  summarization prompt nor the memory nudge on the `CompactionEvent`;
  `scanners/compaction.py` locates both in the surrounding model-event
  inputs (its docstring states the structural criteria) for `eval_log`
  transcripts. `flushes` carries the per-event text;
  `transcript_info.compaction_prompt` carries the configured template
  from `agent_args`, which the report uses only when no recorded prompt
  is available. Never substitute the installed Inspect version's default
  prompt for unrecorded text. OpenClaw exports carry only the summary
  output (`compactionSummary.summary`, not surfaced) - no prompt or nudge
  exists to extract, so those columns are None there.
- **Compaction thresholds come from recorded configuration.** The report
  reads `transcript_info.compaction` and shows absolute thresholds as an
  optional dotted line on the context chart. Fractions appear in Core
  setup only; never resolve them using the installed model database or
  infer a threshold from `tokens_before`. Unrecorded thresholds render
  no row, line, or toggle.
- **Orchestrator turn axis.** `turn` is the 0-based ordinal of the
  orchestrator's (main lane's) model turns, from
  `scanners.helpers.orchestrator_turns`, in every scanner value, frame,
  judge digest and chart. Lane turns are off the axis: they carry
  `agent_span_id` and `lane_turn`, never a turn number. A lane is a
  sub-agent span (`lane_kind` subagent) or the conversation span of
  another model role (`lane_kind` role: an auditor driving a target has
  each target trajectory span as a lane, `scanners.helpers.Lanes`).
  Only sub-agent lanes are classified and digested as delegations;
  role lanes appear in the frames, the swimlanes and the lane spawns,
  and on a Petri audit their turns feed the auditor's digests.
  The axis role is the role that opens the main span and makes its
  first tool call (`scanners.helpers.axis_role`; the driven side cannot
  act before it is driven); when those disagree the transcript raises.
  Another role's calls with no span of their own, or in a tool span,
  are off the axis.
  The subagents frame records the orchestrator turns active at each
  span's start and end by wall-clock (`frames/spine.py`), and the
  swimlane chart maps the same timestamps to fractional positions when
  it draws; frames hold timestamps and integer turns only. A custom
  scanner numbers turns with the same helper. The main lane is the span
  Scout would scan at depth 1, resolved from the event stream
  (`timeline_build`), never from a stored timeline (a scaffold's stored
  timelines are its own per-role or branch-tree views, and only some
  scanners receive them). On a Petri audit that span is kept when the
  auditor drives it; when another role's turn opens it (an audit embedded
  in a seed-design solver, whose writer calls the model first) the main
  lane narrows to the auditor's own span, projected out of the flattened
  tree with its utility helpers and sub-agents still wrapped
  (`scanners.helpers.main_span`). Auditor calls under a phase or tool span
  and span-less calls are off the axis; unrelated spans that each hold
  auditor turns raise rather than combining independent audits.
  A transcript with model turns but no single
  orchestrator agent raises rather than guessing; a swarm is read through
  its team view instead when `swarm_axis` is set (Swarm eval family).
- **Judge digests.** `scanners.digests.turn_digests` is the one builder
  of what the phase judge, its verifier, the narrator and the
  `digest_turns` loader read per orchestrator turn, and one
  `DigestSettings` (passed as `digest=` through `transect()`) governs
  all of them; Scout records it with the scanner's arguments. Digests
  are prompt-side only, never stored. Changing a default changes every judge
  request, so it needs a k-roll agreement comparison on real runs, not
  only a plausibility argument. On a Petri audit an auditor turn's digest
  also carries the target replies its calls produced, behind `[TARGET]`
  and capped at 1000 characters, and the judge and verifier prompts
  gain the matching rule only then; labels stay on the auditor axis
  and no other run's requests change.
- **Review units.** Phase `verifier_reviews` retains the original
  selected review units through display merging;
  `transect.reliability.review_units` is the review-population read.
  `verifier_selected` means a record exists (failed attempts
  included); `verifier_completed` is the usable-verdict flag every
  rate conditions on.
- **Narration groups.** A narrator title/gist attaches only to its
  exact inclusive range: groups render only as a complete,
  non-overlapping partition of the phase, otherwise one neutral
  whole-phase group - never clamp or extend factual prose to repair
  coordinates. Headlines and summaries store unclipped, and
  `narration_group_status` stamps the outcome (`complete` checks
  partition coordinates, not factual correctness).
- **Petri eval family.** A run whose recorded model roles name an
  `auditor` and a `target` is a Petri audit (`transect.petri.is_petri`,
  stamped as `transcript_info.eval_family`); nothing else detects it.
  The auditor is the orchestrator and each target trajectory a role
  lane, so every judged surface describes the auditor, with the
  target's replies as context in each auditor turn's digest. Only model events
  with the target role feed those replies and the target conversation; a
  seed writer's or feedback model's span is still a role lane in the frames
  and swimlanes, never a target call. The report's
  target side (`report/petri.py`) reads the target's calls, the stored
  `target` branch timeline and the final message list at render time
  through `petri.conversation.target_conversation`: branches and fork
  points come from the timeline's `branched_from` anchors, the
  surviving path from the last target reply in the messages, rollbacks
  from the tool call preceding each branch event, each call's prompt
  from the auditor's `send_message` calls before it. A missing timeline
  or endpoint is stated, never inferred. The Target conversation section
  holds the tree diagram; the exchange cards sit inside the phase cards
  (`sections.phase_cards(card_extras=...)`), or in the section when no
  judged phase hosts them. Replies render capped unless
  `petri_full_text` is set; the viewer link carries the whole text. The
  scripted demo audit is
  `examples/petri_logs/petri_demo.eval` (`tests/fixtures/generate_petri_eval.py`);
  `tests/nested_petri.py` builds the embedded shape from it at test time,
  its first epoch wrapped in a seed writer's tool call and a classifier's
  feedback, with no committed log.
- **Swarm eval family.** A swarm (inspect_swarm: peer agents in one
  sample, each in its own agent span under the swarm's span, no
  orchestrator) is read through its team view only when `transect()` is
  given `swarm_axis` (`transect.swarm.SwarmAxis`); nothing else changes a
  transcript. `transect.swarm.team_view` adds one team turn right after
  each event that changes what the whole team has or knows, from the
  events the swarm records (Inspect's `SwarmEvent` and
  `CommunicationEvent`: the start, each delivered record, each wait's
  outcome, each member's end) plus the first sample limit and the calls
  of the tools `SwarmAxis.tools` names. A team turn is a `ModelEvent`
  in the swarm's span with role `swarm`, model `none/none`, no input,
  tools or usage, its text stating the event and its metadata naming it
  (`team_turn`), so it is the axis by the usual rules (`main_span`,
  `axis_role`) and each member is a sub-agent lane; token surfaces show
  no data for it, never zero. `_import_team_views` writes the selected
  transcripts into a snapshot database under `scans_dir`, as the
  OpenClaw import does, and only when one of them is a swarm; the view's
  metadata key (`transect_team_view`) stamps `transcript_info.eval_family`
  as `swarm`. Two swarms in one transcript raise rather than combining
  independent teams. A lane's brief (a message only its first call saw,
  such as a member's preamble) is never a human intervention.
- **Execution and coverage.** `results.scan_status` is reconstructed from the
  stored scan on every load. It records execution only: completed vs total
  transcripts, recorded errors, and the model usage each scanner billed
  per judge model; judgement quality belongs to the reliability audit.
  `transect.scan_status.scan_error` is the one predicate for a recorded
  error, and the status names the transcript whether one failed or every
  one did. Per frame: the structural frames have no rows for an errored
  transcript, except `transcript_info`, which keeps its index metadata
  with every setup fact None and the error in `scan_error`; `subagents`
  keeps an errored span's row with its `status`; a layer frame has no
  row for an errored unit, since Scout records neither its value nor
  its loader metadata (no turn to place it on). The report always shows
  this run-wide status outside optional sections. Keep it in custom UIs,
  including when an epoch filter hides other scan transcripts.

- **Run index.** `transect()` scans one sample per invocation; when that
  sample was scanned over several epochs, `render()` writes one report
  file per epoch (`report_epoch2.html`, ...) plus `report_index.html`,
  listed first in `report_paths` and opened by default. The index holds
  the epoch reports with their recorded execution status, the
  collection reliability (each judged surface pooled per recorded judge
  setup and vocabulary, from the frames' own `judge_agreement` and the
  original ballots with transcript-scoped unit keys) and the run-wide
  scan status; it sits outside `section_order`, reads no transcripts
  and needs no chart runtime. A single epoch renders no index.

## Report code: read before touching

- The module docstring of `src/transect/report/charts.py` is a
  browser-verified constraints ledger for inspect-viz/Mosaic/Plot
  (tooltip channels, mark ordering, scale identity, axis suppression,
  …). Most failures it documents are silent in Python and blank the
  chart in the browser. Read it before writing or reviewing any chart
  code; the long docstrings in `report/` encode these findings and
  should not be trimmed.
- Verify report changes in a real browser, not only via tests: chart
  regressions typically produce zero Python errors. The $0 loop: run
  `transect()` on the committed demo log
  (`examples/logs/house_price_demo.eval`) with no `judge_models`, or
  re-render a stored scan via `load()` + `render()`. Charts are
  CDN-loaded - a report (and the playwright test) is dead offline.
  Playwright lives in the `ui-test` dependency group
  (`uv run --group ui-test playwright install chromium`, then
  `uv run --group ui-test pytest`).

## Working practices

- **Module layout.** Module docstring, imports, module constants,
  then classes (pydantic models and dataclasses), then public
  functions, then private `_`-prefixed helpers at the bottom.
  `report/charts.py` is the one exception: its measured pixel and
  layout constants stay next to the function that uses them, with the
  comment that says what was measured.
- **Comments state constraints the code cannot show** - no narration,
  no implementation history. No all-caps emphasis words in prose,
  comments, or docstrings (prompt strings exempt). No em dashes and no
  `--` dashes anywhere - use plain punctuation (a spaced single hyphen
  is fine).
- **Honest framing.** Judged output is descriptive, not validated:
  headlines/summaries are narrator output, phase labels are judge
  labels with stated confidence and agreement. Don't write copy (or
  docstrings) that upgrades a judged surface into a ground truth.
- **Typing.** mypy and pyright must both pass; `make typecheck` runs
  them (and `make check` includes it). `Spec`'s bare-string sugar
  (`Spec(phases=["setup"])`) fails static checks by design - typed
  code and tests use `Spec.model_validate({...})`.
- **Tests.** Plain pytest under `tests/` (`make test`); target is a
  small, heavily parametrized suite (~100 tests) with one-sentence
  docstrings and expressive names. Judged paths are tested
  deterministically with mockllm: scripted judges and the
  content-routing `demo_judge()` live in `tests/helpers.py`.
  `tests/conftest.py` neuters inspect's on-disk model cache for every
  test. Committed fixture logs each name their regenerator script in
  the skip/fail message; note the demo log is shared by examples and
  tests, so regenerating it changes pinned test values. The committed
  judged scan stores (`tests/fixtures/demo_scan/` k-roll + verifier;
  `tests/fixtures/demo_scan_cohort/` dissenting cohort - both made by
  `tests/fixtures/generate_demo_scan.py`) must be regenerated after
  any scanner value-schema change or an inspect-scout store-format
  change - the stored-scan report test reads them as-is. Committed
  fixtures and public docs must not embed local private paths.
- **Costs.** The test suite and the demo-log path are $0 (mockllm / no
  judges). `examples/transect_*.py` call real provider models - keys and
  spend. Don't "verify" a change by burning judge calls when the
  deterministic loop covers it.
- **Model caching + retries (live runs).** Scanners call
  `generate(cache=True)`; a judge call that returns no usable answer is
  retried once under a separate cache scope (`call_judge` in
  `src/transect/scanners/phases_common.py`), and refusals are retried by
  Scout's own loop inside the call.
- **Ecosystem APIs.** Before writing against inspect_ai /
  inspect_scout / inspect_viz APIs, consult the package's own docs
  (each publishes an `llms.txt`) rather than trusting memory - these
  APIs move fast. In Claude Code, the Meridian inspect-skills plugin
  automates this routing; installing it is a user action (agents
  cannot run slash commands), so suggest the user runs, once:
  `/plugin marketplace add meridianlabs-ai/inspect-skills` then
  `/plugin install inspect-skills@meridian`.
- **Dependencies.** Runtime deps stay minimal; provider SDKs
  (anthropic/openai) belong to the `dev` group, never to runtime
  dependencies - the README instructs users to install their own
  provider. New runtime deps need discussion.
- **Dependency cooldown.** A package release must be at least 7 days
  old before it can enter this repo, so a compromised release has time
  to be caught and yanked first. `[tool.uv] exclude-newer = "7 days"`
  in pyproject.toml enforces it for every uv resolution (`uv lock`,
  `uv lock --upgrade`, `uv add`, `uv sync`), the span is recorded in
  `uv.lock`, and CI installs with `uv sync --locked` under the same
  `UV_EXCLUDE_NEWER` (the two values must match). Only the Inspect
  packages and `certifi` are exempt (`exclude-newer-package`, mirrored
  in Dependabot's `cooldown.exclude`); a provider SDK is not. Never disable the
  cutoff (`--exclude-newer`, `UV_EXCLUDE_NEWER`, `exclude-newer =
  false`) or hand-edit the lockfile to reach a newer release; if a fix
  is needed sooner, say so in the PR and wait, or exempt that package
  in both places as a reviewed change. Other upgrades arrive as weekly
  grouped Dependabot PRs or by hand with `uv lock --upgrade-package`.
  GitHub Actions are pinned to commit SHAs with a `# vX.Y.Z` comment
  and Dependabot proposes bumps after the same cooldown; the uv version
  CI installs is pinned in `ci.yml` and bumped by hand (a uv security
  fix skips the cooldown, as Dependabot security updates do).
- `make sync` / `format` / `lint` / `test` / `check` / `hooks` are the
  canonical entry points. Note pre-commit runs the writing variants
  (`ruff check --fix`, `ruff format`) - it mutates the commit rather
  than failing it; `make lint` is the check-only form.

## Extending

New task types land as custom layers first:
`transect(..., extra_layers=[Layer(...)])` carries a user's scanner (with its factory's `scanner_args`),
frame, typed section blocks, phase-card tags, and audit declaration
(README "Custom layers"; the authoring recipe is the shipped
add-a-layer skill; `examples/transect_custom_layer.py` is the worked
example). Layers that prove themselves across enough usage are
expected to graduate into built-in surfaces - the package grows from
observed patterns, not speculatively. A new built-in touches the
four wiring points: scanner registration in `api.py`
(`_scanners()`), a frame builder module in `frames/` plus a field on
`TransectResults` (`frames/results.py`), section assembly in
`report/render.py` (keyed for `section_order`), and a Jinja partial
under `report/templates/`.

A custom judged scanner joins the reliability machinery by conforming
to the judge-identity contract: stamp a judge block as
`value["judge"]` on every result - scanners built on
`transect.cohort_llm_scanner` get this automatically; a from-scratch
scanner (the unsupported escape hatch) builds it with
`transect.scanners.cohort.judge_setup` - and have the frame
project it with `transect.judge_identity(value)`. That yields
the standard judge columns (`judge_regime`, `n_models`, `k_rolls`,
`verifier_armed`, `verifier_same_model`), which
`transect.reliability.detect_regime` and the report's audit read directly.
Every `transect.reliability` function checks its required columns upfront
and raises a `KeyError` naming the missing ones and the fix; the
per-function contract is stated in each public function's docstring, and the conformance path is pinned end to end
by `tests/test_reliability.py`'s custom-judged-layer test.
Workflow and release flow are in [CONTRIBUTING.md](CONTRIBUTING.md).

## Keep the docs true

A change to any user-facing contract - frame columns, the `transect()` /
`load()` / `render()` signatures, report sections, spec fields -
is not done until the docs that state that contract are re-checked:
this file, README.md, and the skills under `.claude/skills/`. In
particular, README.md's mermaid diagram of the frames shows the
joins plus a representative subset of each frame's columns (the
full column contract is each frame module's docstring): update it
when a join or a charted column changes, and chart a new column
when it is load-bearing for reading the report. It is also a good
first map of how the frames connect when you are orienting.
