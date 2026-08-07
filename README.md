# Passenger Disruption & Rebooking Copilot

[![CI](https://github.com/robsarran65/disruption-rebooking-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/robsarran65/disruption-rebooking-copilot/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Runs offline](https://img.shields.io/badge/runs%20offline-no%20API%20key%20needed-brightgreen)](#running-it)

An agentic AI system for airline **irregular operations (IROPS)**: when a flight
is cancelled, an agent graph works out who is affected, ranks reroutes for each
passenger, resolves seat contention across the whole cohort, computes the
compensation and duty of care actually owed, drafts the passenger messaging,
runs it through compliance guardrails, and stops for a human to approve.

**The decisions are deterministic and auditable. Only the language is generative.**
That sentence is the architecture. Every score decomposes into published weights,
every agent step writes a hash-chained audit event, and no number the model
produces ever reaches a decision.

```
pip install -r requirements.txt
python run.py            # → http://127.0.0.1:8000
```

No API key required. With no `ANTHROPIC_API_KEY` the system runs on a
deterministic template provider and **every feature works identically** —
scoring, entitlements, contention, governance, audit. Add a key and the same
pipeline calls `claude-opus-5` for the narrative and passenger copy.

> Synthetic data, fictional carrier (`NX` — Northstar Air). The EU261/DOT logic
> is an illustrative simplification for demonstration — **not legal advice**.

---

## Contents

- [What it actually does](#what-it-actually-does)
- [Architecture](#architecture)
- [The agent graph](#the-agent-graph)
- [Explainable scoring](#explainable-scoring)
- [Governance](#governance)
- [The provider seam](#the-provider-seam)
- [Running it](#running-it)
- [API](#api)
- [Testing](#testing)
- [Design decisions and tradeoffs](#design-decisions-and-tradeoffs)
- [Roadmap](#roadmap)

---

## What it actually does

The headline scenario (`DSR-001`) is deliberately nasty. `NX0412 ORD–LHR` is
cancelled 3½ hours before departure — a hydraulic fault, so it is
**carrier-controllable** and EU261 cash compensation is in scope. Ten passengers
across six PNRs are displaced onto a network that does not have room for them:

| PNR | Who | What makes it hard |
|---|---|---|
| BKG-0004 | Ruth Chandra, Platinum, **WCHC** | Onward `LHR–AMS` leg — the cancellation breaks a downline connection |
| BKG-0002 | Tomás Vance, age 12, **unaccompanied minor** | Cannot be routed via an added connection or an overnight |
| BKG-0001 | Amara Osei, **Diamond** | Business cabin to protect |
| BKG-0003 | Delacroix family of 4, incl. infant | Must be seated together; francophone |
| BKG-0005 | Raman party of 2, corporate | — |
| BKG-0006 | Jonah Whitfield, basic fare, no status | Lowest priority |

**Eight displaced economy passengers. Six near-term economy seats.** Somebody
does not get one, and the system has to decide who — visibly, and for reasons it
can state.

What the run produces:

- The **unaccompanied minor gets a seat ahead of the Diamond flyer**, because
  duty-of-care urgency is weighted above commercial loyalty in the priority
  function. That is a deliberate, published choice, not an accident.
- The **family of four is rejected from the scarce flight** with the reason
  *"Only 1 of 4 ECONOMY seats remaining — the party cannot travel together"*,
  and falls back to a $1,000 interline routing.
- The **`ORD–DUB–LHR` connection is rejected** — 25 minutes against a 60-minute
  minimum connect time at DUB.
- Three plans **auto-escalate** to a duty manager (WCHC, UMNR, and the
  $1,000 cost threshold); three go to routine approval.
- Rebooking most passengers **inside the EU261 three-hour threshold removes the
  cash liability entirely** — $6,404 of exposure if nothing is done, $0 on the
  recommended plans. The messaging quotes the *recovered* entitlements, so it
  never promises a hotel the plan does not deliver.

---

## Architecture

```mermaid
flowchart LR
    subgraph UI["Browser · no build step, no CDN"]
        CONSOLE["Ops console<br/>scenario · impact · plan · governance · audit"]
    end

    subgraph API["FastAPI"]
        ROUTES["routes.py<br/>thin — no decision logic"]
    end

    subgraph AGENT["Agent graph"]
        RUNTIME["graph.py<br/>runtime + audit hook"]
        NODES["nodes.py<br/>10 pure state→patch nodes"]
    end

    subgraph DET["Deterministic core — every number lives here"]
        ENGINE["disruption_engine<br/>impact · misconnect · priority"]
        SCORING["scoring.py<br/>6-factor weighted sum"]
        PLANNER["rebooking_planner<br/>gates · ranking · contention"]
        ENT["entitlements<br/>EU261 · DOT · duty of care"]
    end

    subgraph GOV["Governance"]
        GUARD["governance.py<br/>8 guardrails · escalation"]
        AUDIT["audit.py<br/>hash chain · PII redaction"]
    end

    subgraph LLM["Language layer — prose only"]
        SEAM["LLMProvider protocol"]
        LIVE["AnthropicProvider<br/>claude-opus-5"]
        OFF["OfflineProvider<br/>deterministic templates"]
    end

    DATA[("src/data/*.json<br/>flights · pax · bookings<br/>policy.json")]

    CONSOLE --> ROUTES --> RUNTIME --> NODES
    NODES --> ENGINE & PLANNER & GUARD
    PLANNER --> SCORING & ENT
    NODES --> SEAM
    SEAM --> LIVE
    SEAM -.->|no key, or live call fails| OFF
    RUNTIME -->|one event per node| AUDIT
    GUARD --> AUDIT
    ENGINE & PLANNER & ENT --> DATA
```

The important boundary is between **DET** and **LLM**. The deterministic core
computes every seat, dollar, minute, and score. The language layer receives
those as *facts* and turns them into sentences. It is handed a pre-redacted
fact pack — no email address, no phone number, no record locator, no loyalty
number — and it returns a validated Pydantic schema, never free text.

### Layout

```
src/app/
  models.py                 every Pydantic shape — the shared contract
  config.py                 weights, caps, thresholds (published at /api/config)
  scoring.py                pure scoring functions, zero I/O
  audit.py                  hash-chained trail + PII redaction
  store.py                  in-memory repository + seat-inventory ledger
  routes.py  main.py        HTTP surface
  agent/
    graph.py                ~200-line graph runtime + to_mermaid()
    nodes.py                the 10 nodes and the wiring
    state.py                RecoveryState
    runner.py               drives the graph, assembles plans, approvals
  services/
    disruption_engine.py    impact, misconnect, priority
    rebooking_planner.py    candidates, gates, ranking, contention
    entitlements.py         EU261 / DOT / duty of care
    messaging_agent.py      fact-pack construction + channel copy
    governance.py           guardrails, escalation, risk
  llm/
    base.py                 LLMProvider protocol + output schemas
    prompts.py              system/user prompts (cache-stable prefix)
    anthropic_provider.py   live path
    offline_provider.py     deterministic path
    offline_templates.py    EN/FR renderers
    resilient.py            per-call degradation
    factory.py              selection
src/data/                   seed dataset + policy.json
src/ui/                     index.html · app.js · styles.css
tests/                      179 offline + 3 live-marked
```

---

## The agent graph

Ten nodes. Each is a pure `(state, deps) -> patch` function — already the
LangGraph node signature.

<!-- GRAPH:BEGIN -->
```mermaid
flowchart TD
    __start__([start])
    __end__([end])
    load_context[load_context]
    assess_disruption[assess_disruption]
    generate_options[generate_options]
    rank_options[rank_options]
    draft_messages[draft_messages]
    compliance_check[compliance_check]
    repair_messages[repair_messages]
    escalate_to_human[escalate_to_human]
    finalize[finalize]
    human_approval_gate[human_approval_gate]
    terminal_error[terminal_error]
    __start__ --> load_context
    load_context -- load failed --> terminal_error
    load_context --> assess_disruption
    assess_disruption --> generate_options
    generate_options --> rank_options
    rank_options -- low confidence --> escalate_to_human
    rank_options --> draft_messages
    draft_messages --> compliance_check
    compliance_check -- blocking violation --> repair_messages
    compliance_check -- repair failed --> escalate_to_human
    compliance_check -- escalation rule --> escalate_to_human
    compliance_check --> finalize
    repair_messages --> compliance_check
    escalate_to_human --> finalize
    finalize --> human_approval_gate
    human_approval_gate --> __end__
    terminal_error --> __end__
```
<!-- GRAPH:END -->

*This diagram is generated by `Graph.to_mermaid()` and a test asserts the README
matches the code, so it cannot drift.*

| Node | LLM? | Does |
|---|---|---|
| `load_context` | — | Resolve disruption, booking, passengers; fail fast |
| `assess_disruption` | **yes** (narrative only) | Misconnect maths, entitlements, priority — deterministic. The model adds one ops-facing paragraph. |
| `generate_options` | — | Search inventory for 1- and 2-leg reroutes inside a 48h horizon |
| `rank_options` | — | Hard gates, then the six-factor score; compute confidence |
| `draft_messages` | **yes** | Per-channel passenger copy from the redacted fact pack |
| `compliance_check` | — | Eight guardrails, escalation rules, risk level |
| `repair_messages` | **yes** | Re-draft against the violation list — reachable at most once |
| `escalate_to_human` | — | Mark for a senior approver with reasons |
| `finalize` | — | Assemble the plan |
| `human_approval_gate` | — | Terminal. Sets `PENDING_APPROVAL` and ends the run. |

### Why hand-rolled instead of LangGraph

Three things this buys that the dependency would take back:

1. **Zero transitive dependencies** — protects the sub-minute cold start.
2. **Deterministic replay** — a run is a sequence of pure patch applications.
3. **Audit events emitted by the runtime, not by the nodes.** `Graph.run` writes
   exactly one event per step. A node *cannot* forget to log, because no node
   does the logging. This is the strongest governance property in the project.

`graph.py` documents the migration in a table: nodes already match
`add_node`, edges map to `add_conditional_edges`, `RecoveryState` maps to a
`TypedDict` with `Annotated[list, operator.add]` reducers, and
`human_approval_gate` maps to `interrupt_before=[...]` with a checkpointer.

The one part that needs real thought is the approval gate. LangGraph's
`interrupt_before` suspends a *live* run against a checkpointer; a stateless
HTTP service cannot hold a thread open waiting for a duty manager. So approval
here is **not** a node that waits — it is a separate `POST /decision` call that
validates the transition and appends its own audit events. That is the honest
model for an API, and it is called out in the code rather than glossed over.

---

## Explainable scoring

Two distinct scores, and keeping them separate is the point.

### `priority_score` — orders *passengers* competing for scarce seats

Loyalty tier is constant across a booking's options, so it cannot discriminate
between them. It belongs here instead.

| Factor | Weight |
|---|---|
| Special-needs urgency | 0.35 |
| Loyalty tier | 0.22 |
| Fare brand | 0.13 |
| Onward connection at risk | 0.15 |
| Time already disrupted | 0.15 |

Urgency outranks loyalty **deliberately**: an unaccompanied minor gets the last
seat ahead of a Diamond flyer. That is a policy choice, and it is published at
`/api/config` rather than buried.

### `option_score` — orders *options within* one booking

Every factor is normalised to `[0,1]` as *goodness*, so contributions are
directly comparable in the UI's stacked bar.

| Factor | Formula | Weight |
|---|---|---|
| `delay` | `1 − min(arrival_delay, 1440) / 1440` | 0.30 |
| `tier` | `1 − tier_weight × shortfall` | 0.15 |
| `cost` | `1 − min(cost, 1500) / 1500` | 0.15 |
| `downline` | `1 − seats_short_after_reserve / 20` | 0.15 |
| `compensation` | `1 − min(exposure, 700) / 700` | 0.15 |
| `care` | `1 − Σ special-handling penalties` | 0.10 |

where `shortfall = 0.60·(downgrade/3) + 0.25·(off-metal) + 0.15·(added connections/2)`

**The invariant, asserted in the test suite:**

```
sum(weighted_contributions) × 100 == score
```

So the bar chart in the UI *is* the score — not an illustration of it. Each
option also carries one rationale line per factor:

> `Delay: arrives 2h10m after the original arrival (factor 0.91 × weight 0.30 = 27.2 pts)`

`compensation` is recomputed **per option**, which is what puts it in genuine
tension with `delay`: a cheaper later flight can cross an EU261 threshold and
cost more than the fare it saved.

### Hard gates (run before scoring)

Rejected options are **kept and shown with their reasons** rather than dropped —
explaining why an obvious-looking flight was rejected is worth more than a
shorter list. Gates: departure before the 45-minute reaccommodation floor;
arrival beyond 48h; more than two connections; any connection below station MCT;
non-partner carrier; fewer remaining seats than the party size; and for
unaccompanied minors, any added connection or an arrival between 22:00 and 06:00.

### Contention

`allocate_inventory` walks bookings in `priority_score` order against a **working
copy** of seat inventory, decrementing as it goes, so booking *N+1* is scored
against what booking *N* actually left. Deterministic, stable, tie-broken on
`booking_id`. This is the pass that makes the demo non-trivial.

---

## Governance

### Eight guardrails

| Guardrail | Severity | Catches |
|---|---|---|
| `no_unapproved_promises` | BLOCK | Denylisted phrases; **any currency figure that isn't the computed amount** |
| `entitlements_match_policy` | BLOCK / WARN | Offering care that isn't owed (block); omitting care that is (warn) |
| `flight_facts_grounded` | BLOCK | Flight numbers, airport codes, or times not in the fact pack — the anti-hallucination check |
| `no_pii_leak` | BLOCK | Loyalty numbers, record locators; email/phone on SMS and push |
| `channel_limits` | WARN / BLOCK | SMS ≤ 320/480, push ≤ 178/240, subject ≤ 78 |
| `tone_and_language` | WARN | Blame language; missing apology when the airline was at fault; wrong language |
| `no_legal_advice` | WARN | Characterising the passenger's legal options |
| `readability` | INFO | Sentence count and length |

A blocking failure routes to `repair_messages`, which re-drafts against the
explicit violation list. If it still fails, the plan escalates rather than ships.

### Auto-escalation

Confidence < 0.55 · no feasible option · unaccompanied minor · WCHC or medical ·
party ≥ 5 · compensation ≥ $500 · cost ≥ $1,000 · top-tier involuntary downgrade ·
a blocking guardrail surviving repair · degraded provider while compensation is
in scope.

### Tamper-evident audit

Every event stores `prev_hash` and

```
hash = sha256(prev_hash + canonical_json(event − hash))
```

Editing any stored line breaks the link to everything after it, so
`GET /api/audit/verify` reports the exact sequence where the trail stops being
trustworthy. Try it:

```bash
curl localhost:8000/api/audit/verify          # {"valid": true, "events": 61, ...}
# edit any line of audit.log.jsonl
curl localhost:8000/api/audit/verify          # {"valid": false, "broken_at": 3, ...}
```

### PII redaction

One `redact()` function, called at exactly two boundaries: **before anything
reaches the model**, and **before anything reaches the audit log**. Emails, phone
numbers, PNRs, loyalty numbers, DOBs, and card-shaped strings are masked;
passenger ids become a stable `pax_<sha256[:8]>` pseudonym so events can still be
joined. The function is idempotent, which is asserted.

### Human in the loop

No plan is actionable until `POST /api/plans/{id}/decision`. Approver identity,
role, and reason are recorded as their own audit events. **A human edit to the
message body is re-run through the full guardrail set** — an override cannot
bypass compliance either.

---

## The provider seam

```python
class LLMProvider(Protocol):
    name: str
    model_id: str
    def is_available(self) -> bool: ...
    def run(self, task: TaskName, context: dict, schema: type[BaseModel]) -> LLMResult: ...
```

One method, **structured output only**. `run` takes a task discriminator and a
*structured context dict* — not a rendered prompt string. The Anthropic provider
renders it through `prompts.py`; the offline provider feeds the same dict to a
pure renderer. Both return the same validated schema, so they are genuinely
interchangeable and testable against each other. The model can never emit free
text into the pipeline.

Two independent layers of protection:

- **Startup selection** — no key means a live client is never even constructed.
- **Per-call degradation** — `ResilientProvider` catches a mid-demo network
  failure, completes the plan on the offline renderer, flags `degraded=True`,
  and records why in the audit event. The demo cannot fail in front of an
  audience; it can only get quieter about it, visibly.

### Four API constraints this code deliberately avoids

Current Claude models reject these, and they are exactly what you write from
muscle memory:

1. `temperature` / `top_p` / `top_k` — removed, returns 400. Steer by prompting.
2. `thinking={"type":"enabled","budget_tokens":N}` — removed, returns 400. Use
   `output_config.effort`.
3. Assistant-turn prefill — rejected. `messages.parse(output_format=...)` replaces it.
4. Omitting `thinking` runs **adaptive** thinking, and `max_tokens` caps thinking
   *plus* visible text — so `max_tokens` is sized with headroom.

And one thing this code deliberately **doesn't** do: set
`thinking={"type":"disabled"}` on the cheap drafting tasks. With thinking off,
current models can emit a tool call as plain text (the call silently never runs)
and can leak `<thinking>` tags into visible output. Adaptive thinking at
`effort: "low"` gets the same cost saving without either failure mode.

Prompt caching: the per-task system prompt is byte-stable and marked
`cache_control`; volatile facts live in the user turn. `cache_read_input_tokens`
is surfaced on the audit event.

### Why `claude-opus-5`

Default, overridable with `ANTHROPIC_MODEL`. Opus is the right call *here*
because the language layer is only ~2 calls per passenger and quality of the
passenger-facing apology is the visible output. At real IROPS scale — thousands
of passengers per event, several events a day — the economics invert and
`claude-sonnet-5` at `effort: "low"` is the defensible production choice. The
model id is one env var precisely so that tradeoff is a config decision, not a
rewrite.

---

## Running it

```bash
git clone https://github.com/robsarran65/disruption-rebooking-copilot.git
cd disruption-rebooking-copilot

python -m venv .venv && .venv/Scripts/activate     # Windows
# python -m venv .venv && source .venv/bin/activate  # macOS / Linux

pip install -r requirements.txt
python run.py
```

Open <http://127.0.0.1:8000>. Pick **DSR-001**, click **Run copilot**.

### Enabling the live model

```bash
cp .env.example .env
# set ANTHROPIC_API_KEY=sk-ant-...
python run.py
```

The badge switches from **OFFLINE · deterministic** to **LIVE · claude-opus-5**.
Re-run the same scenario: the narrative and passenger copy change, and **the
scores, entitlements, contention and escalations are identical** — which is the
whole point.

Force the offline path even with a key set:

```bash
COPILOT_FORCE_OFFLINE=1 python run.py
```

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | *(unset)* | Enables the live provider |
| `ANTHROPIC_MODEL` | `claude-opus-5` | Model for narrative + messaging |
| `COPILOT_FORCE_OFFLINE` | `0` | Force the deterministic provider |
| `COPILOT_AUDIT_LOG` | `audit.log.jsonl` | Audit sink path |
| `COPILOT_PORT` | `8000` | Server port |

---

## API

Interactive docs at `/docs`.

| Method | Path | Behaviour |
|---|---|---|
| `GET` | `/api/health` | Liveness, provider mode, data counts |
| `GET` | `/api/config` | **Every weight, cap and threshold that produces a score** |
| `GET` | `/api/graph` | Node/edge topology + generated Mermaid |
| `GET` | `/api/disruptions` | Scenario list |
| `GET` | `/api/disruptions/{id}` | Scenario + flight |
| `GET` | `/api/disruptions/{id}/impact` | Deterministic assessment only — no LLM, fast |
| `GET` | `/api/flights` | `?origin&destination&after&carrier` |
| `GET` | `/api/bookings/{id}` | PNR detail; PII masked unless `?reveal=true` |
| `POST` | `/api/disruptions/{id}/plan` | Run the graph for one booking. Accepts a `weights` override. |
| `POST` | `/api/disruptions/{id}/plan/batch` | Top-N bookings against **one shared seat ledger** |
| `GET` | `/api/plans` · `/api/plans/{id}` | Ops queue / full plan |
| `POST` | `/api/plans/{id}/decision` | **Human gate.** 409 if already decided, 422 if rejecting without a reason. |
| `POST` | `/api/plans/{id}/messages/regenerate` | Re-draft one channel |
| `GET` | `/api/audit` | Redacted trail |
| `GET` | `/api/audit/verify` | Hash-chain integrity |
| `POST` | `/api/reset` | Reload seed data, keep the audit trail |

Errors use one envelope: `{"error": {"code", "message", "detail"}}`.

### Re-weight live

The scoring function is not a black box — override it per request and watch the
ranking move:

```bash
curl -s localhost:8000/api/disruptions/DSR-001/plan \
  -H 'Content-Type: application/json' \
  -d '{"booking_id":"BKG-0001",
       "weights":{"delay":0.9,"tier":0.02,"cost":0.02,
                  "downline":0.02,"compensation":0.02,"care":0.02}}' \
  | python -c "import json,sys; p=json.load(sys.stdin); print(p['recommended_option_id'], p['options'][0]['score'])"
```

---

## Testing

```bash
pytest                    # 179 tests, fully offline, no API key, ~15s
pytest -m live            # 3 tests against the real Anthropic API (needs a key)
ruff check .
```

The default run excludes the live tests, so **CI needs no secrets**. They exist
so the live path is not *silently* untested — and they earned it: the live suite
caught a false positive the offline templates never trigger, because a real
model cites the regulation by name and **`EU261` is shaped exactly like a flight
number** (two letters, three digits), so the anti-hallucination guardrail flagged
it as invented.

What the suite pins down, beyond the obvious:

- `sum(weighted_contributions) × 100 == score` for **every** scored option
- Contention never oversells a cabin, and is byte-identical across runs
- A party of four is never recommended onto fewer than four seats
- Editing a stored audit line is detected **at the right sequence**
- PII appears in the passenger message but **never** in the audit payload
- Redaction is idempotent; pseudonyms are stable and non-reversible
- A raising node routes to `finalize` instead of 500-ing the API
- Every node emits exactly one audit event — asserted against the runtime
- The README's Mermaid matches `Graph.to_mermaid()`
- The seed scenario still contains real contention (guards the demo itself)

---

## Design decisions and tradeoffs

**Linear-with-cap scoring, not exponential.** Chosen so each contribution stays
explainable as `weight × factor`. The honest cost: it under-penalises a
catastrophic 20-hour delay relative to how an ops controller actually feels
about one.

**The weights are opinions.** Any airline ops person will disagree with
0.30/0.15/0.15/0.15/0.15/0.10. Rather than pretend otherwise, they are published
at `/api/config`, rendered in the UI, and overridable per request. The
normalisation caps (24h, $1,500, 20 seats, $700) are equally arbitrary and
equally tunable.

**Regulatory logic is versioned config, not code.** `policy.json` holds the
EU261 bands, DOT thresholds, MCTs, duty-of-care rates, and the promise denylist,
stamped `policy_version: 2026.08-demo`. A compliance reviewer can read it without
opening Python. It is a real simplification of EU261 — connecting-flight nuance,
final-destination rules, and extraordinary-circumstances case law are out of
scope, and the file says so.

**Great-circle distance is origin → final destination**, not the sum of the legs
flown, so a two-stop reroute can't inflate a passenger into a higher
compensation band.

**Approval state is in-memory.** A restart loses plans. The hash-chained audit
trail survives, because that is the part that matters. Persistence is roadmap #1.

**Generation is capped at two legs.** The `connections > 2` gate exists and is
tested, but the search never emits a three-leg itinerary — the combinatorics
aren't worth it on a 22-flight network.

**Fictional carrier, synthetic passengers, `example.com`, `+1555…`.** No real
airline's policy is being asserted, and nothing here was scraped.

---

## Roadmap

| # | Item | Why |
|---|---|---|
| 1 | SQLite/Postgres persistence for plans and decisions | Survive restart; make the ops queue real |
| 2 | Real inventory adapter behind `Store` | The interface is already the seam; swap the backend |
| 3 | Migrate `agent/graph.py` to LangGraph + a checkpointer | Resumable interrupts for the approval gate |
| 4 | Per-tenant policy packs | `policy.json` is already versioned; make it multi-carrier |
| 5 | Optimiser for cohort-wide allocation | Greedy is explainable but not optimal — an ILP pass with the greedy result as the explainable baseline |
| 6 | Eval harness for the messaging layer | LLM-as-judge over tone/accuracy, gated in CI |
| 7 | Streaming plan generation | Batch runs are the slow path; stream per-passenger results |
| 8 | Auto-approve `risk == LOW` | The gate is hard-closed today; the risk model already identifies the candidates |

---

## Licence

MIT — see [LICENSE](LICENSE).
