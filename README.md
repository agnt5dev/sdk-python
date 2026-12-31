<p align="center">
  <a href="https://agnt5.com"><img src="https://agnt5.com/images/github/github-repo-sdk-banner.png" alt="AGNT5: the reliable platform for AI agents and workflows" width="100%"></a>
</p>

# AGNT5 Python SDK

[![PyPI](https://img.shields.io/pypi/v/agnt5)](https://pypi.org/project/agnt5/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Build reliable AI agents and durable workflows in Python. AGNT5 checkpoints
each workflow step, so a run that fails partway resumes from its last completed
step instead of starting over. The SDK provides typed functions and workflows,
retries, streaming, tool calling, multi-agent handoffs, human-in-the-loop
(HITL) approvals, MCP, evals, and runtime observability.

[Documentation](https://agnt5.com/docs) · [Starter templates](https://github.com/agnt5dev/templates) · [Website](https://agnt5.com)

## Requirements

- Python 3.11 or newer
- An AGNT5 runtime for deployed execution

## Installation

```bash
pip install agnt5
```

## Quick start

Define a function. Type hints are used to derive its input and output schema.

```python
from agnt5 import FunctionContext, function


@function(retries=3, backoff="exponential")
async def greet(ctx: FunctionContext, name: str) -> dict[str, str]:
    ctx.logger.info("greeting user", extra={"name": name})
    return {"message": f"Hello, {name}!"}
```

Register application components with a worker for runtime-backed execution:

```python
import asyncio

from agnt5 import Worker


async def main() -> None:
    worker = Worker(service_name="hello-python")
    await worker.run()


asyncio.run(main())
```

Decorated functions, workflows, agents, tools, and scorers are registered when
their modules are imported. See [`examples/app.py`](examples/app.py) for a
complete application entrypoint.

## Invoke a deployed component

```python
from agnt5 import Client

client = Client(
    gateway_url="https://gw.agnt5.com",
    api_key="agnt5_sk_...",
    deployment_id="deployment-id",
)

result = client.run("greet", {"name": "Ada"})
print(result)
```

`Client` also supports asynchronous submission, status and result polling,
streaming events, batches, cancellation, workflow resume, chat, and evaluation.
Configuration can be supplied explicitly or through `AGNT5_GATEWAY_URL`,
`AGNT5_API_KEY`, and `AGNT5_DEPLOYMENT_ID`.

## Connect a user's accounts (preview)

Your backend can ask for a link where one of your users connects their own
account at a provider, and list what they connected. Both calls need an API key
with the `accounts` scope.

```python
from agnt5 import Client

sam = Client().principal("u_sam")

link = sam.connect_link("github", return_to="https://app.example.com/settings")
# Send Sam to link.url. It is a secret for Sam alone, so don't log it.

for account in sam.accounts.list():
    print(account.provider, account.state, account.scopes)
```

`ConnectLinkError.reason` says why a link can't be made. Any other refusal is a
`CredentialBrokerError` with a `code`. On `AsyncClient` the calls are awaited.

## Durable steps

Use `@step` for an operation inside a durable workflow. Its handler starts
after the runtime acknowledges admission, and its result becomes available
after the runtime acknowledges completion. Those two activation calls also
record the step's lifecycle; the SDK adds no separate function checkpoints.

```python
from agnt5 import StepContext, WorkflowContext, step, workflow


@step(retries=3, backoff="exponential", timeout_ms=5000)
async def prepare_search(ctx: StepContext, topic: str) -> dict[str, str]:
    return {"query": topic.strip()}


@workflow
async def research(ctx: WorkflowContext, topic: str) -> dict[str, str]:
    return await ctx.step(prepare_search, topic, key="search-query")
```

Register the workflow with a worker; `@step` handlers are workflow-local and
are not standalone components. Invoke them through `ctx.step(...)`.
Direct calls and execution without durable activation
support raise an error rather than running without durability. A first
parameter named `ctx`, `context` or `_ctx`, or annotated with a context type,
receives a `StepContext`; it can be omitted when unused.
Sync handlers run in an executor thread.

Use explicit keys for parallel or repeated work. Completed steps replay their
committed result without executing the handler again. Retries reuse the same
activation identity with runtime-owned attempts. External side effects still
need idempotency: `ctx.activation.idempotency_key` is available to handlers.
Existing `@function` handlers remain supported with their function checkpoints.
`ctx.step(...)` is the only way to run a step. `ctx.task(...)` and `ctx.run(...)`
were removed; replace either with `ctx.step(...)` using the same arguments and
keys.

## Core APIs

| API | Purpose |
| --- | --- |
| `@function` | Typed, retryable units of work |
| `@step` | Workflow-local durable operations with acknowledged admission and completion |
| `@workflow` | Durable multi-step orchestration and checkpointing |
| `Agent` and `@agent` | Model and tool orchestration |
| `@tool` | Typed tools with generated schemas |
| `ctx.state` | Durable workflow and component state |
| `ctx.memory` | Conversation and application memory |
| `Client` / `AsyncClient` | Invoke and observe deployed components |
| `Client.agent` / `AsyncClient.agent` | Send events to a keyed agent's instances, and read and change their durable state (preview); see [docs/agent.md](docs/agent.md#sending-events-to-an-agents-instances-preview) |
| `Worker` | Register components and serve runtime dispatch |

Functions called inside workflow steps honor their declared retry and backoff
policy. With negotiated durable activations, each attempt is admitted and
recorded by the runtime; compatibility execution applies the same attempt
budget locally. Completed steps replay their recorded output. Make external
side effects idempotent so an interrupted attempt can safely run again.

In async workflows, use `await ctx.state.set_async(key, value)` and
`await ctx.state.delete_async(key)`. These await the runtime's durable
acknowledgment while allowing other workflows to run. Reads remain local via
`ctx.state.get(key)`. The existing synchronous `set` and `delete` methods remain
supported, but block their calling thread while waiting for persistence.

In a keyed agent's instance run (an agent declared with `per=`), on a runtime
with durable state on, `ctx.state` is the instance's durable state: values last
across the instance's runs, and each change is a new version. Pass
`ephemeral=True` to `set` for a value that lasts only for the run, and
`expect_version=` to `set`, `delete` or `edit` to change a value only if it is
still the version you read. `edit` and `append` change a text value without a
version. `get_entry`, `entries`, `history()` and `starting_version` show
versions, labels and the change log. Your backend reads and changes the same
state through `client.agent(name).instance(key).state` or `.user(user_id).state`.
See [docs/agent.md](docs/agent.md#an-instances-durable-state-preview).

The shared Rust runtime foundation lives in
[`agnt5dev/sdk-core`](https://github.com/agnt5dev/sdk-core). Vendor sandbox
adapters live in
[`agnt5dev/sdk-integrations`](https://github.com/agnt5dev/sdk-integrations).

## Event triggers

Use `event(...)` or `webhook(...)` in a workflow's `triggers` declarations.
Filtering, input mapping, batching, and delays are not supported yet. Leave
`filter_expression`, `input_mapping`, `batch_window_ms`, and `delay_expression`
unset; workflow registration rejects nonempty expressions and nonzero batch
windows with an error naming the option.

## Examples and documentation

- [`examples/`](examples/) contains functions, workflows, agents, tools,
  streaming, HITL, MCP, chat, and evaluation examples.
- [`docs/`](docs/) contains SDK-specific guides.
- [AGNT5 documentation](https://agnt5.com/docs) covers platform concepts and
  deployment.

## Response wait

Run and stream calls wait up to **5 minutes** by default. Set the per-call wait
to any value from zero to 24 hours. Zero returns a pending receipt immediately
after acceptance. This controls response waiting, not the workflow execution
deadline: accepted work continues when the wait expires or the client disconnects.

```python
result = client.run("process_order", order, component_type="workflow", wait_timeout=60)
for event in client.stream_events("process_order", order, component_type="workflow", wait_timeout=60):
    print(event.event_type, event.run_id)
```

`wait_timeout` uses seconds and also applies to async `run` and `stream_events`.
Run calls return `202` pending receipts directly, without additional polling.
Event streams emit `stream.wait_expired` when the wait expires, or
`stream.detached` for a `202` receipt. Use the run ID to read status/results.
Chunk-only `stream` raises `RunError` with the run ID when waiting ends.

The default HTTP timeout allows at least the wait plus 10 seconds, or the client
timeout if longer. Pass `timeout=75` to set it explicitly. Python's HTTP timeout
limits individual network operations; `wait_timeout` bounds the gateway wait.

## Structured assertions

`structured_assertions` is a reserved built-in scorer, so workers need no user
registration. The local helper uses the same SDK-core implementation as the runtime:

```python
from agnt5.eval import ScorerInput, structured_assertions

result = structured_assertions(
    ScorerInput(output=[1, 2, 3], expected={"expected_length": 3}),
    {"assertions": [
        {"name": "unique_ids", "expr": "unique(output_json)"},
        {"name": "count", "expr": "size(output_json) == expected.expected_length"},
    ]},
)
```

The score is the fraction of assertions that pass; `score_threshold` defaults to
1. Configuration and input errors always fail. See the
[SDK-core contract](https://github.com/agnt5dev/sdk-core/tree/82e98e984749f80a31ff6302ba508d55974c608d/crates/eval-scorers)
for supported expressions and execution limits. Requires the matching native extension.

## Serverless signing

Pass `signing_secret` to `agnt5.serverless.serve()` or `ServerlessApp`. It can be a
string or a resolver that reads your provider's environment. Invokes with no
resolved secret return HTTP 503 (`WORKERLESS_SIGNING_SECRET_REQUIRED`) before
running user code. Missing or invalid signatures with a configured secret return
401. The manifest remains available for discovery.

For local development only, `serve(allow_unsigned=True)` permits unsigned invokes
when no secret resolves and logs a warning at startup. It still verifies requests
when a secret is configured. Missing static secrets warn at startup; an empty
request-time resolver warns on its first failed invoke. AGNT5 activation and
dispatch still require a signing secret, regardless of this SDK option.

## Span payload privacy

The spans of worker dispatches, workflow functions, agents and tools omit
`input.data` and `output.data` by default: arguments, results, messages and
answers. Identity, status, timing, and native payload-size attributes remain
available. To opt in, set
`AGNT5_CAPTURE_CONTENT_MODE=redacted` (or `full`). Both modes always redact known
credential fields, including nested `bot_token` and `Authorization`, before
serialization and truncation. Embedded JSON strings are decoded for redaction.
Malformed JSON-like strings are omitted; arbitrary objects have no `repr` fallback.

For application-specific fields, pass `Worker(span_payload_redactor=redact)`,
where `redact(value)` is a synchronous function. It receives a detached,
JSON-safe copy of each opted-in input and output, after credential redaction.
Return the replacement value or `None` to omit that payload. The SDK applies
credential redaction again after the hook. A hook or serialization error omits
the payload without logging its contents. Nested workflows, agents and tools
inherit this policy.
Hooks must be fast and must not log sensitive values.

Model call spans follow the same settings. Opted in, they record the system
prompt, messages, answer and tool definitions as `gen_ai.*` attributes, after the
same credential redaction and hook. The hook gets each of them as a list. A
streamed call's span has no answer.

`AGNT5_CAPTURE=off` disables these span payloads even with an explicit mode.
`AGNT5_SPAN_ATTRIBUTE_VALUE_MAX_BYTES` caps each UTF-8 attribute, including its
truncation marker (default 8192). Zero, negative, or invalid limits omit capture.
In a model call span each message is cut at 10,000 bytes instead, and the answer
isn't cut.

Two limits hold for all of these spans. A list keeps its first 128 items, so a
model call with more messages than that records the oldest ones. And a text that
starts with `[`, `{` or `"` but isn't JSON, such as `[INST] hello`, is recorded as
`[unparseable payload omitted]`, because its credentials can't be told apart.

Invalid content modes also omit capture. The legacy
`AGNT5_LLM_CAPTURE_CONTENT=true/on/1/yes` still opts in when no explicit mode is
set; `false/off/0/no` disables it. Python third-party integrations now also
default to metadata-only through the same mode parser. Deployments that relied
on their former default must opt in explicitly.

This policy does not change handler arguments, results, durable checkpoints,
replay bytes, chat reply credentials, user-authored logs, or exception attributes.
It does not govern other SDKs.
Removing credentials from gateway-produced run input needs a separate producer
and secret-resolution contract; redacting spans does not remove stored run input.

## Telemetry export

A worker sends traces, logs and metrics only when `OTEL_EXPORTER_OTLP_ENDPOINT`
names a collector. Workers that AGNT5 runs and `agnt5 dev` set it for you. Set
`OTEL_SDK_DISABLED=true` to turn all of it off, even when an endpoint is set. Any
other value leaves it on. Run events, which Studio shows, are not telemetry and
are still sent.

Reports of the SDK's own errors go to the AGNT5 team, not to your collector, and
have their own switches. Stable releases send none unless you set
`AGNT5_ENABLE_SDK_TELEMETRY=true`; pre-releases send them unless you set
`AGNT5_DISABLE_SDK_TELEMETRY=true`.

## Development

```bash
uv sync --all-groups
uv run ruff check src tests
uv run pytest tests/unit -q
uv build --sdist
```

Development builds use a sibling checkout of
[`sdk-core`](https://github.com/agnt5dev/sdk-core).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Report security issues according to
[SECURITY.md](SECURITY.md).

## License

Licensed under the [Apache License 2.0](LICENSE).

Declared steps keep managed waits such as `ctx.sleep()` and `ctx.wait_for_user()` at workflow boundaries. Call them between steps. For a timed-out synchronous handler, failure and retries wait until its executor thread exits; a timeout cannot stop a Python thread.
