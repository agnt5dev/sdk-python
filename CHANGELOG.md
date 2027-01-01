# Changelog

All notable changes to the AGNT5 Python SDK are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- **A question no longer gets the answer to another question that is asked in parallel, or that is skipped now.** A question was known by its place only. When a run goes on after an answer, its finished steps return at once, so parallel branches can reach their questions in another order. With a step and then a question in each of two branches, one question was asked twice, the other never, and both branches got the same person's answer. The same happened when a question was skipped after its answer, for example by a flag in `ctx.state`: the next question took its place and its answer, and nobody was asked. A question is now known by its text, input type and options, in the step, tool call or workflow it is asked in. A question with no answer of its own is asked. This holds for `ctx.wait_for_user`, `AskUserTool`, `RequestApprovalTool` and tools with `confirmation=True`, and for serverless workflows. Runs without parallel branches whose questions keep their text go on exactly as before. Inside a step with `retries`, the rule from 0.21.0 still applies: in the first try after a pause, a question whose text has changed gets the answer to the latest question asked in its place.
  - **A question whose text or options change each time the run goes on now stops the run** after its second answer, with `ActivationError` (`NON_DETERMINISTIC_REPLAY`), because a yes to "Pay $20?" says nothing about "Pay $500?". That goes for an amount, an ID, a date or other words that change. The error names the place, not the text, the options or the answers. Before, such a question got the first answer given in its place. Build the text and the options in a step, which returns the same when the run goes on.
  - **When only the time of day in the text changes**, such as 14:05, 2:05pm, or 14:05:03 in a timestamp with the same date and time zone, the question is asked once more and that second answer is used. In a parallel branch, or with the input type `approval`, the run stops instead. On Python 3.11, a question inside your own `asyncio.wait_for` counts as one in a branch.
  - **What a step returned can print differently after a pause**: a Pydantic model as a dict, a tuple as a list, a `datetime` with a "T". With durable steps and in serverless workflows, a question with such a value in its text is still the same one. Every other character counts, so `1,2` and `1 2` are two questions. A model loses its class and the fields it leaves out. When another value the run has reads the same after the pause, such as an order to refund and one to delete with the same fields, the question is asked once more. Without durable steps, or when your code changes such a value before it puts it in the text, the question is asked once more. Build the text in the step to avoid that.
  - **Options can come in another order.** When the options themselves change before the answer is used, the answer counts if the chosen option is still offered with the same content. It doesn't in a parallel branch, for a typed answer, a skipped question or an option that has changed or gone, or once the answer was used with the earlier options. Then the question is asked again, and the run stops if it changes once more.
  - **Steps of one name that ask a question in parallel branches can stop the run**, also with an `ActivationError`. Without a `key`, such a step is known by its name and number, and after a pause one branch could get the other's approval. Now the run stops when something in another branch was running beside the step, and its result belongs to a call that came after other steps, questions, agents, tools, model calls or pauses than this one. It can also stop when only an earlier step without a `key` changed its number, or when a branch skips such an earlier step after the pause. Give steps in parallel branches a `key`, or different names in serverless workflows, which have no keys. `asyncio.gather` over steps of one name goes on as before. It can stop too when a branch starts a step in the background, doesn't wait for it and then runs others in parallel. Branches that differ only in work the SDK doesn't see, such as an HTTP request outside a step or helper functions a branch starts as tasks before its first step, can still get each other's result. On Python 3.11, so can a branch that has called nothing of the SDK yet when the other one asks. A tool that asks in a step of its own can get the answer for other arguments when model calls aren't recorded and the model changes them.
  - When a model asks through `AskUserTool` or `RequestApprovalTool` and words its question differently after the answer, the person isn't asked again. The model is told what was asked and what the answer was. An agent that runs again in the same place with the same input, as in a loop, can be told so about the earlier run's question. This can happen where model calls aren't recorded, such as with your own `LanguageModel` class. In parallel branches it works when one answer fits the same agent, input and place.
  - When a model changes the arguments of a tool with `confirmation=True` after the answer, the call is refused without asking, as it was before. Their order doesn't matter. The model now gets "differs from the one the user was asked to approve" instead of "the user approved". Two such tools called in parallel branches can have one call refused this way without anyone being asked. Without durable steps, a call is also refused when your code gives it an object whose text is only its address, such as `<Order object at 0x7f...>`, because another object can have the same address later. An object whose text hides a difference, such as one that always prints "Order", counts as equal, as before. On a runtime with durable steps, the call of a durable tool with such an argument fails, as before.
  - Two more cases are left. Questions with the same text, input type and options can get each other's answer when they are asked in two parallel branches, or when the first one is skipped after its answer. And when a question with the time of day in it has been answered twice and is then skipped, a question in its place that differs only in the time gets the second answer. Name in the text what it is about, and leave out the time.
  - **Runs in progress when you upgrade:** a run that 0.21.0 or 0.21.1 paused follows the new rule. If that version had already used an answer for the wrong question, that isn't undone. A step that asked and finished there is found by its number, as before. A serverless run that they paused after two or more answers can still mix those up. A run that 0.20.1 or earlier paused goes on as it does on 0.21.0, as its pause doesn't say what was asked. **If you roll back:** runs paused on this version go on with 0.21.1, 0.21.0 and 0.20.1, with the problem described here.

## [0.21.1] - 2027-01-01

### Added

- Steps and tools can be made to fail or time out from `agnt5 faults` in a dev session, without changing your code.

### Removed

- Tools no longer read simulated failures from the run's metadata. The setting was an unfinished, undocumented part of evals that nothing in AGNT5 ever wrote.

## [0.21.0] - 2027-01-01

### Changed

- **Model call spans no longer carry prompts, answers and tool definitions unless you opt in.** The spans keep the model, token counts, cost, duration and number of tools. Run events are unchanged, so Studio shows the same prompts and answers. To keep the content in your own traces, set `AGNT5_LLM_CAPTURE_CONTENT=true` or `AGNT5_CAPTURE_CONTENT_MODE=redacted` or `full`. Credential fields are then redacted and `Worker(span_payload_redactor=...)` runs, as on the other spans. `AGNT5_CAPTURE=off` now turns this content off too.
- **Breaking for misconfigured workers:** a worker whose own settings keep it from recording steps in the runtime refuses `ctx.step`, `ctx.sleep` and `ctx.now` with `ActivationError` (`DURABILITY_UNAVAILABLE`), which names the setting and the fix. That is a worker with `AGNT5_DURABLE_ACTIVATION_MODE=disabled`, or with an `AGNT5_ACTIVATION_ARTIFACT_SHA256` that isn't a SHA-256 or doesn't match its deployment. Before, it logged a warning and kept steps in memory, so a restart ran finished steps again and started pauses over. Runtimes that offer no durable steps, and contexts with no worker, work as before.
- An agent runs the tool calls of one model reply together instead of one after another. Three lookups that take 2 s each take about 2 s, not 6. The model still gets the results in the order it made the calls, and a resumed run replays the finished calls and runs only the others.
  - `Agent(max_parallel_tools=...)` and `@agent(max_parallel_tools=...)` limit how many run at once. There is no limit by default. With `1` they run one at a time in the order of the reply, as before, and an error that stops the run keeps the calls after it from starting. A child agent has its own limit.
  - **A tool that relies on an earlier call of the same reply being done**, such as "click" then "type" on one page, may now start before it. Set `max_parallel_tools=1`, or do both in one tool call.
  - **A `before_tool` callback that allows or refuses a call by what earlier calls did**, such as a spending limit, now runs for every call that runs together before any of them starts, so it can't see what the others are about to do. Count in the callback itself as it allows a call, or set `max_parallel_tools=1`.
  - **Plain `def` tools now run in several threads at once.** Put a lock around data that they share, or set `max_parallel_tools=1`.
  - These keep their place in the reply, with nothing running beside them: a tool that waits for the user (`AskUserTool`, `RequestApprovalTool`), needs confirmation or has `durable=False`; a handoff; the sandbox tools that run code or write files; `load_skill`, if a skill has files of its own; and the file memory tools.
  - Tools that call `ctx.wait_for_user` themselves run beside the others but one after another, so a person gets one question at a time. A tool that asks through another function is only known to ask once it has: the first time, two such tools can both run up to their questions, and the code before the second question runs once more than before.
  - Calls to agents that work in the same sandbox run one after the other. `before_tool` callbacks run one at a time, in call order, before the calls start. For child agents, `after_tool` callbacks run in call order too.
  - In a hosted run, an agent with both `before_tool` and `after_tool` runs its calls to child agents one at a time. Both callbacks can record steps around a child agent, and those steps must keep their order for a run that began on an earlier version or under another limit to go on. Its other tools still run together.
  - When `before_tool` pauses or stops the run, none of the calls that would run together start, also not those before it in the reply: they run on the next attempt.
  - In a hosted run whose runtime doesn't record each tool call, and in a run that goes on from a pause saved by an earlier version, calls still run one at a time.
  - When one call fails, the others finish. An error that stops the run is raised once they have.
  - Closing `agent.stream(...)` stops the tools that are still running. A plain `def` tool runs in a thread, which can't be stopped, so closing waits for it to finish. A child agent that is stopped this way closes its sandbox only then.
- Update the native worker to SDK Core 0.8.0. Its fixes are listed at the end of "Fixed".

### Fixed

- `ctx.attempt` in a workflow is the number of the run's attempt. It was always 0, so a workflow couldn't tell a retry, such as the one after a lost worker, from its first try. Functions and tools already got the right number.
- `agent_judge` tells the model which fields to return and that the score runs from 0 to 1. It did neither, so a model could score on a larger scale, and a failing verdict was then capped to 1 and passed.
- `agent_judge` reports an error when the model's score is outside 0 to 1, instead of capping it. If your own prompt, criteria or `output_schema` asks for a larger scale, such as 1 to 5, change it to 0 to 1 or use `choice_scores`. Other judges still cap the score. A 1 on a larger scale can't be told from a real 1, so it still passes.
- An attempt that lost its lease no longer affects the attempt that replaced it on the same worker. When a lease expires while its attempt is still running, the runtime hands the run out again. Both attempts then ran side by side under the run's ID, and the end of the first one left the second impossible to cancel. The earlier attempt is now stopped when the run arrives under a new lease, it sends no more events, and cancelling a run stops everything of it that still runs on the worker. A synchronous handler can't be interrupted: it runs to its end, but sends nothing more. The end of the first attempt no longer drops the second one's answer, and a late refusal of the old lease no longer cancels the new attempt.
- **A question to a person no longer gets the answer to another question.** `ctx.wait_for_user`, `AskUserTool`, `RequestApprovalTool` and tools with `confirmation=True` numbered their questions across the whole run. When a run went on after a pause, a finished step or tool didn't run again and its questions weren't counted, so the next question got an earlier one's answer without an error. So an approval asked with `ctx.wait_for_user` or `RequestApprovalTool` could count as given though nobody gave it, and a tool with `confirmation=True` didn't run even when a person approved it. A question is now known by the step or tool it is asked in and its number there, and the pause saves which answer belongs to which question. A step with `retries` that asks the same question when it is tried again gets the answer it has; if it asks something else, the person is asked. In a serverless workflow, the next question was asked again or the run never finished, and questions asked side by side could swap answers; both are fixed too. Questions asked at the same moment outside any step are still numbered in the order they are reached, and after a pause that order can change, so ask each one inside a step of its own. **Runs in progress when you upgrade:** an answer that an earlier version saved is used only when it is certain which question it was for. Otherwise the run stops with `ActivationError` (`NON_DETERMINISTIC_REPLAY`), which says that it holds such an answer. Start such a run again, or let paused runs finish on the earlier version, where a question can get another one's answer. A run stops when it reaches a question and one of these holds:
  - A question was answered inside a step or tool that has finished, or failed for good, since.
  - It holds two or more answers, a step finished before this question, and the runtime keeps the finished steps instead of the pause, so their order isn't known.
  - It holds an answer it hasn't used yet, and a tool or a delegated agent that finished before took more than one attempt, or its result was kept without durable steps.
  - A worker was lost during the run, and it isn't certain that a finished step came before the answer.
  - The question is asked in a parallel branch, and either there is more than one answer or its text or input type has changed.
  - It asked more than once in a step with `retries`: see the next entry.

  Other runs go on, also with steps, tools and approvals between their questions, and serverless runs never stop: they ask again when they aren't certain. In three cases a run from an earlier version can still get a wrong answer, and this version can't notice it:
  - Parallel branches ask questions with the same text and the same input type, and reach them in another order after the upgrade.
  - A background task that the workflow started asks a question at the same time as the workflow does.
  - The earlier version had already given a question the wrong answer before the upgrade. Such a run usually stops, but not always.

  **If you roll back:** runs paused on this version go on with 0.20.1, with the problem described here.
- **A step with `retries` no longer acts on an old answer.** A step asked "Charge?", got a yes, and the charge failed. The next try asked again and the person said no, but the resumed run starts the step from the top, where it read the yes and charged. Inside a step with `retries`, a question with the same text, type and options now has the answer it got before, and anything else is a new question with its own answer. In the first try after a pause, a question whose text isn't known gets the answer to the latest question asked in that place, unless a try of the step failed since that answer, whether or not it got as far as reading it. So a step whose text holds a time asks again after a try that failed. If such a question is in an inner step that failed, every try asks again, until the tries run out, as before: give that inner step `retries` of its own, or leave the time out. The same goes for a step that asks such a question itself and then fails in an inner step without `retries`. Outside such steps a question is still known by its place, so its text can hold a time.
  - **On a runtime that offers no durable steps,** a later try runs the steps inside again, but a resumed run uses what they returned first. So when a later try would ask a new question in an inner step without a `key`, and an earlier try finished that step or got an answer in such a step, the run now stops with `ActivationError` (`NON_DETERMINISTIC_REPLAY`) before anyone is asked. Give the inner step a `key` that names what it asks about, such as the amount. A finished step with a `key` returns its result on every try. An inner step that only works out what the step then asks itself, such as the amount, needs a `key` too: the run doesn't stop there, and could use the first amount. The same goes for a tool or model call that asks or works that out: make it in an inner step with such a `key`.
  - **On other runtimes** inner steps with one name are matched by their order on each try. If the order can change, or a later try can need another approval, give each a `key` too. An agent, model or tool call that the step makes with the workflow's context instead of its own is numbered on from one try to the next, and a resumed run counts from the start, so it can get another result. A no to the second question was lost that way, and after a model call that failed, a yes to "Charge 2?" could charge 3. So when a later try makes such a call again and would then ask a new question, the run stops with the same error before anyone is asked. An agent whose tool asks stops with it too, instead of giving it to its model. **This also stops an ordinary run that finished before:** a step with `retries` that runs an agent or calls a tool or model with the workflow's context, fails once, makes that call again and then asks for the first time. Make the call with the step's own context, or in a step inside with a `key`. Several such calls at once don't stop a run in which no try failed, and a failed try stops no other step. Such a call keeps its first result on every try, so pass it what it asks about, such as the amount: when that changes, the run stops.
  - Three cases are left. When the worker is lost after the try failed and before the run pauses, nothing says that the try failed, and the next question in the same place can still get the old answer. And two questions that one try asks side by side can swap answers when the resumed run reaches them in the other order, so ask one after the other in such a step. And without durable steps, when two steps with `retries` run side by side and one fails while the other's question is already pausing the run, that failure isn't saved, and the failed step's next question can get its old answer.
  - A workflow that catches the failure of a `ctx.step("name", ...)` and calls it again could go wrong the same way, in a serverless workflow and without durable steps. The resumed run now goes on with the call that asked. An `@function` step without durable steps that the workflow calls again by itself can still repeat its first call; give it `retries` instead.
  - **Runs in progress when you upgrade:** a run that an earlier version paused now stops with the same error when it holds two or more answers, a step with `retries` in it may not be on its first try, and an answer or an inner step's result from before the latest answer would be used in that step. A step that asked two different questions and never failed can stop too. A run with one answer goes on until a later try would ask where it now stops, as described above. A run that an earlier version paused after a failed try can still use the old answer once, because earlier versions don't save which answers came before a failed try: when a step got a yes, failed, and the run paused before the step asked something else, that question can get the old yes, as it did before. The same goes for a run with one answer that waits for a question asked after a model call that ran again in a later try. Finish such runs, or start them again after the upgrade. **If you roll back:** 0.20.1 can read these pauses, with the problem described here.
- **What a run saves between a question and a later `ctx.sleep` is no longer lost.** After the sleep, the run went on with what it had saved when it asked the question. Changes to `ctx.state` made in between, in a step, were undone. The answer to the question was missing from what the next question saved, so on a runtime that doesn't also send the sleep's own copy with the next answer, the first question was asked again. The run now goes on with what the sleep saved, and after the next answer with what that question saved. This applies to runs that already sleep when you upgrade too.
- **State that a run emptied stays empty after a pause.** When a step emptied `ctx.state`, with `clear()` or by deleting the last value, the next `ctx.wait_for_user` didn't save that, and the old values could come back after the answer. Read and empty state inside a step: code outside a step runs again after an answer, and now finds the state empty. A run that asked its question on an earlier version, with its state empty, can still get the old values back.
- **A tool that is run directly keeps its state after a pause.** A tool with `confirmation=True` that set `ctx.state` in a step and then asked a question itself found the state empty after the answer. This helps on a runtime that offers no durable steps. On a runtime with durable steps, such a run still fails after the answer, as before, whatever the tool's `recovery_policy` is. Ask the question in a workflow, outside its steps, and call the tool after the answer.
- Two steps, or two pauses, with the same name both run. In a serverless workflow, and on a runtime that offers no durable steps, a second `ctx.step` with the same name got the first one's result, and a second `ctx.sleep` with the same name was skipped. On other workers only the named pause was skipped. Each call is now its own. A step called inside another step is counted apart from the workflow's own, so a resumed run can't mix up their results. That holds on a runtime with durable steps, and for steps inside a `ctx.step("name", fn)`. On a runtime that offers no durable steps, a step inside an `@function` that the workflow runs for several items needs a `key` that names the item, as before: without one, the second item gets the first one's result, so a yes for the first counts for all. A run that began on an earlier version keeps the old answers for the names it had already saved, and logs a warning when a later call gets one. A step with an explicit `key` that is tried again after it failed is the same step, so the finished steps inside it don't run again. When a serverless workflow goes on from a failed step to another call of that name, a resumed run gets the failure again, with the same message and as the same class, so `except` clauses catch it as before. Of its fields, only its own public ones that hold text, a number or a boolean come back, such as a status code. Text is cut at 1 KB. A field that holds anything else, such as headers or a response, is missing, and so is one whose name starts with `_` or suggests a secret, such as `api_key` or `access_token`, so credentials in an error don't get into the run's record. The one nested error that comes back is the `reason` of a `urllib.error.URLError`, when it is a standard library `OSError` such as `socket.gaierror` or `ConnectionRefusedError`, with its class, `errno` and text. A `URLError` that wraps anything else, or a file name, or extra details as an `ssl.SSLError` has, can't be made again. In the message, which is cut at 4 KB, and in text fields, the user info in a URL, the value of a query parameter or an HTTP header whose name suggests a secret, and the token after `Bearer` or `Basic` are replaced with `REDACTED`. That catches common forms, not every secret, so keep credentials out of error texts. An error whose class isn't loaded, or can't be made again, is a `RuntimeError`, and a warning names the step. A workflow that checks such an error can then take another branch than it did before the resume, and run a step that didn't run before.
- A step that follows a step with other steps inside it no longer runs again after a pause. The steps inside were numbered together with the workflow's own, so when a run went on from `ctx.sleep` or `ctx.wait_for_user`, the later steps got other numbers: a finished one ran a second time, a step could get the result of a same-named step inside another, and a pause without a name started over. Steps inside a step are now numbered within it. A function step with `retries` keeps the finished steps inside it when it is tried again, and runs the one that failed again. This affected workers on a runtime with durable steps, and steps given as a function or an `@function`; `@step` functions were numbered this way already. **Runs in progress when you upgrade:** one that would repeat a finished step now stops with `ActivationError` (`NON_DETERMINISTIC_REPLAY`), which names the step. Start such a run again, or let paused runs finish on the earlier version, which runs that step a second time. Other runs go on, and a finished step inside an interrupted one isn't repeated. An old run that crashed before its first pause, is paused for a tool approval or a signal, or has more than 32 inner steps in between, isn't caught and repeats the step as before. In an old run whose later step has the same name as a step inside an earlier one, that later step can still get the inner result without running. **If you roll back:** runs paused on this version finish on 0.20.1. In a run that was inside such a step, paused or interrupted, the finished steps inside it run again and an unnamed pause there starts over. From then on the earlier version's numbering applies, with the problem described here.
- `ctx.step(..., key=...)` is honored on a runtime that offers no durable steps. The key was ignored there.
- **Agent and tool spans no longer carry payloads unless you opt in.** An agent's message and answer, and a tool's arguments and result, went to your trace backend as `input.data` and `output.data` whatever you set, credentials included. They now follow the same settings as the other spans: off by default, on with `AGNT5_CAPTURE_CONTENT_MODE=redacted` or `full`, or with `AGNT5_LLM_CAPTURE_CONTENT=true`. When on, credential fields are redacted and `Worker(span_payload_redactor=...)` runs on them. A value the SDK can't turn into JSON is left out instead of recorded as its `repr`. Run events are unchanged, so Studio shows the same inputs and outputs. If your traces already hold credentials from tool arguments, rotate them.
- The warning for `workflow(webhook_secret=...)` no longer says the argument goes away in 0.18.0. It is still accepted and still ignored; a future release removes it.
- The warning for `workflow(webhook_secret=...)` no longer puts the secret in your worker's logs. Python prints the source line a warning points at, so a secret written in a one-line `@workflow(...)` was printed with it. The warning now names your file and line instead. If you passed a literal secret, treat it as exposed to anyone who can read those logs, and rotate it.
- `wait_for_result` and `wait_for_output`, sync and async, keep waiting when the server answers 503, as it does while it restarts, until their own timeout. One 503 used to end the wait. If the server still answers 503 at the timeout, the timeout's message says so.
- `get_result`, sync and async, returns the status `RunStatus.UNKNOWN` for every 503. A 503 that isn't JSON, as a proxy can send, raised `httpx.HTTPStatusError`, and now returns "unknown" too. A 503 whose JSON had a `status` or an `output` of its own was read as the run's, so it could look like a completed or a failed run. `is_error` is true for "unknown", but it doesn't mean the run failed: call again, or use `wait_for_result`. Other errors are returned and raised as before.
- `client.batch`, sync and async, names the run it is called from, as `run`, `submit` and the streaming calls already did. The Runs page shows the runs it starts under that run, and a runtime that keeps a dev session's saved data apart gives them the same data. A `parent_run_id` you set in a batch's or an item's `metadata` still wins.
- A worker no longer answers a run from state it cached for another environment. After a dev session was reset, the same worker could return the old session's memory for up to five minutes, and its next save failed.
- Conversation and session calls name the run that makes them, as state calls did.
- `ctx.now()` in a workflow called directly from inside a run, without a context, returns that run's time and is recorded there. It read the machine's clock, and read it again when the run was retried or resumed.
- Printing or logging a chat message whose text is long and has accents, emoji or non-Latin characters no longer raises `PanicException`, which `except Exception` doesn't catch.
- Changes made at the same time to `ctx.state`, `ctx.session.state`, `ctx.user.state`, `ctx.memory` or `ctx.conversation`, with `asyncio.gather` or by an agent's tools and child agents, are all kept. One was saved and the others raised `StateConflictError`. This holds for changes made through one context and the agents run with it; a change that another worker made in between is still refused.
- Calls made at the same time to a `Sandbox` that hasn't started yet create one provider sandbox. Each created its own, and only the last was destroyed.
- From SDK Core 0.8.0:
  - A model keeps its reasoning between the steps of an agent's tool loop. Claude's thinking and OpenAI's reasoning now go back to the model with the result of the call they led to. Before, they were dropped, so the model started each step without the reasoning behind its last call. The earlier reasoning counts as input tokens. A run started on an older version resumes as it would have there.
  - A streamed Claude tool call has its arguments. They were always `{}`.
  - `reasoning_effort` reaches the Claude models that take it. It was dropped before. `none` and `minimal` are sent as `low`, Claude's lowest level.
  - A model call no longer fails when a long message, system prompt or tool definition with accents, emoji or non-Latin text is cut to fit its trace span.
  - A pull worker replaces a connection whose polls get no answer or keep failing, so it picks up work again after an outage without a restart.
  - State saved while the worker's hourly session is being replaced is saved again on the new session, instead of failing the run.
  - A step no longer fails because the runtime was unreachable for a moment while its logs or streamed output were being sent. Sending is retried for up to 10 seconds, so someone watching the run live can see a line twice.

## [0.20.1] - 2026-12-28

### Added

- `ConnectedAccountNotOwnedError` (preview), a `CredentialBrokerError` raised when a request names, by its id, another connected account than the run's own. `connected_account_id` is the id it named.
- `BrokerUnavailableError` and `BrokerTimeoutError` have a `provider` (preview), as the other connected account errors do.

### Changed

- A connected account's `label` (preview) can't contain `/`, `\`, `?`, `#`, `%` or control characters. The agent that declares one is refused with a message that says so. Before, it registered and then every request was refused.

### Fixed

- A plain `def` tool, function or scorer that starts a run with `Client` names its own run as the parent and acts for the same user. Before, only an `async def` one did, so the new run couldn't use the user's connected accounts. `ctx.http` still needs an async tool.
- An error your code catches from a tool it calls directly is caught again when the run is replayed. The replay raised `ActivationError` (`UNKNOWN_OUTCOME`) instead. Connected account errors come back with their `reason`, `provider`, `missing_scopes` and `retryable`, except that `owner` is empty for a user's account, which isn't recorded. Any other error comes back as its own class with its message; a field its constructor would have set is missing. Runs recorded by 0.20.0 are read too, where a class of your own comes back as an `AGNT5Error` with the same message.
- An error your workflow catches from `ctx.step` is caught again when the run is replayed, for example after a wait. The replay raised `ActivationError` (`UNKNOWN_OUTCOME`) instead, so the `except` missed it and the run failed. This covers a step whose tries are used up; it still isn't run again.
- A request through `ctx.http` (preview) that can't be sent, such as one with a line break in a header, raises `CredentialBrokerError` with `code="invalid_request"` and says that nothing was sent. It raised `BrokerTimeoutError`, which says the service may have received it.
- `params` of a `ctx.http` request (preview) are added to a query already in the path instead of replacing it.
- Semantic memory works in a project whose model keys AGNT5 holds, from sdk-core 0.7.5: its embeddings go through AGNT5's credential broker, as model calls do. Before, it needed `OPENAI_API_KEY` in the worker and was off without it. A key in the environment is still used first.
- Semantic memory that is turned on but can't be used, such as without an embedding key, logs one warning that says why. It was silent.

## [0.20.0] - 2026-12-25

### Added

- `client.principal(user_id)` (preview), on `Client` and `AsyncClient`, names one of your own users. `connect_link("github", return_to=...)` makes a one-time link where that person connects their account at a provider, and `accounts.list()` lists the accounts they connected, with each one's state and scopes and never a token. Both need an API key with the new `accounts` scope. The link's `url` is a secret for that person, so its `repr` leaves it out.
- `client.principal(user_id).accounts.revoke(connected_account_id)` (preview) disconnects one of a person's accounts. AGNT5 stops using it within 30 seconds, deletes its copy of the token and asks the provider to revoke it. A key the person pasted keeps working at its provider until they delete it there. Revoking twice changes nothing, and an id the person has no account with raises `ConnectedAccountNotFoundError`.
- `accounts.list()` (preview) says why an account can't be used: `reason`, such as `"access_removed"` or `"permission_missing"`, `reason_since` and `missing_scopes`. An account that lacks a scope one agent needs stays `"active"`, because it still works for the others.
- `ConnectLinkError`, a `CredentialBrokerError` whose `reason` says why a link can't be made: `"provider_not_supported"`, `"no_oauth_app"` or `"return_to_not_allowed"`. Any other refusal of these calls raises `CredentialBrokerError`, with `code="scope_required"` for a key without the `accounts` scope.
- `await ctx.now()` returns the run's current time in UTC and records it, so a replay reads the same time.
- `ConnectedAccount(owner="principal")` (preview): the tools of an agent declared `per="user"` call GitHub, Linear, Resend or Slack through `ctx.http` as the user the run acts for, with the account that user connected. Your code never holds their token. A user who hasn't connected one raises `ConnectedAccountRequiredError` with `reason="not_connected"`. GitHub's `/user` can be called too.
- `ConnectedAccount(scopes=[...])` (preview) names the access an agent needs at a user's own GitHub, Linear or Slack account. A request with an account that lacks one is refused before it is sent. Two agents that share a label must list the same scopes.
- When a user's account can't be used, the error says why (preview). `ConnectedAccountRequiredError.reason` can also be `"access_removed"`, `"access_lost"`, `"permission_missing"` or `"setup_broken"`, and `missing_scopes` lists the missing access. `ConnectedAccountRevokedError` is raised for an account you disconnected. `BrokerUnavailableError` and `BrokerTimeoutError` have a `reason` that says whether the service or AGNT5 didn't answer. If a tool doesn't handle the error, the model reads the reason and one sentence about what would help.
- A tool call that failed because a user's account can't be used has `reason`, `provider` and `missing_scopes` on its `ToolCallFailed` event, and Studio shows them on the call (preview).
- A run that a user's agent starts with `Client` acts for the same user, so its tools can use that user's connected accounts too (preview).

### Changed

- Update the native worker to SDK Core 0.7.4. A run is named when it reads saved state, as it already was when writing it. A finished run's result is kept and sent again while the runtime can't take it, instead of being dropped after about 9 seconds and the run executed again. A run carries on when the worker's session expires, which happens once an hour.

## [0.19.2] - 2026-12-23

### Added

- `ConnectedAccount` (preview) takes `provider="linear"`, `"notion"`, `"resend"` and `"slack"`: an agent's tools can call these services through `ctx.http` with a key the project added to AGNT5. Notion's version is sent as `2026-12-01` unless the request sets `Notion-Version` itself. Paths whose answers can hold a token, a secret or a link that works without a key can't be called, such as Resend's API keys and webhooks, Notion's file uploads and Slack's OAuth methods. A file on a Notion page comes back as Notion's own link, which expires after an hour.
- A request through `ctx.http` (preview) names its run to AGNT5, so the project's audit entry for the request does too. The service isn't sent it.

### Changed

- A step that runs longer than 1 s under a step write still writes its outcome when recording its start failed, as the Go and TypeScript SDKs do. It used to begin the step again with `BeginActivation` and then settle it, which took two more calls to a runtime that had just failed to answer one. If the runtime refuses the outcome too, the step raises that error.

## [0.19.1] - 2026-12-23

### Added

- `ConnectedAccount(provider="github")` (preview): an agent's tools can call GitHub through `ctx.http` with a token the project added to AGNT5. Comments on issues and pull requests, and a pull request's files, commits, comments and reviews, can be called. An issue, a pull request or a repository itself can't: GitHub's answer for those can hold a token that clones the repository.

- A model call records how many web searches the provider ran and bills for, in streamed and complete responses, so a run's cost can include them. OpenAI, Anthropic and Google are counted. Google's count can be low, because it may leave out queries it didn't cite. The native worker builds on sdk-core 0.7.3.

### Fixed

- A workflow resumed by a fired durable timer records `workflow.started` again, under its original correlation ID, before its next step, as the Go and TypeScript SDKs do. It recorded nothing, so after `ctx.sleep` the run's history showed the next step starting under a workflow it last recorded as paused. The run isn't announced again, and a resume from an answer is unchanged: `wait_for_user` still records `workflow.resumed`.

## [0.19.0] - 2026-12-23

### Added

- `ctx.http(label)` (preview) calls a service such as WhatsApp with a key the project added to AGNT5, which the worker never holds. Declare the service once with `Agent(accounts=[ConnectedAccount("whatsapp", provider="whatsapp", paths=["/v21.0/1055/messages"], owner="project")])`, name it on each tool that uses it with `@tool(accounts=["whatsapp"])`, and call it from an async tool. List the agent on the worker, or reach it from a listed agent: an agent that only a workflow or function calls raises `ConfigurationError` from `ctx.http` until it is in `Worker(agents=[...])`. `get`, `post`, `put`, `patch`, `delete` and `request` return a `BrokerResponse`, whatever the service's status. `base_url` and `transport()` serve a provider library built on `httpx`. It works in a deployed worker that AGNT5 runs; in development it raises `BrokerRefusedError` with reason `worker`. WhatsApp is the only provider so far.

- `CredentialBrokerError` and its subclasses `ConnectedAccountRequiredError`, `ConnectedAccountNotFoundError`, `BrokerRefusedError`, `BrokerUnavailableError` and `BrokerTimeoutError`, each with a `code`, `retryable` and the account's `label`.

### Changed

- A workflow step is recorded with one write after it runs, instead of a `BeginActivation` call before it and a `CompleteActivation` or `FailActivation` call after, when the runtime offers `activation_writes_v1` and assigns the run with nothing recorded. Writes from all of a worker's runs share calls through sdk-core's write queue. A step still running after a second has its start recorded on its own, so it shows as running, and a step that starts a child agent records its start before the child begins. Model calls, tools, child agents, approvals and timers, and the steps of a retried or resumed run, keep the classic calls, and so does every step on a runtime without step writes. `AGNT5_ACTIVATION_WRITES=classic` turns step writes off for a worker. If the runtime turns out not to take step writes, the step is recorded with the classic calls, and the body's outcome is reused only when the classic begin admits the attempt that ran or replays a recorded result; otherwise the step runs again as the attempt the runtime admits. The native worker builds on sdk-core 0.7.2, which has the write queue.

### Fixed

- An `llm_judge` whose prompt template uses `{{context}}` gets the run's trace: which steps ran, in what order, and their errors. It got `null` unless the judge was configured with a context, so a judge made in Studio couldn't see what the agent did. A configured context is still used first. The trace has no tool arguments or results, and is cut at `max_evidence_chars` (20,000 characters by default). `{{context.field}}` picks one value from the full trace, with the same limit.

## [0.18.6] - 2026-12-18

### Changed

- Update the native worker to SDK Core 0.7.1. Empty traces fail glassbox scoring, and Google models also accept the `gemini/` prefix.

### Fixed

- `ScorerInput(trace=...)` reads `TraceEvent` objects, such as those in `ScorerRequest.trace`. It read only dicts and left out everything else without an error, so `trace_scorer` checked an empty trace and passed limits the run had broken. A trace event that is neither a `TraceEvent` nor a dict now raises `TypeError`. A check that passed only because its events were left out can now fail.

- A built-in LLM judge (`llm_judge`, `agent_judge`, `correctness`, `faithfulness`, `goal_success`) no longer names the provider twice when its `model` already starts with it. `{"model": "openai/gpt-5-mini"}`, with or without `"provider": "openai"`, was requested as `openai/openai/gpt-5-mini`, which the provider refuses. An empty `provider` now counts as not set for `llm_judge` too, instead of giving `None/…`. With no provider, a `claude-` model is now requested from Anthropic instead of OpenAI.

## [0.18.5] - 2026-12-17

### Added

- A worker in a project whose model keys AGNT5 holds calls its model through AGNT5's credential broker, from sdk-core 0.7.0. When `AGNT5_MODEL_KEYS=broker` and `AGNT5_CREDENTIAL_BROKER_URL` are set and the provider's key variable is not, the provider sends the worker's credentials token to the broker in place of a key. Agent code doesn't change, and a key in the environment still wins.

- A pull worker can take more runs at once than `AGNT5_MAX_CONCURRENCY` while it keeps up, which suits agent runs that mostly wait on model and tool calls. The worker measures, four times a second, how late its event loop wakes and how long a task waits for a thread in the default executor, where sync handlers run, and reports the larger delay to sdk-core. sdk-core then raises the limit a few slots at a time, and only while the worker is using the slots it has, up to `AGNT5_CONCURRENCY_CEILING` (at most 100, and never past `AGNT5_MAX_SLOTS`). When the delay reaches `AGNT5_RUNTIME_LAG_LIMIT_MS` (default 50), or reports stop, the limit falls back to `AGNT5_MAX_CONCURRENCY`. Growth is off unless `AGNT5_CONCURRENCY_CEILING` is set, and a `max_concurrency` passed to `Worker` stays a hard limit.

### Fixed

- `ScorerRequest.get_tool_calls()`, `get_tool_call_names()`, `tool_trajectory_matches()` and `get_total_tokens()` now work in a deployed scorer. They read only `request.trace`, which the platform doesn't send, so a scorer saw no tool calls and zero tokens. They now fall back to `request.trace_eval_context`, which it does send. Calls read from there have a name, status and timing, but no arguments, which the platform leaves out.

## [0.18.4] - 2026-12-12

### Changed

- The worker's journal flusher, from sdk-core 0.6.2, sleeps until an event is queued instead of waking every 50 ms, so an idle worker no longer drains an empty queue twenty times a second. The first event after a quiet spell goes out at once, and a finished run's completion no longer waits for the next tick.
- A worker decides whether its run spans record payloads once, when `Worker.run()` starts, from `AGNT5_CAPTURE`, `AGNT5_CAPTURE_CONTENT_MODE`, `AGNT5_LLM_CAPTURE_CONTENT` and `AGNT5_SPAN_ATTRIBUTE_VALUE_MAX_BYTES`. Turning capture on in a running worker's environment no longer reaches its run spans; workflow and step spans still read the settings each time. Turning capture off still takes effect everywhere at once.

### Fixed

- A run whose attempt no longer owns it is no longer logged as `run.failed`. When a run is cancelled, or another attempt takes over its lease, the runtime refuses the attempt's next durable call with `STALE_AUTHORITY`. The worker now logs that attempt as `run.superseded`, a warning, since the refusal doesn't say whether the run was cancelled or its lease moved, and logs `run.cancelled` when the runtime says the activation was cancelled or the run's task is cancelled. Each line carries a `reason`: `stale_authority`, `activation_cancelled` or `cancel_signal`. The attempt then stops. A pull attempt, the default, sends no completion for the run, so the worker no longer sends, and retries, a `CompleteJob` that the lease fence refuses. A workflow whose task is cancelled now logs `run.cancelled` instead of ending with an unhandled `CancelledError`, as functions already did, and a cancel repeated for the same run no longer cancels its task again while its cleanup runs. A push attempt still reports its failure to the runtime as before; only its log line changes. Any other error fails the run as before.
- A busy Python worker spends less CPU on each run:
  - The worker no longer resets its execution logger's levels on every run. Each reset cleared the level cache of every logger in the process, about 8% of a busy worker's CPU.
  - A worker in the default metadata-only mode no longer calls into Python twice per run, copying the run's input and output, only for its capture policy to return nothing. That was about 7%.
  - A run no longer logs and exports a leftover info line, "Created execution span with OTel trace_id".
  - A run takes the GIL from the worker's Rust threads twice fewer times, and a run's result is read without first failing a conversion.

## [0.18.3] - 2026-12-12

### Upgrade

- An agent's `before_tool` runs before the tool call begins, on every attempt of the run and every replay, not once per recorded call as in 0.18.2. Make anything it does besides changing the arguments or answering, such as writing an audit entry or sending a notification, safe to repeat. It must change the arguments, and decide whether to answer, the same way each time: a durable run whose `before_tool` answers or raises for a call on one attempt and not on a later one fails with `NON_DETERMINISTIC_REPLAY`.
- A durable agent run started on 0.18.2 may fail with `NON_DETERMINISTIC_REPLAY` or an activation conflict if a worker on this version picks it up and its `before_tool` changes a tool's arguments, makes durable calls, or answered or raised an error for a call. If its `before_tool` answered or raised an error for a `confirmation=True` call, the approval 0.18.2 recorded for that call is skipped, so a later question in the run can be given that answer. Deployments get a new definition, so this affects only runs that keep their definition across the upgrade, such as `agnt5 dev` or a self-hosted worker with a fixed `AGNT5_ACTIVATION_ARTIFACT_SHA256`. Let such runs finish, or start them again, before upgrading, and don't roll back to 0.18.2 with runs started on this version in flight.

### Fixed

- A tool that is safe to retry (`recovery_policy` `idempotent_retry` or `durable_steps`) recovers on the run's next attempt from an outage inside the call, such as while a call the tool makes begins. In 0.18.2 such an outage was recorded as final, so every later attempt of the run failed the same way. With `unknown_outcome` the run still fails again, since the tool may have done its work, and so does a retried tool whose own call with `unknown_outcome`, made directly or as the model's, recorded the outage. A run 0.18.2 already recorded this way still fails on this version, since the record doesn't say the error was an outage: start it again.
- A replay of a tool call whose error failed the run, such as a tool that couldn't pause for a person or an outage inside the call, still fails with an `ActivationError` (`UNKNOWN_OUTCOME`), but its message now names the tool, the error it first failed with, and the record that error was first recorded in, also given as the error's `activation_id` and `attempt`. Its message read `durable activation UNKNOWN_OUTCOME ... RUN_FATAL`, which named neither and looked like a lost worker. The run's failure reports the first error's type as its code on every attempt, so both attempts of one failure group together.
- In a durable run, a model call whose reply `after_model` replaced records the usage the provider billed, so the run's cost cap and spend count it. It recorded the replacement's usage, usually none. A replacement reply without usage now carries the provider's, and a reply `before_model` gave, which no provider billed, records none.
- An agent's `before_tool` runs before the tool call begins again, as it did before 0.18.2 and does in TypeScript, so the arguments it changes are the ones a person approves, the tool policy checks and the call's record keeps. In 0.18.2 it ran after the approval, so a person could approve one set of arguments and the tool run with another. A call `before_tool` answers, or raises an error for, is still recorded with that answer, so a replay keeps it, and a `confirmation=True` call it answers or raises for asks nobody, except on a run whose approvals the platform's tool policy decides: the platform still holds such a call for approval, by the tool's registered `confirmation`, though the tool won't run. An outage while recording `before_tool`'s own work, such as a durable call it makes, isn't kept as its answer: it fails that attempt before the tool's call begins, and the next attempt runs `before_tool` again. In an eval, a fault injected for a tool no longer replaces an answer `before_tool` gave, or is used up by that call. A call `before_tool` answers or raises for is recorded as safe to retry, whatever the tool's `recovery_policy`, since running it again only gives the same answer, so an outage while its record is written no longer fails the run for good. `before_tool` runs on every attempt, so keep what it changes, and whether it answers, the same each time. `after_tool` still runs inside the record.

## [0.18.2] - 2026-12-12

### Upgrade

- An agent that uses all its `max_iterations` while the model is still calling tools now fails with `MaxIterationsExceededError`, as it does in the TypeScript and Go SDKs. It used to return the last message as its output, usually a tool's raw result, as if it were the agent's answer. Catch `MaxIterationsExceededError` (an `ExecutionError`), or raise `max_iterations`, where a run needs more rounds of tool calls. An app that read `result.tool_calls` after such a run gets the error instead.
- A custom `LanguageModel`'s `stream()` must end with an `LMCompleted` event: an agent now fails the run when a stream ends without one, instead of answering with the deltas it got. The `stream()` docstring says what the event carries.
- An agent's `before_tool` and `after_tool` callbacks now run inside the tool call's durable record, after a tool policy check and, for a `confirmation=True` tool, after the person approves the call. A `before_tool` that answered such a call so nobody was asked now runs once the call is approved.
- A durable agent run started on an earlier SDK may fail with `NON_DETERMINISTIC_REPLAY` or an activation conflict if a worker on this version picks it up: its model calls default to a different recovery policy, and its callbacks' results are recorded differently. Deployments get a new definition, so this affects only runs that keep their definition across the upgrade, such as `agnt5 dev` or a self-hosted worker with a fixed `AGNT5_ACTIVATION_ARTIFACT_SHA256`. Let such runs finish, or start them again, before upgrading.

### Added

- `RunCostCapError`, exported from `agnt5`, is raised by a model call that a run's cost cap refused before the call was made. Its `cap_micros`, `spent_micros` and `reservation_micros` give the run's cap, what the run had spent and reserved, and what the call could have cost, in micro-dollars, and its message names them in dollars. `code` is `"run_cost_cap"` and it isn't retryable: a retry of the step gets the same refusal. Catch it to carry on, such as by asking for a shorter answer or ending the run.
- `TimerTooFarError`, `TimerLimitError` and `TimerTooLargeError` in `agnt5.exceptions`. `ctx.timers.set` raises them when the runtime refuses a timer under its limits: due more than 400 days ahead (`due_at`, `longest_delay`), an instance that already has 100 timers pending (`limit`), or content over 16 KiB (`size_bytes`, `limit_bytes`). Nothing is set. On a runtime that predates the limits, `set` behaves as before.
- `UnpricedModelError`, exported from `agnt5`, is raised by a model call on a run with a cost cap when the runtime has no price for the call's model, so it can't reserve what the call could cost. Its `provider` and `model` name the model, and its message says why the call was refused. `code` is `"unpriced_model"` and it isn't retryable: a retry of the step gets the same refusal. Use a model the runtime prices, or run without a cost cap.
- `dead_letters` on every agent instance handle (preview) lists the events an instance couldn't handle, and retries or discards one: `DeadLetterQueue` on `Client`'s handles and `AsyncDeadLetterQueue`, awaited, on `AsyncClient`'s. An event is dead-lettered when its run fails after its last attempt, or the run time limit or the run cost cap ends it, and is kept for 30 days. `list(limit=50, before=None)` returns `DeadLetter`s newest first, `limit` at most 200, each with its `event_id`, `thread_id`, `channel`, the `run_id` that failed, its `reason` (`run_failed`, `run_time_limit` or `run_cost_cap`) and `dead_lettered_at`. `retry(event_id)` puts the same event back to waiting, before the events of its thread accepted after it; `discard(event_id)` removes it. Both need an API key with the `instances` scope, and each call is sent with its own `Idempotency-Key`, so a call sent again takes effect once. Needs a runtime with dead letters on.
- `DeadLetterNotFoundError` (`DEAD_LETTER_NOT_FOUND`, with `event_id`), raised by `retry` and `discard` for an event the instance no longer keeps as a dead letter, and `InboxFullError` (`INBOX_FULL`, with `waiting_limit`, retryable), raised by `retry` when the instance's inbox holds its waiting limit. Both are `AgentInstanceError`s, exported from `agnt5`.

### Changed

- A durable model call now tells the runtime the most it can cost: its provider and model, the output-token limit it sends (your `max_tokens`, else the limit the SDK sends that model by default, else none), and the UTF-8 size of the messages, system prompt and tool schemas it sends. On a run with a cost cap, the runtime reserves that before the call runs, and the call then sends the provider the output limit the runtime reserved. A run without a cap, or a runtime without cost caps, runs the call as before.
- Requires `agnt5-sdk-core` 0.6.1, for model call bounds and spend receipts, the runtime's timer limits as typed errors, and the `resume_state_by_reference_v1` capability, which the worker now advertises.
- A durable model call that fails after its provider reported usage now sends that usage with the failure, so the run's spend counts what the provider billed. That covers a stream that breaks after its final usage arrived, and a provider error that carries usage. A failure with no reported usage sends none, as before.
- An agent's registration includes the largest output one of its calls can ask for, its `max_tokens` or else the SDK's default for its model, so the runtime can set the agent's default run cost cap. It isn't an argument, and nothing changes for an agent's code.
- A timer is due at least a minute after it is set: the runtime moves a shorter delay up to a minute, and the returned `Timer.due_at` shows the moved time. The built-in `schedule_followup` tool's `due_in_seconds` now reports when the timer is due, not the delay asked for.

### Deprecated

- `Agent.resume_from_hitl()`. A durable run resumes by replay, which the runtime does without it. It warns with a `DeprecationWarning` and will be removed in 0.20.0. Until then it continues the run in the same loop `run()` uses: the saved reply keeps its tool calls, and the user's answer goes back as the paused call's tool result. Calls the same reply made after the paused one, which never ran, get a result saying so. A run paused by an earlier SDK, whose snapshot has no call ids, still gets its results as one message.

### Fixed

- `agent.failed` from an agent run that failed after it started reports how many iterations it started, not 0.
- An agent run's explicit `history` given as dicts now keeps an assistant message's `tool_calls` and a tool result's `tool_call_id`, in the agent's own shape or the OpenAI one, so the model sees the calls it made and their results. They used to be dropped, and a `role: "tool"` result became a plain user message. A call whose result isn't in the history, as saved session history often has, is still dropped, since a provider refuses a call without its result.
- A log line written during a run without a worker no longer loops in the SDK's log handler. The handler sent the line as a run event, the event emitter logged that it had no worker to send it to, and that line went back to the handler, until Python's recursion limit stopped it. Each such line cost about a thousand stack frames, and an object finalized during the loop could fail with `RecursionError`. A line logged while the handler sends an event still goes to the runtime's logs, but is not sent as an event again.
- An agent's `before_model` and `after_model` callbacks no longer turn off streaming for the built-in model client (`model="provider/name"`): the reply streams as it arrives, and the agent goes on with the response `after_model` returns. A custom `LanguageModel` with model callbacks is still called through `generate()`, as before. In a durable run, the response a callback gave is now what the model call records, so a replay returns it without running `after_model` again. A replayed run used to run `after_model` again, and a response it changed could make the run fail with `NON_DETERMINISTIC_REPLAY`.
- An agent's `before_tool` and `after_tool` callbacks now run inside the tool call's durable record, so a replayed call returns what they produced without running them again. `after_tool` used to run again on replay, and a result it changed made the next model call fail with `NON_DETERMINISTIC_REPLAY`. A call `before_tool` answered is now recorded too, so a replay keeps that answer instead of running the tool. For a `confirmation=True` tool, the callbacks now run after the person approves the call.
- An agent whose model stream ends without a completion event now fails with `ExecutionError` instead of answering with the text streamed so far. A custom `LanguageModel`, or a run outside the runtime's durable model calls, could close its stream part-way and the agent returned the partial reply as a successful answer.
- An agent no longer runs the tool calls of a reply that reached its output token limit (`finish_reason` `length`, `max_tokens`, `MAX_TOKENS` or `max_output_tokens`). Such a call can end early and still parse, for example with a cut-short number, so the agent ran it with the wrong arguments. Each of its calls now gets an error result saying the reply was cut off, and the model can make the call again.
- A run resumed after a pause for user input behaves like any other run. It used a second copy of the agent loop that sent tool results as one user message, dropped the reply's tool calls, never streamed, and handled approvals and errors differently. The pause snapshot now keeps each message's tool calls and the paused call's id.
- An agent's run recovers when its worker is lost, or the provider fails, during one of the agent's model calls. The agent's model calls used the model default, `unknown_outcome`, which records an interrupted call as final, so every retry of the run failed at that call with `UNKNOWN_OUTCOME`. They now use `idempotent_retry`: the interrupted call runs again when the run is retried. A before-model callback that sets `request.config.recovery_policy` still decides, and `lm.generate` called outside an agent keeps the `unknown_outcome` default.
- A run in which a tool raised can be replayed. The agent gives a tool's error to the model and goes on, but a replay gave the model a different error for the same call (`durable activation UNKNOWN_OUTCOME ...`), so the next model call failed with `NON_DETERMINISTIC_REPLAY`. A replay now raises the error the tool raised the first time, with the same message, and does not run the tool again. That includes a tool with `recovery_policy="idempotent_retry"` or `"durable_steps"`: once the model has been told the call failed, the failure is final. A call whose worker was lost before it finished is unchanged: it is retried, or stays an unknown outcome, as its policy says. A tool error that fails the run rather than the call, such as `ToolCannotPauseError`, fails the run again on replay instead of reaching the model.
- The same holds for an agent used as a tool or a handoff target that fails. Its failure was recorded as retryable, so a replay ran it again, and a required child left that way kept the run from completing with `REQUIRED_CHILD_UNRESOLVED`.
- An error from recording a tool call (`ActivationError`: the write's outcome is unknown, the worker no longer owns the run, the call was cancelled) now fails the run. The agent used to give it to the model as a tool error, so the model was told a tool that had run had failed, and could call it a second time.
- In an agent instance's run with durable state, an outage while a tool call begins (the run's reads of durable state could not be kept) fails the run with that error. The agent used to tell the model the tool had failed, though it never ran, and a later attempt ran it.
- A hosted agent run that handed off to another agent names that agent as `handoff_to` in its result. The key was always missing.
- A failed read of an agent's session history at the start of a run raises the read's own error and is retried on the next attempt. It raised `ActivationError` `INVALID_ARGUMENT` instead and left the read open.
- A workflow that asks with `wait_for_user`, sleeps with `ctx.sleep`, then asks again no longer asks the first question again once the second is answered. The run resumed from the sleep lost the first answer, so the next pause didn't save it.
- A workflow whose earlier steps returned more than about 175 KB in total no longer fails when it pauses at `wait_for_user` or sleeps, on a runtime that offers resume state by reference: the pause and the sleep leave out the step results the runtime already keeps, and the resumed run replays them from the runtime without running the steps again. On a runtime without the offer, a pause saves what it does today.

## [0.18.1] - 2026-12-11

### Added

- `Agent(memory=FileMemory())` (preview) gives a keyed agent's model memory it keeps as files: six file tools on the instance's durable state, a loaded block of core files within a token budget, a weekly consolidation run, and large tool results saved as files with a pointer. `FileMemory`, `Consolidation` and `Offload`, exported from `agnt5`, configure the layout, schedule and threshold; `DEFAULT_STARTER_FILES` lists the starter files. While offloading is on, `offload/` is readable alongside the roots you give. When one of memory's own writes is refused because the instance's state is full, the run still completes and its log says what memory couldn't save. Memory ignores trust labels for now, so use it with agents that don't read untrusted outside content. An agent without `memory=` is unchanged.

## [0.18.0] - 2026-12-11

### Upgrade

- In a keyed agent's instance run, on a runtime with durable state on, values set with `ctx.state` now outlive the run: the instance's next run reads them. Pass `ephemeral=True` to `set` for a value that should last only for the run. `ctx.state.clear()` still removes only the run's values.
- A keyed agent (`per=...`) used as a handoff or a tool outside its own instance run now raises `AgentInstanceError` with code `PER_USER_AGENT_CHILD_UNSUPPORTED` before it runs.
- `StateConflictError` is now also an `AgentStateError`, so `except AgentStateError` catches it. It is still a `StateError` and a `RuntimeError`, and keeps its fields.

### Added

- `ctx.state.edit()` and `append()` change a text value without a version; `expect_version=` on `set`, `delete` and `edit` compares and sets, raising `StateConflictError`; `get_entry`, `entries`, `history()` and `starting_version` show versions, labels and the change log.
- `AgentStateError`, `StateRefusedError`, `StateExpiredError` and `ChildAgentDepthError` in `agnt5`, each with a `reason`, a stable `code` and `retryable`, which is false: a refusal or a conflict fails the same way again. A runtime that can't answer a `ctx.state` call raises `AgentInstanceError` with its `code` and `retryable` instead. `Label`, the type of a value's taint label, is exported from `agnt5`.
- `client.agent(...).instance(...).state` and `.user(...).state` (preview) read, edit and compare an instance's state from your backend; every change names the version it read. `get_entry`, `get_all`, `entries` and `history` read durable values and the change log; `set` and `delete` take `expect_version` and `edit_id`, both required, and return a `StateChange`. A stale version raises `StateConflictError`, a rule or limit `StateRefusedError`. Reading at an earlier version, `diff`, `revert` and `confirm` come later.
- `ctx.crons` (preview) sets, cancels and lists recurring crons on the run's own agent instance. `await ctx.crons.set(key, *, cron, timezone, content, thread_id=None, missed="fire_once")` sets a five-field cron in an IANA time zone, or replaces the cron with that key from its next occurrence, and returns a `Cron` with its `next_occurrence_at` once it is committed. `content` as a string becomes `{"message": content}`; `thread_id` names one thread every occurrence joins, and `None` starts a new one each time; `missed`, a `MissedFire`, is `"fire_once"` or `"skip"`. `await ctx.crons.cancel(key)` returns the cron, cancelled, and `await ctx.crons.list()` returns the instance's crons by key. A set, a cancel and a list are recorded steps, so a replay returns the first answer, refusals included, and asks nothing. In a run that isn't an instance's run they raise `AgentInstancesUnavailableError` with `reason="not_an_instance"`, and on a runtime without crons, `reason="unsupported_runtime"`.
- `crons` on the instance handle (preview): `client.agent(name).instance(key).crons` and `.user(user_id).crons`, `Crons` on `Client` and `AsyncCrons` on `AsyncClient`, with `set(key, *, cron, timezone, content, thread_id=None, missed="fire_once", idempotency_key=None)`, `list()` and `cancel(key)`. `idempotency_key` makes a retried set take effect once; without one the SDK makes one for the call. The instance refusals map as `send`'s do.
- Errors under `AgentEventError`, in `agnt5.exceptions` and exported from `agnt5`: `InvalidCronError` (`INVALID_CRON`, with `reason`) for an expression, time zone or key the runtime refuses; `CronLimitError` (`CRON_LIMIT_REACHED`, with `limit`); `CronTooLargeError` (`CRON_TOO_LARGE`, with `size_bytes` and `limit_bytes`); and `CronNotFoundError` (`CRON_NOT_FOUND`, with `key`) from `cancel`. None is retryable.
- `Cron` and `MissedFire`, exported from `agnt5` and `agnt5.agent`. `Cron`'s times are in UTC.
- `ctx.send(text, to=, key=)` (preview) lets an agent instance's own code message one of its principals, or any other user id in the customer's identity space. It returns a `SentMessage` with the message's id and `status="queued"` as soon as the message is recorded, without waiting for a delivery; the project's webhook subscriptions that select `message` deliver it. Without `to`, a `user` instance's message goes to its user. Needs a runtime with instance sends on; on another, it raises `AgentInstancesUnavailableError` with `reason="unsupported_runtime"`, and outside an agent instance's run with `reason="not_an_instance"`.
- `AgentOutboxError` and its subclass `SendRefusedError` in `agnt5.exceptions`. `ctx.send` raises `SendRefusedError` when the runtime refuses a message, and nothing is recorded: its `reason` is the refusal's code (`empty_text`, `invalid_key`, `too_large`, `no_recipient`, `invalid_recipient`, `waiting_limit` or `instance_hourly_limit`) and its message one sentence saying what to do next. `retryable` for `waiting_limit` and `instance_hourly_limit`.
- `outbox` on every agent instance handle (preview) lists an instance's messages with their status and attempts, and retries a failed one: `Outbox` on `Client`'s handles and `AsyncOutbox`, awaited, on `AsyncClient`'s. `list(thread_id=, status=, recipient=, limit=50, before=)` returns `Message`s newest first, `limit` at most 200; `get(message_id)` returns one with each `MessageDelivery`'s last 10 `MessageAttempt`s; `retry(message_id)` makes a Failed, Partly failed, or no-destination Undeliverable message Queued again with the same id. They raise `MessageNotFoundError` for an id the instance doesn't have or no longer keeps, and `MessageNotRetryableError`, with the message's `status`, for one that can't be retried. Needs a runtime with the messages route.

### Changed

- In a keyed agent's instance run, `ctx.state` is now the instance's durable state: values kept across its runs, each change a new version. Pass `ephemeral=True` to `set` for a value that lasts only for the current run. `ctx.state` in workflows, functions and agents without a key is unchanged.
- A keyed agent (`per=...`) used as a handoff or a tool now runs only as a child of its own instance run; anywhere else it raises `AgentInstanceError` with code `PER_USER_AGENT_CHILD_UNSUPPORTED` before it runs. Child agents nest at most 8 deep in one run; the ninth raises `ChildAgentDepthError`, which also stops a handoff cycle.
- `ctx.timers.set` and `cancel` keep the run's earlier reads of `ctx.state` before they ask the runtime, so a later attempt reads what this one read; when the reads can't be kept, nothing is set or cancelled.
- Requires `agnt5-sdk-core` 0.6.0, for the Engine's cron and instance state RPCs.
- The preview `send` tool's `not_per_user` refusal is now `not_an_instance`.
- Each send is its own message: two sends with the same text send twice. A send interrupted by a worker crash is retried with the same message id, instead of reporting an unknown outcome. `ctx.send` runs as a recorded step that is safe to retry, and its message id comes from the step and a hash of its arguments, so a step retried or replayed in a later attempt returns the message it first recorded, and a replayed refusal raises again. The preview `send` tool is declared `idempotent_retry`.
- `ctx.send` refuses an empty `to` with `invalid_recipient` and an empty `key` with `invalid_key`, before asking the runtime.

### Deprecated

- The built-in `send` tool on `user` agents. It keeps working, built on `ctx.send`, and warns with a `DeprecationWarning`; it will be removed in 0.19.0. Call `ctx.send` from your own tool instead. A refusal now reaches the model as `{"error": <code>, "reason": <sentence>}`. On a runtime without instance sends it asks on the run's journal, as before.

## [0.17.2] - 2026-12-11

### Added

- `.approvals` on the instance handles (preview), `InstanceApprovals` on `Client`'s and `AsyncInstanceApprovals` on `AsyncClient`'s, lists and answers an instance's approval requests from your backend. `pending()` returns the waiting requests, oldest first, `get(approval_id)` one request and its state, and `answer(approval_id, *, approve, token, principal=None)` the outcome. Listing, reading and answering need an API key with the new `approvals` scope. `principal` is recorded, not checked; on a `user` instance it defaults to that user. Requests are `ApprovalRequest` and outcomes `ApprovalOutcome`, frozen dataclasses; they and both handle classes are exported from `agnt5`. Needs a runtime with the instance approvals routes turned on.
- `ApprovalNotFoundError`, `ApprovalConflictError` and `ApproverNotAllowedError` in `agnt5.exceptions`, each a `ToolPolicyError` with `code` and `retryable`. `ApprovalNotFoundError` carries the `approval_id` the instance has no request for, and `ApprovalConflictError` the `winner`, the `ApprovalOutcome` of the answer or expiry that decided the request first. `ApproverNotAllowedError` is raised for an API key without the `approvals` scope, and a `ToolPolicyError` with `code` `invalid_token` for a token that isn't the request's. Any other refusal of the approvals routes raises `httpx.HTTPStatusError`.
- `Agent(approval_expiry=)` (preview), a `timedelta`, says how long each of the agent's approval requests is good for: 72 hours by default. Under one minute raises `ConfigurationError`, and a value that isn't a `timedelta` raises `TypeError`. The worker registers it in the agent's config as `approval_expiry_s`, in whole seconds; a serverless agent's requests keep the default. A request nobody answers in time expires, and a call the model proposed gets `{"error": "expired"}` as its result; an approval that comes too late for its call to run gives `{"error": "expired", "reason": "approval_expired"}`. Needs a runtime that expires requests; an older one ignores the setting.
- `ApprovalExpiredError` in `agnt5.exceptions`, a `ToolPolicyError` with `code` `"expired"`, raised when a call your own code makes had its approval request, or its approval, expire. Its `result` is the platform's result, and making the call again asks again.

### Fixed

- A workflow that pauses more than once no longer fails at a later pause because of its earlier steps. A resumed run replays the steps its last pause saved, and each replay added another copy of the step to the next pause, so a run with two `wait_for_user` calls could pass the runtime's record size limit at the second pause even though the first one fit. A replayed step, or an answer delivered twice, now replaces its saved entry.

## [0.17.1] - 2026-12-10

### Added

- `Client.run`, `Client.submit`, `Client.stream` and `Client.stream_events`, sync and async, called from inside a run, send that run's id as `X-Parent-Run-ID` and its root's as `X-Root-Run-ID`, so the called run links to its caller. The gateway uses them to refuse at once, with 409 `SELF_CALL_WOULD_DEADLOCK`, a run that would wait on its own per-user agent instance, which runs one run at a time. Headers passed in `headers=` win.
- `RunResponse.item_id`: for a per-user agent, the id of the message the call added to the user's instance. When the call's wait ends before a run answers it, the response is in progress (`queued` or `pending`) with `item_id`, and `run_id` once a run has taken the message. A gateway that answers `accepted` for such a message gives `RunStatus.ACCEPTED`, in progress, where it used to give `UNKNOWN` with status code 500.
- Export `StateLoadError` and `StateConflictError` from `agnt5`. Both subclass `RuntimeError`, which earlier releases raised for the same failures.
- `Agent(per=...)` (preview) takes `"group"`, `"resource"` with `key_name`, `"agent"` and `"task"`, besides `"user"`. A `per="resource"` agent keeps one instance for each thing it works on, such as a repository, and `key_name` says what its key names, such as `"repo"`; the worker registers both. `per="resource"` without `key_name`, `key_name` with any other `per`, or an unknown `per` raises `ValueError`. Each trigger on a `resource` agent names its key with `key`, read from the payload as is, and a `mapping` on one raises `ValueError`. The platform says at deploy which key kinds it serves, so a kind it doesn't serve yet fails the deploy rather than the declaration.
- `client.agent(name).instance(key)` and `client.agent(name).user(user_id)` (preview), on `Client` and `AsyncClient`, name one instance of a keyed agent from your backend: `instance(key)` for a key such as a repository, `user(user_id)` for a `per="user"` agent. Getting a handle sends nothing; a key that is empty after trimming raises `ValueError`. `send(content, *, thread_id=None, idempotency_key=None)` adds an event to the instance, creating the instance on its first event, and returns an `AcceptedEvent` with the event's `event_id` once the gateway accepts it, without waiting for a run; on `AsyncClient` it is awaited. A string becomes the event's `{"message": ...}` and a mapping is its data. Without an `idempotency_key` the SDK makes one for the call. It raises `KeyKindMismatchError`, a new `AgentInstanceError` with `key_kind` whose message names the agent and key, when the key doesn't fit the agent's key kind, such as `.user(...)` on a `per="resource"` agent; `AgentInstancesUnavailableError` when the agent keeps no instances, the project doesn't have them, or the runtime doesn't serve the route; and `AgentInstanceError` with the gateway's `code` for any other refusal, such as `COMPONENT_NOT_FOUND` for an agent the gateway doesn't know, `retryable` for a 429 or a 5xx. Needs a runtime with the instance events route. See [docs/agent.md](docs/agent.md).
- `create(*, principals=())` and `set_principals(principals)` (preview) on the instance handles, sync and async. `create` creates the instance before any event, naming its principals, and returns an `Instance` with its `key`, `key_kind`, `generation` and `principals`; `set_principals` replaces the whole list and returns once it is committed, applying from the next run that starts. A principal is a `Principal(user_id, role)`: one of your user ids, by the same rules as a key, with a role of 1 to 64 bytes that the runtime only records. An instance has at most 1,000 principals. `Principal` and `Instance` are frozen dataclasses exported from `agnt5`. New `AgentInstanceError`s: `InstanceExistsError`, with `generation`, when `create` names a key that already has an instance; `InstanceNotFoundError` when `set_principals` names a key with none; and `InvalidInstanceRequestError`, with `reason`, for a principal, role or list the runtime refuses, or principals on a `user` instance, whose one principal is its user. An instance its first event creates starts with no principals. Needs a runtime with the instance create and principals routes; an older one raises `AgentInstancesUnavailableError` with `reason="unsupported_runtime"`. `send`, `create` and `set_principals` raise `InvalidInstanceRequestError` (`code="INVALID_INBOX_ITEM"`, `reason="invalid_inbox_item"`) for a key or event the runtime refuses; `send` raised a plain `AgentInstanceError` with that code before, which still catches it.

### Deprecated

- `workflow(webhook_secret=...)` is ignored and raises a `FutureWarning`, which Python shows by default; it will be removed in 0.18.0. To receive verified webhooks, store the signing secret on a webhook integration in AGNT5 and subscribe the workflow with `triggers=[webhook("<source>", event="<event>")]`. The gateway checks each delivery's signature against the integration's secret before it starts a run.

### Removed

- Agents no longer read session history from the gateway's `/v1/sessions/{id}/history`, which no AGNT5 service serves; any failure there was treated as no history. History comes from the AgentSession entity, or in a workflow from its state.
- **Breaking:** remove `WorkflowContext.batch()` and `WorkflowContext.map()`. Both always failed with `ImportError`, so no working code calls them. Calling either now raises an `AttributeError` that names the replacement: run each item as its own step with a stable key and await them together, `results = await asyncio.gather(*(ctx.step(fn, **item, key=f"item-{i}") for i, item in enumerate(items)))`, or pass the same steps to `ctx.parallel(...)`. `Client.batch()` and the `agnt5.batch` types are unchanged.

### Fixed

- A workflow that pauses (`wait_for_user`, or a tool waiting for approval) saves less: the pause no longer sends each earlier step's input, which resume never reads, or a second copy of the workflow state (`checkpoint_state`). A step's input often repeats earlier results, such as a report step given the research results, so a workflow like that fits much more work before the runtime refuses its pause record (`journal record exceeds the 1048576 byte beta limit`). The runtime limit itself is unchanged.
- A resumed workflow that pauses again without changing `ctx.state` keeps its state. The pause sent `workflow_state` only when the current attempt had changed it, so the run after the next answer started with empty state.
- A failed read of stored state now raises `StateLoadError` instead of returning an empty map, so nothing saves that empty map over the stored state and erases its other keys. This covers `ctx.state`, `ctx.session.state` and `ctx.user.state`, KV and working memory, conversation history and agent session history, and a resumed workflow whose dispatched `workflow_state` or durable-sleep continuation cannot be decoded. The stored state is unchanged and the read is safe to retry.
- After any failed save of `ctx.state`, session or user state, KV memory or working memory, the next access reloads the stored state, so a later write cannot save the change that failed.
- `ctx.state`, session and user state, KV memory and working memory save against the version they read, so a save made after another writer's raises `StateConflictError` instead of overwriting it; the next access reloads. Every other write, including workflow `ctx.state`, agent session history and `ctx.conversation`, is still last-writer-wins, as before; that is tracked separately.
- A `@function` written without a context parameter, such as `async def shout(data: str)`, now runs when a worker dispatches it and when a workflow calls it with `ctx.step(...)`. The worker passed the function context first to every handler, so these failed with `TypeError: got multiple values for argument`.
- One rule now decides whether a handler's first parameter is the context, for `@function`, `@step`, scorers, tool and function input schemas, and serverless invocations. It is the context when its annotation is a context type (`Context`, `FunctionContext`, `WorkflowContext`, `StepContext` and the like), including `Optional[...]` or a union holding one, or a string annotation whose last dotted part names one, such as a type imported only under `TYPE_CHECKING`. Without such an annotation it is the context when it is named `ctx`, `context` or `_ctx`; `context` or `_ctx` annotated with another type, such as `context: str`, is an input. Handlers that match the rule get the context on the worker as before.
- **Behavior change:** a `@function` whose first parameter matches none of these, such as an unannotated `c`, is now called without the context; give it a context annotation or one of the names. A renamed context parameter such as `_ctx: FunctionContext` or `context` no longer appears in the input schema as a required input, and `@step` and scorer handlers with a renamed context parameter now receive the context instead of failing.

### Security

- Stop publishing a workflow's webhook signing secret. `@workflow(webhook=True, webhook_secret="...")` put the secret in the workflow's component metadata, which the worker sent at registration and the serverless endpoint served to anyone from `GET /.well-known/agnt5`. Nothing in AGNT5 verified deliveries with it. The SDK now drops the value and never sends it. **Rotate any secret you passed as `webhook_secret`**: treat it as public, change it where the sender signs deliveries, then update the webhook integration in AGNT5.

## [0.17.0] - 2026-12-05

### Added

- `ctx.timers.set(delay, content, key=None)` (preview) sets a timer on the run's own agent instance, in the run's own thread, and returns it as a `Timer` once committed. The runtime fixes the due time from its own clock. A `key` names the timer within the instance; without one, the step that sets it names it, so every call sets its own timer. The call is a recorded step: a replay returns the same timer and sets nothing new. It needs a runtime with timers by key turned on; elsewhere it raises `AgentInstancesUnavailableError` with `reason="unsupported_runtime"`.
- `ctx.timers.cancel(key)` (preview) cancels a timer on the run's own instance by key, whichever run set it, and returns it, now cancelled. A timer that has fired but whose event no run has taken yet is cancelled too, and its event withdrawn. It raises `TimerNotFoundError` when no timer has had the key and `TimerAlreadyTakenError` when a run already took its event. A replay returns what the first cancel found.
- `AgentEventError`, the family of timer, cron and event errors, with `InvalidTimerError`, `TimerNotFoundError` and `TimerAlreadyTakenError`; and `AgentInstanceError` with `AgentInstancesUnavailableError`, raised with `reason="not_an_instance"` when `ctx.timers` is used in a run that isn't an agent instance's run. Each has a `code` and `retryable`. `AgentInstancesUnavailableError.code` is the API's code for its reason: `INSTANCES_NOT_ENABLED`, `NOT_A_PER_USER_AGENT`, `AGENT_INSTANCES_UNSUPPORTED` (`unsupported_runtime`) or `NOT_AN_INSTANCE`. A refusal the runtime may lift later raises `AgentEventError` with sdk-core's code (`SERVICE_UNAVAILABLE`) and `retryable=True`.
- `Agent(triggers=[...])` (preview): an agent instance takes webhooks and events through `webhook()` and `event()`, which gain `key`, `mapping` and `thread`. On an agent declared `per="user"`, `key` names the payload field that identifies the user, `mapping` the provider whose verified mappings resolve it (required on `webhook()`, since a third party's payload can't name your user), and `thread` the field grouping events into one thread. A trigger that can't reach an instance, or a `webhook()` whose `mapping` names a provider other than its own source, raises `ValueError` at declaration. The serverless manifest carries the new fields too. The worker registers an agent's triggers as it does a workflow's; workflows ignore the new arguments. Needs sdk-core with the trigger routing fields.
- `client.mappings` and `AsyncClient.mappings` (preview) set, remove and list verified mappings: one outside identity of a person, such as a GitHub login, mapped to one of your user ids in the client's environment. A webhook trigger on a `per="user"` agent resolves its user through them. Setting a mapping again replaces its user id for later events. They return `Mapping`, and raise `InvalidMappingError`, in the `AgentEventError` family, for an empty provider, outside id or user id. The gateway serves them only while agent ingress is on for the project; otherwise they raise `AgentInstancesUnavailableError` with `reason` `"instances_not_enabled"`.
- `ToolPolicyError` and `ApprovalRejectedError` in `agnt5.exceptions` (preview). The platform's tool policy decides a keyed agent's tool calls before they run. When it refuses a call your own code makes, the call raises a `ToolPolicyError` with `code`, `retryable`, `tool` and `step_id`; `ApprovalRejectedError` is the one for a call an approver rejected, and adds `decided_by`, which is `None` until the platform's receipt carries the approver. A call the model proposed doesn't raise: the model gets the platform's result, `{"error": "rejected"}` for a rejected call, and the run goes on. Needs a runtime with the tool policy.

- Images, PDFs and audio in model calls. `TextPart` and `FilePart`, in `agnt5` and `agnt5.lm`, follow the AI SDK: `lm.generate` and `lm.stream` take a list of them as `prompt`, and a `messages` dict takes one as its `"content"`, as do `Message.user` and `Message.assistant`. `agnt5.lm.Content` names the type. A `FilePart`'s `data` is bytes, a base64 string or a base64 `data:` URL, with a required `media_type` such as `image/png` and an optional `filename`; bytes go to sdk-core as they are, with no base64 round trip. Dicts in the AI SDK's serialized form (`{"type": "file", "data": ..., "mediaType": ...}`) work too, and a single part on its own is read as a list of one. OpenAI, Anthropic and Google take files, for the media types each model accepts. A message whose parts are all text is sent as the string they join to, in every role. Calls that pass a string send exactly the request they sent before, with the same memo key and durable digest. A call with files is keyed by each file's SHA-256 and size, never its bytes, so bytes, base64 and a data URL of the same file share a key.
- `InvalidDataContentError`, `UnsupportedFunctionalityError` and `FileTooLargeError` in `agnt5.exceptions`, raised before any provider call, so a file is never dropped silently. Each has a `code` and `retryable` (always `False`). `InvalidDataContentError` is for a missing or malformed media type, data that isn't base64, or a bare string in a content list. `UnsupportedFunctionalityError` is for a file the model, provider or message role can't take, with `functionality` (such as `"image/png input"`), `provider` (a short id such as `"anthropic"`), `model` and `tool_name`; it is also raised for a URL as `data`, which a later release downloads. `FileTooLargeError` is for a file over 20 MiB or a call's files over 50 MiB, with `limit` (`"per-file"` or `"per-call"`), `limit_bytes` and `size_bytes`. In a durable run, content that can't be read fails before the model call's activation begins, and a refusal is recorded as not retryable under every recovery policy, with the error's fields. Needs sdk-core 0.5.0.

### Changed

- `tool(confirmation=True)` on a keyed agent (preview): on a run the platform started with its tool policy on, the platform holds each call for a person's approval before the tool runs, instead of the call failing with `ToolCannotPauseError`. The worker commits the wait once the calls it let run have results, ends the attempt, and the run resumes when every request is answered: an approved call runs once, and a rejected one returns `{"error": "rejected"}` to the model. A run started with the policy keeps it after the policy is turned off. Other agents and workflows are unchanged, and so is a keyed agent on a runtime without the tool policy.

### Deprecated

- The built-in `schedule_followup` tool, removed in 0.18.0. Give the model your own tool that calls `ctx.timers.set`, or use a template that does. Until it is removed, the tool warns with a `DeprecationWarning` and sets its timer through `ctx.timers.set`, so a missing key comes from the call's step and a delay may be up to 400 days. On a runtime without timers by key it asks the way it always has, after one refused `ctx.timers.set` call; a durable run records that refusal as a step, so a replay takes the same path. If timers by key are turned off while a run is mid-step, a retried call can set a second, per-run follow-up beside the keyed timer its first attempt set.

## [0.16.4] - 2026-12-01

### Fixed

- Gemini answers no longer stop at 2,048 output tokens when `max_tokens` is unset, through sdk-core 0.3.17. Gemini 3.x counts its thinking tokens against the output limit, so in 0.16.3 ordinary answers on `lm.generate`, `lm.stream` and `Agent` often ended with `finishReason: MAX_TOKENS`. With no `max_tokens`, Gemini now applies the model's own output limit (65,536 tokens on current models). An explicit `max_tokens` is still sent.

## [0.16.3] - 2026-12-01

### Fixed

- Claude web search answers return their citations, through sdk-core 0.3.16. In 0.16.2, `BuiltInTool.WEB_SEARCH` on Claude used dynamic filtering, where Claude searches from inside code execution and answers without citations, so `citations` stayed empty for Claude through `lm.generate`, `lm.stream` and `Agent`. Web search is now called directly, so the answer cites the pages it used. Search-heavy Claude answers use more input tokens as a result.

## [0.16.2] - 2026-11-30

### Added

- `GenerateResponse.citations` and `AgentResult.citations` list the sources a model cited, as `agnt5.lm.Citation(url, title, cited_text)`, through sdk-core 0.3.15. With `BuiltInTool.WEB_SEARCH`, Claude's citations and Gemini's grounding sources now reach `lm.generate`, `lm.stream` and `Agent`. An agent collects them across every model turn of a run, in order and without repeats, adds the target agent's after a handoff, and keeps them across a pause. Hosted agents return them in their run result as `{url, title, cited_text}` entries. A cached or replayed call keeps its citations. Gemini's `url` is a `vertexaisearch.cloud.google.com` redirect, with the source's domain as `title`. Other providers return an empty list for now.

### Fixed

- `raw` on a native Anthropic or Gemini response is the provider's response body unchanged, through sdk-core 0.3.15, so it holds the web search results and Gemini's search queries.
- Report the worker's CPU and memory use to the runtime, through sdk-core 0.3.15, so the runtime stops adding runs to a worker close to its memory limit.

## [0.16.1] - 2026-11-21

### Security

- A `ChatBot` on a hosted worker fetches its integration's bot token with the worker's workload identity when it replies, and keeps it only in memory. Chat runs no longer carry the token in their input, which is stored with the run's history. Outside a hosted worker the token configured on the `ChatBot` is used, as before. Upgrade before the platform stops sending the token: an older SDK replies with the token from the run's input and has none once it is gone.

### Fixed

- Self-hosted workers accept their service key in `AGNT5_API_KEY`, through sdk-core 0.3.14, as Go workers already do. Hosts such as Railway and Render set variables from their dashboards but don't mount files, and a worker given only `AGNT5_API_KEY` used to skip discovery and connect without a token. The key turns on discovery only when `AGNT5_API_KEY_FILE` is unset, the worker has no AGNT5 workload identity, and none of `AGNT5_COORDINATOR_ENDPOINT`, `AGNT5_ENGINE_URL`, `AGNT5_PROJECT_ID` or `AGNT5_DEPLOYMENT_ID` is set, so `agnt5 dev` and workers that AGNT5 runs connect as before. `AGNT5_API_KEY_FILE` wins when both are set.
- Stop dropping run spans when trace export falls behind, through sdk-core 0.3.14. Spans from the worker's own gRPC connections filled the batch span processor's queue, so run spans that ended behind them were dropped with the warning `BatchSpanProcessor dropped a Span due to queue full/internal errors`. Only the SDK's own spans are exported now, and component spans are unchanged. Set `AGNT5_OTEL_SPAN_FILTER` to an `EnvFilter` directive to choose the spans yourself.

### Added

- Add `scopes=` to `MCPServer.add_function`, `add_workflow` and `add_agent`. A hosted server leaves a tool out of `tools/list` for a caller whose token lacks any of its scopes, and refuses their calls with `403 insufficient_scope`; service keys still reach every tool. `scopes` is sent only for tools that set it, and needs a control plane that knows per-tool scopes: an older one refuses the server's registration.

## [0.16.0] - 2026-11-20

### Security

- Build native workers on sdk-core 0.3.13. Workers that AGNT5 runs now send a runtime workload token on every worker call, as self-hosted workers already do: when `AGNT5_WORKLOAD_BROKER_URL` and `AGNT5_WORKLOAD_TOKEN_FILE` are both set and `AGNT5_API_KEY_FILE` is not, the worker trades the pod's identity token at the broker for an `agnt5-runtime` token and refreshes it before it expires. Self-hosted workers and local development are unchanged.

### Added

- Add the built-in `send(text, key=None)` tool to `Agent(per="user")` (preview). It asks the platform, on the run's own journal, to message the user now in the same conversation; the platform delivers it to the project's webhook subscriptions for `message` events, in the order the agent sent its messages. It returns the message id, which a replay of the call gets again, so the app can drop a duplicate.
- Add the built-in `schedule_followup(delay_seconds, message, key=None)` tool to `Agent(per="user")` (preview). It asks the platform, on the run's own journal, to wake the agent again for the same user after the delay; the message arrives as a new item in the same conversation. It returns the follow-up's timer id, which a replay of the call, or a call with the same key, gets again. A tool of the agent's own with the same name wins.

- Add `Agent(per="user")` (preview) to keep one instance of an agent for each user of your app. The worker registers `per` in the agent's component metadata. Calls name the user (`X-User-Id`, or chat's `user_id`) and go into that user's inbox; the platform runs one turn at a time per user. A turn's input is `{"conversation_id": ..., "inbox_items": [...]}`, and the agent reads every item it takes, oldest first, as its message. Needs a runtime with agent instances enabled.

### Removed

- **Breaking:** remove `WorkflowContext.task()` and `WorkflowContext.run()`. Both were aliases for `ctx.step()`; replace either with `ctx.step(...)` using the same arguments and stable keys. Calling them now raises `AttributeError`. `Client.run()` is unchanged.

### Changed

- Running a `confirmation=True` tool directly, for example with `agnt5 run <tool> --type tool`, now pauses the run for approval and runs the tool once approved, as the TypeScript SDK does. It used to fail with `ConfigurationError`. A rejected call completes without running the tool.

### Fixed

- Structured output and tools marked `strict` work with OpenAI, through sdk-core 0.3.13. Strict mode, the default for JSON schema formats, used to fail with a 400 for most schemas; the schema is now rewritten into the form OpenAI's strict mode accepts. Other OpenAI-compatible providers get the schema as given.
- Self-hosted workers get durable steps and sleeps without `AGNT5_ACTIVATION_ARTIFACT_SHA256`, through sdk-core 0.3.13. The worker derives the identity from the deployment ID instead of falling back to legacy checkpoints, where a sleep restarts after a crash.
- Hosted agent streams no longer stall for 200 ms at every message, thinking and tool-call boundary. The worker used to wait a fixed 200 ms at each one; it now waits only until the run's stream events have left its queue, about one 50 ms delivery interval, and the wait no longer holds a thread-pool thread.
- Runs now hand their execution span's trace context to the handler, so LLM spans parent under the run's execution span. The worker read OpenTelemetry's current context, which entering the span never set, so the context was always empty.
- The ADK runtime client keeps working after it connects. It was connected on a temporary Tokio runtime, which stopped the client's stream and response tasks as soon as the connection returned. Every synchronous wait in the native layer now runs on the one shared runtime with the GIL released.
- Fail the run when an agent holds a tool that has to pause for a person where the run cannot pause. A `confirmation=True` tool, `AskUserTool` or `RequestApprovalTool` called by an agent inside `ctx.step(...)`, a delegated agent or a plain function used to hand its configuration error to the model as an ordinary tool result, so the model carried on and the run completed with the approval or question silently skipped. The agent now raises `ToolCannotPauseError`, a `ConfigurationError` that names the tool and says to run the agent from the workflow body. A tool's own errors still go back to the model as before.
- **Behavior change:** the agent raises `ToolCannotPauseError` when it starts, before its first model call, whether or not the model would have called the tool. An agent that holds such a tool but runs where it cannot pause now fails on every run, including an agent run directly rather than from a workflow. Run it from the workflow body, or build it without the tool for that place.
- Do not retry `ToolCannotPauseError`. A step with a retry policy, and a delegated agent, used to report it as retryable, so each attempt ran the model and the earlier tools again before failing the same way.
- `AskUserTool()` and `RequestApprovalTool()` made without a workflow context now pause when an agent in the workflow body calls them. They used to fail with an `AttributeError` that went to the model as a tool result.
- Report each pause once. On every resume, `wait_for_user` emitted `workflow.resumed` and `workflow.step.completed` again for every earlier pause, so after four answers the first pause had four completion events and run timelines showed duplicates. Only the pause the resume answered emits them now; earlier pauses replay their answers silently.
- `wait_for_user` decodes typed text inside a multiselect answer: an entry `"__custom__:<text>"` in the JSON array becomes its text, so ticked options and typed text arrive together (`'["ai","__custom__:Rust"]'` returns `'["ai","Rust"]'`). Only multiselect questions (`"multiselect"`, or the deprecated `"choice"`) are decoded this way, as in the TypeScript SDK: a JSON array answering a text, select or approval question, or a question of unknown type, is returned exactly as sent, and so is a multiselect answer without such an entry.
- A serverless workflow's `wait_for_user` now decodes its answer as a worker-backed workflow does: a skipped question returns `None` and a typed answer returns its text. It used to return the raw `"__skipped__"` and `"__custom__:<text>"` strings.

## [0.15.2] - 2026-11-05

### Fixed

- Filter internal SDK DEBUG diagnostics before creating telemetry, reducing per-step logging work. Explicit debug configuration remains supported, and application log forwarding keeps its existing behavior.
- Build native workers on sdk-core 0.3.12 so ordinary SSE-only log delivery cannot delay activation or checkpoint persistence. Explicit streaming requests retain their ordered event prefix, and durable writes still require their acknowledgments.

## [0.15.1] - 2026-11-04

### Fixed

- Preserve nested step identities across parent replay and retries, including captured outer contexts and mixed function/callback steps. Reject managed waits inside declared steps before allocating workflow wait positions.
- Keep synchronous handlers in flight after timeout or cancellation until their executor thread settles, before recording failure or retrying. Late results do not become successful completions.

## [0.15.0] - 2026-11-04 (unpublished)

### Added

- Add `@step` and `StepContext` for workflow-local durable operations. `ctx.step()` executes declared steps through acknowledged activation admission and completion, without extra function lifecycle checkpoints. Support retry/backoff policies, handler timeouts, and sync handlers. Direct invocation or execution without durable activation support fails explicitly. Existing `@function` execution remains compatible.

### Deprecated

- Deprecate `WorkflowContext.run()` in favor of `ctx.step()` with a caller-attributed `DeprecationWarning`. The alias continues to forward the same arguments and stable keys and preserves results, errors, replay, and durability acknowledgments. `Client.run()` is unchanged.

## [0.14.9] - 2026-11-03

### Fixed

- Build native workers on sdk-core 0.3.11, which batches compatible checkpoint writes within each run. Concurrent workflow functions wait for fewer persistence round trips while required pull-mode acknowledgments, event ordering, and flush, activation, and completion barriers remain enforced.
- Preserve checkpoint failure details and stop push lease renewal after an uncertain checkpoint failure so the run can recover.

## [0.14.8] - 2026-11-03

### Fixed

- Keep the asyncio event loop available while functions, agents, model calls, sandbox tools, and workflow streams wait for checkpoint persistence. Independent work can progress, and required start and completion acknowledgments still gate execution and success in pull mode.
- Wait for a model completion checkpoint before yielding its streamed success event. Propagate checkpoint persistence failures through agent tool-error recovery with their original exception type and identity.
- Run hosted streaming flush waits outside the event loop. Cancellation waits for an in-flight flush to settle before the invocation unwinds.
- Restore agent display parents when an acknowledgment wait is cancelled, and avoid leaving a function context installed when its start acknowledgment fails or is cancelled.
- Close an agent's sandbox when its initial start acknowledgment fails or is cancelled, including the legacy execution path.

## [0.14.7] - 2026-11-02

### Fixed

- Let in-flight steps finish before a workflow suspends. A workflow that started steps concurrently and then reached a durable `ctx.sleep` suspended straight away, which released the run lease those steps were running under. They failed with `CONTENDED` or ran again after the resume. The timer now runs inside the worker while other steps are in flight, and only the time left once they finish goes back to the runtime. `wait_for_user` waits for them the same way before it pauses, so a step that never finishes holds the pause back.
- Treat a timer that the runtime replays as finished, instead of failing the run. A timer that completed inside the worker before a restart replays this way.

## [0.14.6] - 2026-10-30

### Changed

- Build on sdk-core 0.3.10, which lowers the default pull lease from 5 minutes to 60 seconds. A live worker renews at half the lease, so only a crashed worker's runs see the difference: another worker takes them after about a minute instead of five. Set `AGNT5_CLAIM_TIMEOUT_MS`, or `claim_timeout_ms` on the worker, to keep the old value.

### Fixed

- Ask before running a tool marked `confirmation=True`. The flag was sent to the platform but ignored at run time, so the tool ran without approval. Inside a workflow the run now pauses with an approval question before the tool runs, and a rejected call returns a message to the agent instead of running. Outside a workflow, where there is nothing to pause, the call raises `ConfigurationError`. So does a call inside a delegated agent under durable activation, or inside any `ctx.step`, which can't pause for approval yet: in a delegated agent the resumed run would wait on the open activation forever, and a replayed step skips its pause, so later pauses would read earlier answers. The tool and arguments the person is asked to approve are recorded with the pause, and if the model proposes a different call after resuming, nothing runs. An approved call's result is checkpointed, so resuming a later pause doesn't run it again.
- Keep each pause on its own answer after an agent asks a question. When `AskUserTool` or `RequestApprovalTool` was replayed from a saved tool result, `wait_for_user` didn't run, so every later pause read the answer meant for the one before it. These tools now always run on replay and read their recorded answer. Inside a `ctx.step`, or a delegated agent under durable activation, they now raise `ConfigurationError` instead of pausing: a replayed step skips its pause and shifts later answers the same way, and a delegated agent can't resume from a pause yet.
- Report a paused run as in progress. `run()` and `get_result()` returned `status_code` 500 and `is_error` for a run waiting for a person; it now returns 202 with `is_pending`. `RunResponse` and `StatusResponse` gain `is_paused`.
- On resume, emit each earlier pause's completion under its own step name. The pause just answered no longer lends its name and correlation ID to the first pause replayed.
- Fail a pull run with `RESULT_REFUSED` when the runtime refuses its result, for example a pause record over the 1 MB journal record limit. Previously the worker resent the refused completion, gave up, and left the run `assigned`, so Studio kept showing an approval nobody could answer.

## [0.14.5] - 2026-10-09

### Fixed

- Run agents published as MCP tools. A hosted MCP server forwards the tool's `{"input", "session_id"}` arguments unchanged, and the agent executor rejected them because it only read `message`. It now uses a string `input` when `message` is absent; `message` still takes precedence.

## [0.14.4] - 2026-10-07

### Fixed

- Use core 0.3.9 so a worker returns a failure response when a Python `BaseException` escapes an executor. Previously the native core logged the error and dropped the response, leaving the invocation waiting for its lease to expire.
- Preserve empty-string answers when resuming human input. Reject unsupported trigger filters, input mappings, batching and delays during workflow registration instead of allowing the runtime to skip them.
- Apply function retry policies inside workflow steps.
- Resolve output references in client results, add asynchronous output and result-waiting helpers, and return output values from chat helpers.
- Surface classification judge failures instead of returning a zero score, and recover missing classification labels when the response contains a supported label.
- Restrict direct agent and tool dispatch to explicitly listed worker components.

### Security

- **Breaking:** serverless invokes now require a non-empty signing secret. A
  missing secret returns HTTP 503 (`WORKERLESS_SIGNING_SECRET_REQUIRED`) before
  executing user code. For local development, explicitly set `allow_unsigned=True`;
  this logs a startup warning and permits unsigned invokes only when no secret
  resolves. Configured secrets are still verified. The manifest remains public.

## [0.14.3] - 2026-10-06

### Added

- `MCPServer.add_view(name, html=... | path=...)` (AGNT5-1569): ship your own MCP App view with a hosted server and show it for a tool's results in clients that render MCP Apps (ChatGPT, Claude, Cursor, VS Code). A view is one self-contained HTML file (for example built with Vite and `vite-plugin-singlefile`), read when it is added. `add_view` returns an `MCPView` (`name`, `sha256`, `size`); pass it, or its name, as `view=` to `add_function`, `add_workflow` or `add_agent`. Any mode can show a view, `sync` tools too, and it replaces the run card for that tool. The view gets the tool's `structuredContent` and text; a call that hands off gives it the run handle in `_meta["com.agnt5/run"]`, and it can poll `get_run` through the host. Clients without MCP Apps still read the text. Up to 2 MB per view (a larger file is refused before it is read). Views travel in the worker's registration, so the views of all the servers a worker publishes may take up to 3 MB of it, measured JSON-escaped as they travel (`registration_size`); `add_view` holds one server to that, and a worker past it refuses to register, naming each view's size. View names follow the server-name rule, and `run` and `none` are reserved. A missing file, an oversized bundle, or a `view=` naming a view the server doesn't have raises `ValueError` where it is written.
- `ctx.progress(progress, total=None, message=None)` on function, workflow and agent contexts (AGNT5-1569). It writes a `progress.update` record to the run's journal: Studio and `get_run` show the latest report, the AGNT5 run card draws a bar when `total` is known, and an MCP client that sent a progress token on the tool call hears each report as `notifications/progress`. It never blocks, works from sync handlers too, and is cheap to call in a loop: each run writes at most one report a second, always the latest, appended at once rather than held until the run completes, shared across the run's contexts (a workflow, its `ctx.task` children, agents). When the run completes or fails, the latest report is written before the record that ends it; a cancelled execution writes nothing more. Progress never goes backwards: within an execution a report below the last one is dropped, and one with the same figure goes out only when its message or total changed; across executions of a run (a retry, a resumed workflow) the MCP edge and `get_run` ignore a report below the run's last figure. A `progress` or `total` that isn't a number, or a `message` that isn't a string, raises `TypeError`; a value that isn't finite or a `total` that isn't positive raises `ValueError`. Locally and workerless a report is checked, then dropped. `ProgressUpdate` gains a `progress` field and its `total` is a float. Reports reach MCP clients on runtimes with the matching MCP edge.

### Fixed

- Server, tool and view names ending in a newline are refused. The name checks used `re.match` with `$`, which matches before a trailing newline, so `MCPServer("support\n")` passed `valid_server_name` and `add_function("lookup\n", ...)` was accepted; they now match the whole name. The bundle travels in the server's definition (`views[].html`) with its SHA-256; needs a control plane and runtime with custom views, and older control planes refuse servers that publish one.

## [0.14.2] - 2026-10-05

### Added

- `view=` on `MCPServer.add_function`, `add_workflow` and `add_agent` (AGNT5-1571). Hosted `auto` and `background` tools now show an AGNT5 run card in clients that render MCP Apps (ChatGPT, Claude, Cursor, VS Code), with live status, steps, progress, output, **Open in AGNT5** and **Cancel run**. `view=None` turns the card off for a tool and publishes `"view": "none"`; the default (`RUN_VIEW`) publishes nothing, so definitions are unchanged. Text-only clients still get the run handle as text. Needs a runtime with the run view; older control planes reject `"view": "none"`.

## [0.14.1] - 2026-10-05

### Removed

- **Breaking:** `MCPServer.run_http()` is gone (AGNT5-1569). It answered single JSON-RPC POSTs only (no `GET` stream, sessions or SSE), so it wasn't a compliant Streamable HTTP server. Publish tools with `add_function`, `add_workflow` or `add_agent` and AGNT5 serves them over Streamable HTTP at `/mcp/{project}/{env}/{server}`; use `run_stdio()` to serve a server locally.

### Added

- `ctx.caller` on function and workflow contexts (AGNT5-1569): who called the run through a hosted MCP server, as a frozen `Caller` with `server`, `tool`, `subject` (an AGNT5 user id for OAuth, `service_key:{id}` for an API key), `auth_method` (`oauth` or `api_key`) and `client` (the OAuth client id or the client's User-Agent). It is `None` when the run wasn't started by an MCP tool call. It reads the `trigger_type=mcp` and `mcp.*` keys the runtime stamps on the run; no token reaches the run.

### Fixed

- `MCPServer.run_stdio()` follows JSON-RPC 2.0 and MCP (AGNT5-1569). It no longer replies to notifications (any message without an `id`, such as `notifications/initialized`) or to responses from the client. An unknown method is `-32601`; an unknown tool or prompt, `params` or `arguments` that aren't an object, or a missing tool name is `-32602`; an unknown resource is `-32002`; a message without `"jsonrpc": "2.0"`, a method or a string/integer `id` is `-32600`; a line that isn't JSON is `-32700` instead of stopping the server. All of these were `-32603`, and a request without `jsonrpc` was served. A tool that raises now returns a result with `isError: true` and the error text, as hosted servers do, so the model can read it; it was a `-32603` protocol error. `ping` returns `{}`. `dispatch()` returns `None` for messages that get no reply, and `MCPServerError` takes a JSON-RPC `code`.

## [0.14.0] - 2026-10-04

### Added

- Hosted MCP servers (AGNT5-1569). An `MCPServer` that publishes tools with `add_function`, `add_workflow` or `add_agent` now registers with its deployment, and AGNT5 serves it at `/mcp/{project}/{env}/{server}`, where each tool call runs as a durable run of that function, workflow or agent. Each tool takes an optional `title`, `description`, `mode` (`sync`, `auto` or `background`; functions default to `sync`, workflows and agents to `auto`), `visibility` (`model` and/or `app`) and MCP `annotations`; its input schema comes from the component's signature. `MCPServer(id, title=..., instructions=...)` describes the server. The server id is part of its URL, so it must be lowercase letters, digits, `-` and `_` (up to 63 characters); a worker logs an error at startup for an id the platform will refuse. An invalid `mode` or `visibility` raises `ValueError` when the tool is added.
- Input schemas keep plain parameter defaults (`"default": ...`), so MCP clients and Studio show them.

### Fixed

- A `Worker` given `workflows=[...]` now registers and runs only those workflows. `@workflow` registers every workflow in a module as soon as it is imported, and the worker served all of them, so a cron workflow removed from the list kept its schedule and kept running after the deploy that removed it. A run for a workflow the worker doesn't serve now fails with "Component '<name>' of type 'workflow' not found". A worker given no `workflows=` list still serves every imported workflow, as the serverless entrypoint does (AGNT5-1401).
- A `Worker` given `functions=[...]` now registers only those functions and runs only those when called directly; an unlisted `@function` could be called through the API. Workflow steps can still call any `@function`, and the built-in prompt executor is always served. A worker given no `functions=` list still serves every imported function.
- The built-in `correctness` judge no longer marks right answers down for explaining them. Its rubric asked whether the output "matches the expected output" and gave partial credit otherwise, so with the default `gpt-4o-mini` judge an answer like "**Augustus** was the first Roman emperor…" scored 0.5 against "Augustus" and failed a 0.8 pass mark. The rubric now judges agreement with the reference answer, not similarity: a right answer that explains itself is a pass, partial is only for a missing required part, and a wrong or contradicting answer fails. The judge now quotes the output's answer before it labels it, so a long, right answer is no longer failed for its length. The built-in scorer asks for a `pass` / `partial` / `fail` label, scored 1.0 / 0.5 / 0.0, so its results carry that label and the quoted `answer` in their metadata. `Correctness.evaluate()` and the built-in share one rubric and one system prompt (`CORRECTNESS_JUDGE_SYSTEM_PROMPT`), identical in the TypeScript SDK.

## [0.13.8] - 2026-10-02

### Fixed

- Use core 0.3.7, which exports spans with the worker resource so Python traces appear in trace listing, drops sampling parameters for gpt-6 and Claude models that reject them, raises the Claude `max_tokens` default, and adds the `none`/`low` reasoning efforts.
- An `Agent` on a gpt-6 model (such as `openai/gpt-6-luna`) no longer sends its default `temperature` of 0.7. gpt-6 rejects any temperature with a 400, so every agent call to it failed. The gpt-6 family now counts as an OpenAI reasoning model, like gpt-5 and the o-series; an explicit temperature is still sent. Matches TypeScript.
- An `Agent` on Claude Opus 4.7 and later, Sonnet 5, Opus 5 or Fable no longer sends its default `temperature`; these models reject it with a 400, so every default Agent call to them failed. `@agent(...)` agents now get the same default instead of a plain 0.7 that counted as explicit.
- `reasoning_effort` now reaches the provider. The client passed it to the native binding, which never read it, so OpenAI never received the requested effort; `modalities` was dropped the same way.
- `GenerateResponse.finish_reason` is now the provider's stop reason for non-streaming calls instead of always `None`, so a `max_tokens` stop is visible.

### Added

- `Agent(reasoning_effort=...)`, and `ReasoningEffort.NONE` / `ReasoningEffort.LOW`. gpt-6 accepts `none`/`low`/`medium`/`high` and rejects `minimal`; gpt-5 accepts `minimal`.

## [0.13.7] - 2026-10-01

### Fixed

- Use core 0.3.5, which parses JSON and JSON-schema output into the structured object for non-streaming OpenAI responses (AGNT5-1371, AGNT5-1416).
- `lm.generate(..., response_format=X)` now returns the parsed value in `GenerateResponse.structured_output` (and `.parsed` / `.object`) on the first call and after checkpoint replay. The value is a Pydantic model instance for a Pydantic `response_format`, a dataclass instance for a dataclass, and a dict for a JSON schema. It is parsed from the response text when the provider leaves it unset; invalid JSON or a validation failure logs a warning and returns `None` (AGNT5-1371).

### Changed

- A dataclass `response_format` now yields a dataclass instance in `structured_output` instead of a dict. Code that indexes the result like a dict must use attribute access.

## [0.13.6] - 2026-09-25

- Add SDK-core structured assertions to local scorer APIs and automatic native worker routing.

## [0.13.5] - 2026-09-22

### Fixed

- A panic in the native core during a durable activation now drops the cached engine connection, so the next activation reconnects instead of reusing a channel the panic may have left broken. The panic still reaches Python as `rust future panicked: <message>`. Matches TypeScript 0.10.4 (AGNT5-1260).

## [0.13.4] - 2026-09-22

### Fixed

- Use core 0.3.3 to preserve the certificate-assigned worker ID through pull execution and lifecycle checkpoints, reconnect pull workers and retained engine clients after certificate rotation, and keep discovery authority scoped to each connection. Fixes opt-in mTLS execution and renewal recovery; bearer authentication remains the default.

## [0.13.3] - 2026-09-22

### Added

- Opt-in external-worker mTLS with persistent authentication selection, certificate-bound tokens and restart-safe certificate renewal after a lost response.
- Independent server certificate trust through system roots or `AGNT5_WORKER_SERVER_CA_FILE`.

### Upgrade

- Existing bearer workers retain their default behavior. Enable `AGNT5_WORKER_MTLS_ENABLED=true` only after commissioning the compatible control plane and dedicated runtime mTLS endpoint, with a private persistent `AGNT5_WORKER_SESSION_DIR`. A worker already pinned to mTLS cannot silently fall back to bearer authentication.

## [0.13.2] - 2026-09-21

### Fixed

- `Worker(auto_register=True)` now understands `uv_build` projects (`[tool.uv.build-backend]` `module-root` and `module-name`, defaulting to `src/<normalized project name>`) and names every discovered module the way the application imports it: `src/pkg/mod.py` is `pkg.mod`, never `src.pkg.mod`, and a package's `__init__.py` is the package. A module the application already imported is no longer executed a second time, so its components no longer collide with themselves and later modules are no longer dropped (AGNT5-1194). Candidates are deduplicated and imported in a fixed order.

### Changed

- **Breaking:** a module that fails to import during auto-registration now stops the worker with `AutoDiscoveryError`, which lists every failing module with its file, import root and error, instead of being logged and skipped. A worker never reports Ready with only the components that happened to import. Scan only the packages you intend with `auto_register_paths=[...]` if a directory holds modules that are not meant to be imported.
- Registering the very same function, workflow or scorer object twice is a no-op; a different object under an already registered name is still a collision.

## [0.13.1] - 2026-09-21

### Fixed

- Durable model, tool and delegated-agent activations begun inside an agent iteration now carry that iteration as a reader-only display parent, so Studio nests them under the iteration instead of beside the owning workflow step (AGNT5-1101). Durable ownership, activation identity, digests and replay are unchanged. `BeginActivationRequest` gains `display_parent_correlation_id`, forwarded by the native extension; runtimes that predate the field ignore it.

## [0.13.0] - 2026-09-13

### Fixed

- Preserve the initial conversation-history snapshot across durable agent replay, including recovery after snapshot acceptance and before the first model call (AGNT5-1108). Fresh runs still load the session's latest history.

### Changed

- Build the native extension against `agnt5-sdk-core` 0.3.1 for graceful draining of accepted pull work on shutdown, including Unix SIGTERM (AGNT5-1129).
- **Breaking:** synchronous and asynchronous `run()` return an accepted `202` pending receipt directly instead of polling detached runs to completion. Response waiting defaults to 300 seconds and is configurable with `wait_timeout` from zero to 86400 seconds; accepted execution continues after waiting ends.
- Default HTTP operation timeouts now allow at least `wait_timeout + 10` seconds (310 seconds by default), or the client timeout if longer. Set the per-call `timeout` explicitly to retain a shorter network timeout.
- Event streams expose `stream.wait_expired` or `stream.detached`; chunk-only `stream()` raises `RunError` carrying the run ID when response waiting ends.
- `WorkflowProxy.run()` now reserves `timeout` and `wait_timeout`, and `WorkflowProxy.stream_events()` additionally reserves `wait_timeout`, for response/HTTP waiting rather than forwarding those names as workflow input.

### Migration from 0.12.x

- Deploy the AGNT5-1108 runtime compatibility fix before upgrading deployed Python workers. It allows the session creation event emitted with durable completion; publishing this package alone does not install that runtime prerequisite.
- The history fix protects runs that record the initial-history snapshot after upgrade. It cannot reconstruct a missing snapshot for an already in-flight run started with an older SDK.
- Check `response.is_pending` before consuming `response.output`. To keep waiting in synchronous code, call `client.wait_for_result(response.run_id, timeout=...)`; asynchronous callers can use `await client.get_status(run_id)` and `await client.get_result(run_id)` under their own bounded polling policy. Retain the run ID after stream detachment or wait expiry; neither event cancels accepted execution.
- Pass workflow payload fields named `timeout` or `wait_timeout` through the explicit input dictionary of `client.run(name, input_data, component_type="workflow")` or `client.stream_events(...)`, rather than through workflow-proxy keyword arguments.

## [0.12.0] - 2026-09-11

### Fixed

- Share activation counters across sibling agents in one invocation (AGNT5-1111), while isolating durable parents and fresh invocations so skipped replayed steps do not shift later model/tool keys.

### Changed

- Build the native extension against released `agnt5-sdk-core` 0.3.0.

- Workers now default to `pull` when `AGNT5_WORKER_MODE` is unset or empty.
  Explicit `push` remains supported; set it before upgrading if your worker
  relies on coordinator-push dispatch (AGNT5-1100).

## [0.11.2] - 2026-09-08

### Fixed

- Route state responses to the dispatch that requested them.
- Await workflow state writes without blocking the asyncio event loop.

### Added

- Measure business execution with the shared core clock while preserving user
  results, errors, and cancellation if telemetry fails.

### Changed

- Build against SDK core 0.2.7 for session refresh, slot scaling, and execution
  timing observations.

## [0.11.1] - 2026-09-03

### Changed

- Build the native extension against `agnt5-sdk-core` 0.2.6.

## [0.11.0] - 2026-09-03

### Changed

- Preserve provider-specific tool-call data across native prompt, response,
  and streaming conversions, and update the Google API compatibility matrix.
- Build the native extension against `agnt5-sdk-core` 0.2.5.

### Fixed

- Isolate durable step hierarchy state between concurrent asyncio tasks while
  retaining inherited nesting within each task.
- Complete the router iteration and source agent lifecycles after a delegated
  handoff settles.
- Serialize durable sleep continuations with the SDK serializer so typed step
  outputs such as Pydantic models remain resumable.

## [0.11.0b5] - 2026-09-02

### Fixed

- Preserve the runtime-authored assignment commit offset on lifecycle records
  so append-time lease fencing can bridge projection lag immediately after a
  pull claim.

## [0.11.0b4] - 2026-09-02

### Changed

- Durable activations are now the step boundary records. For every call that
  goes through the activation RPCs (workflow steps and timers, model calls,
  durable tools, delegated child agents) the SDK no longer emits its own
  `workflow.step.*`, `lm.*`, `tool_call.*`, or `agent.*` lifecycle events and
  instead supplies `display_name` and a bounded JSON `input_data` (64 KiB,
  truncation marker beyond that) on `BeginActivation`, `cached_tokens` on the
  completion usage, and a measured `latency_ms` on `FailActivation`. The
  runtime journals one kind-named record per side keyed by the activation id;
  a REPLAY appends nothing.
- While an activation executes it is the current activation and the ambient
  parent correlation id, so nested `function.*` events, stream deltas, and
  logs parent to the journaled record. Stream consumers still receive the
  in-memory `lm.*` and `tool_call.*` events under the activation id.
- Legacy (non-durable) paths, HITL resume, and executor-managed top-level
  `agent.*` lifecycle are unchanged.

## [0.11.0b3] - 2026-08-26

### Fixed

- Update the native extension to `agnt5-sdk-core` 0.2.3 so token-auth
  customer-hosted workers configure verified TLS for discovered HTTPS runtime
  endpoints, including coordinator reconnects and engine connections.

## [0.11.0b2] - 2026-08-26

### Fixed

- Update the native extension to `agnt5-sdk-core` 0.2.2 so customer-hosted
  workers preserve discovered project authority across reconnects and honor a
  configured `SSL_CERT_FILE` CA bundle without weakening TLS verification.

## [0.11.0b1] - 2026-08-24

### Changed

- Build Linux wheels for both `manylinux_2_28` and `manylinux_2_39`, verify
  installation on a `manylinux_2_34` baseline, and publish a source
  distribution alongside the wheels.
- Update the native extension to `agnt5-sdk-core` 0.2.1.

### Fixed

- Preserve the durable activation client when `WorkflowContext.step()` invokes
  a decorated function so nested model calls remain durable.

## [0.11.0b0] - 2026-08-12

### Added

- Capture installed OpenAI, OpenAI Agents SDK, and Google ADK calls made
  inside AGNT5 components without requiring application-level instrumentation.
- Emit correlated `agent.*`, `lm.*`, and `tool_call.*` journal events with
  provider, model, token, `source`, and `capture_mode=observed` metadata.
- Add optional dependency groups for the supported OpenAI, OpenAI Agents SDK,
  and Google ADK version bands, including Google ADK Python 1.7 and newer.

### Changed

- Auto-enable available capture integrations at worker and serverless startup
  while keeping missing or disabled third-party libraries as no-ops.
- Preserve provider behavior when capture fails and suppress duplicate raw
  OpenAI events inside OpenAI Agents SDK model spans.

## [0.10.0] - 2026-08-08

### Added

- Add the durable activation V1 contract for fenced checkpoint, function,
  tool, model, and delegated-agent execution.
- Add durable workflow sleeps, invocation idempotency keys, replay-safe model
  finals, and required-child recovery.

### Changed

- Build the native extension against `agnt5-sdk-core` 0.2.0 and enable durable
  activation V1 in default package builds.
- Keep worker lifecycle emission asynchronous and run synchronous workflow
  handlers outside the Python event loop.

### Fixed

- Fail closed when durable checkpoints cannot be acknowledged, preserve
  execution and wait authority across activation boundaries, and wait for
  durably detached runs to be accepted.

## [0.9.8] - 2026-08-04

### Fixed

- Let the runtime own gateway-managed agent session history so workers do not
  reload or persist the same conversation through legacy entity storage.
- Exclude the unresolved assistant tool call that triggered an agent handoff
  before passing conversation history to the target agent.
- Make the worker entity-state adapter available while constructing execution
  contexts.

### Changed

- Align API compatibility and integration tests with the current LM streaming
  event shape, runtime endpoints, journal event names, and package imports.

## [0.9.7] - 2026-07-31

### Added

- Expose explicitly selected functions, workflows, tools, and agents through
  Python serverless endpoints.
- Add raw WSGI, Starlette, Flask, and Django adapters alongside the existing
  ASGI and FastAPI integrations.
- Checkpoint agent session history and return function, tool, and agent events
  through workerless responses.

### Fixed

- Preserve registry fallback when component lists are omitted while honoring
  explicit empty lists as exposing no components.

## [0.9.6] - 2026-07-30

### Fixed

- Update the native extension to `agnt5-sdk-core` 0.1.6 so Python receives
  Gemini tool-call parsing and expanded Amazon Bedrock provider support.

## [0.9.5] - 2026-07-29

### Changed

- Update the native extension to `agnt5-sdk-core` 0.1.5 so Python remains
  aligned with the shared agent terminal-output contract.

## [0.9.4] - 2026-07-29

### Fixed

- Stream OpenAI agent responses incrementally when tools are registered while
  preserving completed tool calls across agent iterations.

## [0.9.3] - 2026-07-26

### Added

- Add schema-aware scoped state adapters and agent streaming tool coverage.

### Fixed

- Preserve deterministic event ordering and timeout behavior across concurrent
  agent, workflow, and worker execution.

## [0.9.2] - 2026-07-24

### Added

- Pull workers now complete jobs through the runtime's typed lease, session,
  and attempt fence.
- Pull workflow pause responses retain checkpoint and resume metadata without
  emitting an unfenced terminal event.

### Fixed

- Hosted Agent and nested Workflow executors now forward LM content and tool events to streaming clients.
- Failed LM streams emit exactly one durable `lm.failed` lifecycle event.
- Current `lm.content_block.*` events use the transient streaming path instead of durable checkpoints.
- Push and pull dispatch metadata can no longer override the runtime-provided
  dispatch mode or lease authority.
- Pull completion waits for queued lifecycle events to flush before
  acknowledging the job.

## [0.9.1] - 2026-07-20

### Added

- Standalone GitHub-hosted release builds for Linux x64, Linux ARM64, and macOS ARM64.
- PyPI publishing for the standalone `agnt5dev/sdk-python` repository.
- Published `agnt5-sdk-core` crate dependency for the native Python extension.

[Unreleased]: https://github.com/agnt5dev/sdk-python/compare/v0.11.1...HEAD
[0.11.1]: https://github.com/agnt5dev/sdk-python/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/agnt5dev/sdk-python/compare/v0.11.0b5...v0.11.0
[0.11.0b5]: https://github.com/agnt5dev/sdk-python/compare/v0.11.0b4...v0.11.0b5
[0.11.0b4]: https://github.com/agnt5dev/sdk-python/compare/v0.11.0b3...v0.11.0b4
[0.11.0b3]: https://github.com/agnt5dev/sdk-python/compare/v0.11.0b2...v0.11.0b3
[0.11.0b2]: https://github.com/agnt5dev/sdk-python/compare/v0.11.0b1...v0.11.0b2
[0.11.0b1]: https://github.com/agnt5dev/sdk-python/compare/v0.11.0b0...v0.11.0b1
[0.11.0b0]: https://github.com/agnt5dev/sdk-python/compare/v0.10.0...v0.11.0b0
[0.10.0]: https://github.com/agnt5dev/sdk-python/compare/v0.9.8...v0.10.0
[0.9.8]: https://github.com/agnt5dev/sdk-python/compare/v0.9.7...v0.9.8
[0.9.7]: https://github.com/agnt5dev/sdk-python/compare/v0.9.6...v0.9.7
[0.9.6]: https://github.com/agnt5dev/sdk-python/compare/v0.9.5...v0.9.6
[0.9.5]: https://github.com/agnt5dev/sdk-python/compare/v0.9.4...v0.9.5
[0.9.4]: https://github.com/agnt5dev/sdk-python/compare/v0.9.3...v0.9.4
[0.9.3]: https://github.com/agnt5dev/sdk-python/compare/v0.9.2...v0.9.3
[0.9.2]: https://github.com/agnt5dev/sdk-python/compare/v0.9.1...v0.9.2
[0.9.1]: https://github.com/agnt5dev/sdk-python/releases/tag/v0.9.1
