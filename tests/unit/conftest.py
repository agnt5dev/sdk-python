"""Fixtures shared by the unit tests that construct a real ``Worker``."""

import sys
from types import ModuleType

import pytest

import agnt5
from agnt5.worker import _core as worker_core


class FakePyWorkerConfig:
    def __init__(
        self,
        service_name: str,
        service_version: str,
        service_type: str,
        max_concurrency: int | None = None,
    ) -> None:
        self.service_name = service_name
        self.service_version = service_version
        self.service_type = service_type
        self.max_concurrency = max_concurrency


class FakePyWorker:
    def __init__(self, config: FakePyWorkerConfig) -> None:
        self.config = config

    def set_span_payload_capture(self, capture):
        self.span_payload_capture = capture

    def report_runtime_lag(self, seconds: float) -> None:
        self.lag_reports = getattr(self, "lag_reports", [])
        self.lag_reports.append(seconds)


class FakePyActivationClient:
    def __init__(self, endpoint: str | None = None, worker: FakePyWorker | None = None) -> None:
        self.endpoint = endpoint
        self.worker = worker


class FakeEntityStateManager:
    def __init__(self, tenant_id: str) -> None:
        self.tenant_id = tenant_id


class FakeComponentInfo:
    def __init__(self, **kwargs) -> None:
        self.__dict__.update(kwargs)


class FakeTriggerSpec:
    def __init__(self, **kwargs) -> None:
        self.__dict__.update(kwargs)


class FakeExecuteComponentResponse:
    def __init__(self, **kwargs) -> None:
        self.__dict__.update(kwargs)


@pytest.fixture
def fake_native_core(monkeypatch):
    fake_module = ModuleType("agnt5._core")
    fake_module.PyWorkerConfig = FakePyWorkerConfig
    fake_module.PyWorker = FakePyWorker
    fake_module.PyActivationClient = FakePyActivationClient
    fake_module.PyComponentInfo = FakeComponentInfo
    fake_module.PyTriggerSpec = FakeTriggerSpec
    fake_module.PyExecuteComponentResponse = FakeExecuteComponentResponse
    fake_module.EntityStateManager = FakeEntityStateManager
    fake_module.log_from_python = lambda *_args, **_kwargs: None
    monkeypatch.setitem(sys.modules, "agnt5._core", fake_module)
    monkeypatch.setattr(agnt5, "_core", fake_module)
    monkeypatch.setattr(worker_core, "init_sdk_telemetry", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(worker_core._sentry, "initialize_sentry", lambda **_kwargs: False)


class FakeStateEngine:
    """An agent instance's durable state as the runtime keeps it, behind the
    native worker's instance-state calls.

    It applies the fold's rules (the runtime decides every change, from the
    store and the change alone) well enough for the SDK's tests: one stored
    result per run and step key, one key one kind per run, versions, edit
    and append, the limits, kept reads, and a starting version fixed when a
    run starts. ``api_set`` stands in for an edit made through the API.
    """

    VALUE_LIMIT = 64 * 1024
    TOTAL_LIMIT = 1024 * 1024
    RUN_CHANGE_LIMIT = 100

    def __init__(self) -> None:
        self.values: dict = {}
        self.state_version = 0
        self.log: list = []
        self.offset = 0
        self.results: dict = {}
        self.runs: dict = {}
        self.changes: list = []
        self.reads: list = []
        self.keeps: list = []
        self.histories: list = []

    # -- what the test drives -------------------------------------------------

    def run(self, run_id: str) -> dict:
        """The run's own keyspace; its starting version is fixed on first use,
        as the runtime fixes it when it applies the run's start."""
        if run_id not in self.runs:
            self.runs[run_id] = {
                "ephemeral": {},
                "count": 0,
                "starting": self.state_version,
                "kept": {},
            }
        return self.runs[run_id]

    def api_set(self, key: str, value) -> None:
        self._commit(key, value, actor="api:test", run_id=None, step=None, model_proposed=False)

    def end_run(self, run_id: str) -> None:
        run = self.runs.get(run_id)
        if run is not None:
            run["ephemeral"].clear()
            run["kept"].clear()
            run["count"] = 0

    def value(self, key: str):
        entry = self.values.get(key)
        return None if entry is None else entry["value"]

    # -- the native worker's calls ---------------------------------------------

    async def change_instance_state_async(
        self,
        run_id,
        metadata,
        op,
        key,
        step_key,
        *,
        value=None,
        ephemeral=False,
        old_text="",
        new_text="",
        text="",
        expect_version=None,
        expect_new=False,
        tool_step=None,
        model_proposed=None,
        reads=(),
    ):
        import json

        request = {
            "run_id": run_id,
            "metadata": dict(metadata),
            "op": op,
            "key": key,
            "step_key": step_key,
            "value": None if value is None else json.loads(value),
            "ephemeral": ephemeral,
            "old_text": old_text,
            "new_text": new_text,
            "text": text,
            "expect_version": expect_version,
            "expect_new": expect_new,
            "tool_step": tool_step,
            "model_proposed": model_proposed,
            "reads": [read_id for read_id, _ in reads],
        }
        self.changes.append(request)
        self.offset += 1
        run = self.run(run_id)
        for read_id, result in reads:
            run["kept"][read_id] = bytes(result)
        stored = self.results.get((run_id, step_key))
        if stored is None:
            stored = self._decide(run_id, run, request)
            self.results[(run_id, step_key)] = stored
        return stored

    async def read_instance_state_async(
        self, run_id, metadata, *, key=None, prefix=None, with_values=True, read_id="", min_offset=0
    ):
        import json
        from types import SimpleNamespace

        self.reads.append(
            {"run_id": run_id, "key": key, "prefix": prefix, "read_id": read_id,
             "min_offset": min_offset, "with_values": with_values}
        )
        assert min_offset <= self.offset, "a read asked for an offset no change returned"
        run = self.run(run_id)
        kept = run["kept"].get(read_id)
        if kept is not None:
            answer = json.loads(kept)
            answer["kept"] = True
        else:
            entries = []
            for name, entry in sorted(self.values.items()):
                entries.append({**entry, "key": name, "ephemeral": False})
            for name, eph in sorted(run["ephemeral"].items()):
                entries.append(
                    {"key": name, "value": eph, "version": None, "label": "unknown",
                     "model_proposed": False, "ephemeral": True}
                )
            if key is not None:
                entries = [entry for entry in entries if entry["key"] == key]
            else:
                entries = [entry for entry in entries if entry["key"].startswith(prefix)]
            for entry in entries:
                entry["size"] = len(json.dumps(entry["value"], separators=(",", ":")))
                entry["value"] = entry["value"] if with_values else None
                entry["named_key"] = None
            answer = {
                "entries": entries,
                "state_version": self.state_version,
                "starting_version": run["starting"],
                "kept": False,
            }
        encoded = json.dumps({**answer, "kept": False}).encode()

        def native(entry):
            value = entry["value"]
            return SimpleNamespace(
                **{**entry, "value": b"" if value is None else json.dumps(value).encode()}
            )

        return SimpleNamespace(
            entries=[native(entry) for entry in answer["entries"]],
            state_version=answer["state_version"],
            starting_version=answer["starting_version"],
            kept=answer["kept"],
            encoded=encoded,
        )

    async def keep_instance_state_reads_async(self, run_id, metadata, reads):
        self.keeps.append([read_id for read_id, _ in reads])
        run = self.run(run_id)
        for read_id, result in reads:
            run["kept"][read_id] = bytes(result)
        self.offset += 1
        return self.offset

    async def instance_state_history_async(
        self, run_id, metadata, *, key=None, by_run_id=None, limit=50, before=None
    ):
        from types import SimpleNamespace

        self.histories.append({"key": key, "by_run_id": by_run_id, "limit": limit, "before": before})
        versions = [
            entry
            for entry in reversed(self.log)
            if (key is None or key in entry["keys"])
            and (by_run_id is None or entry["run_id"] == by_run_id)
            and (before is None or entry["number"] < before)
        ][:limit]
        return SimpleNamespace(
            versions=[SimpleNamespace(**entry) for entry in versions],
            state_version=self.state_version,
        )

    # -- the fold ---------------------------------------------------------------

    def _decide(self, run_id, run, request):
        import json
        from types import SimpleNamespace

        op, key = request["op"], request["key"]

        def answer(outcome, *, reason=None, value_version=None, current_version=None,
                   limit=None, ephemeral=False, landed=key, message=None):
            return SimpleNamespace(
                outcome=outcome, reason=reason, message=message or reason or "", key=landed,
                value_version=value_version, state_version=self.state_version,
                current_version=current_version, limit=limit, ephemeral=ephemeral,
                offset=self.offset,
            )

        def refused(reason, **extra):
            return answer("refused", reason=reason, **extra)

        if run["count"] >= self.RUN_CHANGE_LIMIT:
            return refused("run_change_limit", limit="run_change_limit")
        if op == "clear_ephemeral":
            run["ephemeral"].clear()
            run["count"] += 1
            return answer("applied")

        ephemeral_values = run["ephemeral"]
        durable = self.values.get(key)
        if op == "set":
            if request["ephemeral"] and durable is not None:
                return refused("kind_durable")
            if not request["ephemeral"] and key in ephemeral_values:
                return refused("kind_ephemeral")
            ephemeral = request["ephemeral"]
        else:
            ephemeral = key in ephemeral_values
        current = ephemeral_values.get(key) if ephemeral else (durable or {}).get("value")
        has_value = key in ephemeral_values if ephemeral else durable is not None
        current_version = None if ephemeral or durable is None else durable["version"]

        if request["expect_new"] and has_value:
            return answer("conflict", reason="exists", current_version=current_version)
        if request["expect_version"] is not None and (
            not has_value or current_version != request["expect_version"]
        ):
            return answer("conflict", reason="stale_version", current_version=current_version)

        if op == "delete":
            if not has_value:
                return answer("unchanged")
            run["count"] += 1
            if ephemeral:
                del ephemeral_values[key]
                return answer("applied", ephemeral=True)
            del self.values[key]
            self._log(key, run_id, request)
            return answer("applied")
        if op == "set":
            new = request["value"]
        elif op == "edit":
            if not has_value:
                return refused("no_value")
            if not isinstance(current, str):
                return refused("not_text")
            found = current.count(request["old_text"])
            if found == 0:
                return refused("text_not_found")
            if found > 1:
                # The runtime's message carries the count, as memory's result does.
                return refused(
                    "text_ambiguous",
                    message=f"the text to replace occurs {found} times in {key!r}; it must occur once",
                )
            new = current.replace(request["old_text"], request["new_text"], 1)
        elif op == "append":
            if has_value and not isinstance(current, str):
                return refused("not_text")
            new = (current or "") + request["text"]
        else:
            return refused("unknown_op")

        size = len(json.dumps(new, separators=(",", ":")))
        if size > self.VALUE_LIMIT:
            return refused(
                "value_limit", limit="value_limit",
                message=f"the value for {key!r} would be {size} bytes, past the value limit "
                f"of {self.VALUE_LIMIT} bytes",
            )
        if ephemeral:
            ephemeral_values[key] = new
            run["count"] += 1
            return answer("applied", ephemeral=True)
        if durable is not None and durable["value"] == new and op == "set":
            return answer("unchanged", value_version=durable["version"])
        total = sum(
            len(json.dumps(entry["value"])) for name, entry in self.values.items() if name != key
        )
        if total + size > self.TOTAL_LIMIT:
            return refused("total_limit", limit="total_limit")
        run["count"] += 1
        model_proposed = request["model_proposed"] is not False
        self._commit(
            key, new, actor=f"run:{run_id}/{request['step_key']}", run_id=run_id,
            step=request["tool_step"] or request["step_key"], model_proposed=model_proposed,
        )
        return answer("applied", value_version=self.values[key]["version"])

    def _log(self, key, run_id, request):
        self.state_version += 1
        self.log.append(
            {"number": self.state_version, "keys": [key],
             "actor": f"run:{run_id}/{request['step_key']}", "cause": None,
             "created_at_ns": 1_767_225_600_000_000_000 + self.state_version,
             "edit_id": None, "model_proposed": request["model_proposed"] is not False,
             "run_id": run_id, "step": request["tool_step"] or request["step_key"]}
        )

    def _commit(self, key, value, *, actor, run_id, step, model_proposed):
        self.state_version += 1
        self.values[key] = {
            "value": value,
            "version": self.state_version,
            "label": "trusted" if run_id is None else "unknown",
            "model_proposed": model_proposed,
        }
        self.log.append(
            {"number": self.state_version, "keys": [key], "actor": actor,
             "cause": None if run_id is not None else "set from a test",
             "created_at_ns": 1_767_225_600_000_000_000 + self.state_version,
             "edit_id": None if run_id is not None else f"edit-{self.state_version}",
             "model_proposed": model_proposed, "run_id": run_id, "step": step}
        )


class FakeSchedules:
    """An agent instance's crons and timers, as the runtime keeps them,
    behind the native worker's calls. ``cron_answer`` is the next cron
    set's answer, or the error it raises; ``timer_error`` the next timer
    set's error."""

    def __init__(self) -> None:
        self.crons: dict = {}
        self.timers: dict = {}
        self.calls: list = []
        self.cron_answer = None
        self.timer_error = None

    @staticmethod
    def _native_cron(run_id, key, cron, timezone, content, thread_id, missed, version):
        from types import SimpleNamespace

        return SimpleNamespace(
            key=key, cron=cron, timezone=timezone, content=content, thread_id=thread_id,
            missed=missed, version=version, next_occurrence_ns=None, last_fired_ns=None,
            set_by_run_id=run_id, set_at_ns=0, state="active",
        )

    async def set_instance_cron_async(
        self, run_id, metadata, key, cron, timezone, content, thread_id, missed, step_key
    ):
        import json
        from types import SimpleNamespace

        self.calls.append(("cron_set", key, cron, timezone, json.loads(content), thread_id, missed))
        if self.cron_answer is not None:
            answer, self.cron_answer = self.cron_answer, None
            if isinstance(answer, BaseException):
                raise answer
            return answer
        current = self.crons.get(key)
        version = 1 if current is None else current.version + 1
        native = self._native_cron(run_id, key, cron, timezone, bytes(content), thread_id,
                                   missed, version)
        self.crons[key] = native
        return SimpleNamespace(outcome="set", cron=native, reason=None, limit=None,
                               size_bytes=None, limit_bytes=None)

    async def cancel_instance_cron_async(self, run_id, metadata, key, step_key):
        from types import SimpleNamespace

        self.calls.append(("cron_cancel", key))
        native = self.crons.pop(key, None)
        return SimpleNamespace(outcome="not_found" if native is None else "cancelled", cron=native)

    async def list_instance_crons_async(self, run_id, metadata):
        self.calls.append(("cron_list",))
        return list(self.crons.values())

    async def set_instance_timer_async(
        self, run_id, metadata, key, delay_ms, content, step_key, thread_id
    ):
        import json
        from types import SimpleNamespace

        self.calls.append(("timer_set", key, delay_ms, json.loads(content), thread_id))
        if self.timer_error is not None:
            error, self.timer_error = self.timer_error, None
            raise error
        native = SimpleNamespace(
            timer_id=f"timer-{len(self.calls)}", key=key, state="pending", due_at_ns=delay_ms,
            thread_id=thread_id, content=content, set_at_ns=0, set_by_run_id=run_id,
            event_id=None, taken_by_run_id=None,
        )
        self.timers[key] = native
        return native


class FakeStateWorker:
    """A native worker whose instance-state calls go to a ``FakeStateEngine``,
    whose cron and timer calls go to the engine's ``schedules`` when it has
    them, and whose other event calls do nothing."""

    def __init__(self, engine: FakeStateEngine) -> None:
        self.engine = engine
        self.change_instance_state_async = engine.change_instance_state_async
        self.read_instance_state_async = engine.read_instance_state_async
        self.keep_instance_state_reads_async = engine.keep_instance_state_reads_async
        self.instance_state_history_async = engine.instance_state_history_async

    def __getattr__(self, name):
        schedules = getattr(self.engine, "schedules", None)
        if schedules is not None and hasattr(schedules, name):
            return getattr(schedules, name)
        if name.endswith("_async"):

            async def ignored(*_args, **_kwargs):
                return None

            return ignored
        return lambda *_args, **_kwargs: None


@pytest.fixture
def state_engine() -> FakeStateEngine:
    return FakeStateEngine()


@pytest.fixture
def schedules(state_engine) -> "FakeSchedules":
    """Give the fake worker crons and timers, and return them."""
    state_engine.schedules = FakeSchedules()
    return state_engine.schedules


@pytest.fixture
def instance_context(state_engine):
    """Make a context for a run of a keyed agent's instance, as the worker
    makes it: ``stamped`` says whether the runtime's leader stamped the run's
    metadata ``instance_state=durable``. Each call is a new attempt."""
    from agnt5.agent import AgentContext

    def make(
        *,
        stamped: bool = True,
        run_id: str = "61676e35-0100-8000-8000-0000000000a1",
        agent_name: str = "support",
        **metadata: str,
    ) -> AgentContext:
        trace = {
            "project_id": "project",
            "dispatch_mode": "pull",
            "worker_session_id": "session-1",
            "lease_id": "lease-7",
            "component_name": agent_name,
            **metadata,
        }
        if stamped:
            trace["instance_state"] = "durable"
        return AgentContext(
            run_id=run_id,
            agent_name=agent_name,
            worker=FakeStateWorker(state_engine),
            trace_metadata=trace,
        )

    return make


# -- Keyed agents' file memory ------------------------------------------------


class ScriptedMemoryModel:
    """A model that answers each call from a script of tool calls, then with
    text, and keeps every request it got. Built lazily so the conftest
    imports nothing from the SDK at collection time."""

    def __new__(cls, tool_calls=None, *, final_text="done"):
        from agnt5.lm import GenerateResponse, LanguageModel, TokenUsage

        class _Scripted(LanguageModel):
            def __init__(self) -> None:
                self.tool_calls = list(tool_calls or [])
                self.requests = []

            async def generate(self, request):
                self.requests.append(request)
                calls = self.tool_calls.pop(0) if self.tool_calls else None
                return GenerateResponse(
                    text=final_text if calls is None else "",
                    tool_calls=calls,
                    usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
                )

            async def stream(self, request):  # pragma: no cover - generate is used
                raise NotImplementedError
                yield

        return _Scripted()


@pytest.fixture
def scripted_model():
    """Make a model that answers from a script of tool calls, then with text."""
    return ScriptedMemoryModel


@pytest.fixture
def instance_turn(instance_context):
    """Run code as an instance run of a keyed agent: the worker's instance
    turn is entered for the context's run and thread, as the executor does
    for a run that carries inbox items, and left afterwards."""
    import contextlib

    from agnt5.agent.instance_tools import current_instance_turn, enter_instance_turn

    @contextlib.contextmanager
    def enter(
        *, thread_id: str = "thread-1", stamped: bool = True, items=(), **context_options
    ):
        ctx = instance_context(stamped=stamped, **context_options)
        token = enter_instance_turn(ctx.run_id, thread_id, items=items)
        try:
            yield ctx
        finally:
            current_instance_turn.reset(token)

    return enter


class ReplayActivations:
    """An activation transport that keeps each completed step's output and
    replays it on the next begin, as the runtime answers a later attempt."""

    def __init__(self):
        self.outputs = {}
        self.begun = []

    async def begin(self, request):
        from agnt5.activation import ActivationDecision, ActivationDecisionKind, activation_id

        aid = activation_id(
            request.project_id,
            request.run_id,
            request.parent_activation_id,
            request.kind,
            request.stable_key,
        )
        self.begun.append(request.stable_key)
        if aid in self.outputs:
            return ActivationDecision(
                kind=ActivationDecisionKind.REPLAY,
                activation_id=aid,
                attempt=1,
                accepted_journal_offset=2,
                replay_output=self.outputs[aid],
            )
        return ActivationDecision(
            kind=ActivationDecisionKind.EXECUTE,
            activation_id=aid,
            attempt=1,
            accepted_journal_offset=1,
            fence_token=b"fence",
        )

    async def complete(self, **request):
        from agnt5.activation import ActivationCompletionReceipt

        self.outputs[request["activation_id"]] = request["output"]
        return ActivationCompletionReceipt(
            activation_id=request["activation_id"],
            attempt=request["attempt"],
            accepted_journal_offset=2,
        )

    async def fail(self, **request):
        from agnt5.activation import ActivationFailureReceipt

        return ActivationFailureReceipt(
            activation_id=request["activation_id"],
            attempt=request["attempt"],
            accepted_journal_offset=2,
            status="FAILED",
        )


@pytest.fixture
def replay_activations():
    return ReplayActivations()


@pytest.fixture
def durable_instance_turn(instance_turn, replay_activations):
    """An instance run whose steps are recorded: each entry is a new attempt
    of the same run, and steps the earlier attempts completed replay."""
    import base64
    import contextlib

    from agnt5.activation import ActivationClient

    @contextlib.contextmanager
    def enter(**options):
        with instance_turn(
            durable_activation_v1="true",
            activation_artifact_sha256=base64.b64encode(b"a" * 32).decode(),
            activation_definition_version="v1",
            **options,
        ) as ctx:
            ctx._activation_client = ActivationClient(replay_activations)
            yield ctx

    return enter


@pytest.fixture
def fake_rust_lm():
    """Make the native model client a test's ``generate`` fake stands in
    for, streaming too: ``stream_iter`` answers with the same response as one
    completion chunk, as a provider does that streams it in one piece."""
    from types import SimpleNamespace

    def make(generate):
        async def stream_iter(**kwargs):
            response = await generate(**kwargs)
            yield SimpleNamespace(
                chunk_type="completed",
                block_type=None,
                index=0,
                text=response.text,
                model=kwargs.get("model"),
                usage=response.usage,
                finish_reason=response.finish_reason,
                tool_calls=response.tool_calls,
                citations=[citation.to_dict() for citation in response.citations or []],
            )

        return SimpleNamespace(generate=generate, stream_iter=stream_iter)

    return make
