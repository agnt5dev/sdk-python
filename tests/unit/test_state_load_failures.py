"""A failed state read must never turn into an empty map that is saved back,
and a save must be checked against the version that was read.

These run against a fake of the Rust entity-state core, so they exercise the
same adapter path a worker uses, including the error strings the core and the
runtime return.
"""

import json

import pytest

from agnt5._state_adapter import StateAdapter
from agnt5.exceptions import StateConflictError, StateLoadError
from agnt5.memory import KVMemory, MemoryScope, WorkingMemory
from agnt5.state import StateManager


class FakeEntityCore:
    """Stands in for the Rust EntityStateManager.

    Saves follow the runtime's optimistic locking: version 0 means create, any
    other expected version must match the stored one.
    """

    def __init__(self):
        self.store = {}
        # Number of upcoming loads that time out; a timeout is usually brief,
        # so the load right after it succeeds.
        self.failing_loads = 0
        # Number of upcoming saves that fail for a reason other than a conflict.
        self.failing_saves = 0
        self.invalidated = []

    def put(self, entity_type, entity_key, scope, scope_id, state):
        key = (entity_type, entity_key, scope, scope_id)
        _, version = self.store.get(key, (b"", 0))
        self.store[key] = (json.dumps(state).encode(), version + 1)

    def get(self, entity_type, entity_key, scope, scope_id):
        data, _ = self.store.get((entity_type, entity_key, scope, scope_id), (b"", 0))
        return json.loads(data) if data else {}

    async def py_get_cached_or_load(self, entity_type, entity_key, scope, scope_id, route=""):
        if self.failing_loads:
            self.failing_loads -= 1
            raise RuntimeError("Operation timed out")
        return self.store.get((entity_type, entity_key, scope, scope_id), (b"", 0))

    async def py_save_state(
        self, entity_type, entity_key, state_json, expected_version, scope, scope_id, route=""
    ):
        if self.failing_saves:
            self.failing_saves -= 1
            raise RuntimeError("Operation timed out")
        key = (entity_type, entity_key, scope, scope_id)
        _, current = self.store.get(key, (b"", 0))
        if current != expected_version:
            raise RuntimeError(
                f"Platform error: version conflict: expected {expected_version}, current {current}"
            )
        self.store[key] = (bytes(state_json), current + 1)
        return current + 1

    async def py_invalidate_cache(self, entity_type, entity_key, scope, scope_id):
        self.invalidated.append((entity_type, entity_key, scope, scope_id))


SCOPE = "session"
SCOPE_ID = "sess-1"


def _state_manager(adapter):
    return StateManager(adapter, scope=SCOPE, scope_id=SCOPE_ID)


def _kv(adapter):
    return KVMemory(adapter, scope=MemoryScope.SESSION, scope_id=SCOPE_ID)


def _working(adapter):
    return WorkingMemory(adapter, scope=MemoryScope.SESSION, scope_id=SCOPE_ID)


# (factory, (entity_type, entity_key), write one key)
STORES = {
    "session_state": (_state_manager, ("state", "kv"), lambda s, k, v: s.set(k, v)),
    "kv_memory": (_kv, ("memory", "kv"), lambda s, k, v: s.set(k, v)),
    "working_memory": (_working, ("working_memory", "data"), lambda s, k, v: s.merge({k: v})),
}


@pytest.fixture
def core():
    return FakeEntityCore()


@pytest.fixture
def adapter(core):
    return StateAdapter(rust_core=core)


@pytest.mark.asyncio
async def test_adapter_load_state_raises_when_the_load_fails(core, adapter):
    core.failing_loads = 1

    with pytest.raises(StateLoadError) as excinfo:
        await adapter.load_state("state", "kv", scope=SCOPE, scope_id=SCOPE_ID)

    assert isinstance(excinfo.value, RuntimeError)


@pytest.mark.asyncio
@pytest.mark.parametrize("store_name", list(STORES))
async def test_load_timeout_does_not_overwrite_stored_state(store_name, core, adapter):
    factory, (entity_type, entity_key), write = STORES[store_name]
    core.put(entity_type, entity_key, SCOPE, SCOPE_ID, {"a": 1, "b": 2})
    store = factory(adapter)

    core.failing_loads = 1
    with pytest.raises(StateLoadError):
        await write(store, "c", 3)

    assert core.get(entity_type, entity_key, SCOPE, SCOPE_ID) == {"a": 1, "b": 2}

    # Once the store answers again the same object loads and writes normally.
    await write(store, "c", 3)
    assert core.get(entity_type, entity_key, SCOPE, SCOPE_ID) == {"a": 1, "b": 2, "c": 3}


@pytest.mark.asyncio
@pytest.mark.parametrize("store_name", list(STORES))
async def test_second_concurrent_writer_is_refused_not_lost(store_name, core, adapter):
    factory, (entity_type, entity_key), write = STORES[store_name]
    core.put(entity_type, entity_key, SCOPE, SCOPE_ID, {"base": 0})

    first = factory(adapter)
    second = factory(adapter)
    # Both writers read the same version before either writes.
    if store_name == "working_memory":
        await first.get()
        await second.get()
    else:
        await first.get("base")
        await second.get("base")

    await write(first, "from_first", 1)
    with pytest.raises(StateConflictError):
        await write(second, "from_second", 2)

    # The first writer's change survives the second writer's refused save.
    assert core.get(entity_type, entity_key, SCOPE, SCOPE_ID) == {"base": 0, "from_first": 1}

    # A retry reloads the current state and merges on top of it.
    await write(second, "from_second", 2)
    assert core.get(entity_type, entity_key, SCOPE, SCOPE_ID) == {
        "base": 0,
        "from_first": 1,
        "from_second": 2,
    }
    assert (entity_type, entity_key, SCOPE, SCOPE_ID) in core.invalidated


@pytest.mark.asyncio
async def test_successive_writes_from_one_writer_track_their_own_version(core, adapter):
    state = _state_manager(adapter)

    await state.set("a", 1)
    await state.set("b", 2)
    await state.delete("a")

    assert core.get("state", "kv", SCOPE, SCOPE_ID) == {"b": 2}


@pytest.mark.asyncio
@pytest.mark.parametrize("store_name", list(STORES))
async def test_failed_save_is_not_persisted_by_a_later_write(store_name, core, adapter):
    factory, (entity_type, entity_key), write = STORES[store_name]
    core.put(entity_type, entity_key, SCOPE, SCOPE_ID, {"a": 1})
    store = factory(adapter)

    core.failing_saves = 1
    with pytest.raises(RuntimeError):
        await write(store, "failed", 1)

    # The caller was told "failed" was not saved; an unrelated write must not save it.
    await write(store, "b", 2)
    assert core.get(entity_type, entity_key, SCOPE, SCOPE_ID) == {"a": 1, "b": 2}


@pytest.mark.asyncio
async def test_failed_native_conversation_read_raises(core, adapter):
    from agnt5.memory.conversation import ConversationAccessor

    async def list_messages_fails(*args, **kwargs):
        raise RuntimeError("Operation timed out")

    core.py_list_messages = list_messages_fails
    conversation = ConversationAccessor(adapter, session_id="sess-1")

    with pytest.raises(StateLoadError):
        await conversation.get_messages()


@pytest.mark.asyncio
async def test_conversation_calls_pass_the_run_that_makes_them(core, adapter):
    from agnt5._state_adapter import _state_request_route_ctx

    routes = {}

    def record(name, answer):
        async def call(*args):
            routes[name] = args[-1]
            return answer

        setattr(core, name, call)

    record("py_create_session", "sess-1")
    record("py_send_message", "msg-1")
    record("py_list_messages", [])

    token = _state_request_route_ctx.set("run-1")
    try:
        await adapter.create_session("sess-1", "assistant")
        await adapter.send_message("sess-1", "user", b"{}")
        await adapter.list_messages("sess-1")
    finally:
        _state_request_route_ctx.reset(token)

    assert routes == {
        "py_create_session": "run-1",
        "py_send_message": "run-1",
        "py_list_messages": "run-1",
    }


@pytest.mark.asyncio
async def test_failed_agent_history_read_raises(core, adapter):
    from agnt5.agent import AgentContext

    ctx = AgentContext(
        run_id="run-1", agent_name="assistant", session_id="sess-1", state_manager=adapter
    )
    core.failing_loads = 1

    with pytest.raises(StateLoadError):
        await ctx.get_conversation_history()


@pytest.mark.asyncio
async def test_standalone_history_comes_from_entity_storage_without_the_network(
    core, adapter, monkeypatch
):
    import httpx

    from agnt5.agent import AgentContext

    def no_network(*args, **kwargs):
        raise AssertionError("history must not be read over HTTP")

    monkeypatch.setattr(httpx, "AsyncClient", no_network)
    core.put(
        "AgentSession",
        "agent:assistant:sess-1",
        "session",
        "sess-1",
        {"messages": [{"role": "user", "content": "stored"}]},
    )
    ctx = AgentContext(
        run_id="run-1", agent_name="assistant", session_id="sess-1", state_manager=adapter
    )

    history = await ctx.get_conversation_history()
    assert [m.content for m in history] == ["stored"]


@pytest.mark.parametrize("raw", ["{not json", "[1, 2]"])
def test_malformed_dispatched_workflow_state_raises(raw):
    from agnt5.worker._executors import _parse_workflow_state

    with pytest.raises(StateLoadError):
        _parse_workflow_state(raw)


def test_malformed_durable_sleep_continuation_raises():
    from types import SimpleNamespace

    from agnt5.worker._executors import _workflow_dispatch_metadata

    request = SimpleNamespace(metadata={"continuation_b64": "!!not base64 json!!"})
    with pytest.raises(StateLoadError):
        _workflow_dispatch_metadata(request)
