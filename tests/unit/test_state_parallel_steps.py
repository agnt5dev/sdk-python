"""Steps side by side that edit what the workflow also writes to.

A step's record has the whole value of a key. An edit in place by one of several
steps that overlap can't be told from the workflow's own beside them, so a record
that had it would also carry, or take back, what the workflow wrote.
"""

import asyncio
import json
from dataclasses import dataclass
from datetime import datetime

import pytest

from agnt5 import Agent, step, tool
from agnt5.exceptions import StateLoadError
from agnt5.lm import GenerateResponse

from .test_agent_parallel_tools import reply_with
from .test_state_after_lost_worker import (
    Runtime,
    Scripted,
    after_sleep,
    base,  # noqa: F401 - a fixture
    dies_once,
    dispatch,
    journal,  # noqa: F401 - a fixture
    lose_worker,
    output,
    resume,
)
from .test_state_held_objects import without_recovery

TIMES = {
    "equal": (0.01, 0.01, 0.01),
    "close": (0.01, 0.011, 0.012),
    "staggered": (0.01, 0.03, 0.05),
    "reversed": (0.05, 0.03, 0.01),
}


class SlowRuntime(Runtime):
    """Its answers about a step take different times, as those of a real one do."""

    def __init__(self, answers):
        super().__init__()
        self._answers = answers

    async def begin(self, request):
        for name, seconds in self._answers.items():
            if name in request.stable_key:
                await asyncio.sleep(seconds)
        return await super().begin(request)

    async def complete(self, **request):
        if self._answers:
            await asyncio.sleep(0.005)
        return await super().complete(**request)


ANSWERS = {
    "at once": {},
    "in order": {"fetch-a": 0.001, "fetch-b": 0.004, "fetch-c": 0.007},
    "in reverse": {"fetch-a": 0.007, "fetch-b": 0.004, "fetch-c": 0.001},
}


async def moved(base, journal, handler, how, answers="at once"):  # noqa: F811
    """The run's output after it moved to another worker, by ``how``.

    ``handler`` gets the context and what to wait for before it returns.
    """
    ship = dies_once()

    async def workflow(ctx):
        async def moves():
            if how == "question":
                await ctx.wait_for_user("Go?")
            elif how == "sleep":
                await ctx.sleep(1, name="wait")
            else:
                await ctx.step("ship", ship, key="ship")

        return await handler(ctx, moves)

    runtime = SlowRuntime(ANSWERS[answers])
    journal.clear()
    if how == "lost worker":
        await lose_worker(runtime, base, workflow)
        finished = await dispatch(runtime, base, workflow)
    elif how == "question":
        paused = await dispatch(runtime, base, workflow)
        finished, _ = await resume(runtime, base, paused, workflow)
    else:
        slept = await dispatch(runtime, base, workflow)
        finished = await dispatch(runtime, after_sleep(base, slept, "sleep:wait"), workflow)
    return output(finished, journal)


@pytest.mark.parametrize("how", ["question", "sleep", "lost worker"])
@pytest.mark.parametrize("times", TIMES)
@pytest.mark.parametrize("answers", ANSWERS)
async def test_results_the_workflow_notes_beside_steps_that_edit_stay(  # noqa: F811
    base,  # noqa: F811
    journal,  # noqa: F811
    times,
    answers,
    how,
):
    async def handler(ctx, moves):
        ctx.state.set("job", {"status": {}, "results": {}})

        async def one(name, seconds):
            async def fetch():
                ctx.state.get("job")["status"][name] = "running"
                await asyncio.sleep(seconds)
                ctx.state.get("job")["status"][name] = "done"
                return f"{name}1"

            result = await ctx.step(f"fetch-{name}", fetch, key=f"fetch-{name}")
            ctx.state.get("job")["results"][name] = result

        await asyncio.gather(*(one(name, wait) for name, wait in zip("abc", TIMES[times])))
        await moves()
        return ctx.state.get("job")["results"]

    wanted = {"a": "a1", "b": "b1", "c": "c1"}
    assert await moved(without_recovery(base), journal, handler, how, answers) == wanted
    assert await moved(base, journal, handler, how, answers) == wanted


@pytest.mark.parametrize("how", ["question", "sleep", "lost worker"])
@pytest.mark.parametrize("times", TIMES)
@pytest.mark.parametrize("answers", ANSWERS)
async def test_results_added_beside_steps_that_only_read_are_there_once(  # noqa: F811
    base,  # noqa: F811
    journal,  # noqa: F811
    times,
    answers,
    how,
):
    async def handler(ctx, moves):
        ctx.state.set("job", {"results": []})

        async def one(name, seconds):
            async def fetch():
                assert ctx.state.get("job") is not None
                await asyncio.sleep(seconds)
                return f"{name}1"

            result = await ctx.step(f"fetch-{name}", fetch, key=f"fetch-{name}")
            ctx.state.get("job")["results"].append(result)

        await asyncio.gather(*(one(name, wait) for name, wait in zip("abc", TIMES[times])))
        await moves()
        return sorted(ctx.state.get("job")["results"])

    wanted = ["a1", "b1", "c1"]
    assert await moved(without_recovery(base), journal, handler, how, answers) == wanted
    assert await moved(base, journal, handler, how, answers) == wanted


async def copies_a_list(ctx, step_of, times):
    """A step adds to a copy of the list that the workflow adds results to."""
    ctx.state.set("rows", [])

    def copy():
        ctx.state.set("rows", [*ctx.state.get("rows"), "step-b"])

    async def one(name, seconds):
        result = await step_of(name, seconds, copy if name == "b" else None)
        ctx.state.get("rows").append(result)

    await asyncio.gather(*(one(name, wait) for name, wait in zip("abc", times)))
    return lambda: sorted(ctx.state.get("rows"))


async def copies_a_dict(ctx, step_of, times):
    ctx.state.set("job", {"results": []})

    def copy():
        ctx.state.set("job", {**ctx.state.get("job"), "checked": True})

    async def one(name, seconds):
        result = await step_of(name, seconds, copy if name == "b" else None)
        ctx.state.get("job")[name] = result
        ctx.state.get("job")["results"].append(result)

    await asyncio.gather(*(one(name, wait) for name, wait in zip("abc", times)))
    return lambda: {**ctx.state.get("job"), "results": sorted(ctx.state.get("job")["results"])}


async def copies_what_it_held(ctx, step_of, times):
    """The step has the dict from a variable, and doesn't read the key."""
    job = {"results": []}
    ctx.state.set("job", job)

    def copy():
        ctx.state.set("job", {**job, "checked": True})

    async def one(name, seconds):
        result = await step_of(name, seconds, copy if name == "b" else None)
        ctx.state.get("job")["results"].append(result)

    await asyncio.gather(*(one(name, wait) for name, wait in zip("abc", times)))
    return lambda: sorted(ctx.state.get("job")["results"])


async def sets_without_reading(ctx, step_of, times):
    """The list is from a variable, which has what the workflow added so far."""
    rows = ["old"]
    ctx.state.set("rows", rows)

    async def one(name, seconds):
        change = (lambda: ctx.state.set("rows", [*rows, "step-b"])) if name == "b" else None
        result = await step_of(name, seconds, change)
        ctx.state.get("rows").append(result)

    await asyncio.gather(*(one(name, wait) for name, wait in zip("abc", times)))
    return lambda: sorted(ctx.state.get("rows"))


async def wraps_what_it_found(ctx, step_of, times):
    """A list becomes a dict that has it."""
    rows = []
    ctx.state.set("rows", rows)

    async def one(name, seconds):
        change = (lambda: ctx.state.set("rows", {"rows": rows})) if name == "b" else None
        rows.append(await step_of(name, seconds, change))

    await asyncio.gather(*(one(name, wait) for name, wait in zip("abc", times)))

    def found():
        value = ctx.state.get("rows")
        return sorted(value["rows"] if isinstance(value, dict) else value)

    return found


async def copies_rows_that_move(ctx, step_of, times):
    """Another step puts a row in front of those that the copy takes over."""
    ctx.state.set("rows", [{"id": "old"}])
    first = step_of("a", times[0], lambda: ctx.state.get("rows").insert(0, {"id": "new"}))
    second = step_of("b", times[1], lambda: ctx.state.set("rows", [*ctx.state.get("rows")]))
    await asyncio.gather(first, second)
    return lambda: [row["id"] for row in ctx.state.get("rows")]


@pytest.mark.parametrize("how", ["question", "sleep", "lost worker"])
@pytest.mark.parametrize("answers", ANSWERS)
@pytest.mark.parametrize("times", TIMES)
@pytest.mark.parametrize(
    "copies",
    [
        copies_a_list,
        copies_a_dict,
        copies_what_it_held,
        copies_rows_that_move,
        sets_without_reading,
        wraps_what_it_found,
    ],
)
async def test_a_step_that_sets_a_copy_beside_others_undoes_nothing(  # noqa: F811
    base,  # noqa: F811
    journal,  # noqa: F811
    copies,
    times,
    answers,
    how,
):
    async def handler(ctx, moves):
        def step_of(name, seconds, change):
            async def fetch():
                await asyncio.sleep(seconds)
                if change is not None:
                    change()
                return f"{name}1"

            return ctx.step(f"fetch-{name}", fetch, key=f"fetch-{name}")

        found = await copies(ctx, step_of, TIMES[times])
        await moves()
        return found()

    wanted = await moved(without_recovery(base), journal, handler, how, answers)
    assert await moved(base, journal, handler, how, answers) == wanted


@pytest.mark.parametrize("answers", ANSWERS)
async def test_what_a_step_sets_beside_others_replaces_nothing_the_workflow_sets(  # noqa: F811
    base,  # noqa: F811
    journal,  # noqa: F811
    answers,
):
    """No record says it. Only the key that the workflow doesn't set again has it, from the pause."""

    async def handler(ctx, moves):
        ctx.state.set("unread", "old")
        ctx.state.set("status", "new")
        ctx.state.set("plan", ["old"])

        async def write():
            await asyncio.sleep(0.01)
            ctx.state.set("unread", ["of the step"])
            ctx.state.set("found", [*(ctx.state.get("found") or []), "first"])
            if ctx.state.get("status") == "new":
                ctx.state.set("status", "checked")
            ctx.state.set("plan", " ".join(ctx.state.get("plan")))

        beside = ctx.step("fetch-a", lambda: asyncio.sleep(0.01), key="fetch-a")
        await asyncio.gather(ctx.step("fetch-b", write, key="fetch-b"), beside)
        await moves()
        return [ctx.state.get(key) for key in ("unread", "found", "status", "plan")]

    for how, found in (("question", ["first"]), ("lost worker", None)):
        wanted = ["old", found, "new", ["old"]]
        assert await moved(base, journal, handler, how, answers) == wanted
        assert await moved(without_recovery(base), journal, handler, how, answers) == wanted


async def test_a_step_around_steps_side_by_side_keeps_what_they_edited(base, journal):  # noqa: F811
    async def handler(ctx, moves):
        ctx.state.set("log", [])

        async def outer():
            await asyncio.gather(
                *(
                    ctx.step(name, lambda name=name: ctx.state.get("log").append(name), key=name)
                    for name in "ab"
                )
            )

        await ctx.step("outer", outer, key="outer")
        await moves()
        return sorted(ctx.state.get("log"))

    assert await moved(base, journal, handler, "lost worker", "in order") == ["a", "b"]


async def test_what_steps_side_by_side_edit_is_there_if_a_pause_saved_it(base, journal):  # noqa: F811
    async def handler(ctx, moves):
        await ctx.step("first", lambda: ctx.state.set("log", []), key="first")

        def add(name):
            return lambda: ctx.state.get("log").append(name)

        await asyncio.gather(*(ctx.step(name, add(name), key=name) for name in "ab"))
        await moves()
        return sorted(ctx.state.get("log"))

    for answers in ANSWERS:
        assert await moved(base, journal, handler, "question", answers) == ["a", "b"]
        assert await moved(base, journal, handler, "sleep", answers) == ["a", "b"]


async def test_a_step_that_once_ran_beside_another_records_no_edit_of_a_later_try(base, journal):  # noqa: F811
    """What it finds then can have the workflow's edits from the first try."""

    async def handler(ctx, moves):
        ctx.state.set("job", {"results": [], "tries": 0})
        tries = []

        @step(name="flaky", retries=3)
        async def flaky():
            ctx.state.get("job")["tries"] += 1
            tries.append(1)
            await asyncio.sleep(0.01)
            if len(tries) == 1:
                raise ConnectionError("again")
            return "flaky1"

        async def one(call):
            result = await call
            ctx.state.get("job")["results"].append(result)

        quick = ctx.step("quick", lambda: "quick1", key="quick")
        await asyncio.gather(one(ctx.step(flaky)), one(quick))
        await moves()
        return sorted(ctx.state.get("job")["results"])

    for how in ("question", "sleep", "lost worker"):
        wanted = await moved(without_recovery(base), journal, handler, how, "in order")
        assert wanted == ["flaky1", "quick1"]
        assert await moved(base, journal, handler, how, "in order") == wanted


@dataclass
class Report:
    added: int = 0
    approved: bool = False


@pytest.mark.parametrize("how", ["sleep", "lost worker"])
@pytest.mark.parametrize("inside", [False, True])
async def test_an_object_that_isnt_json_stays_when_the_run_sets_it_again(  # noqa: F811
    base,  # noqa: F811
    journal,  # noqa: F811
    caplog,
    inside,
    how,
):
    """Also as an entry of a dict. A question can't save either, with or without this."""

    async def handler(ctx, moves):
        report = {"due": datetime(2026, 1, 2), "added": 0} if inside else Report()
        ctx.state.set("report", report)

        def add():
            value = ctx.state.get("report")
            if inside:
                value["added"] = 1
            else:
                value.added = 1

        await ctx.step("add", add, key="add")
        await moves()
        now = ctx.state.get("report")
        if inside:
            report["approved"] = True
            return [now is report, now["due"] == datetime(2026, 1, 2), now["approved"]]
        report.approved = True
        return [now is report, now.approved]

    wanted = await moved(without_recovery(base), journal, handler, how)
    assert all(wanted)
    assert await moved(base, journal, handler, how) == wanted
    warned = [text for text in caplog.messages if "is missing" in text]
    assert warned and "report" not in " ".join(warned)


def rows():
    return [{"id": 10_000 + n, "t": "text"} for n in range(1_800)]


@pytest.mark.parametrize("how", ["sorted", "one more in front", "a copy"])
async def test_many_small_rows_that_fit_come_back(base, journal, how):  # noqa: F811
    """Where each row was doesn't fit beside them, but the rows do."""

    async def handler(ctx, moves):
        ctx.state.set("rows", rows())

        def change():
            found = ctx.state.get("rows")
            if how == "sorted":
                found.sort(key=lambda row: -row["id"])
            elif how == "one more in front":
                found.insert(0, {"id": 1, "t": "text"})
            else:
                ctx.state.set("rows", found[::-1])

        await ctx.step("change", change, key="change")
        await moves()
        found = ctx.state.get("rows")
        return [len(found), found[0]["id"]]

    assert 40_000 < len(json.dumps(rows(), separators=(",", ":"))) < 60_000
    wanted = [1_801, 1] if how == "one more in front" else [1_800, 11_799]
    assert await moved(base, journal, handler, "lost worker") == wanted


class Lazy(dict):
    """Loads its entries when they are read, and can't any more."""

    def _fails(self, *_):
        raise LookupError("closed")

    __iter__ = items = values = keys = __len__ = __reduce_ex__ = _fails


@pytest.mark.parametrize("nested", [False, True])
async def test_a_value_whose_own_code_fails_doesnt_fail_the_step(base, journal, caplog, nested):  # noqa: F811
    async def handler(ctx):
        lazy = Lazy(a=1)
        ctx.state.set("lazy", [lazy] if nested else lazy)
        ctx.state.set("count", [])

        def add():
            ctx.state.get("lazy")
            ctx.state.get("count").append(1)

        await ctx.step("one", add, key="one")
        await ctx.step("two", add, key="two")
        return len(ctx.state.get("count"))

    assert output(await dispatch(Runtime(), base, handler), journal) == 2
    assert len([text for text in caplog.messages if "can't be compared" in text]) == 1
    assert "lazy" not in caplog.text


@pytest.fixture(autouse=True)
def warns_again(monkeypatch):
    monkeypatch.setattr("agnt5._held_values._warned", set())


@pytest.mark.parametrize("how", ["question", "sleep", "lost worker"])
@pytest.mark.parametrize("answers", ANSWERS)
@pytest.mark.parametrize("times", TIMES)
@pytest.mark.parametrize("first", ["adds", "sets", "sets what is large", "clears", "deletes"])
async def test_a_value_built_from_the_saved_one_keeps_what_that_has(  # noqa: F811
    base,  # noqa: F811
    journal,  # noqa: F811
    first,
    times,
    answers,
    how,
):
    """The workflow fills in defaults at its start, on each worker. Without a pause
    that saved the edits side by side, it goes on with only those, as it does without
    recorded changes."""

    async def handler(ctx, moves):
        ctx.state.set("doc", {"items": [], **(ctx.state.get("doc") or {})})

        def start():
            if first == "adds":
                ctx.state.get("doc")["items"].append("first")
                return
            if first == "clears":
                ctx.state.clear()
            size = 70_000 if first == "sets what is large" else 1
            ctx.state.set("doc", {"items": ["first"], "text": "x" * size})

        if first == "deletes":
            await ctx.step("delete", lambda: ctx.state.delete("doc"), key="delete")
        await ctx.step("first", start, key="first")

        async def one(name, seconds):
            async def add():
                await asyncio.sleep(seconds)
                ctx.state.get("doc")["items"].append(name)

            await ctx.step(f"fetch-{name}", add, key=f"fetch-{name}")

        await asyncio.gather(*(one(name, wait) for name, wait in zip("ab", TIMES[times])))
        await moves()
        return sorted(ctx.state.get("doc")["items"])

    wanted = [] if how == "lost worker" else ["a", "b", "first"]
    assert await moved(without_recovery(base), journal, handler, how, answers) == wanted
    assert await moved(base, journal, handler, how, answers) == wanted


@pytest.mark.parametrize("answers", ANSWERS)
@pytest.mark.parametrize("clears", ["itself", "in a step", "in a step, then is tried again"])
@pytest.mark.parametrize("beside", [False, True])
async def test_what_a_step_sets_after_a_clear_is_recorded_with_it(  # noqa: F811
    base,  # noqa: F811
    journal,  # noqa: F811
    beside,
    clears,
    answers,
):
    """The record has the clear, so without the value the key would be gone. Beside
    another step it has neither."""
    tries = []

    async def handler(ctx, moves):
        ctx.state.set("rows", ["old"])

        @step(name="replaces", retries=2)
        async def replaces():
            await asyncio.sleep(0.01)
            ctx.state.set("rows", ["first"])
            if clears == "itself":
                ctx.state.clear()
            else:
                await ctx.step("clear", ctx.state.clear, key="clear")
            ctx.state.set("rows", ["second"])
            tries.append(1)
            if clears.endswith("again") and len(tries) == 1:
                raise ValueError("once")

        async def other():
            await asyncio.sleep(0.03)
            return "done"

        steps = [ctx.step(replaces)]
        if beside:
            steps.append(ctx.step("other", other, key="other"))
        await asyncio.gather(*steps)
        await moves()
        return ctx.state.get("rows")

    wanted = ["old"] if beside else ["second"]
    assert await moved(base, journal, handler, "lost worker", answers) == wanted


@pytest.mark.parametrize("how", ["question", "sleep"])
@pytest.mark.parametrize("answers", ANSWERS)
async def test_a_copy_stays_saved_when_a_step_that_edited_the_old_list_ends_later(  # noqa: F811
    base,  # noqa: F811
    journal,  # noqa: F811
    answers,
    how,
):
    async def handler(ctx, moves):
        await ctx.step("make", lambda: ctx.state.set("rows", ["first"]), key="make")

        async def edits():
            await ctx.step("add", lambda: ctx.state.get("rows").append("a"), key="add")
            await asyncio.sleep(0.06)

        async def copies():
            await asyncio.sleep(0.03)
            ctx.state.set("rows", [*ctx.state.get("rows"), "b"])

        await asyncio.gather(
            ctx.step("edits", edits, key="edits"), ctx.step("copies", copies, key="copies")
        )
        await moves()
        return ctx.state.get("rows")

    wanted = ["first", "a", "b"]
    assert await moved(without_recovery(base), journal, handler, how, answers) == wanted
    assert await moved(base, journal, handler, how, answers) == wanted


@pytest.mark.parametrize("answers", ANSWERS)
@pytest.mark.parametrize("lost", [False, True], ids=["answered", "answered, then lost"])
@pytest.mark.parametrize("other", ["ends", "still runs"])
@pytest.mark.parametrize("change", ["edit", "copy", "edit, and the one that asks copies"])
async def test_a_question_inside_a_step_keeps_what_steps_beside_it_changed(  # noqa: F811
    base,  # noqa: F811
    journal,  # noqa: F811
    change,
    other,
    lost,
    answers,
):
    """The pause is saved while the step that asks is still open."""
    ship = dies_once() if lost else lambda: None

    async def handler(ctx):
        await ctx.step("make", lambda: ctx.state.set("rows", ["first"]), key="make")

        async def changes():
            await asyncio.sleep(0.005)
            if change == "copy":
                ctx.state.set("rows", [*ctx.state.get("rows"), "a"])
            else:
                ctx.state.get("rows").append("a")

        async def asks():
            await asyncio.sleep(0.03)
            if "copies" in change:
                ctx.state.set("rows", [*ctx.state.get("rows"), "b"])
            await ctx.wait_for_user("Go?")

        async def waits():
            await asyncio.sleep(0.06 if other == "still runs" else 0.001)

        await asyncio.gather(
            ctx.step("fetch-a", changes, key="fetch-a"),
            ctx.step("fetch-b", asks, key="fetch-b"),
            ctx.step("fetch-c", waits, key="fetch-c"),
        )
        await ctx.step("ship", ship, key="ship")
        return ctx.state.get("rows")

    async def played(metadata):
        runtime = SlowRuntime(ANSWERS[answers])
        journal.clear()
        paused = await dispatch(runtime, metadata, handler)
        resumed = {**metadata, **paused.metadata, "user_response": "yes"}
        if lost:
            await lose_worker(runtime, resumed, handler)
        return output(await dispatch(runtime, resumed, handler), journal)

    # The step that asked runs again from its start, so it adds its own again,
    # which nothing saved before the worker was lost.
    own = ["b"] * (1 if lost else 2) if "copies" in change else []
    if not lost:
        assert await played(without_recovery(base)) == ["first", "a", *own]
    assert await played(base) == ["first", "a", *own]


@pytest.mark.parametrize("how", ["question", "sleep"])
async def test_an_edit_stays_when_the_workflow_copied_it_while_steps_ran(base, journal, how):  # noqa: F811
    async def handler(ctx, moves):
        await ctx.step("make", lambda: ctx.state.set("rows", ["first"]), key="make")

        async def one(name, seconds):
            async def add():
                await asyncio.sleep(seconds)
                if name == "a":
                    ctx.state.get("rows").append(name)

            await ctx.step(name, add, key=name)
            ctx.state.set("rows", [*ctx.state.get("rows"), f"{name} done"])

        await asyncio.gather(one("a", 0.01), one("b", 0.03))
        await moves()
        return ctx.state.get("rows")

    assert "a" in (await moved(without_recovery(base), journal, handler, how))
    assert "a" in (await moved(base, journal, handler, how))


@pytest.mark.parametrize("value", [1, ["x"]], ids=["number", "list"])
@pytest.mark.parametrize("how", ["question", "sleep", "lost worker"])
@pytest.mark.parametrize("act", ["set", "delete"])
@pytest.mark.parametrize("beside", [False, True])
async def test_a_step_changes_a_dict_of_the_whole_state_that_was_handed_out_before(  # noqa: F811
    base,  # noqa: F811
    journal,  # noqa: F811
    beside,
    act,
    how,
    value,
):
    async def handler(ctx, moves):
        whole = ctx.state.to_dict()
        await ctx.step("one", lambda: ctx.state.set("n", value), key="one")

        async def two():
            if act == "set":
                whole["n"] = 2
            else:
                del whole["n"]
            await asyncio.sleep(0.005)

        steps = [ctx.step("two", two, key="two")]
        if beside:
            steps.append(ctx.step("other", lambda: asyncio.sleep(0.01), key="other"))
        await asyncio.gather(*steps)
        await moves()
        return ctx.state.get("n")

    wanted = 2 if act == "set" else None
    if how == "lost worker":
        # Side by side, no record says what changed, and nothing saved it.
        wanted = None if beside else wanted
    else:
        assert await moved(without_recovery(base), journal, handler, how) == wanted
    assert await moved(base, journal, handler, how) == wanted


@pytest.mark.parametrize("how", ["question", "sleep", "lost worker"])
async def test_what_the_workflow_counts_in_such_a_dict_beside_steps_isnt_counted_twice(  # noqa: F811
    base,  # noqa: F811
    journal,  # noqa: F811
    how,
):
    async def handler(ctx, moves):
        ctx.state.set("done", 0)
        whole = ctx.state.to_dict()

        async def one(name, seconds):
            await ctx.step(name, lambda: asyncio.sleep(seconds), key=name)
            whole["done"] += 1

        await asyncio.gather(one("a", 0.01), one("b", 0.02), one("c", 0.03))
        await moves()
        return ctx.state.get("done")

    assert await moved(base, journal, handler, how) == 3


class SlowToRecord(Runtime):
    """It takes a while to answer that it has a step's record."""

    async def complete(self, **request):
        await asyncio.sleep(0.04)
        return await super().complete(**request)


@pytest.mark.parametrize("how", ["question", "sleep"])
@pytest.mark.parametrize("seconds", [0, 0.01, 0.06], ids=["at once", "before the answer", "after"])
@pytest.mark.parametrize("act", ["set", "edit"])
async def test_late_work_that_ends_while_the_record_is_on_its_way_stays(  # noqa: F811
    base,  # noqa: F811
    journal,  # noqa: F811
    act,
    seconds,
    how,
):
    async def handler(ctx):
        left = []

        async def late():
            await asyncio.sleep(seconds)
            if act == "set":
                ctx.state.set("log", ["checked"])
            else:
                ctx.state.get("log").append("checked")

        async def streams():
            ctx.state.set("log", ["streaming"])
            left.append(asyncio.create_task(late()))

        await ctx.step("streams", streams, key="streams")
        if left:
            await left[0]
        if how == "sleep":
            await ctx.sleep(1, name="wait")
        else:
            await ctx.wait_for_user("Go?")
        return ctx.state.get("log")

    runtime = SlowToRecord()
    paused = await dispatch(runtime, base, handler)
    if how == "sleep":
        finished = await dispatch(runtime, after_sleep(base, paused, "sleep:wait"), handler)
    else:
        finished, _ = await resume(runtime, base, paused, handler)
    wanted = ["checked"] if act == "set" else ["streaming", "checked"]
    assert output(finished, journal) == wanted


async def test_a_large_value_that_is_lost_stays_lost_beside_other_steps(base, journal):  # noqa: F811
    """Reading it has to fail, and not find nothing."""
    ship = dies_once()

    async def handler(ctx):
        ctx.state.set("doc", {"text": "x" * 70_000, "rows": []})

        async def edits():
            await asyncio.sleep(0.03)  # So that the step inside runs alone.
            await ctx.step("inner", lambda: ctx.state.get("doc")["rows"].append("a"), key="inner")
            await ctx.step("ship", ship, key="ship")

        await asyncio.gather(
            ctx.step("other", lambda: None, key="other"), ctx.step("edits", edits, key="edits")
        )
        try:
            return ctx.state.get("doc")
        except StateLoadError:
            return "lost"

    runtime = SlowRuntime({"other": 0.01})
    await lose_worker(runtime, base, handler)
    assert output(await dispatch(runtime, base, handler), journal) == "lost"


@pytest.mark.parametrize("how", ["question", "sleep", "lost worker"])
async def test_tools_that_a_reply_runs_together_are_steps_side_by_side(base, journal, how):  # noqa: F811
    replies = [
        reply_with(("1", "search", {"query": "a"}), ("2", "search", {"query": "b"})),
        GenerateResponse(text="done"),
    ]
    model = Scripted(*replies, *replies)  # Asked again on the next worker.

    async def handler(ctx, moves):
        await ctx.step("make", lambda: ctx.state.set("found", ["first"]), key="make")

        @tool
        async def search(tool_ctx, query: str) -> str:
            """Search."""
            await asyncio.sleep(0.01)
            ctx.state.get("found").append(query)
            return query

        agent = Agent(
            name="finder",
            model=model,
            instructions="Find.",
            tools=[search],
        )
        await agent.run("Find", context=ctx)
        await moves()
        return sorted(ctx.state.get("found") or [])

    # Nothing saved what they changed before the worker was lost. What the step before them did
    # goes with it, as it does without recorded changes.
    wanted = [] if how == "lost worker" else ["a", "b", "first"]
    assert await moved(base, journal, handler, how) == wanted
