"""Lists and dicts in ``ctx.state`` that code holds on to and edits in place.

A run that skips a finished step must not lose what it keeps without recorded
changes: an edit made through an object the code already holds, or one that a
step running beside it made.
"""

import asyncio
from dataclasses import dataclass
from datetime import datetime
from typing import NamedTuple

import pytest
from pydantic import BaseModel

from agnt5 import step
from agnt5.agent import Agent

from .test_state_after_lost_worker import (
    Runtime,
    after_sleep,
    base,  # noqa: F401 - a fixture
    dispatch,
    journal,  # noqa: F401 - a fixture
    output,
    resume,
    streaming_provider,
)


def without_recovery(base):  # noqa: F811
    return {key: value for key, value in base.items() if key != "activation_replay_evidence_v1"}


async def after_answer(base, journal, handler):  # noqa: F811
    """The run's output once its question is answered on another worker."""
    runtime = Runtime()
    paused = await dispatch(runtime, base, handler)
    assert paused.event_type.endswith(".paused"), paused.event_type
    finished, metadata = await resume(runtime, base, paused, handler)
    return output(finished, journal)


async def test_an_edit_through_a_held_dict_stays_when_the_step_is_tried_again(base, journal):  # noqa: F811
    tries = []

    async def handler(ctx):
        ctx.state.set("log", {"ok": []})

        @step(name="outer", retries=2)
        async def outer():
            log = ctx.state.get("log")

            def fetch():
                ctx.state.get("log")["fetched"] = True

            await ctx.step("fetch", fetch, key="fetch")
            tries.append(1)
            if len(tries) == 1:
                raise ConnectionError("again")
            log["approved"] = True

        await ctx.step(outer)
        return ctx.state.get("log")

    assert output(await dispatch(Runtime(), base, handler), journal) == {
        "ok": [],
        "fetched": True,
        "approved": True,
    }


async def test_an_edit_through_a_held_dict_stays_after_an_answer(base, journal):  # noqa: F811
    async def handler(ctx):
        report = {"items": []}
        ctx.state.set("log", report)
        await ctx.step("add", lambda: ctx.state.get("log")["items"].append("one"), key="add")
        await ctx.wait_for_user("Go?")
        report["approved"] = True
        return ctx.state.get("log")

    assert await after_answer(base, journal, handler) == {"items": ["one"], "approved": True}


async def test_known_limit_an_edit_between_a_step_and_a_question_hides_the_steps_change(
    base,  # noqa: F811
    journal,  # noqa: F811
):
    """The saved state has both, and the workflow makes its edit again. So it gets what it has
    without recorded changes."""

    async def handler(ctx):
        report = {"items": []}
        ctx.state.set("log", report)
        await ctx.step("add", lambda: ctx.state.get("log")["items"].append("one"), key="add")
        report["approved"] = True
        await ctx.wait_for_user("Go?")
        return ctx.state.get("log")

    left = {"items": [], "approved": True}
    assert await after_answer(base, journal, handler) == left
    assert await after_answer(without_recovery(base), journal, handler) == left


async def test_known_limit_edits_in_a_list_that_two_steps_changed_are_missing_after_a_question(
    base,  # noqa: F811
    journal,  # noqa: F811
):
    """Only the second step puts the saved value back, and the list isn't as that step found it:
    it lacks the first one's entry. So it could be another list."""

    async def handler(ctx):
        items = []
        ctx.state.set("log", {"items": items})
        await ctx.step("first", lambda: items.append("first"), key="first")
        await ctx.step("second", lambda: items.append("second"), key="second")
        await ctx.wait_for_user("Go?")
        items.append("workflow")
        return ctx.state.get("log")

    left = {"items": ["first", "second"]}
    assert await after_answer(base, journal, handler) == left
    left = {"items": ["workflow"]}
    assert await after_answer(without_recovery(base), journal, handler) == left


async def test_an_object_that_a_step_replaced_gets_no_edits_of_the_new_one(base, journal):  # noqa: F811
    async def handler(ctx):
        first = {"id": 1}
        ctx.state.set("order", first)
        await ctx.step("replace", lambda: ctx.state.set("order", {"id": 2}), key="replace")
        await ctx.step("pay", lambda: ctx.state.get("order").update(paid=True), key="pay")
        await ctx.wait_for_user("Go?")
        first["cancelled"] = True
        return ctx.state.get("order")

    assert await after_answer(base, journal, handler) == {"id": 2, "paid": True}


async def test_known_limit_an_object_that_the_workflow_replaced_once_gets_them(base, journal):  # noqa: F811
    """After the pause the run skips the code that replaced it, and nothing shows that it did."""

    async def handler(ctx):
        first = {"id": 1}
        ctx.state.set("order", first)
        if not ctx.state.get("replaced"):
            ctx.state.set("order", {"id": 2})
            ctx.state.set("replaced", True)
        await ctx.step("pay", lambda: ctx.state.get("order").update(paid=True), key="pay")
        await ctx.wait_for_user("Go?")
        first["cancelled"] = True
        return ctx.state.get("order")

    left = {"id": 2, "paid": True, "cancelled": True}
    assert await after_answer(base, journal, handler) == left


async def test_a_step_beside_one_that_is_tried_again_keeps_what_it_added(base, journal):  # noqa: F811
    async def handler(ctx):
        ctx.state.set("log", [])
        added = asyncio.Event()
        tries = []

        @step(name="outer", retries=2)
        async def outer():
            await ctx.step("fetch", lambda: ctx.state.get("log").append("fetched"), key="fetch")
            tries.append(1)
            if len(tries) == 1:
                await added.wait()
                raise ConnectionError("again")
            ctx.state.get("log").append("outer done")

        async def beside():
            while not tries:
                await asyncio.sleep(0)
            ctx.state.get("log").append("sibling")
            added.set()

        await asyncio.gather(ctx.step(outer), ctx.step("beside", beside, key="beside"))
        return ctx.state.get("log")

    assert output(await dispatch(Runtime(), base, handler), journal) == [
        "fetched",
        "sibling",
        "outer done",
    ]


@pytest.mark.parametrize("by", ["reader", "callback", "step"])
@pytest.mark.parametrize("late", ["same key", "other key", "edit"])
async def test_late_work_keeps_its_changes_after_an_answer(base, journal, monkeypatch, by, late):  # noqa: F811
    """Work that a stream's reader, a model callback or a step left running."""
    streaming_provider(monkeypatch, "one", "two")

    async def handler(ctx):
        tasks = []
        ctx.state.set("notes", [])

        def start():
            ctx.state.set("status", "streaming")

            async def check():
                await asyncio.sleep(0.02)
                if late == "same key":
                    ctx.state.set("status", "checked")
                elif late == "other key":
                    ctx.state.set("flagged", True)
                else:
                    ctx.state.get("notes").append("checked")

            tasks.append(asyncio.create_task(check()))

        if by == "step":
            await ctx.step("start", start, key="start")
        else:
            agent = Agent(
                name="writer",
                model="openai/gpt-4o-mini",
                instructions="Write.",
                after_model_callback=(lambda *_: start()) if by == "callback" else None,
            )
            async for event in agent.stream("Count", context=ctx):
                if by == "reader" and event.event_type == "lm.content_block.completed":
                    start()
        await asyncio.gather(*tasks)
        await ctx.wait_for_user("Go?")
        state = ctx.state
        return [state.get("status"), state.get("flagged"), state.get("notes")]

    wanted = await after_answer(without_recovery(base), journal, handler)
    journal.clear()
    assert await after_answer(base, journal, handler) == wanted


async def test_a_held_list_too_large_to_record_still_takes_edits_after_an_answer(base, journal):  # noqa: F811
    """As a workflow does that keeps a long conversation in a variable."""

    async def handler(ctx):
        if ctx.state.get("history") is None:
            ctx.state.set("history", ["x" * 70_000])
        history = ctx.state.get("history")
        await ctx.step("ask", lambda: ctx.state.get("history").append("asked"), key="ask")
        await ctx.wait_for_user("Go?")
        history.append("answered")
        return [entry[:8] for entry in ctx.state.get("history")]

    assert await after_answer(base, journal, handler) == ["xxxxxxxx", "asked", "answered"]


async def test_setting_the_dict_a_key_already_holds_keeps_it_held(base, journal):  # noqa: F811
    async def handler(ctx):
        report = {"items": []}
        ctx.state.set("log", report)

        def add():
            log = ctx.state.get("log")
            log["items"].append("one")
            ctx.state.set("log", log)

        await ctx.step("add", add, key="add")
        await ctx.wait_for_user("Go?")
        report["approved"] = True
        return ctx.state.get("log")

    assert await after_answer(base, journal, handler) == {"items": ["one"], "approved": True}


async def test_a_late_edit_of_what_the_step_set_stays_after_an_answer(base, journal):  # noqa: F811
    async def handler(ctx):
        tasks = []

        def start():
            ctx.state.set("notes", ["started"])

            async def check():
                await asyncio.sleep(0.02)
                ctx.state.get("notes").append("checked")

            tasks.append(asyncio.create_task(check()))

        await ctx.step("start", start, key="start")
        await asyncio.gather(*tasks)
        await ctx.wait_for_user("Go?")
        return ctx.state.get("notes")

    assert await after_answer(base, journal, handler) == ["started", "checked"]


async def test_a_new_dict_that_keeps_a_held_list_keeps_it_held(base, journal):  # noqa: F811
    async def handler(ctx):
        items = []
        ctx.state.set("log", {"items": items})

        def add():
            log = ctx.state.get("log")
            log["items"].append("one")
            ctx.state.set("log", {**log, "status": "ok"})

        await ctx.step("add", add, key="add")
        await ctx.wait_for_user("Go?")
        items.append("two")
        return ctx.state.get("log")

    wanted = {"items": ["one", "two"], "status": "ok"}
    assert await after_answer(base, journal, handler) == wanted


async def test_an_item_that_the_step_left_alone_stays_held(base, journal):  # noqa: F811
    async def handler(ctx):
        ctx.state.set("rows", [{"id": "a"}, {"id": "b"}])
        second = ctx.state.get("rows")[1]
        second["seen"] = True
        await ctx.step("mark", lambda: ctx.state.get("rows")[0].update(sent=True), key="mark")
        await ctx.wait_for_user("Go?")
        second["approved"] = True
        return ctx.state.get("rows")

    assert await after_answer(base, journal, handler) == [
        {"id": "a", "sent": True},
        {"id": "b", "seen": True, "approved": True},
    ]


async def test_a_step_can_edit_a_list_that_it_took_from_outside(base, journal):  # noqa: F811
    async def handler(ctx):
        history = ctx.state.get("history")
        if history is None:
            history = ["start"]
            ctx.state.set("history", history)
        await ctx.step("read", lambda: ctx.state.get("history").append("one"), key="read")
        await ctx.step("closure", lambda: history.append("two"), key="closure")
        await ctx.wait_for_user("Go?")
        return ctx.state.get("history")

    assert await after_answer(base, journal, handler) == ["start", "one", "two"]


@pytest.mark.parametrize("sets_again", [True, False])
async def test_results_added_as_steps_finish_side_by_side_are_there_once(base, journal, sets_again):  # noqa: F811
    async def handler(ctx):
        results = None if sets_again else ctx.state.get("results")
        if results is None:
            results = []
            ctx.state.set("results", results)

        async def one(name, delay):
            if not sets_again and name in results:
                return
            results.append(await ctx.step(name, lambda: asyncio.sleep(delay, name), key=name))

        await asyncio.gather(one("slow", 0.04), one("quick", 0.01), one("quicker", 0))
        await ctx.wait_for_user("Go?")
        return sorted(ctx.state.get("results"))

    assert await after_answer(base, journal, handler) == ["quick", "quicker", "slow"]


async def test_steps_side_by_side_can_edit_a_list_from_outside(base, journal):  # noqa: F811
    async def handler(ctx):
        history = ctx.state.get("history")
        if history is None:
            history = ["start"]
            ctx.state.set("history", history)
        await ctx.step("read", lambda: ctx.state.get("history").append("read"), key="read")

        async def add(name, delay):
            await asyncio.sleep(delay)
            history.append(name)

        await asyncio.gather(
            ctx.step("one", lambda: add("one", 0.01), key="one"),
            ctx.step("two", lambda: add("two", 0.03), key="two"),
        )
        await ctx.wait_for_user("Go?")
        ctx.state.get("history").append("answered")
        return ctx.state.get("history")

    wanted = ["start", "read", "one", "two", "answered"]
    assert await after_answer(base, journal, handler) == wanted


async def test_a_large_copy_that_a_step_set_takes_the_edits_after_it_once(base, journal):  # noqa: F811
    async def handler(ctx):
        ctx.state.set("log", ["x" * 70_000])

        def reply():
            ctx.state.set("log", [*ctx.state.get("log"), "reply"])

        await ctx.step("reply", reply, key="reply")
        ctx.state.get("log").append("thanks")
        await ctx.wait_for_user("Go?")
        return [entry[:8] for entry in ctx.state.get("log")]

    assert (await after_answer(base, journal, handler)).count("thanks") == 1


async def test_a_large_text_that_a_step_set_takes_what_is_added_once(base, journal):  # noqa: F811
    async def handler(ctx):
        ctx.state.set("doc", "")
        await ctx.step("write", lambda: ctx.state.set("doc", "a" * 70_000), key="write")
        ctx.state.set("doc", ctx.state.get("doc") + "b")
        await ctx.wait_for_user("Go?")
        return ctx.state.get("doc").count("b")

    assert await after_answer(base, journal, handler) == 1


async def test_a_step_that_left_work_running_changes_no_list_that_is_set_again(base, journal):  # noqa: F811
    """What that work did is in no record, so the step's own record isn't used either. The
    workflow's value stays, as it does without recorded changes."""

    async def handler(ctx):
        notes = []
        ctx.state.set("notes", notes)
        tasks = []

        def start():
            ctx.state.get("notes").append("started")

            async def check():
                await asyncio.sleep(0.02)
                ctx.state.get("notes").append("checked")

            tasks.append(asyncio.create_task(check()))

        await ctx.step("start", start, key="start")
        await asyncio.gather(*tasks)
        await ctx.wait_for_user("Go?")
        notes.append("answered")
        return ctx.state.get("notes")

    assert await after_answer(base, journal, handler) == ["answered"]
    assert await after_answer(without_recovery(base), journal, handler) == ["answered"]


async def test_a_copy_of_what_steps_side_by_side_edited_keeps_their_edits(base, journal):  # noqa: F811
    async def handler(ctx):
        await ctx.step("first", lambda: ctx.state.set("log", {"entries": ["first"]}), key="first")
        log = ctx.state.get("log")

        async def add(name, delay):
            await asyncio.sleep(delay)
            log["entries"].append(name)

        await asyncio.gather(
            ctx.step("one", lambda: add("one", 0.01), key="one"),
            ctx.step("two", lambda: add("two", 0.03), key="two"),
        )
        ctx.state.set("log", {**ctx.state.get("log"), "done": True})
        await ctx.wait_for_user("Go?")
        return ctx.state.get("log")

    wanted = {"entries": ["first", "one", "two"], "done": True}
    assert await after_answer(base, journal, handler) == wanted


@pytest.mark.parametrize("mark_first", [True, False])
async def test_an_item_taken_from_the_saved_list_stays_held(base, journal, mark_first):  # noqa: F811
    """The saved list already has what the finished step changed."""

    async def handler(ctx):
        rows = ctx.state.get("rows")
        if rows is None:
            rows = [{"id": "old"}]
            ctx.state.set("rows", rows)
        old = next(row for row in rows if row["id"] == "old")
        await ctx.step("add", lambda: ctx.state.get("rows").insert(0, {"id": "new"}), key="add")
        if mark_first:
            old["seen"] = True
        await ctx.wait_for_user("Go?")
        old["approved"] = True
        return ctx.state.get("rows")

    seen = {"seen": True} if mark_first else {}
    wanted = [{"id": "new"}, {"id": "old", **seen, "approved": True}]
    assert await after_answer(base, journal, handler) == wanted


async def test_a_copy_of_what_late_work_edited_keeps_its_edits(base, journal):  # noqa: F811
    async def handler(ctx):
        tasks = []

        def start():
            ctx.state.set("notes", ["started"])

            async def check():
                await asyncio.sleep(0.02)
                ctx.state.get("notes").append("checked")

            tasks.append(asyncio.create_task(check()))

        await ctx.step("start", start, key="start")
        await asyncio.gather(*tasks)
        ctx.state.set("notes", [*ctx.state.get("notes")])
        await ctx.wait_for_user("Go?")
        return ctx.state.get("notes")

    assert await after_answer(base, journal, handler) == ["started", "checked"]


@pytest.mark.parametrize("by", ["late work", "steps side by side"])
async def test_the_saved_list_stays_held_with_what_no_step_recorded(base, journal, by):  # noqa: F811
    """The workflow edits the saved list before it reaches the finished step."""

    async def handler(ctx):
        saved = ctx.state.get("log")
        if saved is not None:
            saved.append("back")
        tasks = []

        def start():
            ctx.state.set("log", ["started"])

            async def check():
                await asyncio.sleep(0.02)
                ctx.state.get("log").append("checked")

            if by == "late work":
                tasks.append(asyncio.create_task(check()))

        await ctx.step("start", start, key="start")
        await asyncio.gather(*tasks)
        if by == "steps side by side":
            log = ctx.state.get("log")

            async def add(name, delay):
                await asyncio.sleep(delay)
                log.append(name)

            await asyncio.gather(
                ctx.step("one", lambda: add("one", 0.01), key="one"),
                ctx.step("two", lambda: add("two", 0.03), key="two"),
            )
        await ctx.wait_for_user("Go?")
        if saved is not None:
            saved.append("answered")
        return ctx.state.get("log")

    added = ["checked"] if by == "late work" else ["one", "two"]
    wanted = ["started", *added, "back", "answered"]
    assert await after_answer(without_recovery(base), journal, handler) == wanted
    journal.clear()
    assert await after_answer(base, journal, handler) == wanted


async def test_nor_a_list_inside_a_dict_that_is_set_again(base, journal):  # noqa: F811
    """The dict stays the one that the workflow holds."""

    async def handler(ctx):
        log = {"entries": []}
        ctx.state.set("log", log)
        tasks = []

        def start():
            ctx.state.get("log")["entries"].append("started")

            async def check():
                await asyncio.sleep(0.02)
                ctx.state.get("log")["entries"].append("checked")

            tasks.append(asyncio.create_task(check()))

        await ctx.step("start", start, key="start")
        await asyncio.gather(*tasks)
        await ctx.wait_for_user("Go?")
        log["approved"] = True
        assert ctx.state.get("log") is log
        return log

    wanted = {"entries": [], "approved": True}
    assert await after_answer(base, journal, handler) == wanted
    assert await after_answer(without_recovery(base), journal, handler) == wanted


class Account:
    """A value of the workflow's own, which can't be listed like a list."""


@pytest.mark.parametrize(
    "make",
    [lambda: datetime(2026, 1, 1), Account, lambda: iter([1, 2]), lambda: {1, 2}, lambda: (1, 2)],
    ids=["datetime", "object", "iterator", "set", "tuple"],
)
@pytest.mark.parametrize("whole", [False, True])
async def test_a_step_can_read_a_value_that_isnt_a_list_or_dict(base, journal, make, whole):  # noqa: F811
    value = make()
    seen = []

    async def handler(ctx):
        ctx.state.set("value", value)

        def read():
            state = ctx.state
            seen.append(state.to_dict()["value"] if whole else state.get("value"))

        await ctx.step("read", read, key="read")
        await ctx.step("again", read, key="again")
        return "done"

    assert output(await dispatch(Runtime(), base, handler), journal) == "done"
    assert seen[0] is value and seen[1] is value
    if hasattr(value, "__next__"):
        assert next(value) == 1


class Column:
    """Compares each entry, as the arrays of number libraries do."""

    def __eq__(self, other):
        raise ValueError("the truth value of more than one entry is ambiguous")

    __hash__ = object.__hash__


async def test_a_step_can_change_an_entry_that_cant_be_compared(base, journal):  # noqa: F811
    async def handler(ctx):
        ctx.state.set("table", {"column": Column()})
        table = ctx.state.get("table")
        await ctx.step("load", lambda: table.update(column=Column()), key="load")
        await ctx.step("read", lambda: len(ctx.state.get("table")), key="read")
        return "done"

    assert output(await dispatch(Runtime(), base, handler), journal) == "done"


class Pair(NamedTuple):
    log: dict
    name: str


@pytest.mark.parametrize("reads", [True, False], ids=["read in the step", "taken from outside"])
@pytest.mark.parametrize("nested", [False, True])
async def test_a_dict_inside_a_tuple_stays_held(base, journal, nested, reads):  # noqa: F811
    """A tuple can't be changed, but what is in it can."""

    async def handler(ctx):
        pair = Pair({}, "a")
        ctx.state.set("pair", {"in": pair} if nested else pair)

        def in_state():
            value = ctx.state.get("pair")
            return value["in"] if nested else value

        def add():
            (in_state() if reads else pair).log["added"] = True

        await ctx.step("add", add, key="add")
        await ctx.wait_for_user("Go?")
        pair.log["approved"] = True
        assert in_state() is pair
        return in_state().log

    assert await after_answer(base, journal, handler) == {"added": True, "approved": True}


class Sealable(list):
    """A list that can be closed for changes."""

    sealed = False

    def __setitem__(self, *args):
        if self.sealed:
            raise TypeError("sealed")
        super().__setitem__(*args)


class HalfSealable(dict):
    """A dict that lets go of its entries, and only then refuses new ones."""

    sealed = False

    def update(self, *args, **more):
        if self.sealed:
            raise TypeError("sealed")
        super().update(*args, **more)


@pytest.mark.parametrize("kind", [Sealable, HalfSealable])
async def test_a_list_or_dict_that_refuses_changes_is_left_as_it_is(  # noqa: F811
    base,  # noqa: F811
    journal,  # noqa: F811
    caplog,
    kind,
):
    workers = []

    async def handler(ctx):
        workers.append(1)
        held = kind([("old", 1)])
        plain = {"n": 0}
        ctx.state.set("log", {"held": held, "plain": plain})

        def add():
            plain["n"] = 1
            held.append(("new", 2)) if kind is Sealable else held.update(new=2)

        held.sealed = len(workers) > 1
        await ctx.step("add", add, key="add")
        await ctx.wait_for_user("Go?")
        assert ctx.state.get("log")["held"] is held
        plain["m"] = 1
        return [len(held), ctx.state.get("log")["plain"]]

    # Nothing of the step's change, rather than half of it.
    assert await after_answer(base, journal, handler) == [1, {"n": 0, "m": 1}]
    assert "refused" in caplog.text


async def test_a_list_that_refuses_changes_doesnt_keep_others_from_changing(base, journal):  # noqa: F811
    async def handler(ctx):
        held = Sealable([1])
        held.sealed = True
        log = {"held": held, "n": 0}
        ctx.state.set("log", log)
        await ctx.step("add", lambda: ctx.state.get("log").update(n=1), key="add")
        await ctx.wait_for_user("Go?")
        assert ctx.state.get("log") is log and log["held"] is held
        return log["n"]

    assert await after_answer(base, journal, handler) == 1


@dataclass
class Report:
    title: str = "secret plan"
    added: int = 0
    approved: bool = False


class Model(BaseModel):
    title: str = "secret plan"
    added: int = 0
    approved: bool = False


async def after_a_sleep(base, journal, handler):  # noqa: F811
    runtime = Runtime()
    slept = await dispatch(runtime, base, handler)
    return output(await dispatch(runtime, after_sleep(base, slept, "sleep:wait"), handler), journal)


@pytest.mark.parametrize("make", [Report, Model])
async def test_an_object_set_again_after_a_sleep_stays_that_object(base, journal, caplog, make):  # noqa: F811
    """The sleep saved it as a dict, which code that uses its fields can't read."""

    async def handler(ctx):
        report = make()
        ctx.state.set("report", report)
        await ctx.step("add", lambda: setattr(ctx.state.get("report"), "added", 1), key="add")
        await ctx.sleep(1, name="wait")
        report.approved = True
        now = ctx.state.get("report")
        return [now is report, now.approved]

    assert await after_a_sleep(without_recovery(base), journal, handler) == [True, True]
    journal.clear()
    assert await after_a_sleep(base, journal, handler) == [True, True]
    warned = [record.getMessage() for record in caplog.records if "is missing" in record.message]
    assert warned and not any("report" in text or "secret" in text for text in warned)


async def test_known_limit_a_large_text_that_replaced_an_object_is_missing_after_a_sleep(
    base,  # noqa: F811
    journal,  # noqa: F811
    caplog,
):
    """Its record doesn't say that it was a text, so it could be the object as a dict."""

    async def handler(ctx):
        ctx.state.set("report", Report())
        await ctx.step("write", lambda: ctx.state.set("report", "x" * 70_000), key="write")
        await ctx.sleep(1, name="wait")
        return type(ctx.state.get("report")).__name__

    assert await after_a_sleep(without_recovery(base), journal, handler) == "Report"
    journal.clear()
    assert await after_a_sleep(base, journal, handler) == "Report"
    assert "is missing" in caplog.text
