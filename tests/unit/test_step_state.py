"""How recorded step changes become state again, without a run around them."""

import json
from copy import deepcopy
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import pytest

from agnt5 import StateLoadError, workflow
from agnt5._step_state import (
    STEP_CHANGES,
    THROUGH,
    _running_step,
    changes_of_step,
    log_for_dispatch,
    stop_using_log,
    use_log,
)
from agnt5.activation import (
    ActivationDecision,
    ActivationDecisionKind,
    ActivationEvidence,
    ActivationKind,
    ActivationRecoveryPolicy,
    ActivationUsage,
    ActivationWrite,
    ActivationWriteCompletion,
    BeginActivationRequest,
    NativeActivationTransport,
)
from agnt5.serverless import serve
from agnt5.workflow import WorkflowEntity, WorkflowState

from .test_serverless import call_asgi

SHARED = json.loads((Path(__file__).parent.parent / "fixtures" / "step_state_v1.json").read_text())
FIXTURES = SHARED["cases"]
ON = {"activation_replay_evidence_v1": "true"}


@pytest.fixture
def start():
    """Start a dispatch from a saved state, as the executor does."""
    tokens = []

    def begin(saved=None):
        metadata = dict(ON)
        entity = WorkflowEntity(run_id="run-1")
        if saved is not None:
            metadata["workflow_state"] = json.dumps(saved["state"])
            if "through" in saved:
                metadata[THROUGH] = json.dumps(saved["through"])
            entity._state = WorkflowState(dict(saved["state"]), entity)
        entity._step_state = log_for_dispatch(entity, metadata)
        tokens.append(use_log(entity._step_state))
        return entity

    yield begin
    for token in reversed(tokens):
        stop_using_log(token)


# Where the journal has the outcomes of the steps that are skipped, one after the other.
offsets = count(1)


def reach(record, asked=lambda: None, name=""):
    payload = record if isinstance(record, bytes) else json.dumps(record).encode()
    changes = changes_of_step("run-1", name)
    with changes.all_tries():
        changes.asking()
        asked()
        changes.replay([ActivationEvidence.inline(STEP_CHANGES, payload)], next(offsets))


def recorded(changes, room_used=0):
    """What a step that ended would send."""
    others = (ActivationEvidence.inline("other", b"x" * room_used),) if room_used else ()
    sent = changes.recorded_with(others)
    return [json.loads(item.payload) for item in sent if item.evidence_type == STEP_CHANGES]


def check(entity, case):
    unset = object()
    for key, value in case["values"].items():
        assert entity.state.get(key, unset) == value, key
    for key in case["absent"]:
        assert entity.state.get(key, unset) is unset, key
    for key in case["unreadable"]:
        with pytest.raises(StateLoadError, match="lost"):
            entity.state.get(key)


@pytest.mark.parametrize("case", FIXTURES, ids=[case["name"] for case in FIXTURES])
def test_shared_case(start, case):
    entity = start(case.get("saved"))
    running = case.get("running", ())
    steps = {name: changes_of_step("run-1") for name in ("beside", "around")}
    trying = {
        name: step.running()
        for name, step in steps.items()
        if any(change["step"] == name for change in running)
    }

    def make(when=None):
        """Make the running steps' changes, each as if in its own step."""
        outer = _running_step.get()
        for change in running:
            if change.get("when") != when:
                continue
            _running_step.set(steps[change["step"]])
            if change.get("clear"):
                entity.state.clear()
            else:
                entity.state.set(change["key"], change["value"])
        _running_step.set(outer)

    def end(name):
        outer = _running_step.get()
        _running_step.set(steps[name])
        trying.pop(name).__exit__(None, None, None)
        _running_step.set(outer)

    for step in trying.values():
        step.__enter__()
        # They run at once: none is inside another.
        _running_step.set(None)
    make()
    _running_step.set(steps["around"] if "around" in trying else None)
    for number, record in enumerate(case["records"]):
        reach(
            record,
            asked=lambda first=number == 0: make("asking") if first else None,
        )
    _running_step.set(None)
    for name in list(trying):
        end(name)
    check(entity, case)
    if "through" in case:
        assert entity._step_state.through() == case["through"]


def containers(value):
    """The lists and dicts in ``value``, by path."""
    found = {}

    def walk(path, value):
        if isinstance(value, (dict, list)):
            found[path] = value
            for step, child in value.items() if isinstance(value, dict) else enumerate(value):
                walk((*path, step), child)

    walk((), value)
    return found


def put_together(shape, was, edit):
    """What ``shape`` says, with each ``$was`` the container that ``was`` has there."""
    if isinstance(shape, dict) and "$was" in shape:
        kept = was[tuple(shape["$was"])]
        if edit and "$now" in shape:
            now = put_together(shape["$now"], was, edit)
            kept.clear()
            kept.update(now) if isinstance(kept, dict) else kept.extend(now)
        return kept
    if isinstance(shape, dict):
        return {key: put_together(child, was, edit) for key, child in shape.items()}
    if isinstance(shape, list):
        return [put_together(child, was, edit) for child in shape]
    return shape


def before_the_edit(shape):
    value = {}

    def build(shape):
        if isinstance(shape, dict) and "$was" in shape:
            found = value["rows"]
            for step in shape["$was"]:
                found = found[step]
            return found
        made = type(shape)() if isinstance(shape, (dict, list)) else shape
        value.setdefault("rows", made)
        if isinstance(shape, dict):
            for key, child in shape.items():
                made[key] = build(child)
        elif isinstance(shape, list):
            for child in shape:
                made.append(build(child))
        return made

    return build(shape)


def check_held(shape, value, was, path=()):
    if isinstance(shape, dict) and "$was" in shape:
        assert value is was[tuple(shape["$was"])], f"{path} isn't the held one"
        shape = shape.get("$now")
    elif isinstance(value, (dict, list)):
        assert all(value is not held for held in was.values()), f"{path} isn't new"
    if isinstance(shape, dict):
        for key, child in shape.items():
            check_held(child, value[key], was, (*path, key))
    elif isinstance(shape, list):
        for index, child in enumerate(shape):
            check_held(child, value[index], was, (*path, index))


@pytest.mark.parametrize("case", SHARED["edits"], ids=[case["name"] for case in SHARED["edits"]])
def test_shared_edit(start, case):
    entity = start()
    entity.state.set("rows", before_the_edit(case["before"]))
    changes = changes_of_step("run-1")
    with changes.running():
        put_together(case["after"], containers(entity.state.get("rows")), edit=True)
    after = json.loads(json.dumps(entity.state.get("rows")))
    [record] = recorded(changes)
    [change] = record["changes"]
    assert change["value"] == after
    assert sorted(change["edited"], key=repr) == sorted(case["edited"], key=repr)

    entity = start()
    held = before_the_edit(case["before"])
    was = containers(held)
    entity.state.set("rows", held)
    reach(record)
    assert entity.state.get("rows") == after
    check_held(case["after"], entity.state.get("rows"), was)


@pytest.mark.parametrize("order", ["skipped first", "skipped last"])
def test_what_a_step_that_still_runs_did_while_the_runtime_was_asked_stays(start, order):
    """Another step that is only skipped was open beside it, so it isn't recorded."""
    record = {"cleared_at": None, "changes": [{"key": "k", "at": 1 << 52, "value": "recorded"}]}
    entity = start()
    outer = changes_of_step("run-1")

    def while_asked():
        before = _running_step.get()
        _running_step.set(outer)
        entity.state.clear()
        with changes_of_step("run-1").running():
            entity.state.set("a", "inner")
        _running_step.set(before)

    with outer.running():
        _running_step.set(None)
        reach(record, asked=while_asked)
        _running_step.set(outer)
    assert entity.state.to_dict() == {"a": "inner"}
    [own] = recorded(outer)
    assert own == {"not_recorded": True, "at": own["at"]}
    entity = start()
    for each in [record, own] if order == "skipped first" else [own, record]:
        reach(each)
    assert entity.state.to_dict() == {}


def test_a_steps_last_change_to_each_key_is_recorded(start):
    entity = start()
    changes = changes_of_step("run-1")
    with changes.running():
        entity.state.set("a", 1)
        entity.state.set("a", 2)
        entity.state.set("b", 1)
        entity.state.delete("b")
    [record] = recorded(changes)
    assert record["cleared_at"] is None
    assert [{k: v for k, v in c.items() if k != "at"} for c in record["changes"]] == [
        {"key": "a", "value": 2},
        {"key": "b", "deleted": True},
    ]
    assert record["changes"][0]["at"] < record["changes"][1]["at"]


def replaced_in_the_dict(state):
    state.to_dict()["a"] = 2
    state.to_dict()


def added_and_removed_in_the_dict(state):
    state.to_dict()["a"] = 2
    del state.to_dict()["old"]
    state.to_dict()


def edited_in_the_dict_after_a_set(state):
    whole = state.to_dict()
    state.set("a", 1)
    whole["a"] = 2


def read_whole_in_a_step_inside(state):
    state.to_dict()["a"] = 2
    with changes_of_step("run-1").running():
        state.to_dict()


def set_in_a_step_inside(state):
    state.to_dict()["a"] = 1
    with changes_of_step("run-1").running():
        state.set("a", 2)


def cleared_after_an_edit_in_the_dict(state):
    state.to_dict()["old"] = 1
    state.clear()
    state.to_dict()["a"] = 2


@pytest.mark.parametrize(
    ("edit", "left"),
    [
        (replaced_in_the_dict, {"old": 0, "a": 2}),
        (added_and_removed_in_the_dict, {"a": 2}),
        (edited_in_the_dict_after_a_set, {"old": 0, "a": 2}),
        (read_whole_in_a_step_inside, {"old": 0, "a": 2}),
        (set_in_a_step_inside, {"old": 0, "a": 2}),
        (cleared_after_an_edit_in_the_dict, {"a": 2}),
    ],
)
def test_edits_of_the_whole_dict_come_back(start, edit, left):
    saved = {"state": {"old": 0}, "through": {}}
    entity = start(saved)
    changes = changes_of_step("run-1")
    with changes.running():
        edit(entity.state)
    assert entity.state.to_dict() == left
    [record] = recorded(changes)
    entity = start(saved)
    reach(record)
    assert entity.state.to_dict() == left


@pytest.mark.parametrize("edit", ["replaced", "removed", "edited"])
def test_what_the_whole_dict_was_edited_to_stays_after_a_pause(start, edit):
    entity = start(
        {
            "state": {"doc": "text", "rows": [1]},
            "through": {"at": 13, "last": {"doc": 12, "rows": 13}},
        }
    )
    whole = entity.state.to_dict()
    for ats in ((10, 11), (12, 13)):
        changes = [
            {"key": key, "at": at, "too_large": True} for key, at in zip(("doc", "rows"), ats)
        ]
        record = {"cleared_at": None, "changes": changes}
        if edit == "replaced":
            whole.update(doc="other", rows=[2])
        elif edit == "removed":
            whole.clear()
        else:
            whole["rows"].append(2)
        edited = deepcopy(whole)
        reach(record)
        assert entity.state.to_dict() == edited


def test_reading_the_whole_dict_twice_records_nothing(start):
    entity = start({"state": {"old": [1]}, "through": {}})
    changes = changes_of_step("run-1")
    with changes.running():
        entity.state.to_dict()
        entity.state.to_dict()
    assert recorded(changes) == []


def test_an_edit_of_the_whole_dict_is_recorded_by_one_of_two_steps(start):
    entity = start({"state": {"old": 0}, "through": {}})
    one, two = changes_of_step("run-1"), changes_of_step("run-1")
    with one.running():
        whole = entity.state.to_dict()
        _running_step.set(None)
        with two.running():
            entity.state.to_dict()
            whole["a"] = 2
        _running_step.set(one)
    assert len(recorded(one)) + len(recorded(two)) == 1


def test_a_clear_is_recorded_with_what_followed_it(start):
    entity = start({"state": {"old": 1}, "through": {"at": 5}})
    changes = changes_of_step("run-1")
    with changes.running():
        entity.state.set("a", 1)
        entity.state.clear()
        entity.state.set("b", 2)
    [record] = recorded(changes)
    assert [change["key"] for change in record["changes"]] == ["b"]
    assert 5 < record["cleared_at"] < record["changes"][0]["at"]


def test_a_step_that_changes_nothing_sends_nothing(start):
    entity = start({"state": {"rows": [1, 2], "n": 1}, "through": {}})
    changes = changes_of_step("run-1")
    with changes.running():
        assert entity.state.get("rows") == [1, 2]
        assert entity.state.to_dict() == {"rows": [1, 2], "n": 1}
        assert entity.state.get("nothing") is None
    others = (ActivationEvidence.inline("other", b"{}"),)
    assert changes.recorded_with(others) is others


def test_an_edit_in_place_is_a_change(start):
    entity = start({"state": {"rows": [1], "same": [1]}, "through": {}})
    changes = changes_of_step("run-1")
    with changes.running():
        entity.state.get("rows").append(2)
        entity.state.get("same")
    [record] = recorded(changes)
    assert [(c["key"], c["value"]) for c in record["changes"]] == [("rows", [1, 2])]


def test_an_edit_after_setting_the_value_is_recorded(start):
    entity = start()
    changes = changes_of_step("run-1")
    with changes.running():
        rows = [1]
        entity.state.set("rows", rows)
        rows.append(2)
    assert recorded(changes)[0]["changes"][0]["value"] == [1, 2]


def test_edits_of_the_dict_that_to_dict_gives_are_changes(start):
    entity = start({"state": {"a": 1, "b": [1], "gone": 1, "same": 1}, "through": {}})
    changes = changes_of_step("run-1")
    with changes.running():
        state = entity.state.to_dict()
        state["a"] = 2
        state["b"].append(2)
        state["new"] = 3
        del state["gone"]
    found = {c["key"]: c.get("value", "deleted") for c in recorded(changes)[0]["changes"]}
    assert found == {"a": 2, "b": [1, 2], "new": 3, "gone": "deleted"}


def test_steps_side_by_side_say_that_their_changes_arent_recorded(start):
    """Also the one that only edits the other's list. Workflow code could have done that."""
    entity = start()
    a, b = changes_of_step("run-1"), changes_of_step("run-1")
    with a.running():
        rows = []
        entity.state.set("rows", rows)
        # B was started beside A, so it isn't inside it.
        with b.running():
            entity.state.get("rows").append("b")
        rows.append("a")
    for step in (a, b):
        [record] = recorded(step)
        assert record == {"not_recorded": True, "at": record["at"]}


def test_a_failed_try_stays_in_the_record(start):
    entity = start()
    changes = changes_of_step("run-1")
    with pytest.raises(ValueError), changes.running():
        entity.state.set("tried", 1)
        raise ValueError
    assert [c["key"] for c in recorded(changes)[0]["changes"]] == ["tried"]
    with changes.running():
        entity.state.set("done", 1)
    assert [c["key"] for c in recorded(changes)[0]["changes"]] == ["tried", "done"]


def test_an_outer_step_records_what_a_skipped_inner_one_changed(start):
    entity = start()
    outer = changes_of_step("run-1")
    with outer.running():
        entity.state.set("order", "new")
        reach({"cleared_at": None, "changes": [{"key": "order", "at": 10, "value": "paid"}]})
        assert entity.state.get("order") == "paid"
    [record] = recorded(outer)
    [change] = record["changes"]
    assert change["value"] == "paid"
    # It followed the outer step's own change, so it is the later one.
    assert change["at"] > 10


def test_an_outer_step_records_that_a_large_value_was_deleted_before_the_pause(start):
    """The saved state says that the key is gone, so its value isn't lost."""
    saved = {"state": {}, "through": {"at": 100, "last": {"doc": 50}}}
    entity = start(saved)
    outer = changes_of_step("run-1")
    with outer.running():
        entity.state.set("doc", "from the new try")
        reach({"cleared_at": None, "changes": [{"key": "doc", "at": 50, "too_large": True}]})
        assert entity.state.get("doc", "none") == "none"
    [record] = recorded(outer)
    assert [change.get("deleted") for change in record["changes"]] == [True]

    entity = start(saved)
    reach(record)
    assert entity.state.get("doc", "none") == "none"


def test_a_value_set_while_the_runtime_answers_stays(start):
    """The finished step ran on a worker whose clock was ahead."""
    entity = start()
    running, finished = changes_of_step("run-1"), changes_of_step("run-1")
    finished.asking()
    with running.running():
        entity.state.set("k", "running")
        record = {"cleared_at": None, "changes": [{"key": "k", "at": 2**52, "value": "recorded"}]}
        finished.replay([ActivationEvidence.inline(STEP_CHANGES, json.dumps(record).encode())])
        assert entity.state.get("k") == "running"


def test_the_clock_is_later_than_every_at_it_saw(start):
    entity = start({"state": {}, "through": {"at": 2**52}})
    changes = changes_of_step("run-1")
    with changes.running():
        entity.state.set("k", 1)
    assert recorded(changes)[0]["changes"][0]["at"] == 2**52 + 1
    reach({"cleared_at": None, "changes": [{"key": "x", "at": 2**52 + 50, "value": 1}]})
    with changes.running():
        entity.state.set("k", 2)
    assert recorded(changes)[0]["changes"][0]["at"] == 2**52 + 51


def test_the_largest_values_are_left_out_first(start):
    entity = start()
    changes = changes_of_step("run-1")
    with changes.running():
        entity.state.set("small", "s")
        entity.state.set("big", "b" * 40_000)
        entity.state.set("bigger", "b" * 50_000)
    [record] = recorded(changes)
    assert {c["key"]: "value" in c for c in record["changes"]} == {
        "small": True,
        "big": True,
        "bigger": False,
    }
    at = {change["key"]: change["at"] for change in record["changes"]}
    assert entity._step_state.through() == {"at": at["bigger"], "last": at}


def test_other_evidence_counts_toward_the_limit(start):
    entity = start()
    changes = changes_of_step("run-1")
    with changes.running():
        entity.state.set("k", "x" * 40_000)
    assert "value" in recorded(changes)[0]["changes"][0]
    assert recorded(changes, room_used=30_000)[0]["changes"][0]["too_large"] is True


@pytest.mark.parametrize("size", [65_536, 65_535, 65_000, 100])
def test_a_record_always_fits(start, size):
    entity = start()
    changes = changes_of_step("run-1")
    with changes.running():
        for number in range(size // 100):
            entity.state.set(f"key-{number}", "é" * 60)
    sent = changes.recorded_with(())
    assert sum(len(item.payload) for item in sent) <= 65_536
    json.loads(sent[0].payload)


@pytest.mark.parametrize("note", ["short", "x" * 70_000])
def test_an_edit_says_what_the_step_found_in_the_items_that_it_changed(start, note):
    """Also when the value itself is too large. An item that it left alone isn't among them."""

    def edit(rows, change):
        entity = start()
        entity.state.set("rows", rows)
        changes = changes_of_step("run-1")
        with changes.running():
            change(entity.state.get("rows"))
        [record] = recorded(changes)
        return record["changes"][0]

    first = edit([{"id": 1}, note], lambda rows: rows[0].update(seen=1))
    same = edit([{"id": 1}, note], lambda rows: rows[0].update(seen=2))
    other = edit([{"id": 2}, note], lambda rows: rows[0].update(seen=1))
    assert ("too_large" in first) == (len(note) > 65_536)
    assert len(first["before"]) == 16
    assert first["before"] == same["before"] != other["before"]
    assert "before" not in edit([{"id": 1}, note], lambda rows: rows.append("new"))


def test_an_edit_of_an_item_isnt_used_after_a_pause_without_what_it_was(start):
    """Then it isn't known whether the step found the same item."""
    record = {"key": "rows", "at": 5, "value": [{"id": 1, "seen": 1}]}
    record["edited"] = [[[], []], [[0], [0]]]
    entity = start({"state": {"rows": record["value"]}, "through": {"at": 5, "last": {"rows": 5}}})
    rows = [{"id": 1}]
    [item] = rows
    entity.state.set("rows", rows)
    reach({"cleared_at": None, "changes": [record]})
    assert entity.state.get("rows") is rows
    assert rows == [{"id": 1, "seen": 1}]
    assert rows[0] is not item


def test_a_value_that_isnt_json_is_marked_as_too_large(start):
    entity = start()
    changes = changes_of_step("run-1")
    with changes.running():
        entity.state.set("object", object())
        entity.state.set("nan", float("nan"))
        entity.state.set("lone", "\ud800")
        entity.state.set("fine", 1)
    marked = {c["key"] for c in recorded(changes)[0]["changes"] if c.get("too_large")}
    assert marked == {"object", "nan", "lone"}


def test_too_many_keys_leave_only_when_it_was(start):
    entity = start({"state": {f"key-{n}": n for n in range(2000)}, "through": {}})
    changes = changes_of_step("run-1")
    with changes.running():
        for number in range(2000):
            entity.state.delete(f"key-{number}")
    [record] = recorded(changes)
    assert list(record) == ["all_too_large_at"]
    through = entity._step_state.through()
    assert through["at"] == record["all_too_large_at"]
    assert len(through["last"]) == 2000


def test_the_step_that_ran_here_keeps_a_value_too_large_to_record(start):
    """The runtime answers with the record of the step that just ran."""
    entity = start()
    changes = changes_of_step("run-1")
    with changes.running():
        entity.state.set("doc", "x" * 70_000)
    [item] = changes.recorded_with(())
    changes.replay([item])
    assert entity.state.get("doc") == "x" * 70_000


def test_the_runtimes_record_of_a_step_replaces_the_edit_it_just_made(start):
    """An earlier worker had finished the step, and only now the runtime says so."""
    entity = start()
    rows = ["workflow"]
    entity.state.set("rows", rows)
    changes = changes_of_step("run-1")
    with changes.all_tries():
        changes.asking()
        with changes.running():
            entity.state.get("rows").append("second")
        edited = {"key": "rows", "at": 1 << 52, "value": ["workflow", "first"]}
        edited["edited"] = [[[], []], None]
        record = json.dumps({"cleared_at": None, "changes": [edited]}).encode()
        changes.replay([ActivationEvidence.inline(STEP_CHANGES, record)], next(offsets))
    assert entity.state.get("rows") == ["workflow", "first"]
    assert entity.state.get("rows") is rows


def test_a_lost_key_can_be_checked_and_set_again(start):
    entity = start({"state": {}, "through": {"at": 1, "lost": ["agent.a", "doc"]}})
    assert entity.list_agents() == ["a"]
    with pytest.raises(StateLoadError, match="'agent.a', 'doc'"):
        entity.state.to_dict()
    entity.state.set("doc", 1)
    entity.state.delete("agent.a")
    assert entity.state.to_dict() == {"doc": 1}
    assert entity._step_state.through() == {"at": 1}


@pytest.mark.parametrize(
    "payload", [b"not json", b"[]", b'{"changes": [{"key": 1, "at": 1}]}', b'{"changes": [{}]}']
)
def test_a_record_that_cant_be_read_isnt_skipped(start, payload):
    start()
    with pytest.raises(StateLoadError, match="can't be read"):
        reach(payload)


@pytest.mark.parametrize("through", ["x", "[]", '{"at": "1"}', '{"lost": [1]}', '{"at": true}'])
def test_a_through_that_cant_be_read_fails_the_dispatch(through):
    entity = WorkflowEntity(run_id="run-1")
    with pytest.raises(StateLoadError, match="workflow_state_through"):
        log_for_dispatch(entity, {**ON, "workflow_state": "{}", THROUGH: through})


def test_nothing_is_kept_without_the_capability():
    entity = WorkflowEntity(run_id="run-1")
    assert log_for_dispatch(entity, {"workflow_state": "{}", THROUGH: '{"lost":["a"]}'}) is None
    assert log_for_dispatch(entity, {"activation_replay_evidence_v1": "false"}) is None


@pytest.mark.parametrize("route", ["begin", "write"])
async def test_recorded_changes_arrive_by_either_route(route):
    native = SimpleNamespace(
        kind="REPLAY",
        activation_id="activation-1",
        attempt=1,
        accepted_journal_offset=9,
        fence_token=b"",
        replay_output=b"null",
        message="",
        replay_evidence=[("workflow_state_changes_v1", b"{}", b"h" * 32)],
    )
    request = BeginActivationRequest(
        project_id="project-1",
        run_id="run-1",
        parent_activation_id="",
        kind=ActivationKind.STEP,
        stable_key="step:pay:0",
        input_digest=b"i" * 32,
        definition_digest=b"d" * 32,
        recovery_policy=ActivationRecoveryPolicy.DURABLE_STEPS,
        worker_session_id="session-1",
        run_authority=b"run-1",
        lease_authority=b"lease-1",
    )

    class Native:
        async def begin_activation(self, *_args, **_kwargs):
            return native

        async def write_activation(self, *_args, **_kwargs):
            return SimpleNamespace(
                outcome="DECIDED",
                activation_id="activation-1",
                attempt=1,
                accepted_journal_offset=9,
                status="COMPLETED",
                fence_token=b"",
                decision=native,
                error_code="",
                message="",
                maybe_written=False,
            )

    transport = NativeActivationTransport(Native())
    if route == "begin":
        decision = await transport.begin(request)
    else:
        decision = (await transport.write(ActivationWrite(request, 1, 0))).decision
    assert decision.replay_evidence == (
        ActivationEvidence("workflow_state_changes_v1", b"{}", b"h" * 32),
    )


def test_other_evidence_is_left_alone(start):
    """A model call records how the provider ended it, beside its changes."""
    entity = start()
    changes = changes_of_step("run-1")
    changes.asking()
    record = b'{"cleared_at":null,"changes":[{"key":"k","at":10,"value":1}]}'
    changes.replay(
        [
            ActivationEvidence.inline("model_provider_terminal_v1", b'{"changes":"not ours"}'),
            ActivationEvidence.inline(STEP_CHANGES, record),
        ]
    )
    assert entity.state.to_dict() == {"k": 1}


def test_a_printed_decision_shows_no_state(start):
    entity = start()
    changes = changes_of_step("run-1")
    with changes.running():
        entity.state.set("secret-key", "secret-value")
    sent = changes.recorded_with(())
    decision = ActivationDecision(
        kind=ActivationDecisionKind.REPLAY,
        activation_id="activation-1",
        attempt=1,
        accepted_journal_offset=1,
        replay_evidence=sent,
    )
    completion = ActivationWriteCompletion(b"null", ActivationUsage(), evidence=sent)
    printed = f"{decision!r} {completion!r} {changes!r}"
    assert "workflow_state_changes_v1" in printed and "secret" not in printed


async def test_a_serverless_run_doesnt_trust_the_key():
    """Nothing checks it there: a caller could have set it."""
    seen = []

    @workflow(name="serverless_state_key")
    async def handler(ctx):
        async def work():
            seen.append(changes_of_step(ctx.run_id))

        await ctx.step("work", work)
        return "done"

    app = serve(allow_unsigned=True, workflows=[handler], agents=[])
    status, body, _ = await call_asgi(
        app,
        "POST",
        "/agnt5/invoke",
        {
            "protocol_version": "workerless.v1",
            "run_id": "run-1",
            "component_type": "workflow",
            "component_name": "serverless_state_key",
            "input": {},
            "metadata": {**ON, "workflow_state": '{"k":1}', THROUGH: '{"lost":["k"]}'},
        },
    )
    assert status == 200 and seen == [None]
    assert "replay_evidence" not in json.dumps(body) and THROUGH not in json.dumps(body)
