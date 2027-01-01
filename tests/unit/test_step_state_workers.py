"""What one worker leaves in ``ctx.state``, and what the next one reads.

Each test plays a run in which steps run inside and beside each other, fail and
are tried again, and lose their worker. The next worker only has the records of
the finished steps, so it has to read the same values from those.
"""

import json
import random
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace

import pytest

from agnt5 import StateLoadError, _step_state
from agnt5._step_state import (
    STEP_CHANGES,
    THROUGH,
    _running_step,
    changes_of_step,
    log_for_dispatch,
)
from agnt5.activation import ActivationEvidence
from agnt5.workflow import WorkflowEntity, WorkflowState

LOST = "lost"

SHARED = json.loads((Path(__file__).parent.parent / "fixtures" / "step_state_v1.json").read_text())
SCRIPTS, RUNS = SHARED["scripts"], SHARED["runs"]


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    """One clock for every worker, which moves with each look at it."""
    now = [1_000_000]

    def time_ns():
        now[0] += 1000
        return now[0] * 1000

    monkeypatch.setattr(
        _step_state, "time", SimpleNamespace(time_ns=time_ns, time=lambda: now[0] / 1e6)
    )


class Run:
    """A run's records, and the worker that it is on now."""

    def __init__(self):
        self.records = {}
        self.inside = {}
        self.saved = {}
        self.lose_worker()

    def lose_worker(self):
        self.entity = WorkflowEntity(run_id="run-1")
        if self.saved:
            state = json.loads(self.saved["workflow_state"])
            self.entity._state = WorkflowState(state, self.entity)
        self.entity._step_state = log_for_dispatch(
            self.entity, {"activation_replay_evidence_v1": "true", **self.saved}
        )
        self.running = {}
        self.ended = {}

    def pause(self):
        """Save the state, as a question does. The next worker starts with it."""
        self.saved = {
            "workflow_state": json.dumps(self.state._state),
            THROUGH: json.dumps(self.entity._step_state.through()),
        }
        self.lose_worker()

    def read(self, key):
        try:
            return self.state.get(key, "nothing")
        except StateLoadError:
            return LOST

    @property
    def state(self):
        return self.entity.state

    def within(self, step, act):
        """Do ``act`` as the code of ``step`` would."""
        log = _step_state.use_log(self.entity._step_state)
        changes = self.running[step][0] if step in self.running else self.ended.get(step)
        outer = _running_step.set(changes)
        try:
            return act()
        finally:
            _running_step.reset(outer)
            _step_state.stop_using_log(log)

    def call(self, step, inside=None):
        """Its code only runs once the runtime has answered."""
        self.inside[step] = inside
        changes = self.within(inside, lambda: changes_of_step("run-1", step))
        changes.begins()
        changes.asking()
        self.running[step] = (changes, None)

    def start(self, step, inside=None):
        if step not in self.running:
            self.call(step, inside)
        self.begin_try(step)

    def begin_try(self, step):
        changes, _ = self.running[step]
        trying = changes.running()
        self.within(None, trying.__enter__)
        self.running[step] = (changes, trying)

    def end_try(self, step):
        self.within(step, lambda: self.running[step][1].__exit__(None, None, None))

    def try_again(self, step):
        self.end_try(step)
        with self.running[step][0].waiting():
            pass
        self.begin_try(step)

    def finish(self, step, returned=True):
        self.end_try(step)
        changes, _ = self.running.pop(step)
        self.ended[step] = changes
        self.records[step] = [
            item.payload for item in changes.recorded_with(()) if item.evidence_type == STEP_CHANGES
        ]
        if returned:
            changes.ends()

    def reach(self, step, inside=None):
        """Skip ``step``, which finished before."""
        if step not in self.running:
            self.call(step, inside)
        changes, _ = self.running.pop(step)
        changes.replay(
            ActivationEvidence.inline(STEP_CHANGES, record) for record in self.records[step]
        )
        changes.ends()

    def next_worker(self, order):
        """What the run reads after another worker skipped its steps."""
        self.lose_worker()
        for step in order:
            self.reach(step)

    def finished(self):
        return [step for step in self.records if self.inside[step] is None]

    def by_the_records(self):
        """The same, worked out from the JSON alone."""
        records = [json.loads(r) for step in self.finished() for r in self.records[step]]
        cleared = max((r["cleared_at"] or 0 for r in records), default=0)
        latest = {}
        for change in (change for r in records for change in r["changes"]):
            if change["at"] > max(cleared, latest.get(change["key"], change)["at"] - 1):
                latest[change["key"]] = change
        return {key: c["value"] for key, c in latest.items() if not c.get("deleted")}


@pytest.mark.parametrize("script", SCRIPTS, ids=[script["name"] for script in SCRIPTS])
def test_shared_script(script):
    run = Run()
    for act in script["acts"]:
        step = act.get("step")
        if act["do"] == "set":
            run.within(step, lambda act=act: run.state.set(act["key"], act["value"]))
        elif act["do"] == "clear":
            run.within(step, lambda: run.state.clear())
        elif act["do"] in ("start", "reach"):
            getattr(run, act["do"])(step, act.get("inside"))
        elif act["do"] == "lose_worker":
            run.lose_worker()
        else:
            {"finish": run.finish, "try_again": run.try_again}[act["do"]](step)
    assert not run.running
    assert run.state.to_dict() == script["values"]
    assert run.by_the_records() == script["values"]
    for order in permutations(run.finished()):
        run.next_worker(order)
        assert run.state.to_dict() == script["values"]


def spelled_out(value, held=None):
    if isinstance(value, dict) and "$text" in value:
        return "x" * value["$text"]
    if isinstance(value, dict) and "$rows" in value:
        first, last = value["$rows"]
        return [{"id": n} for n in range(first, last + 1)]
    if isinstance(value, dict) and "$held" in value:
        return held[value["$held"]]
    if isinstance(value, dict) and "$copy" in value:
        return [*held[value["$copy"]], *(spelled_out(item, held) for item in value["and"])]
    if isinstance(value, dict):
        return {key: spelled_out(child, held) for key, child in value.items()}
    return [spelled_out(child, held) for child in value] if isinstance(value, list) else value


@pytest.mark.parametrize("case", RUNS, ids=[case["name"] for case in RUNS])
def test_shared_run(case):
    run = Run()
    if "saved" in case:
        saved = case["saved"]
        run.saved = {
            "workflow_state": json.dumps(saved["state"]),
            THROUGH: json.dumps(saved["through"]),
        }
        run.lose_worker()
    for step, record in case.get("records", {}).items():
        run.records[step] = [json.dumps(record).encode()]
        run.inside[step] = None
    held = {}
    for act in case["acts"]:
        do, step = act["do"], act.get("step")
        if do == "set":
            value = held[act["held"]] if "held" in act else spelled_out(act["value"], held)
            run.within(step, lambda act=act, value=value: run.state.set(act["key"], value))
        elif do == "get":
            value = run.within(step, lambda act=act: run.state.get(act["key"]))
            for part in act.get("path", ()):
                value = value[part]
            held[act["as"]] = value
        elif do == "put":
            held[act["in"]][act["at"]] = spelled_out(act["value"], held)
        elif do == "append":
            held[act["in"]].append(spelled_out(act["value"], held))
        elif do == "insert":
            held[act["in"]].insert(act["at"], spelled_out(act["value"], held))
        elif do == "remove":
            del held[act["in"]][act["at"]]
        elif do == "pause":
            run.pause()
            through = json.loads(run.saved[THROUGH])
            assert sorted(through.get("late", {})) == sorted(act["late"])
            if "unless_set" in act:
                assert sorted(through.get("late_unless_set", {})) == sorted(act["unless_set"])
            held = {}
        elif do == "lose_worker":
            run.saved = {}
            run.lose_worker()
            held = {}
        elif do in ("call", "start", "reach"):
            getattr(run, do)(step, act.get("inside"))
        elif do == "finish":
            run.finish(step)
            if "changes" in act:
                records = [json.loads(record) for record in run.records[step]]
                changes = [change for record in records for change in record["changes"]]
                for change in changes:
                    del change["at"]
                    if "sha256" in change:
                        change["sha256"] = len(change["sha256"]) == 64
                assert changes == spelled_out(act["changes"])
        else:
            assert do == "try_again"
            run.try_again(step)
    for key, value in case["values"].items():
        assert run.read(key) == spelled_out(value), key
    assert [run.read(key) for key in case["absent"]] == ["nothing"] * len(case["absent"])
    assert [run.read(key) for key in case["unreadable"]] == [LOST] * len(case["unreadable"])
    if "through" in case:
        assert run.entity._step_state.through() == case["through"]


# A random run. Its steps are the branches of the workflow, which run beside each
# other. A step is a list of what it does: a change, or a step inside it.


def random_step(rng, names, keys, depth, clears):
    acts = []
    for _ in range(rng.randint(1, 4)):
        kind = rng.random()
        if depth and kind < 0.45:
            acts.append(("step", *random_step(rng, names, keys, depth - 1, clears)))
        elif kind < 0.55:
            acts.append(("delete", rng.choice(keys)))
        elif clears and kind < 0.65:
            acts.append(("clear",))
        else:
            size = rng.choice([1, 1, 1, 60, 200])
            acts.append(("set", rng.choice(keys), f"v{next(names)}" * size))
    return f"s{next(names)}", acts


def played(run, step, inside, rng, fails):
    """Run ``step``, or skip it. Yields wherever another branch can go on."""
    name, acts = step
    if name in run.records:
        run.reach(name, inside)
        return
    run.start(name, inside)
    while True:
        stop = rng.randint(0, len(acts)) if rng.random() < fails else None
        for number, act in enumerate(acts):
            yield
            if number == stop:
                break
            if act[0] == "step":
                yield from played(run, act[1:], name, rng, fails)
            else:
                method, *values = act
                run.within(name, lambda m=method, v=values: getattr(run.state, m)(*v))
        else:
            yield
            if stop is None:
                run.finish(name)
                return
        run.try_again(name)
        yield


def play(run, steps, rng, *, fails, losses, pauses):
    """Play the run to its end on as many workers as it takes."""
    while True:
        branches = [played(run, step, None, rng, fails) for step in steps]
        lose_after = rng.randint(1, 25) if losses else None
        while branches and lose_after != 0:
            branch = rng.choice(branches)
            if next(branch, "ended") == "ended":
                branches.remove(branch)
            if lose_after is not None:
                lose_after -= 1
        if not branches:
            return
        losses -= 1
        rng.choice([run.lose_worker, run.pause] if pauses else [run.lose_worker])()


def all_run_once(steps, state):
    """What the steps leave when each runs once, one after the other."""
    for _, acts in steps:
        for act in acts:
            if act[0] == "step":
                all_run_once([act[1:]], state)
            elif act[0] == "set":
                state[act[1]] = act[2]
            elif act[0] == "delete":
                state.pop(act[1], None)
            else:
                state.clear()
    return state


def check_random_run(seed, limit=None):
    """``limit`` is how much a step can record. None is more than any here."""
    rng = random.Random(seed)
    names = iter(range(1_000_000))
    beside = rng.randint(1, 3)
    # Steps beside each other that share no key have one right answer too.
    share = beside == 1 or rng.random() < 0.7
    keys = [["a", "b", "c"] if share else [f"{n}a", f"{n}b"] for n in range(beside)]
    steps = [random_step(rng, names, keys[n], depth=2, clears=share) for n in range(beside)]
    run = Run()
    # After a pause, a value that was too large reads as what the state saved
    # there holds, which can be a later one. So those runs only lose workers.
    fails, losses = rng.choice([0, 0.3, 0.5]), rng.randint(0, 3)
    play(run, steps, rng, fails=fails, losses=losses, pauses=limit is None)
    every_key = sorted({key for some in keys for key in some})
    left = {key: run.read(key) for key in every_key}

    def same(read, wanted):
        """A value that was too large may be lost, but it's never another one."""
        return all(
            read[key] == wanted.get(key, "nothing") or (limit is not None and read[key] == LOST)
            for key in every_key
        )

    if beside == 1 or not share:
        assert same(left, all_run_once(steps, {})), "not what the steps set"
    order = run.finished()
    rng.shuffle(order)
    if limit is None:
        by_the_records = {key: run.by_the_records().get(key, "nothing") for key in every_key}
        assert by_the_records == left, "the records say otherwise"
    run.next_worker(order)
    assert same({key: run.read(key) for key in every_key}, left), "the next worker reads otherwise"


@pytest.mark.parametrize("seed", range(300))
def test_the_next_worker_reads_what_this_one_left(seed):
    check_random_run(seed)


@pytest.mark.parametrize("seed", range(300))
def test_a_value_that_was_too_large_is_never_another_one(monkeypatch, seed):
    limit = [120, 300, 700][seed % 3]
    monkeypatch.setattr(_step_state, "_EVIDENCE_LIMIT", limit)
    check_random_run(seed, limit)


@pytest.mark.parametrize(
    "lost",
    [
        '{"cleared_at":null,"changes":[{"key":"a","at":1,"too_large":true}]}',
        '{"all_too_large_at":1}',
    ],
)
def test_a_lost_value_stays_lost_when_the_step_around_it_clears_and_reaches_it_again(
    monkeypatch, lost
):
    run = Run()
    run.records["load"] = [lost.encode()]
    run.start("around")
    run.within("around", run.state.clear)
    run.start("inner", "around")
    run.reach("load", "inner")
    assert run.read("a") == LOST
    # So small that the inner step's record names no key.
    monkeypatch.setattr(_step_state, "_EVIDENCE_LIMIT", 30)
    run.finish("inner")
    run.try_again("around")
    run.within("around", run.state.clear)
    assert run.read("a") == "nothing"
    run.reach("inner", "around")
    assert run.read("a") == LOST


def test_a_record_without_keys_changes_no_other_key_on_the_worker_that_wrote_it(monkeypatch):
    run = Run()
    run.records["beside"] = [b'{"cleared_at":null,"changes":[{"key":"b","at":1,"value":"b"}]}']
    run.start("around")
    run.start("inner", "around")
    run.within("inner", lambda: run.state.set("a", "a"))
    with monkeypatch.context() as patch:
        patch.setattr(_step_state, "_EVIDENCE_LIMIT", 30)
        run.finish("inner")
    run.try_again("around")
    run.reach("inner", "around")
    run.reach("beside")
    assert run.state.to_dict() == {"a": "a", "b": "b"}


def test_a_change_isnt_taken_for_that_of_the_step_around_it():
    """Two workers can give both the same time."""
    run = Run()
    run.start("outer")
    run.within("outer", lambda: run.state.set("log", "outer"))
    run.try_again("outer")
    at = run.running["outer"][0]._latest.of("log").at
    inner = {"cleared_at": None, "changes": [{"key": "log", "at": at, "value": "inner"}]}
    run.records["inner"] = [json.dumps(inner).encode()]
    run.reach("inner", "outer")
    assert run.read("log") == "inner"
