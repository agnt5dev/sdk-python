"""What one worker leaves in ``ctx.state``, and what the next one reads.

Each test plays a run in which steps run inside and beside each other, fail and
are tried again, and lose their worker. The next worker only has the records of
the finished steps, so it has to read the same values from those.
"""

import json
import random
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
RUNS = SHARED["runs"]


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

    def __init__(self, recovery=True):
        #: Without it, the run does what it does on a runtime that hands nothing back.
        self.recovery = recovery
        self.records = {}
        # Where the runtime wrote each outcome, one after the other.
        self.ended_at = {}
        self.inside = {}
        self.saved = {}
        #: Whether any worker got to a step that changed the state, but didn't record how.
        self.reached_markers = False
        #: Whether a pause saved a change that no record has.
        self.saved_more = False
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
        #: The finished steps that the run got to, in this try of the step around them.
        self.reached = set()
        #: Whether this worker did, and an earlier one had run the step.
        self.reached_marker = False

    def waits(self):
        """A question or sleep is open from here on."""
        with self.entity._step_state.waits():
            pass

    def waited(self):
        self.entity._step_state.waited()

    def pause(self):
        """Save the state, as a question does. The next worker starts with it."""
        self.saved_more = self.saved_more or self.entity._step_state._has_gap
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
        self.reached = {each for each in self.reached if step not in self.around(each)}
        self.begin_try(step)

    def around(self, step):
        """The steps around ``step``."""
        while (step := self.inside[step]) is not None:
            yield step

    def finish(self, step, returned=True):
        self.end_try(step)
        changes, _ = self.running.pop(step)
        self.ended[step] = changes
        self.reached.add(step)
        self.records[step] = [
            item.payload for item in changes.recorded_with(()) if item.evidence_type == STEP_CHANGES
        ]
        self.ended_at[step] = len(self.ended_at) + 1
        if returned:
            changes.ends()

    def reach(self, step, inside=None):
        """Skip ``step``, which finished before."""
        if step not in self.running:
            self.call(step, inside)
        changes, _ = self.running.pop(step)
        self.reached.add(step)
        if self.recovery:
            changes.replay(
                [ActivationEvidence.inline(STEP_CHANGES, record) for record in self.records[step]],
                self.ended_at.get(step, 0),
            )
        if self.has_marker(step):
            self.reached_markers = True
            # Nothing is missing on the worker that ran the step.
            self.reached_marker = self.reached_marker or step not in self.ended
        changes.ends()

    def has_marker(self, step):
        """Whether ``step`` recorded only that it changed the state, after what the last pause
        saved."""
        through = json.loads(self.saved.get(THROUGH, "{}"))
        return any(
            record.get("not_recorded") and record["at"] > through.get("at", 0)
            for record in map(json.loads, self.records[step])
        )

    def has_every_step(self):
        """Whether the run got to all steps that finished."""

        def reached(step):
            # One inside a step that was skipped isn't called.
            around = self.inside[step]
            return step in self.reached or (around in self.records and reached(around))

        return all(map(reached, self.records))

    def changed_at(self, step, key):
        """The ``at`` that the record of ``step`` has for its change to ``key``."""
        [record] = map(json.loads, self.records[step])
        named = [change["at"] for change in record["changes"] if change["key"] == key]
        return named[0] if named else record["cleared_at"]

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
            **({THROUGH: json.dumps(saved["through"])} if "through" in saved else {}),
        }
        run.lose_worker()
    for step, record in case.get("records", {}).items():
        run.records[step] = [json.dumps(record).encode()]
        run.ended_at[step] = len(run.ended_at) + 1
        run.inside[step] = None
    held = {}
    for act in case["acts"]:
        do, step, key = act["do"], act.get("step"), act.get("key")
        if do == "set":
            value = held[act["held"]] if "held" in act else spelled_out(act["value"], held)
            run.within(step, lambda act=act, value=value: run.state.set(act["key"], value))
        elif do in ("clear", "delete"):
            run.within(step, run.state.clear if do == "clear" else lambda: run.state.delete(key))
        elif do == "expect":
            assert run.read(key) == act["value"]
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
            last = {key: run.changed_at(step, key) for key, step in act.get("last", {}).items()}
            assert through.get("last", {}) == last
            held = {}
        elif do == "lose_worker":
            run.saved = {}
            run.lose_worker()
            held = {}
        elif do in ("call", "start", "reach"):
            getattr(run, do)(step, act.get("inside"))
        elif do in ("wait", "waited"):
            run.within(step, run.waits if do == "wait" else run.waited)
        elif do == "finish":
            run.finish(step)
            records = [json.loads(record) for record in run.records[step]]
            not_recorded = any(record.get("not_recorded") for record in records)
            assert not_recorded == act.get("not_recorded", False)
            if "changes" in act:
                changes = [change for record in records for change in record["changes"]]
                for change in changes:
                    change.pop("before", None)  # each SDK has its own digest
                    del change["at"]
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
    """Play the run to its end on as many workers as it takes.

    It only pauses once it got to every finished step: a known limit is that the
    changes of another are missing after that."""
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
        pauses_now = rng.choice([False, True]) and pauses and run.has_every_step()
        (run.pause if pauses_now else run.lose_worker)()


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


def check_random_run(seed, *, beside=None, limit=None):
    """``limit`` is how much a step can record. None is more than any here."""
    rng = random.Random(seed)
    names = iter(range(1_000_000))
    beside = beside or rng.randint(2, 3)
    # Steps beside each other that share no key have one right answer too.
    share = beside == 1 or rng.random() < 0.7
    keys = [["a", "b", "c"] if share else [f"{n}a", f"{n}b"] for n in range(beside)]
    steps = [random_step(rng, names, keys[n], depth=2, clears=share) for n in range(beside)]
    # After a pause, a value that was too large reads as what the state saved
    # there holds, which can be a later one. So those runs only lose workers.
    fails, losses = rng.choice([0, 0.3, 0.5]), rng.randint(0, 3)
    pauses = limit is None and rng.random() < 0.7
    schedule = rng.random()

    def played_to_its_end(recovery):
        run = Run(recovery)
        play(run, steps, random.Random(schedule), fails=fails, losses=losses, pauses=pauses)
        return run

    every_key = sorted({key for some in keys for key in some})

    def reads(run):
        return {key: run.read(key) for key in every_key}

    def same(read, wanted):
        """A value that was too large may be lost, but it's never another one."""
        return all(
            read[key] == wanted.get(key, "nothing") or (limit is not None and read[key] == LOST)
            for key in every_key
        )

    run = played_to_its_end(recovery=True)
    left = reads(run)
    if beside == 1:
        assert not any(run.has_marker(step) for step in run.records), "it ran alone"
    without = reads(played_to_its_end(recovery=False))
    right = all_run_once(steps, {})
    if run.reached_marker and not pauses:
        assert same(left, without), "it has half of the changes"
    elif not share and (run.reached_markers or run.saved_more):
        for key in every_key:
            one_of = (right.get(key, "nothing"), without[key], *([LOST] if limit else []))
            assert left[key] in one_of, "neither"
    elif beside == 1 or not share:
        assert same(left, right), "not what the steps set"

    order = run.finished()
    rng.shuffle(order)
    if any(run.has_marker(step) for step in order):
        left = json.loads(run.saved.get("workflow_state", "{}"))
    elif limit is None and not run.saved_more:
        by_the_records = {key: run.by_the_records().get(key, "nothing") for key in every_key}
        assert by_the_records == left, "the records say otherwise"
    run.next_worker(order)
    assert same(reads(run), left), "the next worker reads otherwise"


@pytest.mark.parametrize("seed", range(300))
def test_the_next_worker_reads_what_steps_that_ran_alone_left(seed):
    check_random_run(seed, beside=1)


@pytest.mark.parametrize("seed", range(300))
def test_the_next_worker_reads_all_or_nothing_of_what_steps_side_by_side_left(seed):
    """Nothing is what the last pause saved."""
    check_random_run(seed)


@pytest.mark.parametrize("beside", [1, None], ids=["alone", "side by side"])
@pytest.mark.parametrize("seed", range(300))
def test_a_value_that_was_too_large_is_never_another_one(monkeypatch, seed, beside):
    limit = [120, 300, 700][seed % 3]
    monkeypatch.setattr(_step_state, "_EVIDENCE_LIMIT", limit)
    check_random_run(seed, beside=beside, limit=limit)


def test_a_pause_in_a_step_tried_again_knows_what_steps_side_by_side_left():
    """Their changes are in no record, so only the saved state has them."""
    run = Run()
    run.start("around")
    run.start("first", "around")
    run.start("second", "around")
    run.within("first", lambda: run.state.set("votes", 1))
    run.within("second", lambda: run.state.set("votes", 2))
    run.finish("first")
    run.finish("second")
    run.try_again("around")
    run.pause()
    run.start("around")
    for step in ("first", "second"):
        run.reach(step, "around")
        assert run.read("votes") == 2


@pytest.mark.parametrize("unknown", ["first", "second"])
def test_a_key_that_other_code_changed_stays_when_the_order_of_the_steps_is_unknown(unknown):
    """A runtime can leave out where it wrote how a step ended."""
    run = Run()
    for step, value in (("first", 1), ("second", 2)):
        run.start(step)
        run.within(step, lambda value=value: run.state.set("count", value))
        run.within(step, lambda step=step: run.state.set(step, "done"))
        run.finish(step)
    del run.ended_at[unknown]
    run.lose_worker()
    run.state.set("count", 0)
    run.reach("first")
    assert run.read("count") == 1, "nothing ended before it, so the change can only be older"
    run.state.set("count", 10)
    run.reach("second")
    assert run.read("count") == 10
    assert run.read("second") == "done"


def test_a_key_that_other_code_changed_is_replaced_when_the_order_is_known():
    run = Run()
    for step, value in (("first", 1), ("second", 2)):
        run.start(step)
        run.within(step, lambda value=value: run.state.set("count", value))
        run.finish(step)
    run.lose_worker()
    run.reach("first")
    run.state.set("count", 10)
    run.reach("second")
    assert run.read("count") == 2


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


def set_beside_another(run, inside, value):
    """Step ``c`` sets the key while ``b`` runs, so its change is in no record."""
    run.start("b", inside)
    run.start("c", inside)
    run.finish("b")
    run.within("c", lambda: run.state.set("doc", value))
    run.finish("c")


@pytest.mark.parametrize("first", ["set", "clear"])
def test_a_step_tried_again_keeps_an_unrecorded_change_made_after_its_inner_step(first):
    """Its code between the two inner steps sees that change as well, and can build on it."""
    run = Run()
    run.state.set("doc", {"old": 1})
    run.start("outer")
    run.start("a", "outer")
    run.within("a", run.state.clear if first == "clear" else lambda: run.state.set("doc", {"a": 1}))
    run.finish("a")
    set_beside_another(run, "outer", {"c": 1})
    run.within("outer", lambda: run.state.set("doc", {"c": 1, "outer": 1}))

    run.try_again("outer")
    run.reach("a", "outer")
    assert run.read("doc") == {"c": 1, "outer": 1}
    run.within("outer", lambda: run.state.set("doc", {**run.read("doc"), "between": 1}))
    run.reach("b", "outer")
    run.reach("c", "outer")
    run.finish("outer")
    assert run.read("doc") == {"c": 1, "outer": 1, "between": 1}


def tried_program(rng):
    """Steps that run before a step that is tried again, and what that runs: its own code, steps,
    and steps side by side. Each change is an entry added to one of two values."""

    def change():
        return rng.choice(["edit", "copy", "count"]), rng.choice("pq")

    def part(kinds):
        kind = rng.choice(kinds)
        if kind == "code":
            return kind, [change()]
        if kind == "step":
            return kind, [change() for _ in range(rng.randint(1, 2))]
        return kind, [[change() for _ in range(rng.randint(0, 2))] for _ in range(2)]

    return (
        [part(["code", "step"]) for _ in range(rng.randint(0, 2))],
        [part(["code", "step", "beside"]) for _ in range(rng.randint(2, 5))],
    )


def run_tried_program(program, tries, recovery=True):
    """``tries`` says after how many parts each try ends, and whether the worker is lost then."""
    before, inside = program
    run = Run(recovery)

    def make(step, name, changes):
        for how, key in changes:
            value = run.within(step, lambda key=key: run.state.get(key)) or {}
            if how == "edit" and value:
                value[name] = 1
                continue
            entry = {"n": value.get("n", 0) + 1} if how == "count" else {name: 1}
            new = {**value, **entry}
            run.within(step, lambda key=key, new=new: run.state.set(key, new))

    def go(parts, step):
        for n, (kind, changes) in enumerate(parts):
            name = f"{step or 'run'}-{n}"
            if kind == "code":
                make(step, name, changes)
                continue
            steps = {name: changes} if kind == "step" else dict(zip((name, name + "b"), changes))
            if name in run.records:
                for each in steps:
                    run.reach(each, step)
                continue
            for each in steps:
                run.start(each, step)
            for each, its_changes in steps.items():
                make(each, each, its_changes)
                run.finish(each)

    go(before, None)
    run.start("outer")
    for parts, lost in tries:
        go(inside[:parts], "outer")
        if lost:
            run.lose_worker()
            go(before, None)
            run.start("outer")
        else:
            run.try_again("outer")
    go(inside, "outer")
    run.finish("outer")
    return {(key, name) for key, value in run.state._state.items() for name in value}


@pytest.mark.parametrize("seed", range(400))
def test_a_step_tried_again_finds_what_it_does_without_recovery(seed):
    """What the run has without recovery, and would have without a failure, is there with it too."""
    rng = random.Random(seed)
    program = tried_program(rng)
    tries = [
        (rng.randint(0, len(program[1])), rng.random() < 0.4) for _ in range(rng.randint(1, 3))
    ]
    without_recovery = run_tried_program(program, tries, recovery=False)
    assert run_tried_program(program, tries) >= without_recovery & run_tried_program(program, [])


def run_beside_workflow_code(parts, recovery=True):
    """Parts of a workflow, one after the other. In "beside", workflow code adds its entry between
    a step's call and the step's own code. A "sleep" pauses the run, and the next worker starts at
    the top."""
    run = Run(recovery)

    def add(step, how, key, name):
        value = run.within(step, lambda: run.state.get(key))
        if how == "edit" and value is not None:
            value[name] = 1
        else:
            run.within(step, lambda: run.state.set(key, {**(value or {}), name: 1}))

    def go(slept):
        for n, (kind, key, *hows) in enumerate(parts):
            name = f"s{n}"
            if kind == "sleep":
                if n > slept:
                    run.waits()
                    run.pause()
                    return n
                continue
            if kind == "code":
                add(None, hows[0], key, f"w{n}")
                continue
            run.state.get(key)
            run.call(name)
            if kind == "beside":
                add(None, hows[1], key, f"w{n}")
            if name in run.records:
                run.reach(name)
                continue
            run.start(name)
            if kind == "new":
                run.within(name, lambda key=key: run.state.set(key, {}))
            else:
                add(name, hows[0], key, name)
            run.finish(name)
        return None

    slept = -1
    while slept is not None:
        slept = go(slept)
    return {(key, name) for key, value in run.state._state.items() for name in value}


@pytest.mark.parametrize("seed", range(300))
def test_what_workflow_code_changes_before_a_called_step_runs_stays_after_a_pause(seed):
    """And so does what the step changed: the run has all that it has without recovery."""
    rng = random.Random(seed)
    parts = [
        (
            rng.choice(["new", "code", "step", "beside", "beside", "sleep"]),
            rng.choice("pq"),
            rng.choice(["edit", "copy"]),
            rng.choice(["edit", "copy"]),
        )
        for _ in range(rng.randint(2, 6))
    ]
    once = run_beside_workflow_code([part for part in parts if part[0] != "sleep"])
    without_recovery = run_beside_workflow_code(parts, recovery=False)
    assert run_beside_workflow_code(parts) >= without_recovery & once
