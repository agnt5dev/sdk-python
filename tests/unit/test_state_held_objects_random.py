"""Random runs that hold lists and dicts of ``ctx.state`` and edit them in place.

Each run is played three times: without anything going wrong, and with the same
retries, pauses and lost workers with and without recorded changes. With them,
the state must keep whatever it keeps without them.
"""

import random
from collections import Counter

import pytest

from agnt5 import StateLoadError, _step_state

from .test_step_state_workers import Run, clock  # noqa: F401 - a fixture


class PausedError(Exception):
    pass


class HeldRun(Run):
    def __init__(self, recovery):
        self.recovery = recovery
        super().__init__()

    def lose_worker(self):
        super().lose_worker()
        if not self.recovery:
            self.entity._step_state = None

    def pause(self):
        if self.recovery:
            super().pause()
        else:
            self.saved = {"workflow_state": self.as_json()}
            self.lose_worker()

    def as_json(self):
        import json

        return json.dumps(self.state._state)

    def within(self, step, act):
        return super().within(step, act) if self.recovery else act()

    def call(self, step, inside=None):
        if self.recovery:
            super().call(step, inside)

    def returned(self, step):
        if self.recovery:
            self.ended[step].ends()

    def start(self, step, inside=None):
        if self.recovery:
            super().start(step, inside)

    def try_again(self, step):
        if self.recovery:
            super().try_again(step)

    def finish(self, step):
        if self.recovery:
            super().finish(step, returned=False)
        else:
            self.records[step] = []

    def reach(self, step, inside=None):
        if self.recovery:
            super().reach(step, inside)


# A program: the workflow's code, as a list of acts. An entry is unique to the
# act that adds it, so one that is there twice was added by code that ran twice.


class Program:
    def __init__(self, rng, *, beside, late, large, reads_saved):
        self.rng, self.beside, self.late, self.large = rng, beside, late, large
        self.numbers = iter(range(10_000))
        first = "ensure" if reads_saved else "set"
        self.acts = [(first, key, self.entry()) for key in ("rows", "doc")]
        for _ in range(rng.randint(2, 7)):
            kind = rng.random()
            if beside and kind < 0.4:
                self.acts.append(("beside", [self.step(2) for _ in range(2)]))
            elif kind < 0.55:
                self.acts.append(self.step(2))
            elif kind < 0.7:
                self.acts.append(("pause", next(self.numbers)))
            elif kind < 0.8:
                self.acts.append(self.each())
            else:
                self.acts.append(self.edit())
            if late:
                self.acts.append(("join",))
        self.acts.append(("join",))

    def entry(self):
        name = f"e{next(self.numbers)}"
        big = self.large and self.rng.random() < 0.15
        return {"id": name, **({"text": "x" * 3000} if big else {})}

    def edit(self, in_step=False):
        rng = self.rng
        key = rng.choice(["rows", "doc"])
        kind = rng.random()
        if kind < 0.25:
            return ("hold", key, rng.choice(["a", "b"]), rng.random() < 0.4)
        if kind < 0.6:
            return ("add", rng.choice([key, "a", "b"]), self.entry(), rng.choice([0, 0, 1]))
        if kind < 0.75:
            return ("mark", rng.choice(["a", "b"]), f"m{next(self.numbers)}")
        if kind < 0.85:
            return (rng.choice(["again", "anew"]), key)
        if in_step and kind < 0.92:
            return ("set", key, self.entry())
        if in_step and self.late:
            return ("late", key, self.entry(), rng.random() < 0.3 and not self.beside)
        return ("add", key, self.entry(), 1)

    def each(self):
        """Steps side by side, whose results the workflow adds as they come."""
        where = self.rng.choice(["rows", "doc", "a", "b"])

        def acts():
            count = self.rng.randint(0, 3) if self.beside else 0
            return [self.edit(in_step=True) for _ in range(count)]

        return ("each", where, [(self.step(0, acts()), self.entry()) for _ in range(3)])

    def step(self, depth, acts=None):
        if acts is not None:
            return ("step", f"s{next(self.numbers)}", list(acts))
        acts = []
        for _ in range(self.rng.randint(1, 4)):
            kind = self.rng.random()
            if depth and kind < 0.35:
                acts.append(self.step(depth - 1))
            elif depth and self.beside and kind < 0.45:
                acts.append(("beside", [self.step(depth - 1) for _ in range(2)]))
            elif kind > 0.93:
                acts.append(("pause", next(self.numbers)))
            else:
                acts.append(self.edit(in_step=True))
        return ("step", f"s{next(self.numbers)}", acts)


def fresh(key, entry):
    return [dict(entry)] if key == "rows" else {"items": [dict(entry)]}


def items_of(value):
    return value.get("items") if isinstance(value, dict) else value


class Player:
    def __init__(self, program, run, seed, *, fails, losses, pauses=True):
        self.program, self.run = program, run
        self.rng = random.Random(seed)
        self.fails, self.losses, self.pauses = fails, losses, pauses
        self.answered = set()
        self.tries = Counter()

    def play(self):
        while True:
            self.left_running = []
            stop = self.rng.randint(1, 30) if self.losses else None
            branch = self.code(self.program.acts, None, {})
            try:
                for _ in branch:
                    if stop is not None:
                        stop -= 1
                        if not stop:
                            break
                else:
                    return self.run
            except PausedError:
                self.run.pause()
                continue
            self.losses -= 1
            self.run.lose_worker()

    def code(self, acts, step, held):
        for act in acts:
            yield
            if act[0] == "step":
                yield from self.step(act, step, held)
            elif act[0] == "beside":
                branches = [self.step(one, step, held) for one in act[1]]
                for branch in branches:
                    next(branch)  # All are called before any of them goes on.
                asked = None
                while branches:
                    branch = self.rng.choice(branches)
                    try:
                        ended = next(branch, "ended") == "ended"
                    except PausedError as error:
                        # The others still run, or go on to their end first.
                        if self.rng.random() < 0.5:
                            raise
                        asked, ended = error, True
                    if ended:
                        branches.remove(branch)
                    yield
                if asked:
                    raise asked
            elif act[0] == "each":
                left = [(self.step(one, step, held), entry) for one, entry in act[2]]
                for branch, _ in left:
                    next(branch)
                while left:
                    branch, entry = self.rng.choice(left)
                    if next(branch, "ended") == "ended":
                        left.remove((branch, entry))
                        self.run.within(step, lambda e=entry: self.act(("add", act[1], e, 1), held))
                    yield
            elif act[0] == "pause":
                if self.pauses and act[1] not in self.answered:
                    self.answered.add(act[1])
                    raise PausedError
            elif act[0] == "join":
                for by, late in self.left_running:
                    self.run.within(by, lambda late=late: self.act(late, held))
                self.left_running = []
            elif act[0] == "late":
                _, key, entry, sets = act
                late = ("set", key, entry) if sets else ("add", key, entry, 1)
                self.left_running.append((step, late))
            else:
                self.run.within(step, lambda act=act: self.act(act, held))

    def step(self, act, inside, held):
        _, name, acts = act
        self.run.call(name, inside)
        yield
        # The runtime takes a while to answer, and longer for some.
        for _ in range(self.rng.choice([0, 0, 1, 4])):
            yield
        if name in self.run.records:
            self.run.reach(name, inside)
            return
        self.run.start(name, inside)
        while True:
            stop = None
            if self.tries[name] < 3 and self.rng.random() < self.fails:
                stop = self.rng.randint(0, len(acts))
            self.tries[name] += 1
            yield from self.code(acts[:stop], name, dict(held))
            if stop is None:
                self.run.finish(name)
                for _ in range(self.rng.choice([0, 0, 1, 4])):
                    yield
                self.run.returned(name)
                return
            self.run.try_again(name)
            yield

    def act(self, act, held):
        state, do = self.run.state, act[0]
        if do == "set" or (do == "ensure" and state.get(act[1]) is None):
            state.set(act[1], fresh(act[1], act[2]))
        elif do == "hold":
            _, key, name, item = act
            value = state.get(key)
            rows = items_of(value) if value is not None else None
            # Always the same item, so not by its place.
            oldest = min(rows, key=lambda row: int(row["id"][1:])) if rows else None
            held[name] = oldest if item else value
        elif do == "add":
            _, where, entry, at_end = act
            value = state.get(where) if where in ("rows", "doc") else held.get(where)
            rows = items_of(value) if value is not None else None
            if isinstance(rows, list):
                rows.insert(len(rows) if at_end else 0, dict(entry))
        elif do == "mark":
            value = held.get(act[1])
            if isinstance(value, dict):
                value[act[2]] = True
        elif do == "again" and state.get(act[1]) is not None:
            state.set(act[1], state.get(act[1]))
        elif do == "anew" and state.get(act[1]) is not None:
            state.set(act[1], state.get(act[1]).copy())


def kept(state):
    """Each entry in the state, and each mark with the entry that it is on."""
    found = Counter()
    for key, value in state.items():
        if isinstance(value, dict):
            found.update((key, name) for name in value if name != "items")
        for item in items_of(value):
            found[(key, item["id"])] += 1
            found.update((key, item["id"], name) for name in item if name not in ("id", "text"))
    return found


def check_held_run(seed, limit=None):
    rng = random.Random(seed)
    beside, late, reads_saved = rng.random() < 0.3, rng.random() < 0.3, rng.random() < 0.5
    program = Program(
        rng, beside=beside, late=late, large=limit is not None, reads_saved=reads_saved
    )
    fails, losses = rng.choice([0, 0.4]), rng.choice([0, 0, 1, 2])
    if rng.random() < 0.2:
        program.acts = [act for act in program.acts if act[0] != "pause"]
    return check_program(program, seed, fails, losses, limit)


def check_program(program, seed, fails, losses, limit=None):
    beside, late = program.beside, program.late

    def played(recovery, fails=fails, losses=losses, pauses=True):
        player = Player(program, HeldRun(recovery), seed, fails=fails, losses=losses, pauses=pauses)
        run = player.play()
        return run, bool(player.answered)

    run, paused = played(False)
    off = run.state._state
    try:
        run, _ = played(True)
        run.state.to_dict()
    except StateLoadError:
        assert limit is not None and (losses or fails), "a value was lost for no reason"
        return
    on = run.state._state
    if not fails and not losses and not paused:
        assert on == off, "recording alone changed the state"
        return
    whole = kept(played(False, 0, 0, pauses=False)[0].state._state)
    with_it, without = kept(on), kept(off)
    missing = [entry for entry in without if entry in whole and entry not in with_it]
    if beside and fails and sets_in_steps(program.acts):
        # A step that gives the key a new value when it's tried again, and gets
        # to a step inside it that had finished, goes back to what that one left.
        missing = []
    if late:
        # Nothing says where the items of a value are that late work changed. So
        # an item that the workflow holds isn't in the state any more.
        missing = [entry for entry in missing if len(entry) < 3]
    assert not missing, "lost what it keeps without recorded changes"
    if not fails:
        # A step that is tried again adds its entries again, in any case. And
        # what the workflow edits after such late work can come back twice.
        # So does one that asks a question, which starts again after the answer.
        again = added_again(program.acts)
        twice = [
            entry
            for entry, times in with_it.items()
            if times > 1 and without[entry] == 1 and entry[1] not in again
        ]
        assert not twice or late, "added twice"
    return on, off


def added_again(acts, *, asks=False):
    """The entries that steps add which are open at a pause inside one of them."""
    found = set()
    for act in acts:
        if act[0] == "step":
            inside = asks or "'pause'" in repr(act[2])
            found |= added_again(act[2], asks=inside)
        elif act[0] == "beside":
            inside = asks or "'pause'" in repr(act[1])
            found |= added_again(act[1], asks=inside)
        elif act[0] == "each":
            inside = asks or "'pause'" in repr(act[2])
            found |= added_again([step for step, _ in act[2]], asks=inside)
            if inside:
                # The workflow's own, which it adds again too.
                found |= {entry["id"] for _, entry in act[2]}
        elif asks and act[0] in ("add", "set"):
            found.add(act[2]["id"])
    return found


def sets_in_steps(acts):
    for act in acts:
        inside = act[1] if act[0] == "beside" else act[2] if act[0] == "step" else ()
        if any(one[0] in ("anew", "set") for one in inside) or sets_in_steps(inside):
            return True
    return False


@pytest.mark.parametrize("seed", range(400))
def test_nothing_is_lost_that_is_kept_without_recorded_changes(seed):
    check_held_run(seed)


@pytest.mark.parametrize("seed", range(400))
def test_nor_when_a_value_is_too_large_to_record(monkeypatch, seed):
    monkeypatch.setattr(_step_state, "_EVIDENCE_LIMIT", 2500)
    check_held_run(seed, 2500)
