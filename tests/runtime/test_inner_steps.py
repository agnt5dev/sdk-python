"""Steps that run other steps, across a pause and across SDK versions.

A run that waits on a timer takes about a minute to go on, because the runtime
keeps it leased to the worker that paused it. So the runs share two worker
hand-overs, one from a released version and one back to it, and the tests read
how each run ended.
"""

from __future__ import annotations

import uuid

import httpx
import pytest

pytestmark = pytest.mark.runtime

APP = "inner_steps_app.py"
ORDINARY = {
    "plain_steps": ["lookup", "refund", "notify"],
    "loop_with_one_name": ["item 0", "item 1", "item 2", "item 3"],
    "steps_together": ["part 0", "part 1", "part 2", "last part"],
    "nested_step_last": ["inner charge", "notify"],
}
AFTER_A_NESTED_STEP = {
    "step_after_a_nested_one": ["inner charge", "ship", "notify"],
    "same_name_inside_and_out": ["inner charge", "own charge"],
}


class Run:
    """A run of one of the app's workflows, paused, or stopped being watched once ``until`` ran."""

    def __init__(
        self, workers, workflow: str, seconds: float = 0.0, until: list[str] | None = None, **inputs
    ) -> None:
        self.runtime = runtime = workers.runtime
        self.workers, self.workflow = workers, workflow
        self.key = uuid.uuid4().hex[:8]
        self.id = (
            runtime.client()
            .submit(
                workflow,
                {"run_key": self.key, "seconds": seconds, **inputs},
                component_type="workflow",
            )
            .run_id
        )
        # One run at a time: the runtime's SQLite backend can fail when several
        # runs write at once.
        runtime.wait_until(
            lambda: self.ran() == until if until else runtime.status(self.id) == "paused",
            timeout=30,
            what=f"{workflow} to {'run ' + str(until) if until else 'pause'}",
            on_timeout=workers.started[-1].log_tail,
        )

    def answer(self) -> Run:
        response = httpx.post(
            f"{self.runtime.http_url}/v1/runs/{self.id}/resume",
            json={"user_response": "yes"},
            timeout=10,
        )
        assert response.status_code == 200, response.text
        return self.wait()

    def wait(self) -> Run:
        self.result = self.runtime.client().wait_for_result(self.id, timeout=120)
        return self

    def ran(self) -> list[str]:
        return [entry["ran"] for entry in self.workers.recorded() if entry["run"] == self.key]

    def assert_ran_once(self, steps: list[str]) -> None:
        assert self.result.is_success, f"{self.workflow}: {self.result.error}"
        assert self.result.output == steps, self.workflow
        assert sorted(self.ran()) == sorted(steps), self.workflow


@pytest.fixture(scope="module")
def finished_here(module_workers, released_sdk) -> dict[str, dict[str, Run]]:
    """Runs this version finished: ones a released version paused, and its own."""

    def paused(*workflows: str, seconds: float = 0.0) -> dict[str, Run]:
        return {name: Run(module_workers, name, seconds=seconds) for name in workflows}

    with module_workers.runtime.known_sqlite_lock():
        released = module_workers.start(APP, python=released_sdk)
        old = paused(*ORDINARY, "step_after_a_nested_one")
        # The timer fires once this version has taken over.
        old_timed = paused("pause_inside_a_step", seconds=4.0)
        # Between two tries: that version repeats "charge" in each.
        tries = ["charge", "call", "charge", "call"]
        old_crashed = Run(module_workers, "retried_step", until=tries, fails=2)
        released.kill()
        here = module_workers.start(APP)
        new_retried = Run(module_workers, "retried_step", until=["charge", "call"], fails=1).wait()
        new_crashed = Run(module_workers, "retried_step", until=["charge", "call"], fails=1)
        here.kill()
        here = module_workers.start(APP)
        new_timed = paused("unnamed_pause", "pause_inside_a_step", seconds=2.0)
        new = paused(*ORDINARY, *AFTER_A_NESTED_STEP)
        for run in (*old.values(), *new.values()):
            run.answer()
        for run in (*old_timed.values(), *new_timed.values(), old_crashed, new_crashed):
            run.wait()
        here.stop()
    return {
        "old": {**old, **old_timed, "crashed": old_crashed},
        "new": {**new, **new_timed, "retried": new_retried, "crashed": new_crashed},
    }


def test_a_pause_repeats_no_step(finished_here):
    """An ordinary pause, with no crash and no other version."""
    runs = finished_here["new"]
    for workflow, steps in {**ORDINARY, **AFTER_A_NESTED_STEP}.items():
        runs[workflow].assert_ran_once(steps)
    runs["unnamed_pause"].assert_ran_once(["inner charge", "notify"])
    runs["pause_inside_a_step"].assert_ran_once(["inner charge", "receipt", "ship"])
    for workflow in ("unnamed_pause", "pause_inside_a_step"):
        run = runs[workflow]
        assert run.runtime.event_types(run.id).count("timer.scheduled") == 1, workflow


def test_ordinary_runs_a_released_version_paused_finish_here(finished_here):
    for workflow, steps in ORDINARY.items():
        finished_here["old"][workflow].assert_ran_once(steps)


def test_a_finished_step_inside_an_interrupted_one_keeps_its_old_result(finished_here):
    finished_here["old"]["pause_inside_a_step"].assert_ran_once(["inner charge", "receipt", "ship"])


@pytest.mark.parametrize("when", ["retried", "crashed"])
def test_the_next_try_runs_only_the_inner_step_that_failed(finished_here, when):
    """Also when the worker stopped between the two tries."""
    run = finished_here["new"][when]
    assert run.result.is_success, run.result.error
    assert run.result.output == ["charge", "call"]
    assert run.ran() == ["charge", "call", "call"]


def test_an_old_run_that_crashed_between_two_tries_repeats_no_finished_step(finished_here):
    run = finished_here["old"]["crashed"]
    assert run.result.is_success, run.result.error
    assert run.ran() == ["charge", "call", "charge", "call", "call"]


def test_an_old_run_stops_rather_than_repeat_a_finished_step(finished_here):
    run = finished_here["old"]["step_after_a_nested_one"]
    assert not run.result.is_success
    assert "NON_DETERMINISTIC_REPLAY" in str(run.result.error)
    assert "step 'ship' already finished" in str(run.result.error)
    assert run.ran() == ["inner charge", "ship"]


def test_runs_paused_here_finish_on_a_released_version(finished_here, module_workers, released_sdk):
    """It reads the pause's data and ignores what is new in it."""
    with module_workers.runtime.known_sqlite_lock():
        here = module_workers.start(APP)
        asked = {
            Run(module_workers, workflow): steps
            for workflow, steps in {**ORDINARY, **AFTER_A_NESTED_STEP}.items()
        }
        inside = Run(module_workers, "pause_inside_a_step", seconds=6.0)
        crashed = Run(module_workers, "retried_step", until=["charge", "call"], fails=1)
        here.kill()
        module_workers.start(APP, python=released_sdk)
        for run in asked:
            run.answer()
        inside.wait()
        crashed.wait()

    for run, steps in asked.items():
        run.assert_ran_once(steps)
    # The one step a rollback repeats: a finished one inside a step that hadn't.
    assert crashed.result.is_success, crashed.result.error
    assert crashed.ran() == ["charge", "call", "charge", "call"]
    assert inside.result.is_success, inside.result.error
    assert inside.ran() == ["inner charge", "inner charge", "receipt", "ship"]
