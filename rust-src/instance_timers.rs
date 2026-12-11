//! Python bridge for timers set and cancelled by key on an agent instance.
//!
//! The Python `ctx.timers` API builds its public `Timer` from these plain
//! values. A refusal arrives as `InstanceTimerError(code, message,
//! retryable)`: `code` is sdk-core's `ErrorCode` in SCREAMING_SNAKE form and
//! `retryable` is sdk-core's own verdict, so Python keeps no table of either.

use agnt5_sdk_core::error::{ErrorCode, SdkError};
use agnt5_sdk_core::instance_timers::{
    InstanceTimerCancel, InstanceTimerCancelOutcome, InstanceTimerInfo,
};
use pyo3::create_exception;
use pyo3::prelude::*;

create_exception!(
    _core,
    InstanceTimerError,
    pyo3::exceptions::PyException,
    "An instance-timer request the runtime refused. args are (code, message)."
);

/// A timer on an agent instance, as the runtime answered it.
#[pyclass(frozen)]
#[derive(Clone)]
pub struct PyInstanceTimer {
    #[pyo3(get)]
    pub timer_id: String,
    #[pyo3(get)]
    pub key: String,
    #[pyo3(get)]
    pub state: String,
    #[pyo3(get)]
    pub due_at_ns: i64,
    #[pyo3(get)]
    pub thread_id: String,
    /// The event's data, as JSON.
    #[pyo3(get)]
    pub content: Vec<u8>,
    #[pyo3(get)]
    pub set_at_ns: i64,
    #[pyo3(get)]
    pub set_by_run_id: String,
    #[pyo3(get)]
    pub event_id: Option<String>,
    #[pyo3(get)]
    pub taken_by_run_id: Option<String>,
}

impl From<InstanceTimerInfo> for PyInstanceTimer {
    fn from(timer: InstanceTimerInfo) -> Self {
        Self {
            timer_id: timer.timer_id,
            key: timer.key,
            state: timer.state,
            due_at_ns: timer.due_at_ns,
            thread_id: timer.thread_id,
            content: timer.content,
            set_at_ns: timer.set_at_ns,
            set_by_run_id: timer.set_by_run_id,
            event_id: timer.event_id,
            taken_by_run_id: timer.taken_by_run_id,
        }
    }
}

/// What a cancel found, and the timer as it now stands.
#[pyclass(frozen)]
#[derive(Clone)]
pub struct PyInstanceTimerCancel {
    /// `cancelled_pending`, `cancelled_fired`, `already_taken`,
    /// `already_cancelled` or `not_found`.
    #[pyo3(get)]
    pub outcome: String,
    #[pyo3(get)]
    pub timer: Option<PyInstanceTimer>,
}

impl From<InstanceTimerCancel> for PyInstanceTimerCancel {
    fn from(cancel: InstanceTimerCancel) -> Self {
        let outcome = match cancel.outcome {
            InstanceTimerCancelOutcome::CancelledPending => "cancelled_pending",
            InstanceTimerCancelOutcome::CancelledFired => "cancelled_fired",
            InstanceTimerCancelOutcome::AlreadyTaken => "already_taken",
            InstanceTimerCancelOutcome::AlreadyCancelled => "already_cancelled",
            InstanceTimerCancelOutcome::NotFound => "not_found",
            // A newer runtime's outcome this SDK can't name: Python refuses
            // it rather than guess whether the timer is still live.
            _ => "unknown",
        };
        Self {
            outcome: outcome.to_string(),
            timer: cancel.timer.map(PyInstanceTimer::from),
        }
    }
}

/// sdk-core's code as the string Python sees, `InstanceTimersNotEnabled`
/// becoming `INSTANCE_TIMERS_NOT_ENABLED`. Derived from the variant's name,
/// so the codes stay defined once, in sdk-core.
pub(crate) fn error_code(code: ErrorCode) -> String {
    let name = format!("{code:?}");
    let mut screaming = String::with_capacity(name.len() + 8);
    for (index, character) in name.chars().enumerate() {
        if character.is_ascii_uppercase() && index > 0 {
            screaming.push('_');
        }
        screaming.push(character.to_ascii_uppercase());
    }
    screaming
}

pub fn instance_timer_error(error: SdkError) -> PyErr {
    let code = error_code(error.code());
    let retryable = error.is_retryable();
    let message = match &error {
        // The runtime's own words; the variant's prefix adds nothing for a
        // Python caller.
        SdkError::InstanceTimer { message, .. } => message.clone(),
        other => other.to_string(),
    };
    InstanceTimerError::new_err((code, message, retryable))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_are_sdk_cores_in_screaming_snake_case() {
        assert_eq!(
            error_code(ErrorCode::InstanceTimersNotEnabled),
            "INSTANCE_TIMERS_NOT_ENABLED"
        );
        assert_eq!(error_code(ErrorCode::StaleAuthority), "STALE_AUTHORITY");
        assert_eq!(error_code(ErrorCode::InvalidInput), "INVALID_INPUT");
        assert_eq!(
            error_code(ErrorCode::ServiceUnavailable),
            "SERVICE_UNAVAILABLE"
        );
        assert_eq!(error_code(ErrorCode::InternalError), "INTERNAL_ERROR");
    }
}
