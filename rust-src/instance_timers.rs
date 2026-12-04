//! Python bridge for timers set by key on an agent instance.
//!
//! The Python `ctx.timers` API builds its public `Timer` from these plain
//! values. A refusal arrives as `InstanceTimerError(code, message)`, where
//! `code` is a stable string Python branches on.

use agnt5_sdk_core::error::{ErrorCode, SdkError};
use agnt5_sdk_core::instance_timers::InstanceTimerInfo;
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

/// The stable code Python sees for a refused request.
fn error_code(code: ErrorCode) -> &'static str {
    match code {
        ErrorCode::InstanceTimersNotEnabled => "INSTANCE_TIMERS_NOT_ENABLED",
        ErrorCode::StaleAuthority => "STALE_AUTHORITY",
        ErrorCode::InvalidInput | ErrorCode::InvalidMessage | ErrorCode::InvalidState => {
            "INVALID_ARGUMENT"
        }
        ErrorCode::ResourceExhausted | ErrorCode::QuotaExceeded => "RESOURCE_EXHAUSTED",
        ErrorCode::ServiceUnavailable
        | ErrorCode::ConnectionFailed
        | ErrorCode::ConnectionTimeout => "UNAVAILABLE",
        _ => "INTERNAL",
    }
}

pub fn instance_timer_error(error: SdkError) -> PyErr {
    InstanceTimerError::new_err((error_code(error.code()), error.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_runtime_without_timer_keys_has_its_own_code() {
        assert_eq!(
            error_code(ErrorCode::InstanceTimersNotEnabled),
            "INSTANCE_TIMERS_NOT_ENABLED"
        );
        assert_eq!(error_code(ErrorCode::StaleAuthority), "STALE_AUTHORITY");
        assert_eq!(error_code(ErrorCode::InternalError), "INTERNAL");
    }
}
