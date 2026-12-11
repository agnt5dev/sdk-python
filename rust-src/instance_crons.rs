//! Python bridge for crons set, cancelled and listed by key on an agent
//! instance.
//!
//! The Python `ctx.crons` API builds its public `Cron` from these plain
//! values. A set the runtime refused (an invalid expression, the cron limit,
//! content over the limit) is an answer here, not an error, so Python can
//! record it as the step's result. A refusal of the request itself arrives as
//! `InstanceCronError(code, message, retryable)`, with sdk-core's code and
//! retry verdict, as `InstanceTimerError` does.

use agnt5_sdk_core::error::SdkError;
use agnt5_sdk_core::instance_crons::{
    InstanceCronCancel, InstanceCronCancelOutcome, InstanceCronInfo, InstanceCronSet,
    InstanceCronSetOutcome,
};
use pyo3::create_exception;
use pyo3::prelude::*;

create_exception!(
    _core,
    InstanceCronError,
    pyo3::exceptions::PyException,
    "An instance-cron request the runtime refused. args are (code, message, retryable)."
);

/// A cron on an agent instance, as the runtime answered it.
#[pyclass(frozen)]
#[derive(Clone)]
pub struct PyInstanceCron {
    #[pyo3(get)]
    pub key: String,
    #[pyo3(get)]
    pub cron: String,
    #[pyo3(get)]
    pub timezone: String,
    /// The content each occurrence's event carries, as JSON.
    #[pyo3(get)]
    pub content: Vec<u8>,
    #[pyo3(get)]
    pub thread_id: Option<String>,
    #[pyo3(get)]
    pub missed: String,
    #[pyo3(get)]
    pub version: i64,
    #[pyo3(get)]
    pub next_occurrence_ns: Option<i64>,
    #[pyo3(get)]
    pub last_fired_ns: Option<i64>,
    #[pyo3(get)]
    pub set_by_run_id: Option<String>,
    #[pyo3(get)]
    pub set_at_ns: i64,
    #[pyo3(get)]
    pub state: String,
}

impl From<InstanceCronInfo> for PyInstanceCron {
    fn from(cron: InstanceCronInfo) -> Self {
        Self {
            key: cron.key,
            cron: cron.cron,
            timezone: cron.timezone,
            content: cron.content,
            thread_id: cron.thread_id,
            missed: cron.missed,
            version: cron.version,
            next_occurrence_ns: cron.next_occurrence_ns,
            last_fired_ns: cron.last_fired_ns,
            set_by_run_id: cron.set_by_run_id,
            set_at_ns: cron.set_at_ns,
            state: cron.state,
        }
    }
}

/// What a set decided, with what the runtime said for a refusal.
#[pyclass(frozen)]
#[derive(Clone)]
pub struct PyInstanceCronSet {
    /// `set`, `unchanged`, `invalid`, `limit_reached`, `too_large`, or
    /// `unknown` for an outcome from a newer runtime.
    #[pyo3(get)]
    pub outcome: String,
    /// The cron as it stands, for `set` and `unchanged`.
    #[pyo3(get)]
    pub cron: Option<PyInstanceCron>,
    /// Why the runtime refused it, for `invalid`.
    #[pyo3(get)]
    pub reason: Option<String>,
    /// The cron limit, for `limit_reached`.
    #[pyo3(get)]
    pub limit: Option<u64>,
    /// The content's size and the limit, for `too_large`.
    #[pyo3(get)]
    pub size_bytes: Option<u64>,
    #[pyo3(get)]
    pub limit_bytes: Option<u64>,
}

impl From<InstanceCronSet> for PyInstanceCronSet {
    fn from(set: InstanceCronSet) -> Self {
        let mut answer = Self {
            outcome: String::new(),
            cron: set.cron.map(PyInstanceCron::from),
            reason: None,
            limit: None,
            size_bytes: None,
            limit_bytes: None,
        };
        answer.outcome = match set.outcome {
            InstanceCronSetOutcome::Set => "set",
            InstanceCronSetOutcome::Unchanged => "unchanged",
            InstanceCronSetOutcome::Invalid { reason } => {
                answer.reason = Some(reason);
                "invalid"
            }
            InstanceCronSetOutcome::LimitReached { limit } => {
                answer.limit = Some(limit);
                "limit_reached"
            }
            InstanceCronSetOutcome::TooLarge {
                size_bytes,
                limit_bytes,
            } => {
                answer.size_bytes = Some(size_bytes);
                answer.limit_bytes = Some(limit_bytes);
                "too_large"
            }
            // A newer runtime's outcome this SDK can't name: Python refuses
            // it rather than guess whether the cron is set.
            _ => "unknown",
        }
        .to_string();
        answer
    }
}

/// What a cancel found, and the cron as it now stands.
#[pyclass(frozen)]
#[derive(Clone)]
pub struct PyInstanceCronCancel {
    /// `cancelled`, `already_cancelled`, `not_found`, or `unknown`.
    #[pyo3(get)]
    pub outcome: String,
    #[pyo3(get)]
    pub cron: Option<PyInstanceCron>,
}

impl From<InstanceCronCancel> for PyInstanceCronCancel {
    fn from(cancel: InstanceCronCancel) -> Self {
        let outcome = match cancel.outcome {
            InstanceCronCancelOutcome::Cancelled => "cancelled",
            InstanceCronCancelOutcome::AlreadyCancelled => "already_cancelled",
            InstanceCronCancelOutcome::NotFound => "not_found",
            // As for a set: refused in Python rather than guessed at.
            _ => "unknown",
        };
        Self {
            outcome: outcome.to_string(),
            cron: cancel.cron.map(PyInstanceCron::from),
        }
    }
}

pub fn instance_cron_error(error: SdkError) -> PyErr {
    let code = crate::instance_timers::error_code(error.code());
    let retryable = error.is_retryable();
    let message = match &error {
        // The runtime's own words; the variant's prefix adds nothing for a
        // Python caller.
        SdkError::InstanceCron { message, .. } => message.clone(),
        other => other.to_string(),
    };
    InstanceCronError::new_err((code, message, retryable))
}

#[cfg(test)]
mod tests {
    use super::*;
    use agnt5_sdk_core::error::ErrorCode;

    fn info() -> InstanceCronInfo {
        InstanceCronInfo {
            key: "weekly".into(),
            cron: "0 9 * * 1".into(),
            timezone: "Europe/Berlin".into(),
            content: b"{}".to_vec(),
            thread_id: None,
            missed: "fire_once".into(),
            version: 1,
            next_occurrence_ns: Some(7),
            last_fired_ns: None,
            set_by_run_id: None,
            set_at_ns: 3,
            state: "active".into(),
        }
    }

    #[test]
    fn the_not_enabled_code_is_sdk_cores_in_screaming_snake_case() {
        assert_eq!(
            crate::instance_timers::error_code(ErrorCode::InstanceCronsNotEnabled),
            "INSTANCE_CRONS_NOT_ENABLED"
        );
    }

    #[test]
    fn each_set_outcome_carries_its_own_values() {
        let set = PyInstanceCronSet::from(InstanceCronSet {
            outcome: InstanceCronSetOutcome::Set,
            cron: Some(info()),
        });
        assert_eq!(set.outcome, "set");
        assert_eq!(set.cron.unwrap().key, "weekly");

        let invalid = PyInstanceCronSet::from(InstanceCronSet {
            outcome: InstanceCronSetOutcome::Invalid {
                reason: "unknown time zone".into(),
            },
            cron: None,
        });
        assert_eq!(invalid.outcome, "invalid");
        assert_eq!(invalid.reason.as_deref(), Some("unknown time zone"));

        let full = PyInstanceCronSet::from(InstanceCronSet {
            outcome: InstanceCronSetOutcome::LimitReached { limit: 20 },
            cron: None,
        });
        assert_eq!(full.outcome, "limit_reached");
        assert_eq!(full.limit, Some(20));

        let large = PyInstanceCronSet::from(InstanceCronSet {
            outcome: InstanceCronSetOutcome::TooLarge {
                size_bytes: 9,
                limit_bytes: 8,
            },
            cron: None,
        });
        assert_eq!(large.outcome, "too_large");
        assert_eq!((large.size_bytes, large.limit_bytes), (Some(9), Some(8)));
    }
}
