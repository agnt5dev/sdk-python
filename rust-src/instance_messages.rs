//! Python bridge for messages an agent instance's run sends.
//!
//! `ctx.send` builds its public result and errors from these plain values.
//! A refusal the runtime decided, such as a limit being reached, comes back
//! as an outcome with its code and reason; only a call that failed raises
//! `InstanceMessageError(code, message, retryable)`, where `code` is
//! sdk-core's `ErrorCode` in SCREAMING_SNAKE form and `retryable` is
//! sdk-core's own verdict.

use agnt5_sdk_core::error::SdkError;
use agnt5_sdk_core::instance_messages::InstanceMessageOutcome;
use pyo3::create_exception;
use pyo3::prelude::*;

create_exception!(
    _core,
    InstanceMessageError,
    pyo3::exceptions::PyException,
    "An instance-message send that failed. args are (code, message, retryable)."
);

/// How the runtime answered a send: `outcome` is `sent` or `refused`, or
/// `unknown` for an answer a newer runtime gives that this SDK can't name.
#[pyclass(frozen)]
#[derive(Clone)]
pub struct PyInstanceMessageOutcome {
    #[pyo3(get)]
    pub outcome: String,
    #[pyo3(get)]
    pub message_id: String,
    #[pyo3(get)]
    pub status: String,
    #[pyo3(get)]
    pub recipient: String,
    #[pyo3(get)]
    pub thread_id: String,
    /// The refusal's code, such as `waiting_limit`.
    #[pyo3(get)]
    pub code: String,
    /// The refusal's sentence.
    #[pyo3(get)]
    pub reason: String,
}

impl From<InstanceMessageOutcome> for PyInstanceMessageOutcome {
    fn from(outcome: InstanceMessageOutcome) -> Self {
        let empty = Self {
            outcome: String::new(),
            message_id: String::new(),
            status: String::new(),
            recipient: String::new(),
            thread_id: String::new(),
            code: String::new(),
            reason: String::new(),
        };
        match outcome {
            InstanceMessageOutcome::Sent(sent) => Self {
                outcome: "sent".into(),
                message_id: sent.message_id,
                status: sent.status,
                recipient: sent.recipient,
                thread_id: sent.thread_id,
                ..empty
            },
            InstanceMessageOutcome::Refused { code, reason } => Self {
                outcome: "refused".into(),
                code,
                reason,
                ..empty
            },
            _ => Self {
                outcome: "unknown".into(),
                ..empty
            },
        }
    }
}

pub fn instance_message_error(error: SdkError) -> PyErr {
    let code = crate::instance_timers::error_code(error.code());
    let retryable = error.is_retryable();
    let message = match &error {
        SdkError::InstanceMessage { message, .. } => message.clone(),
        other => other.to_string(),
    };
    InstanceMessageError::new_err((code, message, retryable))
}
