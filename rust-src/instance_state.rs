//! Python bridge for an agent instance's durable state, changed and read
//! from one of the instance's runs.
//!
//! `ctx.state` in an instance run builds its public types from these plain
//! values. A conflict or refusal is a change's `outcome`, not an exception,
//! so Python raises its own typed error with the runtime's reason. A refused
//! request arrives as `InstanceStateError(code, message, retryable)`, with
//! sdk-core's `ErrorCode` in SCREAMING_SNAKE form, as for instance timers.

use agnt5_sdk_core::error::SdkError;
use agnt5_sdk_core::instance_state::{
    ChangeOutcome, InstanceStateChangeResult, InstanceStateEntryInfo, InstanceStateHistory,
    InstanceStateRead, InstanceStateVersionInfo, KeptRead,
};
use pyo3::create_exception;
use pyo3::prelude::*;

create_exception!(
    _core,
    InstanceStateError,
    pyo3::exceptions::PyException,
    "An instance-state request the runtime refused. args are (code, message, retryable)."
);

/// The runtime's answer to a change.
#[pyclass(frozen)]
#[derive(Clone)]
pub struct PyInstanceStateChange {
    /// `applied`, `unchanged`, `conflict` or `refused`.
    #[pyo3(get)]
    pub outcome: String,
    #[pyo3(get)]
    pub reason: Option<String>,
    #[pyo3(get)]
    pub message: String,
    #[pyo3(get)]
    pub key: String,
    #[pyo3(get)]
    pub value_version: Option<u64>,
    #[pyo3(get)]
    pub state_version: u64,
    #[pyo3(get)]
    pub current_version: Option<u64>,
    #[pyo3(get)]
    pub limit: Option<String>,
    #[pyo3(get)]
    pub ephemeral: bool,
    #[pyo3(get)]
    pub offset: u64,
}

impl From<InstanceStateChangeResult> for PyInstanceStateChange {
    fn from(result: InstanceStateChangeResult) -> Self {
        let outcome = match result.outcome {
            ChangeOutcome::Applied => "applied",
            ChangeOutcome::Unchanged => "unchanged",
            ChangeOutcome::Conflict => "conflict",
            ChangeOutcome::Refused => "refused",
            // A newer runtime's outcome this SDK can't name: Python refuses
            // it rather than guess whether the change committed.
            _ => "unknown",
        };
        Self {
            outcome: outcome.to_string(),
            reason: result.reason,
            message: result.message,
            key: result.key,
            value_version: result.value_version,
            state_version: result.state_version,
            current_version: result.current_version,
            limit: result.limit,
            ephemeral: result.ephemeral,
            offset: result.offset,
        }
    }
}

/// One value, as a read answered it.
#[pyclass(frozen)]
#[derive(Clone)]
pub struct PyInstanceStateEntry {
    #[pyo3(get)]
    pub key: String,
    /// The value, as JSON; empty for a listing.
    #[pyo3(get)]
    pub value: Vec<u8>,
    #[pyo3(get)]
    pub version: Option<u64>,
    #[pyo3(get)]
    pub label: String,
    #[pyo3(get)]
    pub ephemeral: bool,
    #[pyo3(get)]
    pub size: u64,
    #[pyo3(get)]
    pub named_key: Option<String>,
    #[pyo3(get)]
    pub model_proposed: bool,
}

impl From<InstanceStateEntryInfo> for PyInstanceStateEntry {
    fn from(entry: InstanceStateEntryInfo) -> Self {
        Self {
            key: entry.key,
            value: entry.value,
            version: entry.version,
            label: entry.label,
            ephemeral: entry.ephemeral,
            size: entry.size,
            named_key: entry.named_key,
            model_proposed: entry.model_proposed,
        }
    }
}

/// The runtime's answer to a read, with the bytes it came as, which the run
/// sends back to keep the read.
#[pyclass(frozen)]
#[derive(Clone)]
pub struct PyInstanceStateRead {
    #[pyo3(get)]
    pub entries: Vec<PyInstanceStateEntry>,
    #[pyo3(get)]
    pub state_version: u64,
    #[pyo3(get)]
    pub starting_version: Option<u64>,
    #[pyo3(get)]
    pub kept: bool,
    #[pyo3(get)]
    pub encoded: Vec<u8>,
}

impl From<InstanceStateRead> for PyInstanceStateRead {
    fn from(read: InstanceStateRead) -> Self {
        Self {
            entries: read.entries.into_iter().map(Into::into).collect(),
            state_version: read.state_version,
            starting_version: read.starting_version,
            kept: read.kept,
            encoded: read.encoded,
        }
    }
}

/// One entry of the change log.
#[pyclass(frozen)]
#[derive(Clone)]
pub struct PyInstanceStateVersion {
    #[pyo3(get)]
    pub number: u64,
    #[pyo3(get)]
    pub keys: Vec<String>,
    #[pyo3(get)]
    pub actor: String,
    #[pyo3(get)]
    pub cause: Option<String>,
    #[pyo3(get)]
    pub created_at_ns: i64,
    #[pyo3(get)]
    pub edit_id: Option<String>,
    #[pyo3(get)]
    pub model_proposed: bool,
    #[pyo3(get)]
    pub run_id: Option<String>,
    #[pyo3(get)]
    pub step: Option<String>,
}

impl From<InstanceStateVersionInfo> for PyInstanceStateVersion {
    fn from(version: InstanceStateVersionInfo) -> Self {
        Self {
            number: version.number,
            keys: version.keys,
            actor: version.actor,
            cause: version.cause,
            created_at_ns: version.created_at_ns,
            edit_id: version.edit_id,
            model_proposed: version.model_proposed,
            run_id: version.run_id,
            step: version.step,
        }
    }
}

/// The change log, newest first, and the instance's state version.
#[pyclass(frozen)]
#[derive(Clone)]
pub struct PyInstanceStateHistory {
    #[pyo3(get)]
    pub versions: Vec<PyInstanceStateVersion>,
    #[pyo3(get)]
    pub state_version: u64,
}

impl From<InstanceStateHistory> for PyInstanceStateHistory {
    fn from(history: InstanceStateHistory) -> Self {
        Self {
            versions: history.versions.into_iter().map(Into::into).collect(),
            state_version: history.state_version,
        }
    }
}

/// Reads as Python passes them: `(read_id, result)` pairs.
pub fn kept_reads(reads: Vec<(String, Vec<u8>)>) -> Vec<KeptRead> {
    reads
        .into_iter()
        .map(|(read_id, result)| KeptRead { read_id, result })
        .collect()
}

pub fn instance_state_error(error: SdkError) -> PyErr {
    let code = crate::instance_timers::error_code(error.code());
    let retryable = error.is_retryable();
    let message = match &error {
        SdkError::InstanceState { message, .. } => message.clone(),
        other => other.to_string(),
    };
    InstanceStateError::new_err((code, message, retryable))
}
