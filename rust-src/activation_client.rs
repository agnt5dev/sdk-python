//! Feature-gated Python bridge for durable activation V1.

use agnt5_sdk_core::client::EngineClient;
use agnt5_sdk_core::error::{ErrorCode, SdkError};
use agnt5_sdk_core::pb::{
    activation_payload, ActivationEvidence, ActivationExternalOutcomeCertainty, ActivationPayload,
    ActivationStatus, ActivationUsage, BeginActivationRequest, ChildActivationLinkage,
    CommitApprovalWaitRequest, CompleteActivationRequest, FailActivationRequest, ModelCallBounds,
};
use agnt5_sdk_core::runtime_adapter::{ActivationAdapter, ActivationDecision};
use agnt5_sdk_core::worker::Worker as CoreWorker;
use futures::FutureExt;
use pyo3::prelude::*;
use pyo3_async_runtimes::tokio::future_into_py;
use std::sync::{Arc, Mutex as StdMutex};
use tokio::sync::Mutex;

use crate::worker::PyWorker;

const NATIVE_ACTIVATION_ERROR_PREFIX: &str = "AGNT5_ACTIVATION_ERROR:";

fn inline_evidence(entries: Vec<(String, Vec<u8>, Vec<u8>)>) -> Vec<ActivationEvidence> {
    entries
        .into_iter()
        .map(|(evidence_type, payload, sha256)| ActivationEvidence {
            evidence_type,
            payload: Some(ActivationPayload {
                value: Some(activation_payload::Value::InlineData(payload)),
            }),
            sha256,
        })
        .collect()
}

fn activation_error_code(code: ErrorCode) -> &'static str {
    match code {
        ErrorCode::DurabilityUnavailable => "DURABILITY_UNAVAILABLE",
        ErrorCode::NondeterministicReplay => "NON_DETERMINISTIC_REPLAY",
        ErrorCode::StaleAuthority => "STALE_AUTHORITY",
        ErrorCode::ActivationCancelled => "CANCELLED",
        ErrorCode::ActivationContended => "CONTENDED",
        ErrorCode::PayloadConflict => "PAYLOAD_CONFLICT",
        ErrorCode::IllegalTransition => "ILLEGAL_TRANSITION",
        ErrorCode::StateVersionConflict => "STATE_VERSION_CONFLICT",
        ErrorCode::RequiredChildUnresolved => "REQUIRED_CHILD_UNRESOLVED",
        ErrorCode::InvalidInput | ErrorCode::InvalidMessage | ErrorCode::InvalidState => {
            "INVALID_ARGUMENT"
        }
        _ => "UNKNOWN_OUTCOME",
    }
}

fn bridge_error(
    code: &str,
    message: impl Into<String>,
    activation_id: &str,
    attempt: u32,
) -> PyErr {
    let payload = serde_json::json!({
        "code": code,
        "message": message.into(),
        "activationId": activation_id,
        "attempt": attempt,
    });
    pyo3::exceptions::PyRuntimeError::new_err(format!("{NATIVE_ACTIVATION_ERROR_PREFIX}{payload}"))
}

fn activation_error(error: SdkError) -> PyErr {
    let code = activation_error_code(error.code());
    let (message, activation_id, attempt) = match error {
        SdkError::Activation {
            message,
            activation_id,
            attempt,
            ..
        } => (
            message,
            activation_id.unwrap_or_default(),
            attempt.unwrap_or_default(),
        ),
        other => (other.to_string(), String::new(), 0),
    };
    bridge_error(code, message, &activation_id, attempt)
}

#[pyclass]
pub struct PyActivationClient {
    adapter: Arc<Mutex<Option<ActivationAdapter>>>,
    endpoint: String,
    worker: Option<Arc<StdMutex<Option<CoreWorker>>>>,
}

#[pyclass]
#[derive(Clone)]
pub struct PyActivationDecision {
    #[pyo3(get)]
    pub kind: String,
    #[pyo3(get)]
    pub activation_id: String,
    #[pyo3(get)]
    pub attempt: u32,
    #[pyo3(get)]
    pub accepted_journal_offset: u64,
    #[pyo3(get)]
    pub fence_token: Vec<u8>,
    #[pyo3(get)]
    pub replay_output: Option<Vec<u8>>,
    #[pyo3(get)]
    pub message: String,
    /// The request a person must answer, on `APPROVAL_REQUIRED`.
    #[pyo3(get)]
    pub request_id: String,
    /// The JSON the call returns instead of running, on `DENIED`.
    #[pyo3(get)]
    pub policy_result: Option<Vec<u8>>,
    /// Why the call was refused, on `DENIED`.
    #[pyo3(get)]
    pub policy_reason: String,
    /// The output-token limit the runtime reserved for a model call on a
    /// run with a cost cap, on `EXECUTE`. The worker sends it to the
    /// provider so the call can't spend more than was reserved.
    #[pyo3(get)]
    pub spend_max_output_tokens: Option<u32>,
    /// What the runtime reserved for that call, in micro-dollars.
    #[pyo3(get)]
    pub spend_reservation_micros: Option<i64>,
    /// The receipt's error code, on `UNKNOWN_OUTCOME`, such as
    /// `run_cost_cap` for a call the run's cost cap refused.
    #[pyo3(get)]
    pub error_code: String,
    /// The receipt's inline error data, on `UNKNOWN_OUTCOME`.
    #[pyo3(get)]
    pub error_data: Option<Vec<u8>>,
    /// The error data an earlier attempt recorded, on `UNKNOWN_OUTCOME`.
    #[pyo3(get)]
    pub failure_data: Option<Vec<u8>>,
}

impl PyActivationDecision {
    /// A decision with no receipt fields set; each outcome fills its own.
    fn empty(kind: &str, activation_id: String) -> Self {
        Self {
            kind: kind.to_string(),
            activation_id,
            attempt: 0,
            accepted_journal_offset: 0,
            fence_token: Vec::new(),
            replay_output: None,
            message: String::new(),
            request_id: String::new(),
            policy_result: None,
            policy_reason: String::new(),
            spend_max_output_tokens: None,
            spend_reservation_micros: None,
            error_code: String::new(),
            error_data: None,
            failure_data: None,
        }
    }
}

#[pyclass]
#[derive(Clone)]
pub struct PyApprovalWaitReceipt {
    #[pyo3(get)]
    pub wait_id: String,
    #[pyo3(get)]
    pub accepted_journal_offset: u64,
    #[pyo3(get)]
    pub replayed: bool,
}

#[pyclass]
#[derive(Clone)]
pub struct PyActivationCompletionReceipt {
    #[pyo3(get)]
    pub activation_id: String,
    #[pyo3(get)]
    pub attempt: u32,
    #[pyo3(get)]
    pub accepted_journal_offset: u64,
    #[pyo3(get)]
    pub replayed: bool,
}

#[pyclass]
#[derive(Clone)]
pub struct PyActivationFailureReceipt {
    #[pyo3(get)]
    pub activation_id: String,
    #[pyo3(get)]
    pub attempt: u32,
    #[pyo3(get)]
    pub accepted_journal_offset: u64,
    #[pyo3(get)]
    pub status: String,
    #[pyo3(get)]
    pub replayed: bool,
}

impl PyActivationClient {
    async fn flush_worker_events(
        worker: Option<Arc<StdMutex<Option<CoreWorker>>>>,
        run_id: &str,
    ) -> PyResult<()> {
        let Some(worker) = worker else {
            return Ok(());
        };
        let core_worker = worker
            .lock()
            .map_err(|error| {
                pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "Failed to lock worker before activation: {error}"
                ))
            })?
            .as_ref()
            .cloned()
            .ok_or_else(|| {
                pyo3::exceptions::PyRuntimeError::new_err(
                    "Worker is not initialized before activation",
                )
            })?;
        core_worker
            .flush_run_events_before_durable_write(run_id)
            .await
            .map_err(activation_error)
    }

    async fn connected_adapter(
        adapter: Arc<Mutex<Option<ActivationAdapter>>>,
        endpoint: String,
    ) -> PyResult<ActivationAdapter> {
        let mut guard = adapter.lock().await;
        if guard.is_none() {
            let client = EngineClient::connect(&endpoint)
                .await
                .map_err(activation_error)?;
            *guard = Some(ActivationAdapter::new(client));
        }
        Ok(guard
            .as_ref()
            .expect("activation adapter initialized")
            .clone())
    }
}

/// Awaits one activation call, dropping the cached engine connection if it
/// panics so the next call reconnects instead of reusing a channel the panic
/// may have left broken (AGNT5-1260). The panic then continues, and
/// pyo3-async-runtimes raises it to Python as "rust future panicked: <message>".
async fn reconnect_after_panic<A, T>(
    adapter: Arc<Mutex<Option<A>>>,
    call: impl std::future::Future<Output = T>,
) -> T {
    match std::panic::AssertUnwindSafe(call).catch_unwind().await {
        Ok(result) => result,
        Err(payload) => {
            tracing::error!("native activation call panicked; reconnecting the engine client");
            *adapter.lock().await = None;
            std::panic::resume_unwind(payload)
        }
    }
}

/// A model call's usage as Python passes it: tokens in, tokens out, cost in
/// dollars, latency in milliseconds, provider, model and cached tokens.
type PyActivationUsage = (i64, i64, f64, i64, String, String, i64);

/// The usage a failed activation reports, when Python passed one. A model
/// call the provider billed before it failed still counts against the run's
/// cost cap, so its usage goes with the failure; anything else sends none.
fn failure_usage(usage: Option<PyActivationUsage>) -> Option<ActivationUsage> {
    usage.map(
        |(tokens_in, tokens_out, cost_usd, latency_ms, provider, model, cached_tokens)| {
            ActivationUsage {
                tokens_in,
                tokens_out,
                cost_usd,
                latency_ms,
                provider,
                model,
                cached_tokens,
            }
        },
    )
}

fn decision_to_python(decision: ActivationDecision) -> PyResult<PyActivationDecision> {
    match decision {
        ActivationDecision::Execute(receipt) => Ok(PyActivationDecision {
            attempt: receipt.attempt,
            accepted_journal_offset: receipt.accepted_journal_offset,
            fence_token: receipt.fence_token,
            spend_max_output_tokens: receipt.spend.map(|spend| spend.max_output_tokens),
            spend_reservation_micros: receipt.spend.map(|spend| spend.reservation_micros),
            ..PyActivationDecision::empty("EXECUTE", receipt.activation_id)
        }),
        ActivationDecision::Replay(receipt) => {
            let replay_output = match receipt.result.value {
                Some(activation_payload::Value::InlineData(value)) => value,
                Some(activation_payload::Value::Reference(_)) => {
                    return Err(bridge_error(
                        "REFERENCE_REQUIRED",
                        "Python activation replay does not yet support referenced payloads",
                        &receipt.activation_id,
                        receipt.attempt,
                    ));
                }
                None => {
                    return Err(bridge_error(
                        "UNKNOWN_OUTCOME",
                        "activation replay receipt has no canonical payload",
                        &receipt.activation_id,
                        receipt.attempt,
                    ));
                }
            };
            Ok(PyActivationDecision {
                attempt: receipt.attempt,
                accepted_journal_offset: receipt.accepted_journal_offset,
                replay_output: Some(replay_output),
                ..PyActivationDecision::empty("REPLAY", receipt.activation_id)
            })
        }
        ActivationDecision::Wait {
            activation_id,
            receipt,
        } => Ok(PyActivationDecision {
            attempt: receipt.attempt,
            accepted_journal_offset: receipt.accepted_journal_offset,
            message: "activation attempt is owned by another worker session".to_string(),
            ..PyActivationDecision::empty("WAIT", activation_id)
        }),
        ActivationDecision::Conflict {
            activation_id,
            receipt,
        } => Ok(PyActivationDecision {
            message: receipt.message,
            ..PyActivationDecision::empty("CONFLICT", activation_id)
        }),
        ActivationDecision::Cancelled {
            activation_id,
            attempt,
            accepted_journal_offset,
        } => Ok(PyActivationDecision {
            attempt,
            accepted_journal_offset,
            message: "activation is cancelled".to_string(),
            ..PyActivationDecision::empty("CANCELLED", activation_id)
        }),
        ActivationDecision::UnknownOutcome {
            activation_id,
            receipt,
        } => {
            // A refusal such as `run_cost_cap` carries its numbers here, so
            // Python can raise an error that names them. Only inline data
            // is read: a refusal's payload is a few bytes of JSON.
            let error_data = match receipt.error_data.and_then(|payload| payload.value) {
                Some(activation_payload::Value::InlineData(value)) => Some(value),
                _ => None,
            };
            Ok(PyActivationDecision {
                accepted_journal_offset: receipt.accepted_journal_offset,
                message: receipt.error_code.clone(),
                error_code: receipt.error_code,
                // A caller that already handed this failure to its own
                // caller, such as an agent that gave it to the model,
                // needs the same error again to replay the same way.
                failure_data: error_data.clone(),
                error_data,
                ..PyActivationDecision::empty("UNKNOWN_OUTCOME", activation_id)
            })
        }
        ActivationDecision::ApprovalRequired {
            activation_id,
            request_id,
        } => Ok(PyActivationDecision {
            message: "the call waits for a person's approval".to_string(),
            request_id,
            ..PyActivationDecision::empty("APPROVAL_REQUIRED", activation_id)
        }),
        ActivationDecision::Denied {
            activation_id,
            result,
            reason,
        } => Ok(PyActivationDecision {
            message: format!("the call was refused: {reason}"),
            policy_result: Some(result),
            policy_reason: reason,
            ..PyActivationDecision::empty("DENIED", activation_id)
        }),
    }
}

fn status_name(status: ActivationStatus) -> &'static str {
    match status {
        ActivationStatus::Active => "ACTIVE",
        ActivationStatus::RetryReady => "RETRY_READY",
        ActivationStatus::Completed => "COMPLETED",
        ActivationStatus::Failed => "FAILED",
        ActivationStatus::Suspended => "SUSPENDED",
        ActivationStatus::Cancelled => "CANCELLED",
        ActivationStatus::UnknownOutcome => "UNKNOWN_OUTCOME",
        ActivationStatus::Unspecified => "UNSPECIFIED",
    }
}

#[pymethods]
impl PyActivationClient {
    #[new]
    #[pyo3(signature = (endpoint = None, worker = None))]
    pub fn new(endpoint: Option<String>, worker: Option<PyRef<'_, PyWorker>>) -> Self {
        let endpoint = endpoint
            .or_else(|| std::env::var("AGNT5_ENGINE_URL").ok())
            .or_else(|| std::env::var("AGNT5_COORDINATOR_ENDPOINT").ok())
            .unwrap_or_else(|| "http://localhost:34186".to_string());
        Self {
            adapter: Arc::new(Mutex::new(None)),
            endpoint,
            worker: worker.map(|worker| worker.worker.clone()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        project_id,
        run_id,
        parent_activation_id,
        kind,
        stable_key,
        input_digest,
        definition_digest,
        recovery_policy,
        worker_session_id,
        run_authority,
        lease_authority,
        child,
        display_name,
        input_data,
        display_parent_correlation_id,
        requires_confirmation,
        model_bounds = None,
    ))]
    fn begin_activation<'py>(
        &self,
        py: Python<'py>,
        project_id: String,
        run_id: String,
        parent_activation_id: String,
        kind: i32,
        stable_key: String,
        input_digest: Vec<u8>,
        definition_digest: Vec<u8>,
        recovery_policy: i32,
        worker_session_id: String,
        run_authority: Vec<u8>,
        lease_authority: Vec<u8>,
        child: Option<(String, String, String, Vec<u8>, i32)>,
        display_name: String,
        input_data: Vec<u8>,
        display_parent_correlation_id: String,
        requires_confirmation: bool,
        // (provider, model, max_output_tokens, input_bytes) on a model call,
        // so a run with a cost cap can reserve the call before it runs.
        model_bounds: Option<(String, String, u32, u64)>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let adapter = self.adapter.clone();
        let endpoint = self.endpoint.clone();
        let worker = self.worker.clone();
        future_into_py(
            py,
            reconnect_after_panic(self.adapter.clone(), async move {
                Self::flush_worker_events(worker, &run_id).await?;
                let mut adapter = Self::connected_adapter(adapter, endpoint).await?;
                let decision = adapter
                    .begin(BeginActivationRequest {
                        project_id,
                        run_id,
                        parent_activation_id,
                        kind,
                        stable_key,
                        input_digest,
                        definition_digest,
                        recovery_policy,
                        worker_session_id,
                        run_authority,
                        lease_authority,
                        child: child.map(
                            |(
                                child_key,
                                child_run_id,
                                child_session_id,
                                child_definition_digest,
                                join_policy,
                            )| ChildActivationLinkage {
                                child_key,
                                child_run_id,
                                child_session_id,
                                child_definition_digest,
                                join_policy,
                            },
                        ),
                        display_name,
                        input_data,
                        display_parent_correlation_id,
                        requires_confirmation,
                        model_bounds: model_bounds.map(
                            |(provider, model, max_output_tokens, input_bytes)| ModelCallBounds {
                                provider,
                                model,
                                max_output_tokens,
                                input_bytes,
                            },
                        ),
                        ..Default::default()
                    })
                    .await
                    .map_err(activation_error)?;
                decision_to_python(decision)
            }),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn complete_activation<'py>(
        &self,
        py: Python<'py>,
        project_id: String,
        run_id: String,
        activation_id: String,
        attempt: u32,
        fence_token: Vec<u8>,
        output: Vec<u8>,
        output_digest: Vec<u8>,
        tokens_in: i64,
        tokens_out: i64,
        cost_usd: f64,
        latency_ms: i64,
        provider: String,
        model: String,
        cached_tokens: i64,
        evidence: Vec<(String, Vec<u8>, Vec<u8>)>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let adapter = self.adapter.clone();
        let endpoint = self.endpoint.clone();
        let worker = self.worker.clone();
        future_into_py(
            py,
            reconnect_after_panic(self.adapter.clone(), async move {
                Self::flush_worker_events(worker, &run_id).await?;
                let mut adapter = Self::connected_adapter(adapter, endpoint).await?;
                let receipt = adapter
                    .complete(CompleteActivationRequest {
                        project_id,
                        run_id,
                        activation_id,
                        attempt,
                        fence_token,
                        output: Some(ActivationPayload {
                            value: Some(activation_payload::Value::InlineData(output)),
                        }),
                        output_digest,
                        state_mutations: Vec::new(),
                        outbox_intents: Vec::new(),
                        usage: Some(ActivationUsage {
                            tokens_in,
                            tokens_out,
                            cost_usd,
                            latency_ms,
                            provider,
                            model,
                            cached_tokens,
                        }),
                        evidence: inline_evidence(evidence),
                    })
                    .await
                    .map_err(activation_error)?;
                Ok(PyActivationCompletionReceipt {
                    activation_id: receipt.activation_id,
                    attempt: receipt.attempt,
                    accepted_journal_offset: receipt.accepted_journal_offset,
                    replayed: receipt.replayed,
                })
            }),
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        project_id,
        run_id,
        activation_id,
        attempt,
        fence_token,
        error_code,
        error_data,
        retryable,
        external_outcome_certainty,
        evidence,
        latency_ms,
        usage = None,
    ))]
    fn fail_activation<'py>(
        &self,
        py: Python<'py>,
        project_id: String,
        run_id: String,
        activation_id: String,
        attempt: u32,
        fence_token: Vec<u8>,
        error_code: String,
        error_data: Vec<u8>,
        retryable: bool,
        external_outcome_certainty: String,
        evidence: Vec<(String, Vec<u8>, Vec<u8>)>,
        latency_ms: i64,
        // What a model call billed before it failed, when the provider
        // reported it; None for every other failure.
        usage: Option<PyActivationUsage>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if external_outcome_certainty != "UNKNOWN" {
            return Err(bridge_error(
                "INVALID_ARGUMENT",
                "Python V1 failure bridge currently requires UNKNOWN external outcome certainty",
                &activation_id,
                attempt,
            ));
        }
        let adapter = self.adapter.clone();
        let endpoint = self.endpoint.clone();
        let worker = self.worker.clone();
        future_into_py(
            py,
            reconnect_after_panic(self.adapter.clone(), async move {
                Self::flush_worker_events(worker, &run_id).await?;
                let mut adapter = Self::connected_adapter(adapter, endpoint).await?;
                let receipt = adapter
                    .fail(FailActivationRequest {
                        project_id,
                        run_id,
                        activation_id,
                        attempt,
                        fence_token,
                        error_code,
                        error_data: Some(ActivationPayload {
                            value: Some(activation_payload::Value::InlineData(error_data)),
                        }),
                        retryable,
                        external_outcome_certainty: ActivationExternalOutcomeCertainty::Unknown
                            as i32,
                        evidence: inline_evidence(evidence),
                        latency_ms,
                        usage: failure_usage(usage),
                    })
                    .await
                    .map_err(activation_error)?;
                Ok(PyActivationFailureReceipt {
                    activation_id: receipt.activation_id,
                    attempt: receipt.attempt,
                    accepted_journal_offset: receipt.accepted_journal_offset,
                    status: status_name(receipt.status).to_string(),
                    replayed: receipt.replayed,
                })
            }),
        )
    }

    /// Commit the approval wait for the requests this attempt got. The
    /// runtime writes the requests and the run's pause, and releases the
    /// lease; a repeat of the same ids replays the first commit.
    #[allow(clippy::too_many_arguments)]
    fn commit_approval_wait<'py>(
        &self,
        py: Python<'py>,
        project_id: String,
        run_id: String,
        worker_session_id: String,
        run_authority: Vec<u8>,
        lease_authority: Vec<u8>,
        request_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let adapter = self.adapter.clone();
        let endpoint = self.endpoint.clone();
        let worker = self.worker.clone();
        future_into_py(
            py,
            reconnect_after_panic(self.adapter.clone(), async move {
                Self::flush_worker_events(worker, &run_id).await?;
                let mut adapter = Self::connected_adapter(adapter, endpoint).await?;
                let receipt = adapter
                    .commit_approval_wait(CommitApprovalWaitRequest {
                        project_id,
                        run_id,
                        worker_session_id,
                        run_authority,
                        lease_authority,
                        request_ids,
                    })
                    .await
                    .map_err(activation_error)?;
                Ok(PyApprovalWaitReceipt {
                    wait_id: receipt.wait_id,
                    accepted_journal_offset: receipt.accepted_journal_offset,
                    replayed: receipt.replayed,
                })
            }),
        )
    }
}

pub fn register_activation_client(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyActivationClient>()?;
    m.add_class::<PyApprovalWaitReceipt>()?;
    m.add_class::<PyActivationDecision>()?;
    m.add_class::<PyActivationCompletionReceipt>()?;
    m.add_class::<PyActivationFailureReceipt>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_panicking_activation_call_drops_the_cached_connection() {
        let adapter = Arc::new(Mutex::new(Some("engine client")));

        let ok = reconnect_after_panic(adapter.clone(), async { 7 }).await;
        assert_eq!(ok, 7);
        assert!(adapter.lock().await.is_some());

        let panicked = tokio::spawn(reconnect_after_panic(adapter.clone(), async {
            panic!("engine channel poisoned: {}", std::hint::black_box(3))
        }))
        .await
        .unwrap_err();
        let payload = panicked.into_panic();
        assert_eq!(
            payload.downcast_ref::<String>().map(String::as_str),
            Some("engine channel poisoned: 3"),
            "the panic reaches Python unchanged"
        );
        assert!(adapter.lock().await.is_none(), "the next call reconnects");
    }

    #[test]
    fn wait_message_does_not_expose_worker_session_authority() {
        let secret_session = "agnt5ws1.payload.signature";
        let decision = ActivationDecision::Wait {
            activation_id: "activation-1".to_string(),
            receipt: agnt5_sdk_core::pb::ActivationWaitReceipt {
                attempt: 2,
                active_worker_session_id: secret_session.to_string(),
                accepted_journal_offset: 7,
            },
        };

        let converted = decision_to_python(decision).expect("WAIT decision");

        assert_eq!(
            converted.message,
            "activation attempt is owned by another worker session"
        );
        assert!(!converted.message.contains(secret_session));
    }

    #[test]
    fn an_unknown_outcome_reaches_python_with_the_recorded_failure() {
        let recorded = br#"{"message":"boom","type":"ValueError"}"#.to_vec();
        let decision = ActivationDecision::UnknownOutcome {
            activation_id: "activation-1".to_string(),
            receipt: agnt5_sdk_core::pb::ActivationUnknownOutcomeReceipt {
                error_code: "TOOL_FAILED".to_string(),
                error_data: Some(ActivationPayload {
                    value: Some(activation_payload::Value::InlineData(recorded.clone())),
                }),
                accepted_journal_offset: 9,
            },
        };

        let converted = decision_to_python(decision).expect("UNKNOWN_OUTCOME decision");

        assert_eq!(converted.message, "TOOL_FAILED");
        assert_eq!(converted.failure_data, Some(recorded));
    }

    #[test]
    fn an_unknown_outcome_without_inline_failure_data_reaches_python_without_it() {
        let decision = ActivationDecision::UnknownOutcome {
            activation_id: "activation-1".to_string(),
            receipt: agnt5_sdk_core::pb::ActivationUnknownOutcomeReceipt {
                error_code: "WORKER_LOST".to_string(),
                error_data: None,
                accepted_journal_offset: 9,
            },
        };

        let converted = decision_to_python(decision).expect("UNKNOWN_OUTCOME decision");

        assert_eq!(converted.message, "WORKER_LOST");
        assert_eq!(converted.failure_data, None);
    }

    #[test]
    fn the_policys_outcomes_reach_python_with_their_receipts() {
        let approval = decision_to_python(ActivationDecision::ApprovalRequired {
            activation_id: "activation-1".to_string(),
            request_id: "request-1".to_string(),
        })
        .expect("APPROVAL_REQUIRED decision");
        assert_eq!(approval.kind, "APPROVAL_REQUIRED");
        assert_eq!(approval.request_id, "request-1");
        assert!(approval.fence_token.is_empty(), "no attempt was started");

        let denied = decision_to_python(ActivationDecision::Denied {
            activation_id: "activation-2".to_string(),
            result: br#"{"error":"rejected"}"#.to_vec(),
            reason: "rejected".to_string(),
        })
        .expect("DENIED decision");
        assert_eq!(denied.kind, "DENIED");
        assert_eq!(
            denied.policy_result.as_deref(),
            Some(br#"{"error":"rejected"}"#.as_slice())
        );
        assert_eq!(denied.policy_reason, "rejected");
        assert!(denied.fence_token.is_empty());
    }

    #[test]
    fn an_execute_decision_carries_its_spend_receipt() {
        let decision = decision_to_python(ActivationDecision::Execute(
            agnt5_sdk_core::runtime_adapter::ActivationExecutionReceipt {
                activation_id: "activation-1".to_string(),
                attempt: 1,
                fence_token: b"fence".to_vec(),
                accepted_journal_offset: 4,
                spend: Some(agnt5_sdk_core::pb::ActivationSpendReceipt {
                    max_output_tokens: 4096,
                    reservation_micros: 61_440,
                }),
            },
        ))
        .expect("EXECUTE decision");
        assert_eq!(decision.kind, "EXECUTE");
        assert_eq!(decision.spend_max_output_tokens, Some(4096));
        assert_eq!(decision.spend_reservation_micros, Some(61_440));

        let uncapped = decision_to_python(ActivationDecision::Execute(
            agnt5_sdk_core::runtime_adapter::ActivationExecutionReceipt {
                activation_id: "activation-2".to_string(),
                attempt: 1,
                fence_token: b"fence".to_vec(),
                accepted_journal_offset: 5,
                spend: None,
            },
        ))
        .expect("EXECUTE decision");
        assert_eq!(uncapped.spend_max_output_tokens, None);
        assert_eq!(uncapped.spend_reservation_micros, None);
    }

    #[test]
    fn a_failure_carries_the_usage_python_passed_and_none_otherwise() {
        assert_eq!(failure_usage(None), None);
        assert_eq!(
            failure_usage(Some((
                120,
                40,
                0.0,
                900,
                "anthropic".to_string(),
                "anthropic/claude-sonnet-5".to_string(),
                16,
            ))),
            Some(ActivationUsage {
                tokens_in: 120,
                tokens_out: 40,
                cost_usd: 0.0,
                latency_ms: 900,
                provider: "anthropic".to_string(),
                model: "anthropic/claude-sonnet-5".to_string(),
                cached_tokens: 16,
            })
        );
    }

    #[test]
    fn a_refused_call_reaches_python_with_its_code_and_data() {
        let data = br#"{"cap_micros":1000000,"spent_micros":50000,"reservation_micros":960000}"#;
        let decision = decision_to_python(ActivationDecision::UnknownOutcome {
            activation_id: "activation-1".to_string(),
            receipt: agnt5_sdk_core::pb::ActivationUnknownOutcomeReceipt {
                error_code: "run_cost_cap".to_string(),
                error_data: Some(ActivationPayload {
                    value: Some(activation_payload::Value::InlineData(data.to_vec())),
                }),
                accepted_journal_offset: 9,
            },
        })
        .expect("UNKNOWN_OUTCOME decision");
        assert_eq!(decision.kind, "UNKNOWN_OUTCOME");
        assert_eq!(decision.error_code, "run_cost_cap");
        assert_eq!(decision.message, "run_cost_cap");
        assert_eq!(decision.error_data.as_deref(), Some(data.as_slice()));
        assert_eq!(decision.accepted_journal_offset, 9);
    }

    #[test]
    fn preserves_required_child_error_code() {
        assert_eq!(
            activation_error_code(ErrorCode::RequiredChildUnresolved),
            "REQUIRED_CHILD_UNRESOLVED"
        );
    }
}
